"""Model pipeline checks on made-up rows."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from fraud_detection.ieee.data import DAY_SECONDS
from fraud_detection.ieee.decide import (
    at_capacity,
    operating_cost,
    select_thresholds,
)
from fraud_detection.ieee.evaluate import main as evaluate
from fraud_detection.ieee.evaluate import row_costs, top_share
from fraud_detection.ieee.features import (
    FEATURE_SETS,
    FOLDS,
    HISTORY,
    Encoder,
    fold_masks,
    history_features,
    prepare,
)
from fraud_detection.ieee.train import main

ROOT = Path(__file__).resolve().parents[2]
SPLIT = ROOT / "configs" / "ieee_split.toml"
COSTS = {
    "fraud_loss_multiplier": 1.0,
    "manual_review_cost": 5.0,
    "false_decline_cost": 25.0,
    "max_manual_review_rate": 0.2,
    "review_catch_rate": 0.8,
}


def _write(directory: Path, rows: int = 2000, seed: int = 0) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    times = np.sort(rng.integers(0, 180 * DAY_SECONDS, rows))
    fraud = rng.random(rows) < 0.15
    rows_card = rng.integers(0, 30, rows)
    pd.DataFrame(
        {
            "TransactionID": np.arange(rows) + 1,
            "isFraud": fraud.astype(int),
            "TransactionDT": times,
            "TransactionAmt": np.round(rng.gamma(2, 40, rows) + 100 * fraud + 1, 2),
            "ProductCD": rng.choice(["a", "b"], rows),
            "card1": rows_card,
            "addr1": rng.choice([1.0, 2.0, np.nan], rows),
            # Low card numbers keep one proxy for life, so later rows are "seen".
            "D1": np.where(
                rows_card < 15, times // DAY_SECONDS, times // DAY_SECONDS % 3
            ),
            "V1": rng.random(rows) + fraud,
            "P_emaildomain": rng.choice(["x.test", "y.test"], rows),
            "R_emaildomain": rng.choice(["x.test", None], rows),
        }
    ).to_csv(directory / "train_transaction.csv", index=False)
    pd.DataFrame({"TransactionID": [1, 2], "DeviceType": ["t", "u"]}).to_csv(
        directory / "train_identity.csv", index=False
    )
    return directory


def test_history_matches_a_row_by_row_replay() -> None:
    rng = np.random.default_rng(1)
    frame = pd.DataFrame(
        {
            "TransactionDT": np.sort(rng.integers(0, 40, 300)) * 3600,
            "TransactionAmt": rng.integers(1, 100, 300).astype("float32"),
            "card1": rng.integers(0, 3, 300),
            "addr1": rng.choice([7.0, np.nan], 300, p=[0.9, 0.1]),
            "D1": 0.0,
        }
    )
    frame["D1"] = (frame["TransactionDT"] // DAY_SECONDS).astype("float32")

    result = history_features(frame)

    for index, row in frame.iterrows():
        if np.isnan(row["addr1"]):
            assert result.loc[index].isna().all()
            continue
        past = frame[
            (frame["TransactionDT"] < row["TransactionDT"])
            & (frame["card1"] == row["card1"])
            & (frame["addr1"] == row["addr1"])
        ]
        got = result.loc[index]
        assert got["hist_count"] == len(past)
        if past.empty:
            assert got[list(HISTORY[1:])].isna().all()
        else:
            mean = past["TransactionAmt"].mean()
            assert np.isclose(got["hist_mean_amount"], mean)
            assert np.isclose(got["hist_amount_ratio"], row["TransactionAmt"] / mean)
            assert got["hist_seconds_since"] == (
                row["TransactionDT"] - past["TransactionDT"].max()
            )


def test_encoder_learns_from_fitting_rows_only() -> None:
    fit = pd.DataFrame({"card1": [1, 1, 2] + list(range(3, 14)), "ProductCD": "a"})
    fit.loc[0, "ProductCD"] = "b"
    encoder = Encoder.fit(fit, ["card1", "ProductCD"])

    out = encoder.transform(
        pd.DataFrame({"card1": [1, 999, np.nan], "ProductCD": ["a", "new", None]})
    )

    assert encoder.names == ["card1", "ProductCD=a", "ProductCD=b"]
    assert np.isclose(out[0, 0], 2 / 14)
    assert out[1].tolist() == [0.0, 0.0, 0.0]
    assert np.isnan(out[2, 0])


def test_folds_stay_in_train_with_a_gap() -> None:
    frame = pd.DataFrame(
        {
            "TransactionDT": np.arange(200) * DAY_SECONDS,
            "split": ["train"] * 100 + ["validation"] * 100,
        }
    )
    for fold in FOLDS[:3]:
        fit, scored = fold_masks(frame, fold)
        times = frame["TransactionDT"]
        assert times[scored].min() - times[fit].max() > 7 * DAY_SECONDS
        assert times[scored].max() < 100 * DAY_SECONDS


def test_prepare_never_reads_test_rows_or_excluded_columns(tmp_path: Path) -> None:
    data = _write(tmp_path / "data")
    prepare(data, SPLIT, tmp_path / "one")
    frame = pd.read_csv(data / "train_transaction.csv")
    late = frame.index >= int(len(frame) * 0.9)
    frame.loc[late, "TransactionAmt"] = 99999.0
    frame.loc[late, "isFraud"] = 1
    frame.to_csv(data / "train_transaction.csv", index=False)
    prepare(data, SPLIT, tmp_path / "two")

    for path in (tmp_path / "one").glob("*.npy"):
        np.testing.assert_array_equal(
            np.load(path), np.load(tmp_path / "two" / path.name)
        )
    for feature_set in FEATURE_SETS:
        names = json.loads(
            (tmp_path / "one" / f"names_{feature_set}_3.json").read_text()
        )
        banned = {"TransactionID", "TransactionDT", "isFraud", "split", "anchor"}
        assert not banned & {name.split("=")[0] for name in names}
        assert ("V1" in names) == (feature_set == "full")


def test_thresholds_are_the_cheapest_within_capacity() -> None:
    rng = np.random.default_rng(3)
    scores = rng.random(60).round(2)
    y = (rng.random(60) < scores).astype(int)
    amounts = rng.gamma(2, 50, 60)

    chosen = select_thresholds(scores, y, amounts, COSTS)

    cuts = [*np.unique(scores), np.inf]
    costs = [
        outcome["cost_per_1000"]
        for low in cuts
        for high in cuts
        if low <= high
        and (outcome := operating_cost(scores, y, amounts, low, high, COSTS))[
            "review_rate"
        ]
        <= 0.2
    ]
    best = operating_cost(scores, y, amounts, *chosen, COSTS)
    assert best["review_rate"] <= 0.2
    assert np.isclose(best["cost_per_1000"], min(costs))


def test_run_writes_a_report_end_to_end(tmp_path: Path) -> None:
    config = tmp_path / "model.toml"
    config.write_text(
        "[search]\nseed = 42\nlogistic_trials = 1\nxgboost_trials = 1\n"
        "lightgbm_trials = 1\nthreads = 1\nminimum_pr_auc_gain = 0.01\n"
        "max_hours = 2.0\nserving_history = false\n"
    )
    common = [
        "--data-dir", str(_write(tmp_path / "data")),
        "--split-config", str(SPLIT),
        "--config", str(config),
        "--prepared", str(tmp_path / "prepared"),
        "--report", str(tmp_path / "report.md"),
        "--selected", str(tmp_path / "selected.json"),
        "--costs", str(ROOT / "configs" / "ieee_costs.toml"),
    ]  # fmt: skip

    assert main(["prepare", *common]) == 0
    assert main(["run", *common]) == 1  # not timed yet
    assert main(["time", *common]) == 0
    assert main(["run", *common]) == 0

    report = (tmp_path / "report.md").read_text()
    assert "## Calibration and thresholds: serving" in report
    assert "x.test" not in report
    assert report.count("What sets each threshold:") == len(FEATURE_SETS)
    selected = json.loads((tmp_path / "selected.json").read_text())
    assert set(selected["feature_sets"]) == set(FEATURE_SETS)
    assert set(HISTORY) <= set(selected["feature_sets"]["serving"]["dropped"])

    evaluation = tmp_path / "evaluation.toml"
    evaluation.write_text(
        "[evaluation]\nseed = 42\nbootstrap_samples = 20\n"
        "capacity_shares = [0.05]\n[sensitivity]\nmanual_review_cost = [1.0]\n"
    )
    shared = [
        *common[:8], "--selected", str(tmp_path / "selected.json"),
        "--evaluation", str(evaluation),
        "--scenarios", str(tmp_path / "scenarios.json"),
        "--report", str(tmp_path / "test.md"),
    ]  # fmt: skip
    for command in ("freeze", "rehearse", "score", "report"):
        assert evaluate([command, *shared]) == 0
    assert evaluate(["score", *shared]) == 1  # the test period is scored once
    result = (tmp_path / "test.md").read_text()
    assert "| full | seen |" in result and "| serving | unseen |" in result
    assert "x.test" not in result


def test_weighted_metrics_match_the_unweighted_ones() -> None:
    rng = np.random.default_rng(5)
    p = rng.random(500).round(2)
    y = (rng.random(500) < p).astype(int)
    amounts = rng.gamma(2, 50, 500)
    order = np.argsort(-p, kind="stable")

    for share in (0.01, 0.05, 0.3):
        assert np.allclose(
            top_share(order, y, np.ones(500), share), at_capacity(p, y, share)
        )
    cost = row_costs(p, y, amounts, 0.4, 0.7, COSTS)[0]
    assert np.isclose(
        cost.mean() * 1000,
        operating_cost(p, y, amounts, 0.4, 0.7, COSTS)["cost_per_1000"],
    )
