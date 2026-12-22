"""Phase 3: freeze the scenarios, score the test period once, then report.

``freeze`` picks the sensitivity thresholds on validation. ``rehearse`` renders
the report on the later half of validation. ``score`` fits on train and scores
the test period, and refuses to run twice. ``report`` renders its scores.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import subprocess
import tomllib
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from fraud_detection.ieee.data import (
    DAY_SECONDS,
    DEFAULT_CONFIG_PATH,
    DEFAULT_DATA_DIRECTORY,
    load_split_frame,
)
from fraud_detection.ieee.decide import apply_platt, rule_scores, select_thresholds
from fraud_detection.ieee.features import (
    FEATURE_SETS,
    Encoder,
    _aux,
    add_derived,
    feature_columns,
)
from fraud_detection.ieee.fit import MODELS
from fraud_detection.ieee.train import MODEL_CONFIG, PREPARED, load_settings, run_fit

LOGGER = logging.getLogger(__name__)
GROUPS = ("seen", "unseen", "no key")
COUNTED = ("pr_auc", "roc_auc", "brier", "cost_per_1000")


def proxy_keys(frame: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "card1": frame["card1"],
            "addr1": frame["addr1"],
            "anchor": frame["TransactionDT"] // DAY_SECONDS - frame["D1"],
        }
    )


def describe_rows(train: pd.DataFrame, rows: pd.DataFrame) -> dict:
    """Bootstrap cluster and seen/unseen group of each evaluated row.

    Seen means the whole proxy key appears among the training rows. Incomplete
    keys still cluster together, so no row is treated as independent by default.
    """
    keys = proxy_keys(rows)
    complete = keys.notna().all(axis=1).to_numpy()
    known = pd.MultiIndex.from_frame(proxy_keys(train).dropna())
    seen = pd.MultiIndex.from_frame(keys).isin(known)
    group = np.where(~complete, 2, np.where(seen, 0, 1)).astype(np.int8)
    cluster = keys.groupby(list(keys), dropna=False).ngroup().to_numpy()
    return {"cluster": cluster, "group": group}


def top_share(order, y, weight, share) -> tuple[float, float]:
    """Precision and recall in the top share of rows, rows counted by weight."""
    y, weight = y[order], weight[order]
    k = max(1, int(weight.sum() * share))
    taken = np.clip(k - (np.cumsum(weight) - weight), 0, weight)
    fraud = (taken * y).sum()
    return float(fraud / k), float(fraud / max(1, (weight * y).sum()))


def row_costs(p, y, amounts, review_at, decline_at, costs) -> tuple:
    decline = p >= decline_at
    review = (p >= review_at) & ~decline
    loss = np.where(y == 1, amounts * costs["fraud_loss_multiplier"], 0.0)
    cost = np.where(
        decline,
        costs["false_decline_cost"] * (y == 0),
        np.where(
            review,
            costs["manual_review_cost"] + (1 - costs["review_catch_rate"]) * loss,
            loss,
        ),
    )
    return cost, loss, review, decline


def measure(model: dict, data: dict, costs, shares, weight=None, order=None) -> dict:
    """Ranking, calibration and frozen-threshold results for one model."""
    p, y = model["p"], data["y"]
    w = np.ones(len(y)) if weight is None else weight
    order = np.argsort(-p, kind="stable") if order is None else order
    cost, loss, review, decline = row_costs(
        p, y, data["amount"], model["review_at"], model["decline_at"], costs
    )
    total, fraud = w.sum(), (w * y).sum()
    both = 0 < fraud < total
    out = {
        "rows": float(total),
        "fraud_rate": float(fraud / total) if total else np.nan,
        "pr_auc": float(average_precision_score(y, p, sample_weight=w))
        if fraud
        else np.nan,
        "roc_auc": float(roc_auc_score(y, p, sample_weight=w)) if both else np.nan,
        "brier": float((w * (p - y) ** 2).sum() / total),
        "mean_predicted": float((w * p).sum() / total),
        "cost_per_1000": float((w * cost).sum() * 1000 / total),
        "approve_all": float((w * loss).sum() * 1000 / total),
        "approve": float((w * (~review & ~decline)).sum()),
        "review": float((w * review).sum()),
        "decline": float((w * decline).sum()),
        "review_rate": float((w * review).sum() / total),
        "fraud_flagged": float((w * y * (review | decline)).sum() / max(1, fraud)),
        "fraud_declined": float((w * y * decline).sum() / max(1, fraud)),
        "decline_precision": float(
            (w * y * decline).sum() / max(1e-12, (w * decline).sum())
        ),
    }
    for share in shares:
        precision, recall = top_share(order, y, w, share)
        out[f"precision@{share}"] = precision
        out[f"recall@{share}"] = recall
    return out


def bootstrap(models: dict, data: dict, costs, shares, samples, seed) -> dict:
    """95% percentile intervals, resampling whole proxy customers.

    Both models see the same draws, which gives an interval for their gap. Rows
    of one group are those of a group only, so group intervals use the same draws.
    """
    _, cluster = np.unique(data["cluster"], return_inverse=True)
    count = cluster.max() + 1
    rng = np.random.default_rng(seed)
    orders = {n: np.argsort(-m["p"], kind="stable") for n, m in models.items()}
    draws: dict = {}
    for _ in range(samples):
        picks = np.bincount(rng.integers(0, count, count), minlength=count)
        weight = picks[cluster].astype("float64")
        for name, model in models.items():
            result = measure(model, data, costs, shares, weight, orders[name])
            for metric, value in result.items():
                draws.setdefault((name, "all", metric), []).append(value)
            for index, group in enumerate(GROUPS):
                part = weight * (data["group"] == index)
                if not part.sum():
                    continue
                result = measure(model, data, costs, shares, part, orders[name])
                for metric in (*COUNTED, "fraud_flagged"):
                    draws.setdefault((name, group, metric), []).append(result[metric])
    full, serving = (draws["full", "all", "pr_auc"], draws["serving", "all", "pr_auc"])
    draws["gap", "all", "pr_auc"] = list(np.subtract(full, serving))
    return {
        key: tuple(np.nanpercentile(values, [2.5, 97.5]))
        for key, values in draws.items()
    }


def reliability(p, y) -> list[tuple[float, float]]:
    return [
        (float(p[part].mean()), float(y[part].mean()))
        for part in np.array_split(np.argsort(p, kind="stable"), 10)
    ]


def late_validation(prepared: Path) -> tuple[np.ndarray, dict]:
    """Mask of the later validation half and its labels and amounts."""
    times = np.load(prepared / "dt_eval_final.npy")
    late = times >= np.sort(times)[len(times) // 2]
    y = np.load(prepared / "y_eval_final.npy")[late]
    amount = np.load(prepared / "aux_eval_final.npy")[late, 0].astype("float64")
    return late, {"y": y, "amount": amount}


def final_fit(prepared, settings, selected, feature_set, model) -> np.ndarray:
    chosen = selected["feature_sets"][feature_set]
    fit = run_fit(
        prepared, settings, feature_set, model, chosen["params"][model], "final",
        chosen["dropped"],
    )  # fmt: skip
    return np.load(fit["scores"])


def scenarios(prepared, settings, selected, sensitivity) -> list[dict]:
    """Thresholds per changed assumption, picked on the later validation half."""
    late, data = late_validation(prepared)
    out = []
    for feature_set in FEATURE_SETS:
        chosen = selected["feature_sets"][feature_set]
        raw = final_fit(prepared, settings, selected, feature_set, chosen["champion"])
        p = apply_platt(raw[late], *chosen["platt"])
        for name, values in sensitivity.items():
            for value in values:
                costs = selected["costs"] | {name: value}
                review_at, decline_at = select_thresholds(
                    p, data["y"], data["amount"], costs
                )
                out.append(
                    {"feature_set": feature_set, "assumption": name, "value": value}
                    | {"review_at": review_at, "decline_at": decline_at}
                )
    return out


def score(prepared, settings, selected, data_directory, split_config, output) -> None:
    """Fit on train, check validation is reproduced, then keep the test scores."""
    result = output / "scores.npz"
    if result.exists():
        raise RuntimeError(f"{result} exists: the test period is scored once")
    output.mkdir(parents=True, exist_ok=True)
    (output / "fingerprint").write_text((prepared / "fingerprint").read_text())
    frame = add_derived(load_split_frame(data_directory, split_config))
    train, validation, test = (
        frame[frame["split"] == name] for name in ("train", "validation", "test")
    )
    for part, side in ((train, "fit"), (validation, "eval")):
        saved = np.load(prepared / f"y_{side}_final.npy")
        if not np.array_equal(saved, part["isFraud"].to_numpy()):
            raise RuntimeError(f"the {side} rows differ from the prepared ones")
    for feature_set in FEATURE_SETS:
        stem = f"{feature_set}_final"
        columns = feature_columns(frame, feature_set)
        encoder = Encoder.fit(train[columns], columns)
        names = (prepared / f"names_{stem}.json").read_text()
        matrix = encoder.transform(validation)
        if json.loads(names) != encoder.names or not np.array_equal(
            matrix, np.load(prepared / f"X_eval_{stem}.npy"), equal_nan=True
        ):
            raise RuntimeError(f"{feature_set} features differ from the prepared ones")
        (output / f"names_{stem}.json").write_text(names)
        link = output / f"X_fit_{stem}.npy"
        link.unlink(missing_ok=True)
        link.symlink_to((prepared / f"X_fit_{stem}.npy").resolve())
        np.save(
            output / f"X_eval_{stem}.npy", np.vstack([matrix, encoder.transform(test)])
        )
        del matrix
    for side, parts in (("fit", [train]), ("eval", [validation, test])):
        labels = np.concatenate([p["isFraud"].to_numpy(np.int8) for p in parts])
        np.save(output / f"y_{side}_final.npy", labels)

    aux = _aux(test)
    p95 = np.quantile(np.load(prepared / "aux_fit_final.npy")[:, 0], 0.95)
    arrays = {
        "y": test["isFraud"].to_numpy(np.int8),
        "amount": aux[:, 0].astype("float64"),
        "rules": rule_scores(aux, p95),
        **describe_rows(train, test),
    }
    start = len(validation)
    del frame, train, validation, test

    for feature_set in FEATURE_SETS:
        for model in MODELS:
            scores = final_fit(output, settings, selected, feature_set, model)
            before = final_fit(prepared, settings, selected, feature_set, model)
            if not np.allclose(scores[:start], before, rtol=0, atol=1e-6):
                raise RuntimeError(
                    f"{feature_set} {model} did not reproduce its validation scores"
                )
            arrays[f"{feature_set}_{model}"] = scores[start:]
    arrays["commit"] = np.array(_git("log", "-1", "--format=%h"))
    with result.open("xb") as target:
        np.savez(target, **arrays)


def rehearsal_data(prepared, settings, selected, data_directory, split_config) -> dict:
    """The later validation half, shaped like the saved test scores."""
    frame = add_derived(load_split_frame(data_directory, split_config))
    late, data = late_validation(prepared)
    train = frame[frame["split"] == "train"]
    rows = frame[frame["split"] == "validation"][late]
    aux_fit = np.load(prepared / "aux_fit_final.npy")
    aux = np.load(prepared / "aux_eval_final.npy")[late]
    data["rules"] = rule_scores(aux, np.quantile(aux_fit[:, 0], 0.95))
    data |= describe_rows(train, rows)
    for feature_set in FEATURE_SETS:
        for model in MODELS:
            raw = final_fit(prepared, settings, selected, feature_set, model)
            data[f"{feature_set}_{model}"] = raw[late]
    return data


def _interval(value: float, bounds, style: str) -> str:
    low, high = (format(b, style) for b in bounds)
    return f"{value:{style}} ({low} to {high})"


def render(data, selected, frozen, evaluation, title, note) -> str:
    costs = selected["costs"]
    shares = evaluation["capacity_shares"]
    models = {}
    for name in FEATURE_SETS:
        chosen = selected["feature_sets"][name]
        raw = data[f"{name}_{chosen['champion']}"]
        models[name] = {
            "raw": raw,
            "p": apply_platt(raw, *chosen["platt"]),
            "review_at": chosen["review_at"],
            "decline_at": chosen["decline_at"],
        }
    results = {n: measure(m, data, costs, shares) for n, m in models.items()}
    ci = bootstrap(
        models, data, costs, shares, evaluation["bootstrap_samples"], evaluation["seed"]
    )
    base = results["full"]["fraud_rate"]
    y = data["y"]

    def cell(name, metric, style=".4f", group="all", result=None):
        result = result or results[name]
        return _interval(result[metric], ci[name, group, metric], style)

    def both(label, metric, style=".4f"):
        return f"| {label} | " + " | ".join(
            cell(n, metric, style) for n in FEATURE_SETS
        ) + " |"  # fmt: skip

    lines = [
        f"# {title}",
        "",
        note,
        "",
        f"{len(y):,} rows, {int(y.sum()):,} fraud. Fraud rate {base:.2%}, which is",
        "the PR-AUC of random ranking. Models were fitted on the train period only.",
        "Platt scaling and thresholds were fixed on validation. Values in brackets",
        f"are 95% intervals from {evaluation['bootstrap_samples']:,} bootstrap",
        "resamples of proxy customers (`card1`, `addr1`, day minus `D1`), seed "
        f"{evaluation['seed']}.",
        "They do not include the uncertainty from training or choosing thresholds.",
        "",
        "## Ranking",
        "",
        "| Metric | full | serving |",
        "| --- | ---: | ---: |",
        both("PR-AUC (primary)", "pr_auc"),
        both("ROC-AUC", "roc_auc"),
    ]
    for share in shares:
        lines.append(both(f"Precision, top {share:.0%}", f"precision@{share}", ".2%"))
        lines.append(both(f"Recall, top {share:.0%}", f"recall@{share}", ".2%"))
    gap = results["full"]["pr_auc"] - results["serving"]["pr_auc"]
    lines += [
        "",
        f"Full minus serving PR-AUC: {_interval(gap, ci['gap', 'all', 'pr_auc'], '.4f')}.",
        "",
        "For context only, chosen before this run and not used to choose anything:",
        "",
        "| Features | Model | PR-AUC | ROC-AUC |",
        "| --- | --- | ---: | ---: |",
        f"| both | rules | {average_precision_score(y, data['rules']):.4f} | "
        f"{roc_auc_score(y, data['rules']):.4f} |",
    ]
    for name in FEATURE_SETS:
        for model in MODELS:
            raw = data[f"{name}_{model}"]
            lines.append(
                f"| {name} | {model} | {average_precision_score(y, raw):.4f} | "
                f"{roc_auc_score(y, raw):.4f} |"
            )

    lines += [
        "",
        "## Calibration",
        "",
        "| Metric | full | serving |",
        "| --- | ---: | ---: |",
        "| Brier before Platt scaling | "
        + " | ".join(
            f"{np.mean((models[n]['raw'] - y) ** 2):.5f}" for n in FEATURE_SETS
        )
        + " |",
        both("Brier after", "brier", ".5f"),
        both("Mean predicted", "mean_predicted", ".2%"),
        "",
        "| Score tenth | full predicted | full observed | serving predicted | "
        "serving observed |",
        "| ---: | ---: | ---: | ---: | ---: |",
    ]
    tenths = [reliability(models[n]["p"], y) for n in FEATURE_SETS]
    lines += [
        f"| {i} | {a:.2%} | {b:.2%} | {c:.2%} | {d:.2%} |"
        for i, ((a, b), (c, d)) in enumerate(zip(*tenths, strict=True), 1)
    ]

    lines += [
        "",
        "## Decisions at the frozen thresholds",
        "",
        "| | full | serving |",
        "| --- | ---: | ---: |",
    ]
    for label, key in (("Review at", "review_at"), ("Decline at", "decline_at")):
        lines.append(
            f"| {label} | "
            + " | ".join(f"{models[n][key]:.4f}" for n in FEATURE_SETS)
            + " |"
        )
    for label, key in (
        ("Approved", "approve"),
        ("Reviewed", "review"),
        ("Declined", "decline"),
    ):
        lines.append(
            f"| {label} | "
            + " | ".join(f"{results[n][key]:,.0f}" for n in FEATURE_SETS)
            + " |"
        )
    lines += [
        both("Review share", "review_rate", ".2%"),
        both("Fraud reviewed or declined", "fraud_flagged", ".2%"),
        both("Fraud declined", "fraud_declined", ".2%"),
        both("Precision of declines", "decline_precision", ".2%"),
        both("Cost per 1,000, $", "cost_per_1000", ",.0f"),
        both("Approving everything, $", "approve_all", ",.0f"),
    ]
    cap = costs["max_manual_review_rate"]
    for name in FEATURE_SETS:
        share = results[name]["review_rate"]
        if share > cap:
            lines += [
                "",
                f"The {name} review share is {share:.2%}, over the {cap:.0%} capacity.",
                "Thresholds are fixed score cuts and were not re-picked.",
            ]
        if not results[name]["review"]:
            lines += ["", f"The {name} review band is empty on these rows."]

    lines += [
        "",
        "## Proxy customers seen and unseen in training",
        "",
        "Seen means the same proxy key has a row in the train period. PR-AUC depends",
        "on the fraud rate, so compare each group with its own rate.",
        "",
        "| Features | Group | Rows | Fraud rate | PR-AUC | ROC-AUC | "
        "Fraud reviewed or declined | Cost per 1,000, $ |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in FEATURE_SETS:
        for index, group in enumerate(GROUPS):
            weight = (data["group"] == index).astype("float64")
            if not weight.sum():
                continue
            r = measure(models[name], data, costs, shares, weight)
            columns = [
                cell(name, metric, style, group, r)
                for metric, style in (
                    ("pr_auc", ".4f"),
                    ("roc_auc", ".4f"),
                    ("fraud_flagged", ".2%"),
                    ("cost_per_1000", ",.0f"),
                )
            ]
            lines.append(
                f"| {name} | {group} | {int(r['rows']):,} | {r['fraud_rate']:.2%} | "
                + " | ".join(columns)
                + " |"
            )

    lines += [
        "",
        "## Cost sensitivity",
        "",
        "One assumption changes at a time. Thresholds for each row were picked on",
        "validation under that assumption and frozen before the test period was",
        "scored.",
        "",
        "| Features | Assumption | Value | Review at | Decline at | Review share | "
        "Declined | Cost per 1,000 | Approve everything |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    base_rows = [
        {"feature_set": n, "assumption": "none (defaults)", "value": None}
        | {k: models[n][k] for k in ("review_at", "decline_at")}
        for n in FEATURE_SETS
    ]
    empty = False
    for row in [*base_rows, *frozen]:
        name = row["feature_set"]
        changed = {} if row["value"] is None else {row["assumption"]: row["value"]}
        r = measure(models[name] | row, data, costs | changed, shares)
        empty |= not r["review"]
        decline_at = row["decline_at"]
        lines.append(
            f"| {name} | {row['assumption']} | "
            f"{'' if row['value'] is None else format(row['value'], 'g')} | "
            f"{row['review_at']:.4f} | {decline_at:.4f} | {r['review_rate']:.2%} | "
            f"{int(r['decline']):,} | ${r['cost_per_1000']:,.0f} | "
            f"${r['approve_all']:,.0f} |"
        )
    if empty:
        lines += [
            "",
            "A review share of 0% means no pair of score cuts with a review band was",
            "cheaper on validation under that assumption. The band was left empty.",
        ]

    lines += [
        "",
        "## Limitations",
        "",
        "- This is a portfolio evaluation, not a production-ready system.",
        "- Costs are simulated: "
        f"${costs['manual_review_cost']:.0f} per review, "
        f"${costs['false_decline_cost']:.0f} per false decline, fraud loss "
        f"{costs['fraud_loss_multiplier']:.1f} times the amount, review catches "
        f"{costs['review_catch_rate']:.0%} of fraud, capacity {cap:.0%}.",
        "- Fraud labels spread across linked transactions, which can flatter results",
        "  for proxy customers seen in training. See [the data notes](ieee_cis_data.md).",
        "- The C, D and V columns are computed by the vendor and their timing cannot",
        "  be verified. `D1` as days since the card was first seen is an assumption.",
        "- One test period from one data set. The buffers do not reproduce a real",
        "  label delay.",
    ]
    return "\n".join(lines) + "\n"


def _git(*args: str) -> str:
    run = subprocess.run(["git", *args], capture_output=True, text=True)
    return run.stdout.strip()


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Evaluate the IEEE-CIS models.")
    parser.add_argument("command", choices=["freeze", "rehearse", "score", "report"])
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIRECTORY)
    parser.add_argument("--split-config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--config", type=Path, default=MODEL_CONFIG)
    parser.add_argument("--prepared", type=Path, default=PREPARED)
    parser.add_argument(
        "--selected", type=Path, default=Path("configs/ieee_selected.json")
    )
    parser.add_argument(
        "--evaluation", type=Path, default=Path("configs/ieee_evaluation.toml")
    )
    parser.add_argument(
        "--scenarios", type=Path, default=Path("configs/ieee_scenarios.json")
    )
    parser.add_argument(
        "--report", type=Path, default=Path("docs/ieee_cis_test_report.md")
    )
    args = parser.parse_args(argv)
    settings = load_settings(args.config)
    selected = json.loads(args.selected.read_text())
    with args.evaluation.open("rb") as config_file:
        config = tomllib.load(config_file)
    output = args.prepared / "test"

    if args.command == "freeze":
        frozen = scenarios(args.prepared, settings, selected, config["sensitivity"])
        args.scenarios.write_text(json.dumps(frozen, indent=2) + "\n")
        return 0
    if args.command == "score":
        try:
            score(
                args.prepared, settings, selected, args.data_dir, args.split_config,
                output,
            )  # fmt: skip
        except RuntimeError as error:
            LOGGER.error("ieee_test_score_failed error=%s", error)
            return 1
        return 0

    frozen = json.loads(args.scenarios.read_text())
    if args.command == "rehearse":
        data = rehearsal_data(
            args.prepared, settings, selected, args.data_dir, args.split_config
        )
        title = "Rehearsal on the later half of validation"
        note = "Not a result: these rows chose the thresholds."
    else:
        data = dict(np.load(output / "scores.npz"))
        title = "IEEE-CIS test report"
        digest = hashlib.sha256(args.selected.read_bytes()).hexdigest()[:12]
        commit = str(data.pop("commit", "not recorded"))
        note = (
            "Generated by `fraud-ieee-evaluate score` and `report`. The test period\n"
            f"was scored once. Frozen at commit `{commit}`,"
            f" `{args.selected.name}` SHA-256 `{digest}`."
        )
    args.report.write_text(
        render(data, selected, frozen, config["evaluation"], title, note),
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
