"""Tests on made-up rows; no competition data is used."""

from pathlib import Path

import pandas as pd
import pytest

from fraud_detection.ieee.data import (
    DAY_SECONDS,
    load_joined,
    load_split_frame,
    main,
)

CONFIG = Path(__file__).resolve().parents[2] / "configs" / "ieee_split.toml"


def _write(directory: Path, identity_ids=(1, 3), days=range(1, 101)) -> Path:
    days = list(days)
    pd.DataFrame(
        {
            "TransactionID": range(1, len(days) + 1),
            "isFraud": [int(i % 10 == 0) for i in range(len(days))],
            "TransactionDT": [day * DAY_SECONDS for day in days],
            "TransactionAmt": 12.5,
            "ProductCD": "Z",
        }
    ).to_csv(directory / "train_transaction.csv", index=False)
    pd.DataFrame(
        {"TransactionID": list(identity_ids), "id_01": -1.0, "DeviceType": "toaster"}
    ).to_csv(directory / "train_identity.csv", index=False)
    return directory


def test_left_join_keeps_every_transaction_and_downcasts(tmp_path: Path) -> None:
    frame = load_joined(_write(tmp_path))

    assert len(frame) == 100
    assert frame["has_identity"].sum() == 2
    assert frame["TransactionAmt"].dtype == "float32"
    assert frame["id_01"].dtype == "float32"
    assert frame["ProductCD"].dtype == "category"
    assert frame["DeviceType"].dtype == "category"


@pytest.mark.parametrize(
    ("identity_ids", "message"),
    [((1, 999), "no matching transaction"), ((1, 1), "one-to-one")],
)
def test_bad_identity_rows_fail(tmp_path: Path, identity_ids, message) -> None:
    with pytest.raises(ValueError, match=message):
        load_joined(_write(tmp_path, identity_ids=identity_ids))


def test_split_is_chronological_with_a_seven_day_gap(tmp_path: Path) -> None:
    frame = load_split_frame(_write(tmp_path), CONFIG)

    days = frame["TransactionDT"] // DAY_SECONDS
    ranges = {
        name: (group.min(), group.max())
        for name, group in days.groupby(frame["split"], observed=True)
    }
    assert ranges["train"] == (1, 60)
    assert ranges["validation"] == (68, 80)
    assert ranges["test"] == (88, 100)
    assert (frame["split"] == "buffer").sum() == 14


def test_equal_timestamps_stay_in_one_partition(tmp_path: Path) -> None:
    days = [1] * 55 + [10] * 15 + [20] * 5 + [30] * 10 + [40] * 15
    frame = load_split_frame(_write(tmp_path, days=days), CONFIG)

    assert frame.groupby("TransactionDT")["split"].nunique().eq(1).all()


def test_an_empty_partition_fails(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="partition is empty"):
        load_split_frame(_write(tmp_path, days=[1] * 100), CONFIG)


def test_report_holds_aggregates_only(tmp_path: Path) -> None:
    report = tmp_path / "report.md"

    assert (
        main(
            [
                "--data-dir",
                str(_write(tmp_path)),
                "--config",
                str(CONFIG),
                "--output",
                str(report),
            ]
        )
        == 0
    )
    text = report.read_text(encoding="utf-8")
    assert "| train | 60 |" in text
    assert "toaster" not in text
