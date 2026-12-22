"""Load the labelled IEEE-CIS files and split them by time."""

from __future__ import annotations

import argparse
import hashlib
import logging
import math
import tomllib
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

LOGGER = logging.getLogger(__name__)
DAY_SECONDS = 86_400
PARTITIONS = ("train", "validation", "test")
BUFFER = "buffer"
DEFAULT_DATA_DIRECTORY = Path("data/raw/ieee-cis")
DEFAULT_CONFIG_PATH = Path("configs/ieee_split.toml")
DEFAULT_REPORT_PATH = Path("docs/ieee_cis_data_report.md")
TRANSACTION_FILE = "train_transaction.csv"
IDENTITY_FILE = "train_identity.csv"

_INTEGER_DTYPES = {
    "TransactionID": "int32",
    "TransactionDT": "int32",
    "isFraud": "int8",
}
# Every other column is numeric and read as float32, so an unlisted text column
# fails the load instead of silently becoming an object column.
_TEXT_COLUMNS = frozenset(
    ["ProductCD", "card4", "card6", "P_emaildomain", "R_emaildomain"]
    + [f"M{i}" for i in range(1, 10)]
    + ["DeviceType", "DeviceInfo"]
    + [f"id_{i}" for i in (12, 15, 16, 23, 27, 28, 29, 30, 31, 33, 34)]
    + [f"id_{i}" for i in range(35, 39)]
)


@dataclass(frozen=True)
class SplitConfig:
    """Row-count shares of the three chronological partitions."""

    train_fraction: float
    validation_fraction: float
    test_fraction: float

    def __post_init__(self) -> None:
        shares = (self.train_fraction, self.validation_fraction, self.test_fraction)
        if not all(0 < share < 1 for share in shares):
            raise ValueError("split fractions must be between 0 and 1")
        if not math.isclose(sum(shares), 1.0):
            raise ValueError("split fractions must sum to 1")


def load_split_config(path: Path) -> SplitConfig:
    with path.open("rb") as config_file:
        section = tomllib.load(config_file)["split"]
    return SplitConfig(
        *(section[f"{name}_fraction"] for name in PARTITIONS),
    )


def load_joined(data_directory: Path) -> pd.DataFrame:
    """Left-join identity onto the labelled transactions, one row per transaction."""
    transactions = _read(data_directory / TRANSACTION_FILE)
    identity = _read(data_directory / IDENTITY_FILE)
    missing = {"TransactionID", "TransactionDT", "isFraud"} - set(transactions)
    if missing:
        raise ValueError(f"{TRANSACTION_FILE} is missing columns: {sorted(missing)}")
    if transactions["TransactionID"].duplicated().any():
        raise ValueError(f"{TRANSACTION_FILE} repeats a TransactionID")
    if not transactions["isFraud"].isin((0, 1)).all():
        raise ValueError("isFraud must be 0 or 1")
    matched = identity["TransactionID"].isin(transactions["TransactionID"])
    if not matched.all():
        raise ValueError(f"{IDENTITY_FILE} has rows with no matching transaction")

    identity["has_identity"] = True
    joined = transactions.merge(
        identity, how="left", on="TransactionID", validate="one_to_one"
    )
    if len(joined) != len(transactions):
        raise ValueError("left join changed the transaction row count")
    joined["has_identity"] = joined["has_identity"].notna()
    return joined


def assign_splits(
    transaction_dt: pd.Series, config: SplitConfig, buffer_days: int
) -> pd.Categorical:
    """Label each row train, validation, test or buffer from its TransactionDT.

    Boundaries are the timestamps found at the configured row-count shares, so
    equal timestamps always land together.
    """
    times = transaction_dt.to_numpy()
    ordered = np.sort(times)
    first = ordered[int(len(ordered) * config.train_fraction)]
    second = ordered[
        int(len(ordered) * (config.train_fraction + config.validation_fraction))
    ]
    gap = buffer_days * DAY_SECONDS
    labels = np.full(len(times), BUFFER, dtype=object)
    labels[times < first] = "train"
    labels[(times >= first + gap) & (times < second)] = "validation"
    labels[times >= second + gap] = "test"
    for name in PARTITIONS:
        if name not in labels:
            raise ValueError(f"the {name} partition is empty")
    return pd.Categorical(labels, categories=[*PARTITIONS, BUFFER])


def load_split_frame(
    data_directory: Path, config_path: Path = DEFAULT_CONFIG_PATH
) -> pd.DataFrame:
    """Return the joined rows in time order with a ``split`` column.

    Buffer rows are kept: past-only history may use them, training and
    evaluation must not.
    """
    with config_path.open("rb") as config_file:
        buffer_days = tomllib.load(config_file)["split"].get("buffer_days")
    if type(buffer_days) is not int or buffer_days < 0:
        raise ValueError("buffer_days must be a non-negative integer")
    frame = load_joined(data_directory).sort_values(
        ["TransactionDT", "TransactionID"], ignore_index=True
    )
    split = assign_splits(
        frame["TransactionDT"], load_split_config(config_path), buffer_days
    )
    return pd.concat([frame, pd.Series(split, name="split")], axis=1)


def render_report(frame: pd.DataFrame, data_directory: Path) -> str:
    """Summarise the split as aggregates only; no row values are written."""
    lines = [
        "# IEEE-CIS data report",
        "",
        "Generated by `fraud-ieee-data`. The split is deterministic and uses no",
        "random seed. Days are `TransactionDT / 86400`, counted from an unknown",
        "reference date. See [the data notes](ieee_cis_data.md) for limitations.",
        "",
        "## Input files",
        "",
        "| File | SHA-256 |",
        "| --- | --- |",
    ]
    for name in (TRANSACTION_FILE, IDENTITY_FILE):
        with (data_directory / name).open("rb") as source:
            digest = hashlib.file_digest(source, "sha256").hexdigest()
        lines.append(f"| `{name}` | `{digest}` |")
    lines += [
        "",
        f"Joined rows: {len(frame):,}, equal to the transaction file. Rows with an",
        f"identity record: {int(frame['has_identity'].sum()):,}.",
        "",
        "## Split",
        "",
        "| Partition | Rows | First day | Last day | Fraud rows | Fraud rate | "
        "With identity |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name in (*PARTITIONS, BUFFER):
        part = frame[frame["split"] == name]
        if part.empty:
            continue
        days = part["TransactionDT"] / DAY_SECONDS
        lines.append(
            f"| {name} | {len(part):,} | {days.min():.2f} | {days.max():.2f} | "
            f"{int(part['isFraud'].sum()):,} | {part['isFraud'].mean():.2%} | "
            f"{part['has_identity'].mean():.1%} |"
        )
    lines += [
        "",
        "The buffer row is two separate gaps, one before validation and one before",
        "test, so its first and last day also span the validation period.",
    ]
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    """Check the join and split, then write the aggregate report."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Check and split the IEEE-CIS data.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIRECTORY)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_REPORT_PATH)
    arguments = parser.parse_args(argv)
    try:
        frame = load_split_frame(arguments.data_dir, arguments.config)
        report = render_report(frame, arguments.data_dir)
        arguments.output.parent.mkdir(parents=True, exist_ok=True)
        arguments.output.write_text(report, encoding="utf-8")
    except (OSError, ValueError) as error:
        LOGGER.error("ieee_data_failed error=%s", error)
        return 1
    LOGGER.info(
        "ieee_data_complete rows=%d memory_mb=%.0f report=%s",
        len(frame),
        frame.memory_usage(deep=True).sum() / 1e6,
        arguments.output,
    )
    return 0


def _read(path: Path) -> pd.DataFrame:
    """Read one CSV, downcasting as it loads to keep peak memory low."""
    columns = pd.read_csv(path, nrows=0).columns
    dtypes = {
        column: _INTEGER_DTYPES.get(
            column, "category" if column in _TEXT_COLUMNS else "float32"
        )
        for column in columns
    }
    return pd.read_csv(path, dtype=dtypes)


if __name__ == "__main__":
    raise SystemExit(main())
