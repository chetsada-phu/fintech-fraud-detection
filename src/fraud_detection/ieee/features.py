"""Past-only history, fold-fitted encoders and the prepared training matrices."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from fraud_detection.ieee.data import (
    DAY_SECONDS,
    IDENTITY_FILE,
    TRANSACTION_FILE,
    load_split_frame,
)

HISTORY = ("hist_count", "hist_mean_amount", "hist_amount_ratio", "hist_seconds_since")
SERVING_FIELDS = (
    "TransactionAmt",
    "ProductCD",
    *(f"card{i}" for i in range(1, 7)),
    "addr1",
    "addr2",
    "dist1",
    "dist2",
    "P_emaildomain",
    "R_emaildomain",
    "DeviceType",
    "DeviceInfo",
    "id_30",
    "id_31",
    "id_33",
    "D1",
)
# The host lists these as categorical. Those not read as text are numeric codes.
CATEGORICAL = frozenset(
    ["ProductCD", "P_emaildomain", "R_emaildomain", "DeviceType", "DeviceInfo"]
    + [f"card{i}" for i in range(1, 7)]
    + ["addr1", "addr2"]
    + [f"M{i}" for i in range(1, 10)]
    + [f"id_{i}" for i in range(12, 39)]
)
NEVER_INPUTS = frozenset(["TransactionID", "TransactionDT", "isFraud", "split"])
FEATURE_SETS = ("full", "serving")
FOLD_CUTS = (0.4, 0.6, 0.8)
FOLDS = ("1", "2", "3", "final")
FOLD_GAP_SECONDS = 7 * DAY_SECONDS
ONE_HOT_MAX_LEVELS = 10
AUX = ("amount", "hist_count", "hist_amount_ratio", "hist_seconds_since", "mismatch")


def history_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Proxy-customer history from strictly earlier timestamps; labels unused.

    The proxy is card1, addr1 and the day minus D1. A row missing any part gets
    missing values; a proxy's first timestamp gets a count of zero.
    """
    keys = pd.DataFrame(
        {
            "card1": frame["card1"],
            "addr1": frame["addr1"],
            "anchor": frame["TransactionDT"] // DAY_SECONDS - frame["D1"],
        }
    )
    complete = keys.notna().all(axis=1)
    rows = keys[complete].assign(
        dt=frame.loc[complete, "TransactionDT"],
        amount=frame.loc[complete, "TransactionAmt"].astype("float64"),
    )
    key = ["card1", "addr1", "anchor"]
    # One row per proxy and timestamp, so tied transactions cannot see each other.
    moments = rows.groupby([*key, "dt"])["amount"].agg(["count", "sum"])
    moments["dt"] = moments.index.get_level_values("dt")
    by_key = moments.groupby(level=key)
    count = by_key["count"].cumsum() - moments["count"]
    total = by_key["sum"].cumsum() - moments["sum"]
    past = pd.DataFrame(
        {
            "hist_count": count,
            "hist_mean_amount": total / count.where(count > 0),
            "hist_seconds_since": moments["dt"] - by_key["dt"].shift(),
        }
    )
    joined = rows.join(past, on=[*key, "dt"])
    joined["hist_amount_ratio"] = joined["amount"] / joined["hist_mean_amount"]
    return joined[list(HISTORY)].reindex(frame.index).astype("float32")


def fold_masks(frame: pd.DataFrame, fold: str) -> tuple[np.ndarray, np.ndarray]:
    """Rows to fit and to score. Folds 1-3 stay inside train."""
    times = frame["TransactionDT"].to_numpy()
    train = (frame["split"] == "train").to_numpy()
    if fold == "final":
        return train, (frame["split"] == "validation").to_numpy()
    index = int(fold) - 1
    ordered = np.sort(times[train])
    cuts = [ordered[int(len(ordered) * share)] for share in FOLD_CUTS]
    start = cuts[index]
    end = cuts[index + 1] if index + 1 < len(cuts) else ordered[-1] + 1
    fit = train & (times < start)
    scored = train & (times >= start + FOLD_GAP_SECONDS) & (times < end)
    if not fit.any() or not scored.any():
        raise ValueError(f"fold {fold} has an empty side")
    return fit, scored


@dataclass
class Encoder:
    """What each column becomes, learnt from the fitting rows only."""

    plan: list[tuple[str, str, dict]]

    @classmethod
    def fit(cls, rows: pd.DataFrame, columns: list[str]) -> Encoder:
        plan = []
        for column in columns:
            values = rows[column]
            if values.isna().mean() > 0.99 or values.nunique(dropna=False) <= 1:
                continue
            if column not in CATEGORICAL:
                plan.append((column, "number", {}))
                continue
            counts = values.astype(object).value_counts()
            shares = {level: count / len(rows) for level, count in counts.items()}
            kind = "one_hot" if len(shares) <= ONE_HOT_MAX_LEVELS else "frequency"
            plan.append((column, kind, shares))
        return cls(plan)

    @property
    def names(self) -> list[str]:
        names = []
        for column, kind, shares in self.plan:
            if kind == "one_hot":
                names += [f"{column}={level}" for level in shares]
            else:
                names.append(column)
        return names

    def transform(self, rows: pd.DataFrame) -> np.ndarray:
        """Unseen categories become all-zero or frequency zero."""
        matrix = np.empty((len(rows), len(self.names)), dtype=np.float32)
        position = 0
        for column, kind, shares in self.plan:
            values = rows[column]
            if kind == "number":
                matrix[:, position] = values.to_numpy(np.float32, na_value=np.nan)
                position += 1
                continue
            values = values.astype(object)
            if kind == "one_hot":
                for level in shares:
                    matrix[:, position] = (values == level).to_numpy()
                    position += 1
                continue
            encoded = values.map(shares).astype("float32")
            encoded[values.notna() & encoded.isna()] = 0.0
            matrix[:, position] = encoded.to_numpy()
            position += 1
        return matrix


def add_derived(frame: pd.DataFrame) -> pd.DataFrame:
    """History, and relative hour and weekday (the time origin is unknown)."""
    seconds = frame["TransactionDT"]
    derived = history_features(frame)
    derived["hour"] = (seconds % DAY_SECONDS // 3600).astype("float32")
    derived["weekday"] = (seconds // DAY_SECONDS % 7).astype("float32")
    return pd.concat([frame, derived], axis=1)


def feature_columns(frame: pd.DataFrame, feature_set: str) -> list[str]:
    if feature_set == "serving":
        return [c for c in (*SERVING_FIELDS, *HISTORY) if c in frame]
    return [c for c in frame.columns if c not in NEVER_INPUTS]


def _aux(rows: pd.DataFrame) -> np.ndarray:
    """Readable values the rules baseline and the cost calculation need."""
    purchaser, recipient = (
        rows[c].astype(object) if c in rows else pd.Series(None, rows.index)
        for c in ("P_emaildomain", "R_emaildomain")
    )
    mismatch = purchaser.notna() & recipient.notna() & (purchaser != recipient)
    values = [rows["TransactionAmt"], *(rows[c] for c in AUX[1:4]), mismatch]
    return np.column_stack([v.to_numpy(np.float32) for v in values])


def prepare(data_directory: Path, config_path: Path, output: Path) -> None:
    """Write every fold's matrices. Test rows are dropped before anything else."""
    frame = load_split_frame(data_directory, config_path)
    test_start = frame.loc[frame["split"] == "test", "TransactionDT"].min()
    frame = add_derived(
        frame[frame["TransactionDT"] < test_start].reset_index(drop=True)
    )
    output.mkdir(parents=True, exist_ok=True)
    for fold in FOLDS:
        masks = fold_masks(frame, fold)
        for side, mask in zip(("fit", "eval"), masks, strict=True):
            rows = frame[mask]
            np.save(output / f"y_{side}_{fold}.npy", rows["isFraud"].to_numpy(np.int8))
            np.save(output / f"aux_{side}_{fold}.npy", _aux(rows))
            np.save(output / f"dt_{side}_{fold}.npy", rows["TransactionDT"].to_numpy())
        for feature_set in FEATURE_SETS:
            fit_rows = frame.loc[masks[0], feature_columns(frame, feature_set)]
            encoder = Encoder.fit(fit_rows, list(fit_rows.columns))
            stem = f"{feature_set}_{fold}"
            (output / f"names_{stem}.json").write_text(json.dumps(encoder.names))
            np.save(output / f"X_fit_{stem}.npy", encoder.transform(fit_rows))
            del fit_rows
            np.save(
                output / f"X_eval_{stem}.npy", encoder.transform(frame.loc[masks[1]])
            )

    digest = hashlib.sha256()
    for path in (
        data_directory / TRANSACTION_FILE,
        data_directory / IDENTITY_FILE,
        config_path,
    ):
        with path.open("rb") as source:
            digest.update(hashlib.file_digest(source, "sha256").digest())
    (output / "fingerprint").write_text(digest.hexdigest())
