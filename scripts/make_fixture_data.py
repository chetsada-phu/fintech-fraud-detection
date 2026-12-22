"""Write made-up IEEE-CIS-shaped files, for CI and tests. No real rows."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

DAY = 86_400


def write(directory: Path, rows: int = 3000, seed: int = 0) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    times = np.sort(rng.integers(0, 180 * DAY, rows))
    fraud = rng.random(rows) < 0.15

    def pick(*levels, missing=0.2):
        values = rng.choice(np.array(levels, dtype=object), rows)
        values[rng.random(rows) < missing] = None
        return values

    def number(high, missing=0.2):
        values = rng.integers(1, high, rows).astype("float64")
        values[rng.random(rows) < missing] = np.nan
        return values

    identifiers = np.arange(rows) + 1
    pd.DataFrame(
        {
            "TransactionID": identifiers,
            "isFraud": fraud.astype(int),
            "TransactionDT": times,
            "TransactionAmt": np.round(rng.gamma(2, 40, rows) + 100 * fraud + 1, 2),
            "ProductCD": rng.choice(["a", "b", "c"], rows),
            "card1": rng.integers(1000, 1060, rows),
            "card2": number(40),
            "card3": number(4),
            "card4": pick("red", "blue"),
            "card5": number(30),
            "card6": pick("debit", "credit"),
            "addr1": number(20),
            "addr2": number(3),
            "dist1": number(500),
            "dist2": number(500, missing=0.6),
            "P_emaildomain": pick(*(f"p{i}.test" for i in range(15))),
            "R_emaildomain": pick("r0.test", "r1.test", missing=0.6),
            "D1": number(100),
        }
    ).to_csv(directory / "train_transaction.csv", index=False)
    half = identifiers[::2]
    pd.DataFrame(
        {
            "TransactionID": half,
            "DeviceType": rng.choice(["desktop", "mobile"], len(half)),
            "DeviceInfo": rng.choice([f"device{i}" for i in range(15)], len(half)),
            "id_30": rng.choice(["os1", "os2"], len(half)),
            "id_31": rng.choice(["browser1", "browser2"], len(half)),
            "id_33": rng.choice(["1x1", "2x2"], len(half)),
        }
    ).to_csv(directory / "train_identity.csv", index=False)
    return directory


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Write made-up fixture data.")
    parser.add_argument("directory", type=Path)
    write(parser.parse_args(argv).directory)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
