"""Build the served model from the train period and the frozen config."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from fraud_detection.ieee.data import (
    DEFAULT_CONFIG_PATH,
    DEFAULT_DATA_DIRECTORY,
    load_split_frame,
)
from fraud_detection.ieee.decide import apply_platt, operating_cost
from fraud_detection.ieee.features import SERVING_FIELDS, Encoder
from fraud_detection.ieee.fit import lightgbm_estimator
from fraud_detection.ieee.train import MODEL_CONFIG, load_settings
from fraud_detection.serving.model import DEFAULT_MODEL_DIRECTORY, METADATA, MODEL

LOGGER = logging.getLogger(__name__)


def build(data_directory, split_config, settings, selected_path, output) -> dict:
    """Fit on train only and write the model as text plus its JSON metadata."""
    selected = json.loads(selected_path.read_text())
    chosen = selected["feature_sets"]["serving"]
    if chosen["champion"] != "lightgbm":
        raise ValueError("only a LightGBM serving champion can be served")
    frame = load_split_frame(data_directory, split_config)
    train = frame[frame["split"] == "train"]
    validation = frame[frame["split"] == "validation"]
    columns = [c for c in SERVING_FIELDS if c not in chosen["dropped"]]
    missing = [c for c in columns if c not in frame]
    if missing:
        raise ValueError(f"the data lacks serving fields: {missing}")
    encoder = Encoder.fit(train[columns], columns)
    estimator = lightgbm_estimator(
        chosen["params"]["lightgbm"], settings["seed"], settings["threads"]
    )
    estimator.fit(encoder.transform(train), train["isFraud"].to_numpy(np.int8))

    # The later validation half chose the thresholds, so its counts must repeat.
    times = validation["TransactionDT"].to_numpy()
    late = validation[times >= np.sort(times)[len(times) // 2]]
    scores = estimator.predict_proba(encoder.transform(late))[:, 1]
    check = operating_cost(
        apply_platt(scores, *chosen["platt"]),
        late["isFraud"].to_numpy(),
        late["TransactionAmt"].to_numpy(np.float64),
        chosen["review_at"],
        chosen["decline_at"],
        selected["costs"],
    )

    output.mkdir(parents=True, exist_ok=True)
    model_text = estimator.booster_.model_to_string()
    (output / MODEL).write_text(model_text, encoding="utf-8")
    metadata = {
        "model_sha256": hashlib.sha256(model_text.encode()).hexdigest(),
        "selected_sha256": hashlib.sha256(selected_path.read_bytes()).hexdigest(),
        "columns": columns,
        "encoder": [
            [column, kind, list(shares.items())]
            for column, kind, shares in encoder.plan
        ],
        "platt": chosen["platt"],
        "review_at": chosen["review_at"],
        "decline_at": chosen["decline_at"],
    }
    (output / METADATA).write_text(json.dumps(metadata), encoding="utf-8")
    return {k: check[k] for k in ("approve", "review", "decline", "cost_per_1000")}


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Build the served model.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIRECTORY)
    parser.add_argument("--split-config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--config", type=Path, default=MODEL_CONFIG)
    parser.add_argument(
        "--selected", type=Path, default=Path("configs/ieee_selected.json")
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_MODEL_DIRECTORY)
    args = parser.parse_args(argv)
    try:
        check = build(
            args.data_dir,
            args.split_config,
            load_settings(args.config),
            args.selected,
            args.output,
        )
    except (OSError, ValueError) as error:
        LOGGER.error("ieee_model_build_failed error=%s", error)
        return 1
    LOGGER.info(
        "ieee_model_built output=%s later_validation=%s", args.output, json.dumps(check)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
