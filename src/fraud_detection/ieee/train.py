"""Prepare, time, search and report the IEEE-CIS models."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import subprocess
import sys
import time
import tomllib
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from sklearn.model_selection import ParameterGrid, ParameterSampler

from fraud_detection.ieee.data import DEFAULT_CONFIG_PATH, DEFAULT_DATA_DIRECTORY
from fraud_detection.ieee.features import FEATURE_SETS, FOLDS, prepare
from fraud_detection.ieee.fit import MODELS

LOGGER = logging.getLogger(__name__)
PREPARED = Path("data/processed/ieee-cis")
MODEL_CONFIG = Path("configs/ieee_model.toml")
CV_FOLDS = FOLDS[:3]
# Fit rows of folds 1 to 3, relative to the largest: 40%, 60% and 80% of train.
FOLD_WORK = 0.5 + 0.75 + 1.0

LOGISTIC_SPACE = {"C": [0.001, 0.01, 0.1, 1.0], "class_weight": [None, "balanced"]}
_SHARED_SPACE = {
    "n_estimators": [200, 400, 800],
    "learning_rate": [0.02, 0.05, 0.1],
    "subsample": [0.7, 0.9],
    "colsample_bytree": [0.5, 0.8],
    "reg_lambda": [1.0, 10.0],
}
SPACES = {
    "xgboost": _SHARED_SPACE
    | {"max_depth": [4, 6, 8, 10], "min_child_weight": [1, 5, 20]},
    "lightgbm": _SHARED_SPACE
    | {"num_leaves": [31, 63, 127, 255], "min_child_samples": [20, 100, 500]},
}
_TYPICAL = {
    "n_estimators": 400,
    "learning_rate": 0.05,
    "subsample": 0.9,
    "colsample_bytree": 0.8,
    "reg_lambda": 1.0,
}
TIMING_PARAMS = {
    "logistic": {"C": 1.0, "class_weight": None},
    "xgboost": _TYPICAL | {"max_depth": 8, "min_child_weight": 5},
    "lightgbm": _TYPICAL | {"num_leaves": 127, "min_child_samples": 100},
}


def trial_params(model: str, settings: dict) -> list[dict]:
    """The fixed, seeded list of settings tried for one model."""
    budget = settings[f"{model}_trials"]
    if model == "logistic":
        return list(ParameterGrid(LOGISTIC_SPACE))[:budget]
    return list(
        ParameterSampler(SPACES[model], n_iter=budget, random_state=settings["seed"])
    )


def run_fit(prepared, settings, feature_set, model, params, fold, drop=()) -> dict:
    """Fit once in a subprocess; a finished fit is reused, so runs can resume."""
    task = {
        "prepared": str(prepared),
        "feature_set": feature_set,
        "model": model,
        "params": params,
        "fold": fold,
        "drop": sorted(drop),
        "seed": settings["seed"],
        "threads": settings["threads"],
    }
    fingerprint = (prepared / "fingerprint").read_text()
    key = hashlib.sha256(
        (fingerprint + json.dumps(task, sort_keys=True)).encode()
    ).hexdigest()[:20]
    directory = prepared / "fits"
    directory.mkdir(exist_ok=True)
    result_path = directory / f"{key}.json"
    if result_path.exists():
        cached = json.loads(result_path.read_text())
        # Final fits are reused only with their scores, which reports need.
        if fold != "final" or Path(cached["scores"]).exists():
            return cached
    task["scores"] = str(directory / f"{key}.npy")
    started = time.monotonic()
    process = subprocess.run(
        [sys.executable, "-m", "fraud_detection.ieee.fit", json.dumps(task)],
        capture_output=True,
        text=True,
    )
    if process.returncode != 0:
        raise RuntimeError(
            f"{model} {feature_set} fold {fold} exited {process.returncode}: "
            f"{process.stderr[-2000:]}"
        )
    result = json.loads(process.stdout.strip().splitlines()[-1])
    result |= {"seconds": time.monotonic() - started, "scores": task["scores"]}
    temporary = result_path.with_suffix(".tmp")
    temporary.write_text(json.dumps(result))
    temporary.replace(result_path)
    LOGGER.info(
        "fit %s %s fold=%s pr_auc=%.4f seconds=%.0f peak_mb=%.0f",
        feature_set, model, fold, result["pr_auc"], result["seconds"],
        result["peak_mb"],
    )  # fmt: skip
    return result


def estimate(prepared: Path, settings: dict) -> dict:
    """Time one typical fit per model and feature set, then scale to the job."""
    rows, total = [], 0.0
    for feature_set in FEATURE_SETS:
        longest = 0.0
        for model in MODELS:
            fit = run_fit(
                prepared, settings, feature_set, model, TIMING_PARAMS[model], "3"
            )
            trials = trial_params(model, settings)
            units = sum(p.get("n_estimators", 400) / 400 for p in trials)
            seconds = fit["seconds"] * units * FOLD_WORK
            total += seconds
            longest = max(longest, fit["seconds"])
            rows.append(
                {"feature_set": feature_set, "model": model, "trials": len(trials)}
                | {k: fit[k] for k in ("seconds", "peak_mb", "columns")}
                | {"search_hours": seconds / 3600}
            )
        # Ablation refits (up to 6) and 3 final fits, at the slowest model's pace.
        total += longest * 9
    result = {"fits": rows, "total_hours": total / 3600}
    (prepared / "estimate.json").write_text(json.dumps(result, indent=2))
    return result


def search(prepared: Path, settings: dict) -> dict:
    """Cross-validate every trial. Returns the best per feature set and model."""
    best = {}
    for feature_set in FEATURE_SETS:
        for model in MODELS:
            for params in trial_params(model, settings):
                folds = [
                    run_fit(prepared, settings, feature_set, model, params, f)
                    for f in CV_FOLDS
                ]
                scores = [f["pr_auc"] for f in folds]
                trial = {"params": params, "folds": scores, "mean": np.mean(scores)}
                current = best.get((feature_set, model))
                if current is None or trial["mean"] > current["mean"]:
                    best[feature_set, model] = trial
    return best


def rules_cv(prepared: Path, fold: str) -> tuple[np.ndarray, np.ndarray]:
    """Rule scores and labels for one fold, cut-off taken from its fitting rows."""
    from fraud_detection.ieee.decide import rule_scores

    p95 = np.quantile(np.load(prepared / f"aux_fit_{fold}.npy")[:, 0], 0.95)
    aux = np.load(prepared / f"aux_eval_{fold}.npy")
    return rule_scores(aux, p95), np.load(prepared / f"y_eval_{fold}.npy")


def load_settings(path: Path) -> dict:
    with path.open("rb") as config_file:
        return tomllib.load(config_file)["search"]


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Train the IEEE-CIS models.")
    parser.add_argument("command", choices=["prepare", "time", "run"])
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIRECTORY)
    parser.add_argument("--split-config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--config", type=Path, default=MODEL_CONFIG)
    parser.add_argument("--prepared", type=Path, default=PREPARED)
    parser.add_argument(
        "--report", type=Path, default=Path("docs/ieee_cis_model_report.md")
    )
    parser.add_argument(
        "--selected", type=Path, default=Path("configs/ieee_selected.json")
    )
    parser.add_argument("--costs", type=Path, default=Path("configs/ieee_costs.toml"))
    parser.add_argument(
        "--allow-long", action="store_true", help="run past the time limit"
    )
    arguments = parser.parse_args(argv)
    settings = load_settings(arguments.config)
    prepared = arguments.prepared

    if arguments.command == "prepare":
        prepare(arguments.data_dir, arguments.split_config, prepared)
        LOGGER.info("prepared %s", prepared)
        return 0
    if not (prepared / "fingerprint").exists():
        LOGGER.error("run `fraud-ieee-train prepare` first")
        return 1
    if arguments.command == "time":
        result = estimate(prepared, settings)
        LOGGER.info(json.dumps(result, indent=2))
        return 0

    estimate_path = prepared / "estimate.json"
    if not arguments.allow_long:
        if not estimate_path.exists():
            LOGGER.error("run `fraud-ieee-train time` first, or pass --allow-long")
            return 1
        hours = json.loads(estimate_path.read_text())["total_hours"]
        if hours > settings["max_hours"]:
            LOGGER.error("estimated %.1f hours; pass --allow-long to run", hours)
            return 1
    from fraud_detection.ieee.report import write_report

    write_report(
        prepared,
        settings,
        search(prepared, settings),
        arguments.report,
        arguments.selected,
        arguments.costs,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
