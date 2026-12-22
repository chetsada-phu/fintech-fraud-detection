"""One model fit in its own process, to bound memory and keep OpenMP apart."""

from __future__ import annotations

import json
import resource
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score

MODELS = ("logistic", "xgboost", "lightgbm")


def select_columns(names: list[str], drop: list[str]) -> np.ndarray:
    """Positions to keep; dropping a column also drops its one-hot parts."""
    return np.array([i for i, n in enumerate(names) if n.split("=")[0] not in drop])


def lightgbm_estimator(params: dict, seed: int, threads: int):
    """The one LightGBM set-up, shared by training and the served model."""
    from lightgbm import LGBMClassifier

    return LGBMClassifier(
        n_jobs=threads,
        random_state=seed,
        deterministic=True,
        force_row_wise=True,
        subsample_freq=1,
        verbosity=-1,
        **params,
    )


def fit_predict(model: str, params: dict, seed: int, threads: int, x, y, x_eval):
    """Return fraud scores for the evaluation rows."""
    if model == "xgboost":
        from xgboost import XGBClassifier

        estimator = XGBClassifier(
            tree_method="hist", n_jobs=threads, random_state=seed, **params
        )
    elif model == "lightgbm":
        estimator = lightgbm_estimator(params, seed, threads)
    else:
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        estimator = make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True, copy=False),
            StandardScaler(copy=False),
            LogisticRegression(max_iter=200, **params),
        )
    estimator.fit(x, y)
    return estimator.predict_proba(x_eval)[:, 1]


def main() -> int:
    task = json.loads(sys.argv[1])
    prepared = Path(task["prepared"])
    stem = f"{task['feature_set']}_{task['fold']}"
    names = json.loads((prepared / f"names_{stem}.json").read_text())
    keep = select_columns(names, task["drop"])
    matrices = []
    for side in ("fit", "eval"):
        matrix = np.load(prepared / f"X_{side}_{stem}.npy")
        if len(keep) < len(names):
            matrix = matrix[:, keep]
        if task["model"] == "logistic":
            amount = [names[i] for i in keep].index("TransactionAmt")
            matrix[:, amount] = np.log1p(matrix[:, amount])
        matrices.append(matrix)
    y = np.load(prepared / f"y_fit_{task['fold']}.npy")
    y_eval = np.load(prepared / f"y_eval_{task['fold']}.npy")
    scores = fit_predict(
        task["model"], task["params"], task["seed"], task["threads"],
        matrices[0], y, matrices[1],
    )  # fmt: skip
    np.save(task["scores"], scores)
    # ru_maxrss is bytes on macOS and kilobytes on Linux.
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(
        json.dumps(
            {
                "pr_auc": float(average_precision_score(y_eval, scores)),
                "peak_mb": peak / (1e6 if sys.platform == "darwin" else 1e3),
                "columns": int(len(keep)),
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
