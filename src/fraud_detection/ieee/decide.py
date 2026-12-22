"""Calibration, cost-based thresholds and ranking metrics."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression


def logit(scores: np.ndarray) -> np.ndarray:
    clipped = np.clip(scores.astype("float64"), 1e-7, 1 - 1e-7)
    return np.log(clipped / (1 - clipped))


def fit_platt(scores: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Slope and intercept of an effectively unpenalised fit on the logit."""
    model = LogisticRegression(C=1e10, max_iter=1000).fit(
        logit(scores).reshape(-1, 1), y
    )
    return float(model.coef_[0, 0]), float(model.intercept_[0])


def apply_platt(scores: np.ndarray, slope: float, intercept: float) -> np.ndarray:
    return 1 / (1 + np.exp(-(slope * logit(scores) + intercept)))


def operating_cost(scores, y, amounts, review_at, decline_at, costs) -> dict:
    """Simulated cost of approve / review / decline at two thresholds."""
    decline = scores >= decline_at
    review = (scores >= review_at) & ~decline
    fraud_loss = np.where(y == 1, amounts * costs["fraud_loss_multiplier"], 0.0)
    total = (
        fraud_loss[~review & ~decline].sum()
        + costs["manual_review_cost"] * review.sum()
        + (1 - costs["review_catch_rate"]) * fraud_loss[review].sum()
        + costs["false_decline_cost"] * (decline & (y == 0)).sum()
    )
    return {
        "approve": int((~review & ~decline).sum()),
        "review": int(review.sum()),
        "decline": int(decline.sum()),
        "review_rate": float(review.mean()),
        "cost_per_1000": float(total * 1000 / len(y)),
    }


def select_thresholds(scores, y, amounts, costs, candidates: int = 500) -> tuple:
    """Cheapest (review_at, decline_at) within review capacity.

    Candidates are score quantiles plus "never". Equal thresholds mean no review.
    """
    cuts = np.unique(np.quantile(scores, np.linspace(0, 1, candidates + 1)))
    cuts = np.append(cuts, np.inf)
    order = np.argsort(scores, kind="stable")
    ranked = scores[order]
    fraud_loss = np.where(y == 1, amounts * costs["fraud_loss_multiplier"], 0.0)[order]
    legit = (y == 0)[order]
    start = np.searchsorted(ranked, cuts, side="left")
    loss_below = np.concatenate([[0.0], np.cumsum(fraud_loss)])[start]
    legit_below = np.concatenate([[0], np.cumsum(legit)])[start]
    best = (np.inf, np.inf, np.inf)
    # Walk from the highest decline threshold so ties decline as few as possible.
    for d in range(len(cuts) - 1, -1, -1):
        reviewed = start[d] - start[: d + 1]
        total = (
            loss_below[: d + 1]
            + costs["manual_review_cost"] * reviewed
            + (1 - costs["review_catch_rate"]) * (loss_below[d] - loss_below[: d + 1])
            + costs["false_decline_cost"] * (legit.sum() - legit_below[d])
        )
        total[reviewed > costs["max_manual_review_rate"] * len(scores)] = np.inf
        r = len(total) - 1 - int(np.argmin(total[::-1]))
        if total[r] < best[0]:
            best = (total[r], cuts[r], cuts[d])
    return float(best[1]), float(best[2])


def at_capacity(scores, y, share: float) -> tuple[float, float]:
    """Precision and recall among the top ``share`` of scores."""
    k = max(1, int(len(y) * share))
    top = y[np.argsort(-scores, kind="stable")[:k]]
    return float(top.mean()), float(top.sum() / max(1, y.sum()))


def rule_scores(aux: np.ndarray, amount_p95: float) -> np.ndarray:
    """Count the fixed rules each row meets; aux columns follow features.AUX."""
    amount, count, ratio, since, mismatch = aux.T
    return (
        (amount > amount_p95).astype(int)
        + (ratio > 3)
        + (since < 3600)
        + (count == 0)
        + (mismatch == 1)
    ).astype("float64")
