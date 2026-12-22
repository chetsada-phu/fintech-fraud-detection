"""Ablations, final fits, calibration, thresholds and the model report."""

from __future__ import annotations

import json
import tomllib
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from fraud_detection.ieee.decide import (
    apply_platt,
    at_capacity,
    fit_platt,
    operating_cost,
    select_thresholds,
)
from fraud_detection.ieee.features import FEATURE_SETS, FOLDS, HISTORY
from fraud_detection.ieee.fit import MODELS
from fraud_detection.ieee.train import rules_cv, run_fit

CAPACITIES = (0.01, 0.02, 0.05)


def load_costs(path: Path) -> dict:
    with path.open("rb") as config_file:
        section = tomllib.load(config_file)["business_costs"]
    costs = {
        name: float(section[name])
        for name in (
            "fraud_loss_multiplier",
            "manual_review_cost",
            "false_decline_cost",
            "max_manual_review_rate",
            "review_catch_rate",
        )
    }
    if not all(0 <= value < float("inf") for value in costs.values()):
        raise ValueError("business costs must be finite and non-negative")
    if not 0 < costs["max_manual_review_rate"] <= 1:
        raise ValueError("max_manual_review_rate must be in (0, 1]")
    if not costs["review_catch_rate"] <= 1:
        raise ValueError("review_catch_rate must be in [0, 1]")
    return costs


def ablate(prepared, settings, champions, best) -> tuple[list[dict], dict]:
    """Refit each champion on fewer columns and decide what the models keep."""
    gain = settings["minimum_pr_auc_gain"]
    arms = {
        "full": {"with history": [], "without history": list(HISTORY)},
        "serving": {
            "D1 and history": [],
            "D1 only": list(HISTORY),
            "neither": ["D1", *HISTORY],
        },
    }
    rows, drops = [], {}
    for feature_set in FEATURE_SETS:
        model = champions[feature_set]
        params = best[feature_set, model]["params"]
        means = {}
        for arm, drop in arms[feature_set].items():
            folds = [
                run_fit(prepared, settings, feature_set, model, params, f, drop)
                for f in FOLDS[:3]
            ]
            means[arm] = float(np.mean([f["pr_auc"] for f in folds]))
            rows.append(
                {"feature_set": feature_set, "model": model, "arm": arm}
                | {"folds": [f["pr_auc"] for f in folds], "mean": means[arm]}
            )
        if feature_set == "full":
            keep = means["with history"] - means["without history"] >= gain
            drops[feature_set] = [] if keep else list(HISTORY)
        elif (
            settings.get("serving_history", True)
            and means["D1 and history"] - means["neither"] >= gain
        ):
            drops[feature_set] = []
        elif means["D1 only"] - means["neither"] >= gain:
            drops[feature_set] = list(HISTORY)
        else:
            drops[feature_set] = ["D1", *HISTORY]
    return rows, drops


def decide_on_validation(scores, y, amounts, times, costs) -> dict:
    """Calibrate on the earlier half of validation, set thresholds on the later."""
    cut = np.sort(times)[len(times) // 2]
    early, late = times < cut, times >= cut
    slope, intercept = fit_platt(scores[early], y[early])
    calibrated = apply_platt(scores[late], slope, intercept)
    y_late, amount_late = y[late], amounts[late].astype("float64")
    review_at, decline_at = select_thresholds(calibrated, y_late, amount_late, costs)
    bins = []
    for part in np.array_split(np.argsort(calibrated, kind="stable"), 10):
        bins.append([float(calibrated[part].mean()), float(y_late[part].mean())])
    uncapped = select_thresholds(
        calibrated, y_late, amount_late, costs | {"max_manual_review_rate": 1.0}
    )
    approve_all = amount_late[y_late == 1].sum() * costs["fraud_loss_multiplier"]
    return {
        "platt": [slope, intercept],
        "review_at": review_at,
        "decline_at": decline_at,
        "calibration_rows": int(early.sum()),
        "threshold_rows": int(late.sum()),
        "fraud_rate": float(y_late.mean()),
        "brier_raw": float(np.mean((scores[late] - y_late) ** 2)),
        "brier_calibrated": float(np.mean((calibrated - y_late) ** 2)),
        "mean_predicted": float(calibrated.mean()),
        "reliability": bins,
        "capacity": {s: at_capacity(calibrated, y_late, s) for s in CAPACITIES},
        "outcome": operating_cost(
            calibrated, y_late, amount_late, review_at, decline_at, costs
        ),
        "uncapped": operating_cost(calibrated, y_late, amount_late, *uncapped, costs),
        "approve_all_cost_per_1000": float(approve_all * 1000 / len(y_late)),
    }


def write_report(
    prepared: Path,
    settings: dict,
    best: dict,
    report_path: Path,
    selected_path: Path,
    costs_path: Path,
) -> None:
    costs = load_costs(costs_path)
    champions = {
        fs: max(MODELS, key=lambda m: best[fs, m]["mean"]) for fs in FEATURE_SETS
    }
    ablations, drops = ablate(prepared, settings, champions, best)

    y = np.load(prepared / "y_eval_final.npy")
    aux = np.load(prepared / "aux_eval_final.npy")
    times = np.load(prepared / "dt_eval_final.npy")
    rule_folds = [
        average_precision_score(labels, scores)
        for scores, labels in (rules_cv(prepared, f) for f in FOLDS[:3])
    ]
    rules = rules_cv(prepared, "final")[0]
    validation = [
        ("both", "rules", average_precision_score(y, rules), roc_auc_score(y, rules))
    ]
    decisions = {}
    for feature_set in FEATURE_SETS:
        for model in MODELS:
            fit = run_fit(
                prepared, settings, feature_set, model,
                best[feature_set, model]["params"], "final", drops[feature_set],
            )  # fmt: skip
            scores = np.load(fit["scores"])
            validation.append(
                (
                    feature_set,
                    model,
                    average_precision_score(y, scores),
                    roc_auc_score(y, scores),
                )
            )
            if model == champions[feature_set]:
                decisions[feature_set] = decide_on_validation(
                    scores, y, aux[:, 0], times, costs
                ) | {"columns": fit["columns"]}

    selected = {
        "seed": settings["seed"],
        "costs": costs,
        "feature_sets": {
            fs: {
                "champion": champions[fs],
                "dropped": drops[fs],
                "params": {m: best[fs, m]["params"] for m in MODELS},
                "platt": decisions[fs]["platt"],
                "review_at": decisions[fs]["review_at"],
                "decline_at": decisions[fs]["decline_at"],
            }
            for fs in FEATURE_SETS
        },
    }
    selected_path.write_text(json.dumps(selected, indent=2) + "\n", encoding="utf-8")
    report_path.write_text(
        render(best, champions, rule_folds, ablations, drops, validation, decisions,
               costs, float(y.mean()), settings),
        encoding="utf-8",
    )  # fmt: skip


def _folds(values) -> str:
    return " | ".join(f"{v:.4f}" for v in values)


def render(
    best,
    champions,
    rule_folds,
    ablations,
    drops,
    validation,
    decisions,
    costs,
    base,
    settings,
) -> str:
    lines = [
        "# IEEE-CIS model report",
        "",
        "Generated by `fraud-ieee-train run` with seed 42. The test period has not",
        "been scored. PR-AUC is average precision. Scores here are for choosing and",
        "setting up models, not an estimate of final performance.",
        "",
        "## Cross-validation inside train",
        "",
        "| Features | Model | Fold 1 | Fold 2 | Fold 3 | Mean PR-AUC |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
        f"| both | rules | {_folds(rule_folds)} | {np.mean(rule_folds):.4f} |",
    ]
    for (fs, model), trial in best.items():
        mark = " (chosen)" if champions[fs] == model else ""
        lines.append(
            f"| {fs} | {model}{mark} | {_folds(trial['folds'])} | {trial['mean']:.4f} |"
        )
    means = {(r["feature_set"], r["arm"]): r["mean"] for r in ablations}
    kept = {
        "full": "without history" if drops["full"] else "with history",
        "serving": {0: "D1 and history", len(HISTORY): "D1 only"}.get(
            len(drops["serving"]), "neither"
        ),
    }
    gap = means["full", kept["full"]] - means["serving", kept["serving"]]
    lines += [
        "",
        f"Full minus serving, chosen models and kept columns, mean PR-AUC: {gap:.4f}.",
        "Each score is the best of its trials, so it is slightly optimistic.",
        "",
        "Best settings:",
        "",
    ]
    lines += [f"- {fs} {m}: `{json.dumps(t['params'])}`" for (fs, m), t in best.items()]
    lines += [
        "",
        "## History ablations",
        "",
        "Parameters were tuned with every column present, which favours the arms",
        "that keep more of them.",
        "",
        "| Features | Model | Arm | Fold 1 | Fold 2 | Fold 3 | Mean PR-AUC |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: |",
    ]
    lines += [
        f"| {r['feature_set']} | {r['model']} | {r['arm']} | {_folds(r['folds'])} | "
        f"{r['mean']:.4f} |"
        for r in ablations
    ]
    lines.append("")
    lines += [
        f"- {fs} models drop: {', '.join(f'`{c}`' for c in drops[fs]) or 'nothing'}."
        for fs in FEATURE_SETS
    ]
    both, d1, neither = (
        means["serving", arm] for arm in ("D1 and history", "D1 only", "neither")
    )
    gain = settings["minimum_pr_auc_gain"]
    if not settings.get("serving_history", True) and both - neither >= gain:
        lines += [
            "",
            "Change to the pre-agreed rule, decided after seeing CV scores. The rule",
            f"keeps serving history if `D1` and history ({both:.4f}) beats neither",
            f"({neither:.4f}) by {gain}, which it does. History was dropped anyway and",
            f"only `D1` kept, because `D1` only scores {d1:.4f} against {both:.4f}",
            "with history, and history needs per-customer state on the server.",
        ]
    lines += [
        "",
        "## Validation",
        "",
        f"Fraud rate {base:.2%}, which is the PR-AUC of random ranking. These",
        "numbers did not choose any model.",
        "",
        "| Features | Model | PR-AUC | ROC-AUC |",
        "| --- | --- | ---: | ---: |",
    ]
    lines += [f"| {fs} | {m} | {ap:.4f} | {roc:.4f} |" for fs, m, ap, roc in validation]
    for fs, d in decisions.items():
        outcome = d["outcome"]
        lines += [
            "",
            f"## Calibration and thresholds: {fs} {champions[fs]}",
            "",
            f"{d['columns']} model columns. Platt scaling on the earlier half of",
            f"validation ({d['calibration_rows']:,} rows), thresholds on the later",
            f"half ({d['threshold_rows']:,} rows, fraud rate {d['fraud_rate']:.2%}).",
            "Threshold results are measured on the rows that chose them.",
            "",
            f"Brier score on the later half: {d['brier_raw']:.5f} before and",
            f"{d['brier_calibrated']:.5f} after. Mean calibrated score "
            f"{d['mean_predicted']:.2%}.",
            "",
            "| Score tenth | Mean predicted | Observed fraud rate |",
            "| ---: | ---: | ---: |",
        ]
        lines += [
            f"| {i} | {p:.2%} | {o:.2%} |"
            for i, (p, o) in enumerate(d["reliability"], 1)
        ]
        lines += ["", "| Top share reviewed | Precision | Recall |"]
        lines += ["| ---: | ---: | ---: |"]
        lines += [
            f"| {share:.0%} | {p:.2%} | {r:.2%} |"
            for share, (p, r) in d["capacity"].items()
        ]
        lines += [
            "",
            f"Review at {d['review_at']:.4f}, decline at {d['decline_at']:.4f}:",
            f"{outcome['approve']:,} approved, {outcome['review']:,} reviewed "
            f"({outcome['review_rate']:.2%}), {outcome['decline']:,} declined.",
            f"Simulated cost per 1,000 transactions: ${outcome['cost_per_1000']:,.0f}, "
            f"against ${d['approve_all_cost_per_1000']:,.0f} for approving everything.",
        ]
        cap = costs["max_manual_review_rate"]
        free = d["uncapped"]
        lines += ["", "What sets each threshold:", ""]
        if free["review_rate"] > cap:
            lines += [
                "- Review: the capacity limit. With no limit the cheapest pair reviews",
                f"  {free['review_rate']:.2%} and declines {free['decline']:,}, so the",
                f"  review threshold is where the {cap:.0%} band below the decline",
                "  threshold runs out.",
            ]
        else:
            lines += ["- Review: cost. The capacity limit does not bind."]
        lines += [
            "- Decline: cost. It is the cheapest cut with that review band, searched",
            "  over 500 score quantiles, so counts move in steps of about "
            f"{d['threshold_rows'] / 500:.0f} rows.",
        ]
        if outcome["review"] == 0:
            lines += [
                "",
                "The review band is empty: no pair of score thresholds with a review",
                "band was cheaper under these costs. It was left empty.",
            ]
    lines += [
        "",
        "## Assumptions and limitations",
        "",
        f"- Costs are simulated: ${costs['manual_review_cost']:.0f} per review, "
        f"${costs['false_decline_cost']:.0f} per false decline, fraud loss "
        f"{costs['fraud_loss_multiplier']:.1f} times the amount, review catches "
        f"{costs['review_catch_rate']:.0%} of fraud, capacity "
        f"{costs['max_manual_review_rate']:.0%}.",
        "- Thresholds use the score alone, although the cost of a mistake also",
        "  depends on the amount.",
        "- The C, D and V columns are computed by the vendor and their timing cannot",
        "  be verified. `D1` as days since the card was first seen is an assumption.",
        "- Labels spread across linked transactions; see",
        "  [the data notes](ieee_cis_data.md).",
    ]
    return "\n".join(lines) + "\n"
