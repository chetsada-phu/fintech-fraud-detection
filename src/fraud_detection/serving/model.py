"""The served LightGBM model: load, score one request, explain readable fields."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import lightgbm
import pandas as pd

from fraud_detection.ieee.decide import apply_platt
from fraud_detection.ieee.features import Encoder

DEFAULT_MODEL_DIRECTORY = Path("models/ieee_serving")
MODEL = "model.txt"
METADATA = "model.json"
TEXT_FIELDS = frozenset(
    ["ProductCD", "card4", "card6", "P_emaildomain", "R_emaildomain"]
    + ["DeviceType", "DeviceInfo", "id_30", "id_31", "id_33"]
)
# Only fields a person can read get a reason code. Card, address, distance and
# product codes are masked, id_* is undocumented, and D1's meaning is assumed.
REASON_FIELDS = {
    "TransactionAmt": "AMOUNT_RAISED_SCORE",
    "card4": "CARD_NETWORK_RAISED_SCORE",
    "card6": "CARD_TYPE_RAISED_SCORE",
    "P_emaildomain": "PURCHASER_EMAIL_DOMAIN_RAISED_SCORE",
    "R_emaildomain": "RECIPIENT_EMAIL_DOMAIN_RAISED_SCORE",
    "DeviceType": "DEVICE_TYPE_RAISED_SCORE",
    "DeviceInfo": "DEVICE_INFO_RAISED_SCORE",
}
MAX_REASONS = 3


@dataclass(frozen=True)
class ServingModel:
    booster: lightgbm.Booster
    encoder: Encoder
    columns: list[str]
    platt: tuple[float, float]
    review_at: float
    decline_at: float
    version: str

    def score(self, values: dict) -> tuple[float, str, list[str]]:
        """Calibrated score, decision and reason codes for one transaction."""
        row = pd.DataFrame(
            {
                column: pd.Series(
                    [values.get(column)],
                    dtype=object if column in TEXT_FIELDS else "float32",
                )
                for column in self.columns
            }
        )
        matrix = self.encoder.transform(row)
        raw = self.booster.predict(matrix)
        score = float(apply_platt(raw, *self.platt)[0])
        if score >= self.decline_at:
            decision = "decline"
        elif score >= self.review_at:
            decision = "review"
        else:
            return score, "approve", []
        return score, decision, self._reasons(matrix, values, decision)

    def _reasons(self, matrix, values: dict, decision: str) -> list[str]:
        # The last contribution is the model's base value.
        contributions = self.booster.predict(matrix, pred_contrib=True)[0][:-1]
        by_field: dict[str, float] = {}
        for name, value in zip(self.encoder.names, contributions, strict=True):
            field = name.split("=")[0]
            by_field[field] = by_field.get(field, 0.0) + float(value)
        raised = sorted(
            (
                (value, field)
                for field, value in by_field.items()
                if value > 0
                and field in REASON_FIELDS
                and values.get(field) is not None
            ),
            reverse=True,
        )
        codes = [REASON_FIELDS[field] for _, field in raised[:MAX_REASONS]]
        return codes or [f"RISK_SCORE_{decision.upper()}"]


def load_model(directory: Path = DEFAULT_MODEL_DIRECTORY) -> ServingModel:
    """Load a locally built model and check its text matches the metadata."""
    metadata = json.loads((directory / METADATA).read_text(encoding="utf-8"))
    model_text = (directory / MODEL).read_text(encoding="utf-8")
    digest = hashlib.sha256(model_text.encode()).hexdigest()
    if digest != metadata["model_sha256"]:
        raise ValueError(f"{MODEL} does not match {METADATA}")
    encoder = Encoder(
        [
            (column, kind, {level: share for level, share in shares})
            for column, kind, shares in metadata["encoder"]
        ]
    )
    booster = lightgbm.Booster(model_str=model_text)
    if booster.num_feature() != len(encoder.names):
        raise ValueError("the model and encoder disagree on the number of columns")
    return ServingModel(
        booster,
        encoder,
        metadata["columns"],
        tuple(metadata["platt"]),
        metadata["review_at"],
        metadata["decline_at"],
        digest[:12],
    )
