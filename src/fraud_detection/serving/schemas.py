"""Request and response of the scored-decision endpoint."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

Code = Annotated[float | None, Field(ge=0, allow_inf_nan=False)]
Text = Annotated[str | None, Field(min_length=1, max_length=100)]


class ScoredDecisionRequest(BaseModel):
    """The 20 fields a caller supplies. Null or omitted means unknown.

    D1 is read as whole days since the card was first seen. The server computes
    no history and cannot check that the caller uses the same definition.
    """

    model_config = ConfigDict(extra="forbid")

    transaction_id: int = Field(ge=0, strict=True)
    TransactionAmt: float = Field(gt=0, allow_inf_nan=False)
    ProductCD: str = Field(min_length=1, max_length=10)
    card1: Code = None
    card2: Code = None
    card3: Code = None
    card4: Text = None
    card5: Code = None
    card6: Text = None
    addr1: Code = None
    addr2: Code = None
    dist1: Code = None
    dist2: Code = None
    P_emaildomain: Text = None
    R_emaildomain: Text = None
    DeviceType: Text = None
    DeviceInfo: Text = None
    id_30: Text = None
    id_31: Text = None
    id_33: Text = None
    D1: Code = None


class ScoredDecisionResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    transaction_id: int
    risk_score: float
    decision: Literal["approve", "review", "decline"]
    reason_codes: list[str]
    review_at: float
    decline_at: float
    model_version: str
