"""FastAPI factory for the served IEEE-CIS model."""

from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import HTMLResponse

from fraud_detection.serving.analyst_demo import load_analyst_demo_html
from fraud_detection.serving.model import DEFAULT_MODEL_DIRECTORY, load_model
from fraud_detection.serving.schemas import (
    ScoredDecisionRequest,
    ScoredDecisionResponse,
)


def create_scored_app(model_directory: Path = DEFAULT_MODEL_DIRECTORY) -> FastAPI:
    """Load the model once. Requests never fit anything or keep state."""
    model = load_model(model_directory)
    application = FastAPI(
        title="Fraud scored-decision demo",
        version="0.2.0",
        description=(
            "Scores caller-supplied transaction fields with a model trained on "
            "IEEE-CIS. A portfolio demo, not a production system."
        ),
    )

    @application.get("/healthz", include_in_schema=False)
    def healthcheck() -> dict[str, str]:
        return {"status": "ok", "model_version": model.version}

    @application.get(
        "/analyst-demo", response_class=HTMLResponse, include_in_schema=False
    )
    def analyst_demo() -> HTMLResponse:
        return HTMLResponse(
            load_analyst_demo_html(),
            headers={
                "Content-Security-Policy": (
                    "default-src 'self'; script-src 'unsafe-inline'; "
                    "style-src 'unsafe-inline'; connect-src 'self'; "
                    "img-src 'self' data:; object-src 'none'; "
                    "base-uri 'none'; frame-ancestors 'none'"
                ),
                "X-Content-Type-Options": "nosniff",
            },
        )

    @application.post("/scored-decisions", response_model=ScoredDecisionResponse)
    def create_scored_decision(
        request: ScoredDecisionRequest,
    ) -> ScoredDecisionResponse:
        score, decision, reasons = model.score(request.model_dump())
        return ScoredDecisionResponse(
            transaction_id=request.transaction_id,
            risk_score=score,
            decision=decision,
            reason_codes=reasons,
            review_at=model.review_at,
            decline_at=model.decline_at,
            model_version=model.version,
        )

    return application
