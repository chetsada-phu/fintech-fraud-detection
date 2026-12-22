"""Check a locally built model through the API, without a network server."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from fastapi.testclient import TestClient

from fraud_detection.serving.api import create_scored_app
from fraud_detection.serving.model import DEFAULT_MODEL_DIRECTORY

# Made-up values.
REQUEST = {"transaction_id": 1, "TransactionAmt": 300.0, "ProductCD": "W", "D1": 0}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Smoke-test the scored demo.")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_DIRECTORY)
    with TestClient(create_scored_app(parser.parse_args(argv).model)) as client:
        for response in (
            client.get("/healthz"),
            client.get("/analyst-demo"),
            client.post("/scored-decisions", json=REQUEST),
        ):
            response.raise_for_status()
    result = response.json()
    print(f"demo_smoke_ok decision={result['decision']} {result['model_version']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
