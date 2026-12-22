"""The served model and API, on a model built from made-up rows."""

import runpy
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from fraud_detection.ieee.artifact import main as build
from fraud_detection.ieee.data import load_split_frame
from fraud_detection.ieee.decide import apply_platt
from fraud_detection.ieee.features import SERVING_FIELDS
from fraud_detection.serving.api import create_scored_app
from fraud_detection.serving.model import REASON_FIELDS, load_model

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = runpy.run_path(str(ROOT / "scripts" / "make_fixture_data.py"))["write"]
SPLIT = ROOT / "configs" / "ieee_split.toml"


@pytest.fixture(scope="module")
def built(tmp_path_factory) -> tuple[Path, Path]:
    directory = tmp_path_factory.mktemp("served")
    data = FIXTURE(directory / "data")
    model = directory / "model"
    arguments = [
        "--data-dir", str(data),
        "--split-config", str(SPLIT),
        "--config", str(ROOT / "configs" / "ieee_model.toml"),
        "--selected", str(ROOT / "configs" / "ieee_selected.json"),
        "--output", str(model),
    ]  # fmt: skip
    assert build(arguments) == 0
    return data, model


def _request(row, number: int) -> dict:
    body = {"transaction_id": number}
    for name in SERVING_FIELDS:
        value = row[name]
        if value is None or value != value:
            continue
        body[name] = value if isinstance(value, str) else float(value)
    return body


def test_single_requests_match_batch_scoring(built) -> None:
    data, directory = built
    rows = load_split_frame(data, SPLIT).iloc[::20]
    model = load_model(directory)
    batch = apply_platt(
        model.booster.predict(model.encoder.transform(rows)), *model.platt
    )

    with TestClient(create_scored_app(directory)) as client:
        for number, ((_, row), expected) in enumerate(
            zip(rows.iterrows(), batch, strict=True)
        ):
            response = client.post("/scored-decisions", json=_request(row, number))
            result = response.json()
            assert np.isclose(result["risk_score"], expected, rtol=0, atol=1e-9)
            assert (result["decision"] == "approve") == (not result["reason_codes"])
            allowed = {*REASON_FIELDS.values(), "RISK_SCORE_REVIEW"}
            assert set(result["reason_codes"]) <= allowed | {"RISK_SCORE_DECLINE"}


def test_unknown_and_missing_values_are_scored(built) -> None:
    body = {"transaction_id": 1, "TransactionAmt": 5.0, "ProductCD": "never-seen"}
    with TestClient(create_scored_app(built[1])) as client:
        assert client.post("/scored-decisions", json=body).status_code == 200
        assert client.get("/analyst-demo").status_code == 200
        assert client.get("/healthz").json()["status"] == "ok"


@pytest.mark.parametrize(
    "change",
    [
        {"isFraud": 1},
        {"TransactionAmt": 0},
        {"D1": -1},
        {"ProductCD": None},
        {"card1": "abc"},
    ],
)
def test_bad_requests_are_rejected(built, change) -> None:
    body = {"transaction_id": 1, "TransactionAmt": 5.0, "ProductCD": "a"} | change
    with TestClient(create_scored_app(built[1])) as client:
        assert client.post("/scored-decisions", json=body).status_code == 422


def test_a_changed_model_file_is_refused(built, tmp_path: Path) -> None:
    for name in ("model.txt", "model.json"):
        (tmp_path / name).write_bytes((built[1] / name).read_bytes())
    with (tmp_path / "model.txt").open("a") as handle:
        handle.write("\n")
    with pytest.raises(ValueError, match="does not match"):
        load_model(tmp_path)
