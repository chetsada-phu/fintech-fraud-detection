"""Static contract tests for the bounded local container image."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DOCKERFILE = (PROJECT_ROOT / "Dockerfile").read_text(encoding="utf-8")


def test_container_runs_the_scored_factory_as_a_non_root_user() -> None:
    assert "FROM python:3.13.7-slim-bookworm AS runtime" in DOCKERFILE
    assert "USER 10001:10001" in DOCKERFILE
    assert "fraud_detection.serving.api:create_scored_app" in DOCKERFILE
    assert '"--factory"' in DOCKERFILE
    assert "http://127.0.0.1:8000/healthz" in DOCKERFILE


def test_image_holds_no_data_or_model() -> None:
    patterns = (PROJECT_ROOT / ".dockerignore").read_text().split()

    assert patterns[0] == "*"
    assert not any(
        p.startswith(("!data", "!models", "!.git", "!.env")) for p in patterns
    )
    for copied in ("COPY data", "COPY models", "COPY . "):
        assert copied not in DOCKERFILE
