"""Phase 0 tests for healthcheck, configuration, and security middleware."""

from fastapi.testclient import TestClient

from app.config import Settings
from app.main import create_app


def test_healthz_returns_ok() -> None:
    """GET /healthz returns 200 OK with status='ok'."""
    app = create_app(Settings())
    client = TestClient(app)
    resp = client.get("/healthz")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert "timestamp" in body


def test_request_size_limit_rejects_large_payload() -> None:
    """Requests exceeding max_request_size_bytes are rejected with HTTP 413."""
    app = create_app(Settings(max_request_size_bytes=16))
    client = TestClient(app)
    resp = client.post(
        "/healthz",
        content=b"x" * 64,
        headers={"Content-Length": "64"},
    )
    assert resp.status_code == 413
