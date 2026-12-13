"""Test for the liveness endpoint."""
from fastapi.testclient import TestClient   # calls the app in-process (no server, no network)

from app.main import app                    # the FastAPI application under test


def test_health():
    resp = TestClient(app).get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}