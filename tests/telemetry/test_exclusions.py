"""Noise filter: docs, health and favicon requests are skipped; API calls are still traced."""
from app.telemetry.exclusions import is_noise  # the predicate under test


def test_docs_and_health_requests_are_excluded() -> None:
    assert is_noise({"type": "http", "path": "/openapi.json"})  # schema request from the docs page
    assert is_noise({"type": "http", "path": "/docs"})  # the docs page itself
    assert is_noise({"type": "http", "path": "/health"})  # health check


def test_api_requests_are_still_traced() -> None:
    assert not is_noise({"type": "http", "path": "/chat"})  # the main endpoint must stay traced
    assert not is_noise({"type": "http", "path": "/search"})  # search must stay traced


def test_websocket_requests_are_not_excluded_by_this_rule() -> None:
    assert not is_noise({"type": "websocket", "path": "/docs"})  # only HTTP requests are filtered