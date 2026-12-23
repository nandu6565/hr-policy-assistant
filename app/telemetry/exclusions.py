"""Decide which HTTP requests FastAPI should not trace: docs, static assets and health checks."""
from collections.abc import MutableMapping  # the ASGI scope is a mutable mapping, not a plain dict
from typing import Any  # scope values have mixed types (strings, lists, objects)

# Routes that generate traces with no business value. Health checks and the docs page
# can run often, and their traces would crowd out real /chat and /search traces in Jaeger.
NOISY_PATHS = frozenset(
    {
        "/openapi.json",  # the schema Swagger UI loads
        "/docs",  # the Swagger UI page
        "/docs/oauth2-redirect",  # Swagger UI's OAuth redirect page
        "/redoc",  # the ReDoc page
        "/favicon.ico",  # the browser's automatic icon request
        "/health",  # the health-check endpoint
    }
)


def is_noise(scope: MutableMapping[str, Any]) -> bool:
    """Return True when FastAPI should skip tracing this request."""
    if scope.get("type") != "http":  # leave websockets and lifespan events to FastAPI
        return False
    path = str(scope.get("path", ""))  # the URL path, without the query string
    return path in NOISY_PATHS  # exact match: /docs is excluded, but /docs-anything is not