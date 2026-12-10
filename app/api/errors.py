"""Translate LLM provider errors into clean HTTP responses."""
import logging

import groq
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

logger = logging.getLogger(__name__)

# Order matters: APITimeoutError is a subclass of APIConnectionError.
_ERROR_MAP: list[tuple[type[Exception], int, str]] = [
    (groq.RateLimitError,      429, "LLM rate limit reached, please retry shortly"),
    (groq.APITimeoutError,     504, "LLM request timed out"),
    (groq.APIConnectionError,  503, "LLM service is unreachable"),
    (groq.AuthenticationError, 502, "LLM provider rejected our credentials"),
    (groq.NotFoundError,       502, "Configured LLM model is not available"),
]


def map_llm_error(exc: Exception) -> tuple[int, str]:
    """Return (HTTP status, safe client message) for a provider exception."""
    for exc_type, status_code, message in _ERROR_MAP:
        if isinstance(exc, exc_type):
            return status_code, message
    return 502, "LLM provider error"


async def llm_error_handler(request: Request, exc: Exception) -> JSONResponse:
    """Global handler: any groq.APIError raised in any route ends up here."""
    status_code, message = map_llm_error(exc)
    logger.warning("LLM error %s on %s -> HTTP %d",
                   type(exc).__name__, request.url.path, status_code)
    return JSONResponse(status_code=status_code, content={"detail": message})


def register_error_handlers(app: FastAPI) -> None:
    """Attach all custom exception handlers to the app."""
    app.add_exception_handler(groq.APIError, llm_error_handler)