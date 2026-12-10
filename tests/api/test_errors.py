import groq
import httpx
import pytest

from app.api.errors import map_llm_error

REQ = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")


def status_error(cls, code: int) -> Exception:
    return cls("boom", response=httpx.Response(code, request=REQ), body=None)


@pytest.mark.parametrize("exc, expected", [
    (status_error(groq.RateLimitError, 429), 429),
    (status_error(groq.AuthenticationError, 401), 502),
    (status_error(groq.NotFoundError, 404), 502),
    (groq.APITimeoutError(request=REQ), 504),
    (groq.APIConnectionError(request=REQ), 503),
    (status_error(groq.InternalServerError, 500), 502),
])
def test_map_llm_error(exc, expected):
    status_code, message = map_llm_error(exc)
    assert status_code == expected
    assert "boom" not in message