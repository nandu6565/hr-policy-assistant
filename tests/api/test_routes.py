import groq
import httpx
import pytest
from fastapi.testclient import TestClient
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from app.core import get_settings, load_settings
from app.llm import get_llm
from app.main import app

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"


class FailingLLM:
    """Stand-in model whose invoke() raises a given exception."""
    def __init__(self, exc: Exception):
        self.exc = exc

    def invoke(self, messages):
        raise self.exc


def status_error(cls, code: int) -> Exception:
    request = httpx.Request("POST", GROQ_URL)
    return cls("boom-secret-detail", response=httpx.Response(code, request=request), body=None)


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_123")
    monkeypatch.delenv("GROQ_MODEL", raising=False)
    app.dependency_overrides[get_settings] = lambda: load_settings(env_file=None)
    yield TestClient(app)
    app.dependency_overrides.clear()


def use_llm(llm) -> None:
    app.dependency_overrides[get_llm] = lambda: llm


def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_chat_success(client):
    use_llm(FakeListChatModel(responses=["You get 12 sick leaves per year."]))
    resp = client.post("/chat", json={"question": "  How many sick leaves?  "})
    assert resp.status_code == 200
    body = resp.json()
    assert body["answer"] == "You get 12 sick leaves per year."
    assert body["model"] == "openai/gpt-oss-120b"
    assert body["latency_ms"] >= 0


@pytest.mark.parametrize("payload", [{}, {"question": ""}, {"question": "   "},
                                     {"question": "a" * 2001}])
def test_invalid_question_returns_422(client, payload):
    use_llm(FakeListChatModel(responses=["unused"]))
    assert client.post("/chat", json=payload).status_code == 422


@pytest.mark.parametrize("exc, expected_status", [
    (status_error(groq.RateLimitError, 429), 429),
    (status_error(groq.AuthenticationError, 401), 502),
    (status_error(groq.NotFoundError, 404), 502),
    (groq.APITimeoutError(request=httpx.Request("POST", GROQ_URL)), 504),
    (groq.APIConnectionError(request=httpx.Request("POST", GROQ_URL)), 503),
])
def test_llm_errors_mapped_to_http(client, exc, expected_status):
    use_llm(FailingLLM(exc))
    resp = client.post("/chat", json={"question": "hi"})
    assert resp.status_code == expected_status
    assert "boom-secret-detail" not in resp.text