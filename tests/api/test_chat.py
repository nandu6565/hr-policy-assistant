"""API tests for POST /chat (real route + real RagPipeline, fake retriever and LLM)."""
import groq    # Groq exception classes, to simulate provider failures
import httpx   # build fake HTTP request/response objects that Groq errors require
import pytest  # fixtures and parametrize

from fastapi.testclient import TestClient   # in-process HTTP client for the app
from langchain_core.language_models.chat_models import BaseChatModel   # type hint for use_pipeline()
from app.cache.null import NullAnswerCache  # no-op cache, so these tests never touch Redis
from app.cache.provider import get_answer_cache, get_cache_scope  # the two new dependencies

from app.core import get_settings, load_settings   # override settings so tests ignore your .env
from app.main import app                           # app under test
from app.rag import NOT_FOUND_MESSAGE, RagPipeline, get_rag_pipeline   # expected refusal, class
                                                                       # to build, provider to override
from tests.rag.conftest import (
    SICK,            # sample retrieved chunk
    FailingLLM,      # real BaseChatModel that raises a given Groq error
    FakeRetriever,   # retriever double
    SpyLLM,          # real BaseChatModel with a fixed reply
)

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"


def status_error(cls: type[groq.APIStatusError], code: int) -> groq.APIStatusError:
    """Build a Groq HTTP error (they require a real httpx.Response)."""
    request = httpx.Request("POST", GROQ_URL)
    return cls("boom-secret-detail", response=httpx.Response(code, request=request), body=None)


@pytest.fixture
def client(monkeypatch):
    """Test client with settings that ignore your real .env."""
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_123")
    monkeypatch.delenv("GROQ_MODEL", raising=False)
    app.dependency_overrides[get_settings] = lambda: load_settings(env_file=None)
    app.dependency_overrides[get_answer_cache] = lambda: NullAnswerCache()  # every request misses
    app.dependency_overrides[get_cache_scope] = lambda: "test-scope"        # fixed scope; no docs read
    yield TestClient(app)
    app.dependency_overrides.clear()   # don't leak overrides into other test files


def use_pipeline(retriever: FakeRetriever, llm: BaseChatModel) -> None:
    """Make /chat use a REAL RagPipeline built from fakes (no model, Chroma or Groq)."""
    app.dependency_overrides[get_rag_pipeline] = lambda: RagPipeline(retriever, llm)


def test_chat_returns_grounded_answer_with_citations(client):
    use_pipeline(FakeRetriever([SICK]), SpyLLM(reply="You get 12 days of paid sick leave [1]."))
    body = client.post("/chat", json={"question": "How many sick days?"}).json()
    assert body["grounded"] is True
    assert body["answer"] == "You get 12 days of paid sick leave [1]."
    # Full JSON contract that a frontend would consume:
    assert body["citations"] == [{"number": 1, "citation": "leave_policy.md › Sick Leave",
                                  "chunk_id": "leave_policy-002", "score": 0.8}]
    assert body["model"] == "openai/gpt-oss-120b"


def test_chat_out_of_scope_returns_refusal(client):
    use_pipeline(FakeRetriever([]), SpyLLM(reply="unused"))
    body = client.post("/chat", json={"question": "Capital of France?"}).json()
    assert body["answer"] == NOT_FOUND_MESSAGE
    assert body["grounded"] is False and body["citations"] == []


def test_chat_passes_sources_to_retriever(client):
    retriever = FakeRetriever([SICK])
    use_pipeline(retriever, SpyLLM(reply="12 days [1]."))
    client.post("/chat", json={"question": "sick?", "sources": ["leave_policy.md"]})
    assert retriever.calls[0][1] == ["leave_policy.md"]   # API -> pipeline -> retriever


@pytest.mark.parametrize("payload", [{}, {"question": ""}, {"question": "   "},
                                     {"question": "a" * 2001}])
def test_invalid_question_returns_422(client, payload):
    use_pipeline(FakeRetriever([SICK]), SpyLLM(reply="unused"))
    assert client.post("/chat", json=payload).status_code == 422


@pytest.mark.parametrize("error, expected_status", [
    (status_error(groq.RateLimitError, 429), 429),
    (status_error(groq.AuthenticationError, 401), 502),
    (status_error(groq.NotFoundError, 404), 502),
    (groq.APITimeoutError(request=httpx.Request("POST", GROQ_URL)), 504),
    (groq.APIConnectionError(request=httpx.Request("POST", GROQ_URL)), 503),
])
def test_llm_errors_mapped_to_http(client, error, expected_status):
    # The failing model sits INSIDE the real pipeline and goes through LangChain's invoke():
    # proves Groq errors still reach the global handler and become the right HTTP code.
    use_pipeline(FakeRetriever([SICK]), FailingLLM(error=error))
    resp = client.post("/chat", json={"question": "hi"})
    assert resp.status_code == expected_status
    assert "boom-secret-detail" not in resp.text   # provider details never leak to clients