"""Route-level cache tests: repeated grounded questions skip the pipeline; refusals and other source filters do not reuse entries."""
from types import SimpleNamespace  # stands in for Settings, since the route only reads groq_model

import fakeredis  # in-memory Redis stand-in, so no server is needed
import pytest  # test runner; the fixtures below use plain functions, so this is only for markers if added later
from fastapi import FastAPI  # a minimal app that mounts only the chat router
from fastapi.testclient import TestClient  # calls the app in-process

from app.api.routes.chat import router  # the endpoint under test
from app.cache.provider import get_answer_cache, get_cache_scope  # dependencies overridden below
from app.cache.store import RedisAnswerCache  # the real cache logic, backed by fakeredis
from app.core import get_settings  # dependency overridden below
from app.rag import get_rag_pipeline  # dependency overridden below
from app.rag.schemas import RagAnswer  # the pipeline's return type


class FakePipeline:
    """Returns a fixed answer and counts how often the route reaches it."""

    def __init__(self, answer: RagAnswer) -> None:
        self.answer_value = answer  # the RagAnswer returned on every call
        self.calls = 0  # how many times the route reached the pipeline

    def answer(self, question: str, sources: list[str] | None = None) -> RagAnswer:
        """Count the call and return the fixed answer."""
        self.calls += 1
        return self.answer_value


def _build(answer: RagAnswer) -> tuple[TestClient, FakePipeline]:
    """Build an app with the chat router and fake dependencies."""
    pipeline = FakePipeline(answer)  # the fake that counts calls
    cache = RedisAnswerCache(fakeredis.FakeRedis(decode_responses=True), 60)  # real cache logic, 60-second TTL
    app = FastAPI()  # a fresh app for each test
    app.include_router(router)  # mount only the chat endpoint
    app.dependency_overrides[get_rag_pipeline] = lambda: pipeline  # use the fake pipeline
    app.dependency_overrides[get_settings] = lambda: SimpleNamespace(groq_model="test-model")  # minimal settings
    app.dependency_overrides[get_answer_cache] = lambda: cache  # use the fakeredis-backed cache
    app.dependency_overrides[get_cache_scope] = lambda: "scope-a"  # fixed scope, so keys are predictable
    return TestClient(app), pipeline


GROUNDED = RagAnswer(answer="Sick leave is 10 days [1].", citations=[], grounded=True, retrieved=1)
REFUSAL = RagAnswer(answer="I couldn't find this in the HR policies.", citations=[], grounded=False, retrieved=0)


def test_second_identical_question_is_served_from_cache() -> None:
    client, pipeline = _build(GROUNDED)
    first = client.post("/chat", json={"question": "How many sick days?"}).json()
    second = client.post("/chat", json={"question": "How many sick days?"}).json()
    assert first["cached"] is False  # the first call runs the pipeline
    assert second["cached"] is True  # the second is a hit
    assert second["answer"] == first["answer"]  # same stored answer
    assert pipeline.calls == 1  # the pipeline ran once


def test_case_and_spacing_share_one_entry() -> None:
    client, pipeline = _build(GROUNDED)
    client.post("/chat", json={"question": "How many sick days?"})
    client.post("/chat", json={"question": "  how many   SICK days?  "})  # same question after normalisation
    assert pipeline.calls == 1


def test_refusals_are_never_cached() -> None:
    client, pipeline = _build(REFUSAL)
    first = client.post("/chat", json={"question": "What is the stock price?"}).json()
    second = client.post("/chat", json={"question": "What is the stock price?"}).json()
    assert first["cached"] is False
    assert second["cached"] is False  # a refusal is recomputed, not served from the cache
    assert pipeline.calls == 2


def test_different_sources_get_different_entries() -> None:
    client, pipeline = _build(GROUNDED)
    client.post("/chat", json={"question": "How many sick days?", "sources": ["leave_policy.md"]})
    client.post("/chat", json={"question": "How many sick days?"})  # no filter, so a different answer is possible
    assert pipeline.calls == 2