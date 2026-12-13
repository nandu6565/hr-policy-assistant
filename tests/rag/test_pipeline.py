"""Tests for the full RAG pipeline (with fake retriever + fake LLM)."""
from app.rag import NOT_FOUND_MESSAGE, RagPipeline   # class under test + expected refusal text
from tests.rag.conftest import (
    CASUAL, SICK,       # sample chunks the fake retriever returns
    FakeRetriever,      # retriever double: fixed results, records calls
    SpyLLM,             # real BaseChatModel subclass: fixed reply, records prompts and call count
)


def test_grounded_answer_with_resolved_citation():
    llm = SpyLLM(reply="Employees get 12 days of paid sick leave per year [1].")
    result = RagPipeline(FakeRetriever([SICK, CASUAL]), llm).answer("How many sick days?")
    assert result.grounded is True
    assert [c.label for c in result.citations] == ["leave_policy.md › Sick Leave"]
    assert result.retrieved == 2


def test_no_chunks_refuses_without_calling_llm():
    llm = SpyLLM(reply="should never be used")
    result = RagPipeline(FakeRetriever([]), llm).answer("What is the capital of France?")
    assert result.answer == NOT_FOUND_MESSAGE
    assert result.grounded is False
    assert llm.calls == 0                        # proves the early return: no Groq call, no cost


def test_llm_refusal_is_passed_through():
    # Chunks exist but don't answer the question -> the model's refusal is respected.
    llm = SpyLLM(reply=NOT_FOUND_MESSAGE)
    result = RagPipeline(FakeRetriever([CASUAL]), llm).answer("Paternity leave?")
    assert result.answer == NOT_FOUND_MESSAGE and result.grounded is False


def test_prompt_contains_numbered_excerpts_and_question():
    llm = SpyLLM(reply="12 days [1].")
    RagPipeline(FakeRetriever([SICK]), llm).answer("How many sick days?")
    # last_prompt = text of the user message (typed str -> no Pylance warnings).
    assert "[1] (leave_policy.md › Sick Leave)" in llm.last_prompt
    assert "Question: How many sick days?" in llm.last_prompt


def test_sources_filter_is_passed_to_retriever():
    retriever = FakeRetriever([SICK])
    RagPipeline(retriever, SpyLLM(reply="12 days [1].")).answer("sick?", sources=["leave_policy.md"])
    assert retriever.calls == [("sick?", ["leave_policy.md"], None)]


def test_context_budget_limits_excerpts_sent():
    llm = SpyLLM(reply="12 days [1].")
    # 60 chars fits only the first chunk -> excerpt [2] never reaches the model.
    result = RagPipeline(FakeRetriever([SICK, CASUAL]), llm, max_context_chars=60).answer("sick?")
    assert result.retrieved == 1
    assert "[2]" not in llm.last_prompt