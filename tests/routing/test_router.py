"""Tests for route_question with a spy policy handler (no models, no network)."""
from types import SimpleNamespace   # stand-in for RagAnswer: the router only reads answer and grounded
from typing import cast             # tells the type checker to accept the stand-in as a RagAnswer

import pytest   # parametrize and raises

from app.classification import QueryType                # labels used in assertions
from app.rag.schemas import RagAnswer                   # the type the policy handler must return
from app.routing import CANNED_REPLIES, route_question  # code under test


class SpyPolicy:
    """Policy handler double: records every question it receives and returns a fixed RAG-like result."""

    def __init__(self) -> None:
        self.calls: list[str] = []                       # every question the policy path was given

    def __call__(self, question: str) -> RagAnswer:
        self.calls.append(question)                      # record the call
        # cast: the test double has only the fields the router reads, so it is not a full RagAnswer.
        # At runtime nothing is checked; the cast only keeps the type checker quiet.
        return cast(RagAnswer, SimpleNamespace(answer="policy answer", grounded=True))


@pytest.mark.parametrize("question, expected_type", [
    ("hi", QueryType.GREETING),
    ("Who are you?", QueryType.META),
    ("leave?", QueryType.CLARIFY),
    ("I was harassed by my manager", QueryType.ESCALATE),
])
def test_non_policy_questions_get_canned_replies_without_retrieval(question, expected_type):
    spy = SpyPolicy()
    result = route_question(question, spy)
    assert result.query_type == expected_type
    assert result.handled_by == "canned"
    assert result.answer == CANNED_REPLIES[expected_type]
    assert spy.calls == []                               # the policy path was never touched


def test_policy_question_goes_to_rag_once():
    spy = SpyPolicy()
    result = route_question("How many sick leaves do I get?", spy)
    assert spy.calls == ["How many sick leaves do I get?"]   # called exactly once
    assert result.handled_by == "rag"
    assert result.answer == "policy answer"
    assert result.rag is not None                            # narrows the Optional type for the checker
    assert result.rag.grounded is True                       # the full RAG result is kept


def test_escalation_reply_points_to_hr():
    assert "HR" in CANNED_REPLIES[QueryType.ESCALATE]        # a personal concern is referred to people


def test_every_non_policy_type_has_a_reply():
    # Fails if a new label is added to QueryType without a reply.
    assert set(CANNED_REPLIES) == set(QueryType) - {QueryType.POLICY}


def test_blank_question_rejected():
    with pytest.raises(ValueError):
        route_question("   ", SpyPolicy())