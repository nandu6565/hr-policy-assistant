"""Tests for the workflow graph with a spy policy handler and the real classifier (no models, no LLM)."""
from types import SimpleNamespace                                     # stand-in for a RagAnswer (only some fields are read)
from typing import cast                                               # tells the type checker the stand-in is a RagAnswer

import pytest                                                         # raises() and parametrize

from app.classification import Classification                         # result type, used to inject a fake classifier
from app.classification.schemas import QueryType                      # category values for assertions
from app.rag.schemas import RagAnswer                                 # type the spy pretends to return
from app.routing.responses import CANNED_REPLIES                      # the expected canned replies
from app.workflow import build_graph, run_workflow                    # the code under test
from app.workflow.state import initial_state             # builds the invoke() input for the tests


class SpyPolicy:
    """Records every question it is asked and returns a fixed answer, or raises if told to."""

    def __init__(self, answer: str = "You get 12 days. [1]", raises: Exception | None = None) -> None:
        self.answer = answer          # the reply text to return
        self.raises = raises          # an exception to raise instead of answering
        self.calls: list[str] = []    # every question received

    def __call__(self, question: str) -> RagAnswer:
        self.calls.append(question)
        if self.raises is not None:
            raise self.raises
        # cast: the stand-in has only the fields the workflow reads.
        return cast(RagAnswer, SimpleNamespace(answer=self.answer, grounded=True,
                                               citations=[], excerpts_used=1))


def test_policy_question_goes_through_rag_once():
    spy = SpyPolicy()
    graph = build_graph(spy)
    # test_policy_question_goes_through_rag_once
    state = graph.invoke(initial_state("How many sick leaves do I get?"))
    assert spy.calls == ["How many sick leaves do I get?"]                # RAG was called exactly once
    assert state["path"] == ["classify", "answer_policy", "finalize"]    # the policy branch was taken
    assert state["result"].handled_by == "rag"


def test_greeting_skips_rag_and_uses_the_canned_reply():
    spy = SpyPolicy()
    state = build_graph(spy).invoke(initial_state("hi"))
    assert spy.calls == []                                                # no retrieval, no LLM
    assert state["path"] == ["classify", "answer_canned", "finalize"]
    assert state["result"].answer == CANNED_REPLIES[QueryType.GREETING]
    assert state["result"].rag is None


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("Who are you?", QueryType.META),
        ("leave?", QueryType.CLARIFY),
        ("I was harassed by my manager", QueryType.ESCALATE),
    ],
)
def test_every_non_policy_type_is_answered_without_rag(question, expected):
    spy = SpyPolicy()
    result = run_workflow(question, build_graph(spy))
    assert spy.calls == []                                                # never reached RAG
    assert result.query_type == expected
    assert result.answer == CANNED_REPLIES[expected]


def test_policy_handler_errors_propagate_to_the_caller():
    graph = build_graph(SpyPolicy(raises=RuntimeError("llm down")))
    with pytest.raises(RuntimeError):                                     # not swallowed: the API maps it
        run_workflow("How many sick leaves do I get?", graph)


def test_blank_question_rejected_before_any_node_runs():
    spy = SpyPolicy()
    with pytest.raises(ValueError):
        run_workflow("   ", build_graph(spy))
    assert spy.calls == []


def test_injected_classifier_controls_the_branch():
    # A fake classifier that always says "greeting": a policy-looking question must take the canned path.
    always_greeting = lambda question: Classification(query_type=QueryType.GREETING, reason="test")
    spy = SpyPolicy()
    state = build_graph(spy, classify=always_greeting).invoke(initial_state("How many sick leaves?"))
    assert spy.calls == []
    assert state["path"] == ["classify", "answer_canned", "finalize"]


def test_graph_contains_both_branches():
    diagram = build_graph(SpyPolicy()).get_graph().draw_mermaid()
    assert "answer_policy" in diagram and "answer_canned" in diagram      # both branches are wired