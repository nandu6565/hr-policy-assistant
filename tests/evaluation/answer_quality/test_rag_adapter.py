"""Tests for the workflow-to-RAGAS adapter, using fake workflow results (no Groq, no models)."""

# SimpleNamespace: lightweight stand-in objects that mimic the workflow result's shape.
from types import SimpleNamespace

# The module under test. Imported as a module so monkeypatch can replace run_workflow inside it.
import app.evaluation.answer_quality.rag_adapter as adapter


def _citation(chunk_id: str, text: str) -> SimpleNamespace:
    """Build a stand-in Citation: .chunk holds an object with chunk_id and text."""
    return SimpleNamespace(chunk=SimpleNamespace(chunk_id=chunk_id, text=text))


def _patch_workflow(monkeypatch, fake) -> None:
    """Replace run_workflow inside the adapter with a function that returns the fake result."""
    monkeypatch.setattr(adapter, "run_workflow", lambda question: fake)


def test_canned_reply_has_no_contexts(monkeypatch):
    # A greeting: rag is None because retrieval never ran.
    _patch_workflow(monkeypatch, SimpleNamespace(answer="Hello!", rag=None))

    out = adapter.answer_with_workflow("hi")

    assert out.answer == "Hello!"
    assert out.contexts == ()


def test_contexts_are_cited_chunk_texts_in_citation_order(monkeypatch):
    # The answer cites chunk c2 first, then c1. The contexts must follow citation order.
    citations = [_citation("c2", "chunk two"), _citation("c1", "chunk one")]
    _patch_workflow(monkeypatch, SimpleNamespace(answer="grounded", rag=SimpleNamespace(citations=citations)))

    out = adapter.answer_with_workflow("a question")

    assert out.answer == "grounded"
    assert out.contexts == ("chunk two", "chunk one")


def test_repeated_citation_of_one_chunk_is_counted_once(monkeypatch):
    # [1] and [2] both point at c1; the context must appear only once.
    citations = [_citation("c1", "chunk one"), _citation("c1", "chunk one")]
    _patch_workflow(monkeypatch, SimpleNamespace(answer="grounded", rag=SimpleNamespace(citations=citations)))

    out = adapter.answer_with_workflow("a question")

    assert out.contexts == ("chunk one",)


def test_ungrounded_answer_has_no_contexts(monkeypatch):
    # A refusal or an answer with no valid citations: rag exists but cites nothing.
    _patch_workflow(
        monkeypatch,
        SimpleNamespace(answer="I couldn't find this", rag=SimpleNamespace(citations=[])),
    )

    out = adapter.answer_with_workflow("a question")

    assert out.contexts == ()