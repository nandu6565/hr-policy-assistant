"""End-to-end with the real embedding model, ChromaDB index and Groq.

Requires: python -m app.vectorstore (index built) and
    $env:RUN_LIVE_TESTS="1"; $env:RUN_MODEL_TESTS="1"
"""
import os       # read RUN_LIVE_TESTS / RUN_MODEL_TESTS opt-in flags

import pytest   # skipif marker: skip unless both flags are set

from app.rag import get_rag_pipeline   # the REAL pipeline: bge model + ChromaDB + Groq

# Module-level marker: every test in this file is skipped unless both flags are "1".
pytestmark = pytest.mark.skipif(
    not (os.getenv("RUN_LIVE_TESTS") == "1" and os.getenv("RUN_MODEL_TESTS") == "1"),
    reason="needs RUN_LIVE_TESTS=1 and RUN_MODEL_TESTS=1",
)


def test_policy_question_is_answered_with_correct_citation():
    result = get_rag_pipeline().answer("How many sick leaves do I get per year?")
    # Loose assertions on purpose: exact LLM wording varies between runs.
    assert "12" in result.answer
    assert result.grounded
    assert any(c.chunk.section == "Sick Leave" for c in result.citations)


def test_out_of_scope_question_is_refused():
    result = get_rag_pipeline().answer("What is the capital of France?")
    assert result.grounded is False