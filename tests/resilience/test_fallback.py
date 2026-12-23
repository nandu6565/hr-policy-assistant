"""Fallback: best retrieved text with its citation, or a plain message when nothing was retrieved."""
from app.resilience.fallback import DEGRADED_PREFIX, NO_CONTEXT_MESSAGE, extractive_fallback  # function and messages under test
from app.retrieval.schemas import RetrievedChunk  # chunk type used to build test input


def make_chunk(text: str) -> RetrievedChunk:
    """Build a chunk with the fields the fallback reads; other fields are fixed test values."""
    return RetrievedChunk(
        chunk_id="leave_policy.md#2",
        text=text,
        source="leave_policy.md",
        title="Leave Policy",
        section="Sick Leave",
        score=0.9,
        found_by=("vector",),
    )


def test_no_chunks_returns_plain_message() -> None:
    assert extractive_fallback([]) == NO_CONTEXT_MESSAGE


def test_top_chunk_is_returned_with_label_and_citation() -> None:
    result = extractive_fallback([make_chunk("Employees receive 12 days of paid sick leave.")])
    assert result.startswith(DEGRADED_PREFIX)  # the reply is labelled as not generated
    assert "12 days of paid sick leave" in result  # the passage itself is present
    assert "Sick Leave" in result  # the citation names the section


def test_long_passage_is_truncated() -> None:
    result = extractive_fallback([make_chunk("x" * 2000)], max_chars=100)
    assert "x" * 101 not in result  # no more than max_chars of passage survives
    assert result.endswith("Sick Leave") or "..." in result  # truncation is marked