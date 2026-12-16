"""Tests for ExpandingRetriever with a map-based retriever and fixed expanders (no models)."""
import pytest   # raises() and parametrize

from app.retrieval import RetrievedChunk              # result type
from app.retrieval.expand import ExpandingRetriever   # class under test


def chunk(cid: str) -> RetrievedChunk:
    return RetrievedChunk(chunk_id=cid, text=f"text {cid}", source="s.md", title="T",
                          section=cid, score=0.0, found_by=("vector",))


class MapRetriever:
    """Returns different results for different query strings, and records every query it was asked."""

    def __init__(self, results: dict[str, list[RetrievedChunk]]) -> None:
        self.results = results
        self.calls: list[str] = []

    def retrieve(self, query, sources=None, top_k=None):
        self.calls.append(query)
        return list(self.results.get(query, []))


class FixedExpander:
    """Always returns the same extra queries."""

    def __init__(self, extra: list[str]) -> None:
        self.extra = extra

    def expand(self, question: str) -> list[str]:
        return list(self.extra)


class BrokenExpander:
    """Simulates an LLM outage."""

    def expand(self, question: str) -> list[str]:
        raise RuntimeError("llm down")


# The original query finds A then B; the rewrite finds B then C.
RESULTS = {"unwell": [chunk("A"), chunk("B")], "sick": [chunk("B"), chunk("C")]}


def test_chunk_found_by_several_queries_ranks_first():
    base = MapRetriever(RESULTS)
    retriever = ExpandingRetriever(base, FixedExpander(["sick"]), top_k=3, candidate_k=3)
    ids = [c.chunk_id for c in retriever.retrieve("unwell")]
    assert ids == ["B", "A", "C"]                       # B agreed by both queries comes first
    assert base.calls == ["unwell", "sick"]              # both variants were searched


def test_duplicate_rewrites_are_searched_once():
    base = MapRetriever(RESULTS)
    retriever = ExpandingRetriever(base, FixedExpander(["UNWELL", "sick", "Sick"]), top_k=3, candidate_k=3)
    retriever.retrieve("unwell")
    assert base.calls == ["unwell", "sick"]              # case-insensitive repeats are dropped


def test_expander_failure_falls_back_to_original_query():
    base = MapRetriever(RESULTS)
    retriever = ExpandingRetriever(base, BrokenExpander(), top_k=2, candidate_k=2)
    ids = [c.chunk_id for c in retriever.retrieve("unwell")]
    assert base.calls == ["unwell"]                       # only the original query was searched
    assert ids == ["A", "B"]                              # and its results are still returned


def test_blank_query_rejected():
    retriever = ExpandingRetriever(MapRetriever({}), FixedExpander([]), top_k=2, candidate_k=2)
    with pytest.raises(ValueError):
        retriever.retrieve("   ")


@pytest.mark.parametrize("kwargs", [{"top_k": 0}, {"top_k": 5, "candidate_k": 3}])
def test_invalid_config_rejected(kwargs):
    params = {"base": MapRetriever({}), "expander": FixedExpander([]), **kwargs}
    with pytest.raises(ValueError):
        ExpandingRetriever(**params)