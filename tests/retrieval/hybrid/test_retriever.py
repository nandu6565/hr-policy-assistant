"""Tests for HybridRetriever (delegation, fusion, validation)."""
import pytest   # raises(), parametrize

from app.retrieval import HybridRetriever, RetrievedChunk   # class under test + result type
from tests.rag.conftest import FakeRetriever                # records (query, sources, top_k) calls


def chunk(cid: str) -> RetrievedChunk:
    return RetrievedChunk(chunk_id=cid, text=cid, source="s.md", title="T", section="S", score=0.0)


def test_asks_every_retriever_with_candidate_depth_and_filter():
    vector, bm25 = FakeRetriever([chunk("A")]), FakeRetriever([chunk("B")])
    HybridRetriever({"vector": vector, "bm25": bm25}, top_k=4, candidate_k=10) \
        .retrieve("  sick leave  ", sources=["leave_policy.md"])
    assert vector.calls == [("sick leave", ["leave_policy.md"], 10)]
    assert bm25.calls == [("sick leave", ["leave_policy.md"], 10)]


def test_large_per_call_top_k_increases_depth():
    vector = FakeRetriever([])
    HybridRetriever({"vector": vector}, top_k=4, candidate_k=10).retrieve("q", top_k=15)
    assert vector.calls[0][2] == 15                      # depth = max(candidate_k, top_k)


def test_fused_and_cut_to_top_k():
    vector = FakeRetriever([chunk("A"), chunk("B"), chunk("C")])
    bm25 = FakeRetriever([chunk("C"), chunk("D")])
    results = HybridRetriever({"vector": vector, "bm25": bm25}, top_k=2).retrieve("q")
    assert [c.chunk_id for c in results] == ["C", "A"]   # C agreed by both -> first
    assert results[0].found_by == ("vector", "bm25")


def test_both_empty_means_no_results():
    hybrid = HybridRetriever({"vector": FakeRetriever([]), "bm25": FakeRetriever([])})
    assert hybrid.retrieve("capital of France") == []    # RAG pipeline will refuse


def test_one_side_empty_keeps_the_other_order():
    hybrid = HybridRetriever({"vector": FakeRetriever([]),
                              "bm25": FakeRetriever([chunk("A"), chunk("B")])})
    assert [c.chunk_id for c in hybrid.retrieve("POSH")] == ["A", "B"]


def test_blank_query_rejected():
    with pytest.raises(ValueError):
        HybridRetriever({"vector": FakeRetriever([])}).retrieve("   ")


@pytest.mark.parametrize("kwargs", [
    {"retrievers": {}},                                                  # nothing to fuse
    {"top_k": 0},                                                        # invalid top_k
    {"top_k": 5, "candidate_k": 3},                                      # fetch < return
    {"rrf_k": 0},                                                        # invalid RRF constant
    {"weights": {"bm_25": 1.0}},                                         # typo / unknown name
    {"weights": {"vector": 0.0}},                                        # weight must be > 0
])
def test_invalid_config_rejected(kwargs):
    params = {"retrievers": {"vector": FakeRetriever([])}, **kwargs}
    with pytest.raises(ValueError):
        HybridRetriever(**params)