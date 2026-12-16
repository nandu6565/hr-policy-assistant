"""Tests for fuse_query_results (pure function, no models)."""
import pytest   # raises() and parametrize

from app.retrieval import RetrievedChunk            # result type
from app.retrieval.expand import fuse_query_results # function under test


def chunk(cid: str) -> RetrievedChunk:
    return RetrievedChunk(chunk_id=cid, text=f"text {cid}", source="s.md", title="T",
                          section=cid, score=0.0, found_by=("vector",))


def test_scores_follow_the_rrf_formula():
    fused = fuse_query_results([[chunk("A"), chunk("B")]], k=2)
    assert fused[0].score == round(1 / 61, 6)           # rank 1 in one list: 1 / (60 + 1)
    assert fused[1].score == round(1 / 62, 6)           # rank 2 in one list: 1 / (60 + 2)


def test_chunk_found_by_several_queries_ranks_first():
    # B is rank 2 for the original query and rank 1 for the rewrite, so it beats A (rank 1 once).
    fused = fuse_query_results([[chunk("A"), chunk("B")], [chunk("B"), chunk("C")]], k=3)
    assert [c.chunk_id for c in fused] == ["B", "A", "C"]


def test_keeps_only_top_k():
    fused = fuse_query_results([[chunk("A"), chunk("B"), chunk("C")]], k=2)
    assert len(fused) == 2


def test_empty_lists_give_empty_result():
    assert fuse_query_results([[], []], k=3) == []


@pytest.mark.parametrize("k", [0, -1])
def test_invalid_k_rejected(k):
    with pytest.raises(ValueError):
        fuse_query_results([[chunk("A")]], k=k)