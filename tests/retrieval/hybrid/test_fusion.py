"""Tests for Reciprocal Rank Fusion."""
import pytest   # approx() for float comparisons, raises()

from app.retrieval import RetrievedChunk, reciprocal_rank_fusion   # type + function under test


def chunk(cid: str, score: float = 0.0) -> RetrievedChunk:
    """Minimal chunk; only chunk_id matters for fusion."""
    return RetrievedChunk(chunk_id=cid, text=f"text {cid}", source="s.md",
                          title="T", section="S", score=score)


def ids(chunks: list[RetrievedChunk]) -> list[str]:
    return [c.chunk_id for c in chunks]


def test_scores_follow_the_rrf_formula():
    fused = reciprocal_rank_fusion({"vector": [chunk("A"), chunk("B"), chunk("C")],
                                    "bm25": [chunk("C"), chunk("A")]}, k=60)
    scores = {c.chunk_id: c.score for c in fused}
    assert scores["A"] == pytest.approx(1 / 61 + 1 / 62, abs=1e-6)   # rank 1 + rank 2
    assert scores["C"] == pytest.approx(1 / 63 + 1 / 61, abs=1e-6)   # rank 3 + rank 1
    assert scores["B"] == pytest.approx(1 / 62, abs=1e-6)            # only one list
    assert ids(fused) == ["A", "C", "B"]


def test_agreement_beats_a_single_top_rank():
    # Y is never ranked first, but BOTH lists contain it -> it wins.
    fused = reciprocal_rank_fusion({"vector": [chunk("X"), chunk("Y")],
                                    "bm25": [chunk("Z"), chunk("Y")]})
    assert ids(fused)[0] == "Y"


def test_weights_change_the_vote():
    fused = reciprocal_rank_fusion({"vector": [chunk("A")], "bm25": [chunk("B")]},
                                   weights={"vector": 2.0, "bm25": 1.0})
    assert ids(fused) == ["A", "B"]


def test_ties_are_broken_by_chunk_id():
    fused = reciprocal_rank_fusion({"vector": [chunk("B")], "bm25": [chunk("A")]})
    assert ids(fused) == ["A", "B"]                     # equal scores -> alphabetical, stable


def test_found_by_records_every_list():
    fused = reciprocal_rank_fusion({"vector": [chunk("A")], "bm25": [chunk("A"), chunk("B")]})
    found = {c.chunk_id: c.found_by for c in fused}
    assert found == {"A": ("vector", "bm25"), "B": ("bm25",)}


def test_original_chunks_are_not_modified():
    original = chunk("A", score=0.77)
    fused = reciprocal_rank_fusion({"vector": [original]})
    assert original.score == 0.77                       # untouched (frozen + replace)
    assert fused[0].score != 0.77
    assert fused[0].text == "text A"                    # text/metadata carried over


def test_empty_lists_give_empty_result():
    assert reciprocal_rank_fusion({"vector": [], "bm25": []}) == []


def test_invalid_k_rejected():
    with pytest.raises(ValueError):
        reciprocal_rank_fusion({"vector": [chunk("A")]}, k=0)