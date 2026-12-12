import pytest

from app.retrieval import VectorRetriever
from tests.retrieval.conftest import CHUNKS

SICK = CHUNKS[0].page_content          # exact text -> identical fake vector -> score ~1.0


def retriever(store, top_k=4, min_score=-1.0) -> VectorRetriever:
    # min_score=-1 disables the threshold so tests control it explicitly.
    return VectorRetriever(store, top_k=top_k, min_score=min_score)


def test_exact_match_ranks_first_with_top_score(store):
    results = retriever(store).retrieve(SICK)
    assert results[0].chunk_id == "leave-000"
    assert results[0].score == pytest.approx(1.0, abs=1e-3)


def test_results_sorted_best_first(store):
    scores = [c.score for c in retriever(store).retrieve(SICK)]
    assert scores == sorted(scores, reverse=True)


def test_default_top_k_respected(store):
    assert len(retriever(store, top_k=2).retrieve(SICK)) == 2


def test_per_call_top_k_overrides_default(store):
    assert len(retriever(store, top_k=1).retrieve(SICK, top_k=3)) == 3


def test_threshold_drops_weak_matches(store):
    results = retriever(store, min_score=0.99).retrieve(SICK)
    assert [c.chunk_id for c in results] == ["leave-000"]


def test_single_source_filter(store):
    results = retriever(store).retrieve(SICK, sources=["it_security.md"])
    assert {c.source for c in results} == {"it_security.md"}


def test_multiple_source_filter(store):
    results = retriever(store).retrieve(SICK, sources=["it_security.md", "travel.md"])
    assert {c.source for c in results} <= {"it_security.md", "travel.md"}
    assert "leave_policy.md" not in {c.source for c in results}


def test_blank_query_rejected(store):
    with pytest.raises(ValueError):
        retriever(store).retrieve("   ")


@pytest.mark.parametrize("top_k, min_score", [(0, 0.5), (4, 1.5), (4, -2.0)])
def test_invalid_config_rejected(store, top_k, min_score):
    with pytest.raises(ValueError):
        VectorRetriever(store, top_k=top_k, min_score=min_score)