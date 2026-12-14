"""Tests for BM25Retriever (thresholds, filters, top_k, validation)."""
import pytest   # raises() and parametrize

from app.retrieval.bm25 import BM25Index, BM25Retriever   # classes under test
from tests.retrieval.conftest import CHUNKS                # 4 sample chunks from 3 files


@pytest.fixture
def retriever() -> BM25Retriever:
    return BM25Retriever(BM25Index(CHUNKS), top_k=4, min_score=0.0)


def test_keyword_match_ranks_first(retriever):
    results = retriever.retrieve("password characters")
    assert results[0].chunk_id == "it-000"
    assert results[0].score > 0


def test_no_shared_words_returns_nothing(retriever):
    assert retriever.retrieve("capital of France") == []


def test_source_filter(retriever):
    results = retriever.retrieve("passwords hotel", sources=["travel.md"])
    assert [c.chunk_id for c in results] == ["travel-000"]


def test_per_call_top_k(retriever):
    assert len(retriever.retrieve("passwords hotel sick carried", top_k=2)) == 2


def test_threshold_removes_weak_matches():
    strict = BM25Retriever(BM25Index(CHUNKS), min_score=100.0)
    assert strict.retrieve("passwords") == []


def test_blank_query_rejected(retriever):
    with pytest.raises(ValueError):
        retriever.retrieve("   ")


@pytest.mark.parametrize("top_k, min_score", [(0, 0.0), (4, -1.0)])
def test_invalid_config_rejected(top_k, min_score):
    with pytest.raises(ValueError):
        BM25Retriever(BM25Index(CHUNKS), top_k=top_k, min_score=min_score)