"""Tests for create_retriever (mode selection)."""
import pytest   # raises()

from app.retrieval import (
    BM25Retriever,        # expected type for "bm25"
    HybridRetriever,      # expected type for "hybrid"
    VectorRetriever,      # expected type for "vector"
    create_retriever,     # factory under test
)


def test_vector_mode_builds_vector_retriever(store):
    assert isinstance(create_retriever("vector", store), VectorRetriever)


def test_bm25_mode_builds_index_from_chroma(store):
    retriever = create_retriever("bm25", store)
    assert isinstance(retriever, BM25Retriever)
    assert len(retriever.index) == 4                     # all chunks in the temp store
    assert retriever.retrieve("password characters")[0].chunk_id == "it-000"


def test_hybrid_mode_combines_vector_and_bm25(store):
    # vector_min_score=-1 keeps every vector candidate (fake embeddings give arbitrary cosines).
    retriever = create_retriever("hybrid", store, vector_min_score=-1.0)
    assert isinstance(retriever, HybridRetriever)
    assert set(retriever.retrievers) == {"vector", "bm25"}
    top = retriever.retrieve("password characters")[0]
    assert top.chunk_id == "it-000"                      # BM25's only hit + a vector vote
    assert top.found_by == ("vector", "bm25")


def test_unknown_mode_rejected(store):
    with pytest.raises(ValueError, match="unknown retrieval mode"):
        create_retriever("magic", store)                 # type: ignore[arg-type]