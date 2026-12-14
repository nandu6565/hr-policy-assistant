"""Tests for create_retriever (mode selection)."""
import pytest   # raises()

from app.retrieval import BM25Retriever, VectorRetriever, create_retriever   # factory + expected types


def test_vector_mode_builds_vector_retriever(store):
    assert isinstance(create_retriever("vector", store), VectorRetriever)


def test_bm25_mode_builds_index_from_chroma(store):
    retriever = create_retriever("bm25", store)
    assert isinstance(retriever, BM25Retriever)
    assert len(retriever.index) == 4                     # all chunks in the temp store
    assert retriever.retrieve("password characters")[0].chunk_id == "it-000"


def test_unknown_mode_rejected(store):
    with pytest.raises(ValueError, match="unknown retrieval mode"):
        create_retriever("magic", store)                 # type: ignore[arg-type]