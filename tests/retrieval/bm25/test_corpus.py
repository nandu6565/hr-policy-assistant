"""Tests for loading the BM25 corpus from ChromaDB."""
from app.retrieval.bm25 import load_documents_from_store   # function under test
from tests.retrieval.conftest import CHUNKS                 # the 4 chunks indexed by the `store` fixture


def test_loads_every_indexed_chunk(store):
    docs = load_documents_from_store(store)
    assert len(docs) == len(CHUNKS)


def test_metadata_and_ids_survive(store):
    docs = {d.metadata["chunk_id"]: d for d in load_documents_from_store(store)}
    assert docs["it-000"].metadata["source"] == "it_security.md"
    assert "Passwords" in docs["it-000"].page_content


def test_order_is_deterministic(store):
    ids = [d.metadata["chunk_id"] for d in load_documents_from_store(store)]
    assert ids == sorted(ids)