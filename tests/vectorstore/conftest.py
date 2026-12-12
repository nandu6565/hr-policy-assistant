"""Shared fixtures: a throwaway Chroma DB in a temp folder + fake embeddings."""
from pathlib import Path

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding

from app.vectorstore import build_vector_store, create_chroma_client

FAKE_MODEL_NAME = "fake-embedding-model"


@pytest.fixture
def fake_embeddings() -> DeterministicFakeEmbedding:
    # Same text -> same vector; no download, runs in milliseconds.
    return DeterministicFakeEmbedding(size=16)


@pytest.fixture
def client(tmp_path: Path):
    # Each test gets its own database folder -> tests can't affect each other
    # or your real chroma_db/.
    return create_chroma_client(tmp_path / "chroma")


@pytest.fixture
def store(client, fake_embeddings):
    return build_vector_store(client, "test_collection", fake_embeddings, FAKE_MODEL_NAME)


def make_chunk(chunk_id: str, text: str, section: str = "General") -> Document:
    """Build a chunk with the same metadata shape app.ingestion produces."""
    return Document(
        page_content=text,
        metadata={"source": "test.md", "title": "Test", "section": section,
                  "chunk_index": 0, "chunk_id": chunk_id},
    )