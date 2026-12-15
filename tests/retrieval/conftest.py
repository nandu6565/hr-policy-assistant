"""A small indexed Chroma store (temp folder + fake embeddings) for retrieval tests."""
import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding

from app.vectorstore import build_vector_store, create_chroma_client, index_chunks


def make_chunk(chunk_id: str, text: str, source: str, section: str) -> Document:
    return Document(page_content=text, metadata={
        "source": source, "title": source.removesuffix(".md"), "section": section,
        "chunk_index": 0, "chunk_id": chunk_id,
    })


CHUNKS = [
    make_chunk("leave-000", "Employees receive 12 days of paid sick leave.", "leave_policy.md", "Sick Leave"),
    make_chunk("leave-001", "Earned leave can be carried forward up to 30 days.", "leave_policy.md", "Earned Leave"),
    make_chunk("it-000", "Passwords must be at least 12 characters.", "it_security.md", "Passwords"),
    make_chunk("travel-000", "Hotel stays are capped at 6000 rupees per night.", "travel.md", "Hotels"),
]


@pytest.fixture
def store(tmp_path):
    client = create_chroma_client(tmp_path / "chroma")
    store = build_vector_store(client, "retrieval_test", DeterministicFakeEmbedding(size=16), "fake")
    index_chunks(store, CHUNKS)
    return store

class FakeScorer:
    """Scorer double: returns a preset score per text (default 0.0) and records calls."""

    def __init__(self, scores: dict[str, float] | None = None):
        self.scores = scores or {}                       # text -> score
        self.calls: list[tuple[str, list[str]]] = []     # (query, texts) per call

    def score(self, query: str, texts: list[str]) -> list[float]:
        self.calls.append((query, list(texts)))
        return [self.scores.get(text, 0.0) for text in texts]