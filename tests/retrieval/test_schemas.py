import pytest
from langchain_core.documents import Document

from app.retrieval import RetrievedChunk


def doc(section: str = "Sick Leave") -> Document:
    return Document(page_content="text", metadata={
        "chunk_id": "leave-002", "source": "leave_policy.md",
        "title": "Leave Policy", "section": section,
    })


def test_distance_is_converted_to_similarity():
    assert RetrievedChunk.from_scored_document(doc(), distance=0.2).score == pytest.approx(0.8)


def test_citation_includes_section():
    assert RetrievedChunk.from_scored_document(doc(), 0.1).citation == "leave_policy.md › Sick Leave"


def test_citation_without_section_falls_back_to_file():
    assert RetrievedChunk.from_scored_document(doc(section=""), 0.1).citation == "leave_policy.md"


def test_missing_metadata_does_not_crash():
    chunk = RetrievedChunk.from_scored_document(Document(page_content="x"), 0.5)
    assert chunk.source == "unknown"
    assert chunk.chunk_id == ""


def test_chunk_is_immutable():
    chunk = RetrievedChunk.from_scored_document(doc(), 0.1)
    with pytest.raises(AttributeError):
        chunk.score = 0.99          # frozen dataclass  # type: ignore[misc]