import pytest

from app.ingestion import load_documents, split_documents


@pytest.fixture
def chunks(docs_dir):
    return split_documents(load_documents(docs_dir), chunk_size=300, chunk_overlap=30)


def test_chunks_have_section_metadata(chunks):
    sick = [c for c in chunks if c.metadata["section"] == "Sick Leave"]
    assert len(sick) == 1
    assert "12 days" in sick[0].page_content
    assert sick[0].metadata["title"] == "Leave Policy"
    assert sick[0].page_content.startswith("## Sick Leave")


def test_long_section_split_within_size(chunks):
    earned = [c for c in chunks if c.metadata["section"] == "Earned Leave"]
    assert len(earned) > 1
    assert all(len(c.page_content) <= 300 for c in chunks)


def test_chunk_ids_unique_and_stable(docs_dir):
    first = [c.metadata["chunk_id"] for c in split_documents(load_documents(docs_dir))]
    second = [c.metadata["chunk_id"] for c in split_documents(load_documents(docs_dir))]
    assert len(first) == len(set(first))
    assert first == second
    assert first[0] == "leave-000"


def test_no_none_values_in_metadata(chunks):
    for chunk in chunks:
        assert None not in chunk.metadata.values()


def test_invalid_overlap_rejected(docs_dir):
    with pytest.raises(ValueError):
        split_documents(load_documents(docs_dir), chunk_size=100, chunk_overlap=100)