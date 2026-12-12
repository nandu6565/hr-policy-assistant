import pytest

from app.vectorstore import index_chunks
from tests.vectorstore.conftest import make_chunk

CHUNKS = [
    make_chunk("leave-000", "Employees receive 12 days of paid sick leave.", "Sick Leave"),
    make_chunk("leave-001", "Earned leave can be carried forward up to 30 days.", "Earned Leave"),
    make_chunk("it-000", "Passwords must be at least 12 characters.", "Passwords"),
]


def test_first_index_adds_everything(store):
    report = index_chunks(store, CHUNKS)
    assert (report.upserted, report.deleted, report.total) == (3, 0, 3)


def test_reindexing_is_idempotent(store):
    index_chunks(store, CHUNKS)
    report = index_chunks(store, CHUNKS)
    assert report.total == 3                     # no duplicates after a second run


def test_removed_chunk_is_deleted(store):
    index_chunks(store, CHUNKS)
    report = index_chunks(store, CHUNKS[:2])     # "it-000" no longer exists in docs
    assert report.deleted == 1
    assert report.total == 2
    assert "it-000" not in store.get()["ids"]


def test_changed_text_is_updated_in_place(store):
    index_chunks(store, CHUNKS)
    updated = make_chunk("leave-000", "Employees receive 15 days of paid sick leave.", "Sick Leave")
    index_chunks(store, [updated, *CHUNKS[1:]])
    stored = store.get(ids=["leave-000"])["documents"][0]
    assert "15 days" in stored


def test_metadata_is_stored(store):
    index_chunks(store, CHUNKS)
    meta = store.get(ids=["leave-001"])["metadatas"][0]
    assert meta["section"] == "Earned Leave"
    assert meta["source"] == "test.md"


def test_search_finds_indexed_chunk(store):
    index_chunks(store, CHUNKS)
    # Fake embeddings are deterministic: the exact same text gives the exact same vector.
    best = store.similarity_search(CHUNKS[2].page_content, k=1)[0]
    assert best.metadata["chunk_id"] == "it-000"


def test_duplicate_ids_rejected(store):
    dupes = [make_chunk("same", "a"), make_chunk("same", "b")]
    with pytest.raises(ValueError, match="duplicate"):
        index_chunks(store, dupes)


def test_missing_chunk_id_rejected(store):
    chunk = make_chunk("x", "text")
    del chunk.metadata["chunk_id"]
    with pytest.raises(ValueError, match="chunk_id"):
        index_chunks(store, [chunk])