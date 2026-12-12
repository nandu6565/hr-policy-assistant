import pytest

from app.vectorstore import build_vector_store, open_collection, reset_collection
from tests.vectorstore.conftest import FAKE_MODEL_NAME


def test_collection_records_metric_and_model(client):
    collection = open_collection(client, "meta_check", FAKE_MODEL_NAME)
    assert collection.metadata["hnsw:space"] == "cosine"
    assert collection.metadata["embedding_model"] == FAKE_MODEL_NAME


def test_reopening_with_same_model_is_fine(client):
    open_collection(client, "same_model", FAKE_MODEL_NAME)
    open_collection(client, "same_model", FAKE_MODEL_NAME)      # no error


def test_different_model_is_rejected(client, fake_embeddings):
    open_collection(client, "model_guard", "model-A")
    with pytest.raises(RuntimeError, match="--reset"):
        build_vector_store(client, "model_guard", fake_embeddings, "model-B")


def test_reset_allows_switching_model(client, fake_embeddings):
    open_collection(client, "switch", "model-A")
    reset_collection(client, "switch")
    build_vector_store(client, "switch", fake_embeddings, "model-B")   # now allowed


def test_reset_missing_collection_does_not_crash(client):
    reset_collection(client, "never_created")


def test_database_is_persisted_to_disk(client, tmp_path):
    open_collection(client, "persisted", FAKE_MODEL_NAME)
    assert (tmp_path / "chroma" / "chroma.sqlite3").exists()