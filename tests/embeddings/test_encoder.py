import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import DeterministicFakeEmbedding

from app.embeddings import embed_chunks, embed_query

FAKE = DeterministicFakeEmbedding(size=8)        # same text -> same vector, no download


def test_one_vector_per_chunk_with_correct_dim():
    chunks = [Document(page_content="sick leave"), Document(page_content="passwords")]
    vectors = embed_chunks(chunks, FAKE)
    assert len(vectors) == 2
    assert all(len(v) == 8 for v in vectors)


def test_empty_chunk_list_returns_empty():
    assert embed_chunks([], FAKE) == []


def test_embeddings_are_deterministic():
    chunk = [Document(page_content="earned leave carry forward")]
    assert embed_chunks(chunk, FAKE) == embed_chunks(chunk, FAKE)


def test_query_embedding_dim():
    assert len(embed_query("how many leaves?", FAKE)) == 8


@pytest.mark.parametrize("blank", ["", "   "])
def test_blank_query_rejected(blank):
    with pytest.raises(ValueError):
        embed_query(blank, FAKE)