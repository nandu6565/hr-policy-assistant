"""Real cross-encoder compressing REAL docs. Opt in: RUN_MODEL_TESTS=1 (model is already cached)."""
import os       # read the RUN_MODEL_TESTS opt-in flag

import pytest   # skipif marker, module-scoped fixtures

from app.core import get_settings                      # thresholds and compression settings
from app.embeddings import get_embeddings              # real bge-small model
from app.ingestion import load_and_split               # real policy docs -> chunks
from app.retrieval import create_retriever, get_scorer # builder + real cross-encoder
from app.vectorstore import build_vector_store, create_chroma_client, index_chunks   # temp index

pytestmark = pytest.mark.skipif(os.getenv("RUN_MODEL_TESTS") != "1",
                                reason="set RUN_MODEL_TESTS=1 to use the real models")


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    """Real model + real docs in a temporary Chroma folder (your chroma_db/ is untouched)."""
    s = get_settings()
    client = create_chroma_client(tmp_path_factory.mktemp("chroma"))
    vector_store = build_vector_store(client, "compress_live", get_embeddings(), s.embedding_model)
    index_chunks(vector_store, load_and_split())
    return vector_store


def build(store, compress: bool):
    """Reranked hybrid, optionally with compression on top."""
    s = get_settings()
    scorer = get_scorer()
    return create_retriever(
        "hybrid", store, top_k=4, vector_min_score=s.retrieval_min_score,
        scorer=scorer, rerank_candidate_k=10, rerank_min_score=0.0,
        compress_scorer=scorer if compress else None,
        compress_max_sentences=s.compression_max_sentences,
        compress_min_score=s.compression_min_score,
    )


def test_compression_shortens_the_context(store):
    plain = build(store, compress=False).retrieve("I'm unwell, how many paid days off?")
    short = build(store, compress=True).retrieve("I'm unwell, how many paid days off?")
    assert sum(len(c.text) for c in short) < sum(len(c.text) for c in plain)


def test_answer_sentence_survives_compression(store):
    top = build(store, compress=True).retrieve("I'm unwell, how many paid days off?")[0]
    # The sentence that answers the question must still be in the compressed text.
    assert top.section == "Sick Leave"
    assert "12" in top.text and "sick" in top.text.lower()