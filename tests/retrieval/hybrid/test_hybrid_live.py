"""Hybrid retrieval on the REAL docs with the REAL embedding model. Opt in: RUN_MODEL_TESTS=1."""
import os       # read the RUN_MODEL_TESTS opt-in flag

import pytest   # skipif marker, module-scoped fixture, parametrize

from app.core import get_settings                       # real thresholds from .env / defaults
from app.embeddings import get_embeddings               # real bge-small model
from app.ingestion import load_and_split                # real policy docs -> chunks
from app.retrieval import create_retriever              # builds the hybrid retriever
from app.vectorstore import build_vector_store, create_chroma_client, index_chunks   # temp index

pytestmark = pytest.mark.skipif(os.getenv("RUN_MODEL_TESTS") != "1",
                                reason="set RUN_MODEL_TESTS=1 to use the real embedding model")


@pytest.fixture(scope="module")
def hybrid(tmp_path_factory):
    """Real model + real docs in a temporary Chroma folder (your chroma_db/ is untouched)."""
    s = get_settings()
    client = create_chroma_client(tmp_path_factory.mktemp("chroma"))
    store = build_vector_store(client, "hybrid_live", get_embeddings(), s.embedding_model)
    index_chunks(store, load_and_split())
    return create_retriever("hybrid", store, top_k=3, vector_min_score=s.retrieval_min_score)


@pytest.mark.parametrize("question, expected_section", [
    ("I'm unwell, how many paid days off?", "Sick Leave"),           # vector fixes BM25's miss
    ("What is the POSH Act process?", "Workplace Harassment"),       # BM25's strength kept
    ("Is AC 2-tier allowed?", "Flights and Trains"),                 # exact code
    pytest.param("Can I expense a taxi on a work trip?", "Daily Allowance and Local Transport",
             marks=pytest.mark.xfail(reason="RRF ranks by position; the reranker fixes this (Step 11)",
                                        strict=False)),  # known first-stage limitation
])
def test_hybrid_finds_the_right_section(hybrid, question, expected_section):
    assert hybrid.retrieve(question)[0].section == expected_section


def test_out_of_scope_still_returns_nothing(hybrid):
    assert hybrid.retrieve("Who won the cricket world cup?") == []