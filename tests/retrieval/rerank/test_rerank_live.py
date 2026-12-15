"""Real cross-encoder on the REAL docs. Opt in: $env:RUN_MODEL_TESTS="1" (downloads ~90 MB once)."""
import os       # read the RUN_MODEL_TESTS opt-in flag

import pytest   # skipif marker, module fixture, parametrize

from app.core import get_settings                      # thresholds and model names
from app.embeddings import get_embeddings              # real bge-small model
from app.ingestion import load_and_split               # real policy docs -> chunks
from app.retrieval import create_retriever, get_scorer # retriever builder + real cross-encoder
from app.vectorstore import build_vector_store, create_chroma_client, index_chunks   # temp index

pytestmark = pytest.mark.skipif(os.getenv("RUN_MODEL_TESTS") != "1",
                                reason="set RUN_MODEL_TESTS=1 to use the real models")


@pytest.fixture(scope="module")
def reranked(tmp_path_factory):
    """Hybrid + real cross-encoder over a temporary index of the real docs."""
    s = get_settings()
    client = create_chroma_client(tmp_path_factory.mktemp("chroma"))
    store = build_vector_store(client, "rerank_live", get_embeddings(), s.embedding_model)
    index_chunks(store, load_and_split())
    return create_retriever("hybrid", store, top_k=10, vector_min_score=s.retrieval_min_score,
                            scorer=get_scorer(), rerank_candidate_k=10, rerank_min_score=0.0)


@pytest.mark.parametrize("question, expected_section", [
    ("I'm unwell, how many paid days off?", "Sick Leave"),
    ("What is the POSH Act process?", "Workplace Harassment"),
    ("Is AC 2-tier allowed?", "Flights and Trains"),
    ("Can I expense a taxi on a work trip?", "Daily Allowance and Local Transport"),
])
def test_right_section_ranked_first(reranked, question, expected_section):
    assert reranked.retrieve(question)[0].section == expected_section


def test_reranker_separates_relevant_from_same_topic(reranked):
    scores = {c.section: c.score for c in reranked.retrieve("I'm unwell, how many paid days off?")}
    # The Step 10 problem: RRF scored these 0.0325 vs 0.0310. The reranker must separate them.
    assert scores["Sick Leave"] > scores.get("Submitting Claims", 0.0)


def test_out_of_scope_returns_nothing(reranked):
    assert reranked.retrieve("Who won the cricket world cup?") == []