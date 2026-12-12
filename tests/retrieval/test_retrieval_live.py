"""Real-model retrieval quality checks. Opt in: $env:RUN_MODEL_TESTS="1"."""
import os

import pytest

from app.core import get_settings
from app.embeddings import get_embeddings
from app.ingestion import load_and_split
from app.retrieval import VectorRetriever
from app.vectorstore import build_vector_store, create_chroma_client, index_chunks

pytestmark = pytest.mark.skipif(os.getenv("RUN_MODEL_TESTS") != "1",
                                reason="set RUN_MODEL_TESTS=1 to use the real embedding model")


@pytest.fixture(scope="module")
def real_retriever(tmp_path_factory):
    client = create_chroma_client(tmp_path_factory.mktemp("chroma"))
    store = build_vector_store(client, "live", get_embeddings(), get_settings().embedding_model)
    index_chunks(store, load_and_split())
    return VectorRetriever(store, top_k=3, min_score=-1.0)


@pytest.mark.parametrize("question, expected_section", [
    ("I'm unwell, how many paid days off can I take?", "Sick Leave"),
    ("Can I expense a taxi on a work trip?", "Daily Allowance and Local Transport"),
    ("I clicked a suspicious link in an email, what now?", "Reporting Incidents"),
    ("How much can I spend on a hotel in Mumbai?", "Hotels"),
])
def test_paraphrased_questions_find_right_section(real_retriever, question, expected_section):
    assert real_retriever.retrieve(question)[0].section == expected_section


def test_in_scope_scores_higher_than_out_of_scope(real_retriever):
    in_scope = real_retriever.retrieve("How many sick leaves do I get?")[0].score
    out_of_scope = real_retriever.retrieve("What is the capital of France?")[0].score
    assert in_scope > out_of_scope