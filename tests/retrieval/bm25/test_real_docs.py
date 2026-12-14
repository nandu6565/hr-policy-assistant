"""BM25 on the REAL policy documents (fast: no model, no Chroma, no network)."""
import pytest   # parametrize

from app.ingestion import load_and_split                  # real docs -> real chunks
from app.retrieval.bm25 import BM25Index, BM25Retriever   # retriever under test


@pytest.fixture(scope="module")
def retriever() -> BM25Retriever:
    # Built once for the module: tokenizing 23 chunks is instant.
    return BM25Retriever(BM25Index(load_and_split()), top_k=3)


@pytest.mark.parametrize("question, expected_section", [
    ("What is the POSH Act process?", "Workplace Harassment"),
    ("Is AC 2-tier allowed?", "Flights and Trains"),
    ("ergonomic chair reimbursement", "Home Office Allowance"),
    ("phishing email", "Reporting Incidents"),
])
def test_exact_terms_find_the_right_section(retriever, question, expected_section):
    assert retriever.retrieve(question)[0].section == expected_section


def test_out_of_scope_question_finds_nothing(retriever):
    assert retriever.retrieve("Who won the cricket world cup?") == []