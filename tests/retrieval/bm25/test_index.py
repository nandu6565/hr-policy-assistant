"""Tests for BM25Index scoring."""
from langchain_core.documents import Document   # build a tiny corpus by hand

from app.retrieval.bm25 import BM25Index        # class under test

DOCS = [
    Document(page_content="Employees receive 12 days of paid sick leave.", metadata={"chunk_id": "sick"}),
    Document(page_content="Passwords must be at least 12 characters.", metadata={"chunk_id": "pwd"}),
    Document(page_content="Hotel stays are capped at 6000 rupees per night.", metadata={"chunk_id": "hotel"}),
]


def ids(pairs):
    return [doc.metadata["chunk_id"] for doc, _ in pairs]


def test_rare_term_ranks_its_chunk_first():
    results = BM25Index(DOCS).score("passwords")
    assert ids(results)[0] == "pwd"
    assert results[0][1] > 0


def test_scores_are_sorted_descending():
    scores = [score for _, score in BM25Index(DOCS).score("sick hotel passwords")]
    assert scores == sorted(scores, reverse=True)


def test_unknown_word_scores_zero_everywhere():
    assert all(score == 0 for _, score in BM25Index(DOCS).score("helicopter"))


def test_stopword_only_query_returns_nothing():
    assert BM25Index(DOCS).score("what is the") == []


def test_empty_corpus_is_safe():
    index = BM25Index([])
    assert len(index) == 0
    assert index.score("passwords") == []