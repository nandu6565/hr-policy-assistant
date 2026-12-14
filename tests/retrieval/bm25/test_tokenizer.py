"""Tests for the BM25 tokenizer."""
from app.retrieval.bm25 import tokenize   # function under test


def test_lowercases_and_splits_on_punctuation():
    assert tokenize("AC 2-tier Train") == ["ac", "2", "tier", "train"]


def test_email_split_into_parts():
    assert tokenize("security@nimbus.example") == ["security", "nimbus", "example"]


def test_stopwords_removed():
    assert tokenize("How do I claim a cab?") == ["claim", "cab"]


def test_single_letters_dropped_but_digits_kept():
    assert tokenize("couldn't take 3 days") == ["couldn", "take", "3", "days"]


def test_only_stopwords_gives_empty_list():
    assert tokenize("what is the") == []