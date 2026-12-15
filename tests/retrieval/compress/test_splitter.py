"""Tests for split_sentences (pure function, no models)."""
from app.retrieval.compress import split_sentences   # function under test (exported via the package)


def test_splits_sentences_and_lines():
    text = "Employees get 12 days.\n- Sick leave needs a note? Yes."
    assert split_sentences(text) == ["Employees get 12 days.", "Sick leave needs a note?", "Yes."]


def test_decimals_are_not_split():
    assert split_sentences("The rate is 2.5 days.") == ["The rate is 2.5 days."]


def test_blank_and_marker_only_lines_ignored():
    assert split_sentences("\n\n-  \n# Heading\n") == ["Heading"]


def test_empty_text_gives_empty_list():
    assert split_sentences("   ") == []