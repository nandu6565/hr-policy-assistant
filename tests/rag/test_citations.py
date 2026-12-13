"""Tests for citation validation and refusal detection."""
import pytest   # parametrize (run one test with many inputs)

from app.rag import NOT_FOUND_MESSAGE                                         # expected refusal text
from app.rag.citations import clean_citations, is_not_found, parse_answer    # functions under test
from tests.rag.conftest import CASUAL, SICK                                  # sample excerpts


def test_valid_citations_kept_in_order_without_duplicates():
    text, used = clean_citations("Sick leave is 12 days [2]. Casual too [1][2].", max_number=2)
    assert used == [2, 1]                  # first-appearance order, each number once
    assert text == "Sick leave is 12 days [2]. Casual too [1][2]."


def test_grouped_citations_are_normalised():
    text, used = clean_citations("Both are 12 days [1, 2].", max_number=2)
    assert text == "Both are 12 days [1][2]."   # one consistent format for the UI
    assert used == [1, 2]


def test_out_of_range_citations_removed():
    text, used = clean_citations("You get 12 days [1][7].", max_number=2)
    assert text == "You get 12 days [1]."       # [7] doesn't exist -> removed
    assert used == [1]


def test_fully_invalid_citation_removed_and_spacing_tidied():
    text, _ = clean_citations("You get 12 days [9].", max_number=2)
    assert text == "You get 12 days."           # no " ." left behind


@pytest.mark.parametrize("reply", [
    NOT_FOUND_MESSAGE,                                       # exact
    "I couldn't find this in the HR policies.",              # shortened
    "Sorry - I couldn’t find this in the HR policies.",      # prefixed + curly apostrophe
])
def test_refusal_variants_detected(reply):
    assert is_not_found(reply)


def test_parse_resolves_citations_to_chunks():
    result = parse_answer("You get 12 days of paid sick leave [1].", [SICK, CASUAL])
    assert result.grounded is True
    assert result.citations[0].chunk is SICK     # `is`: the SAME object that was in the prompt
    assert result.citations[0].label == "leave_policy.md › Sick Leave"


def test_parse_refusal_returns_standard_message():
    result = parse_answer("i couldn't find this in the hr policies", [SICK])
    assert result.answer == NOT_FOUND_MESSAGE    # our standard wording, not the model's
    assert result.grounded is False and result.citations == []


def test_uncited_answer_is_marked_ungrounded():
    # Looks like outside knowledge: no citation -> flagged.
    result = parse_answer("You probably get around 10 days.", [SICK])
    assert result.grounded is False
    assert result.citations == []


def test_empty_reply_treated_as_refusal():
    assert parse_answer("   ", [SICK]).answer == NOT_FOUND_MESSAGE