"""Tests for classify_query (pure rules, no models or network)."""
import pytest   # parametrize and raises

from app.classification import QueryType, classify_query   # function and labels under test


@pytest.mark.parametrize("question, expected", [
    # policy: real questions, including ones containing trigger words
    ("How many sick leaves do I get?", QueryType.POLICY),
    ("What is the POSH Act process?", QueryType.POLICY),
    ("How do you work from home?", QueryType.POLICY),          # "how do you work" must NOT be meta
    ("How do I report harassment?", QueryType.POLICY),         # asking the process is not an incident
    ("dress code", QueryType.POLICY),                          # two content words is enough to search
    # greeting: normalised, punctuation-insensitive
    ("hi", QueryType.GREETING),
    ("Hello!", QueryType.GREETING),
    ("Thank you", QueryType.GREETING),
    ("Good morning!", QueryType.GREETING),
    # meta: questions about the assistant
    ("Who are you?", QueryType.META),
    ("What can you do?", QueryType.META),
    ("how can you help", QueryType.META),
    # clarify: a single content word is too little to search
    ("leave?", QueryType.CLARIFY),
    ("gym", QueryType.CLARIFY),
    # escalate: a personal incident
    ("I was harassed by my manager", QueryType.ESCALATE),
    ("Someone is harassing me at work", QueryType.ESCALATE),
    ("I want to report my manager", QueryType.ESCALATE),
])
def test_classifies_each_message_type(question, expected):
    assert classify_query(question).query_type == expected


def test_reason_is_always_given():
    assert classify_query("hi").reason          # every decision is explainable


def test_blank_question_rejected():
    with pytest.raises(ValueError):
        classify_query("   ")