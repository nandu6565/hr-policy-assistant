"""Tests for the expanders and the reply parser, with a fake chat model (no network)."""
from types import SimpleNamespace   # stand-in for the chat model's reply object (only .content is read)
from typing import cast             # tells the type checker the fake is a chat model

import pytest                                    # raises() and parametrize
from langchain_core.language_models import BaseChatModel   # type the fake stands in for

from app.retrieval.expand import HydeExpander, ParaphraseExpander, build_expander
from app.retrieval.expand.expanders import parse_paraphrases   # pure parser under test


class FakeLLM:
    """Returns a fixed reply and records every message list it was sent."""

    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.calls: list[list] = []

    def invoke(self, messages):
        self.calls.append(messages)
        return SimpleNamespace(content=self.reply)


def as_llm(fake: FakeLLM) -> BaseChatModel:
    # cast: the fake has only the invoke() method the expanders use, so it is not a full chat model.
    return cast(BaseChatModel, fake)


def test_parse_strips_numbering_bullets_and_quotes():
    text = '1. "Am I allowed sick days?"\n- How many sick days?\n* Sick leave quota'
    assert parse_paraphrases(text, limit=3) == [
        "Am I allowed sick days?", "How many sick days?", "Sick leave quota",
    ]


def test_parse_drops_duplicates_and_respects_limit():
    text = "Sick days?\nsick days?\nLeave quota?\nAnother?\nMore?"
    assert parse_paraphrases(text, limit=2) == ["Sick days?", "Leave quota?"]


def test_parse_ignores_blank_and_marker_only_lines():
    assert parse_paraphrases("\n  \n-\n", limit=3) == []


def test_paraphrase_expander_parses_the_reply_and_sends_the_question():
    llm = FakeLLM("1. Am I allowed sick days?\n2. Sick leave quota?")
    expander = ParaphraseExpander(as_llm(llm), count=2)
    assert expander.expand("I'm unwell, how many paid days off?") == [
        "Am I allowed sick days?", "Sick leave quota?",
    ]
    assert llm.calls[0][-1].content == "I'm unwell, how many paid days off?"   # the question was sent


def test_hyde_returns_the_passage_as_one_query():
    llm = FakeLLM("Employees receive 12 days of paid sick leave per year.")
    assert HydeExpander(as_llm(llm)).expand("sick days?") == [
        "Employees receive 12 days of paid sick leave per year.",
    ]


def test_hyde_blank_reply_gives_no_extra_query():
    assert HydeExpander(as_llm(FakeLLM("   "))).expand("sick days?") == []


def test_build_expander_modes():
    assert build_expander("none", None) is None
    assert isinstance(build_expander("multi", as_llm(FakeLLM("x"))), ParaphraseExpander)
    assert isinstance(build_expander("hyde", as_llm(FakeLLM("x"))), HydeExpander)
    with pytest.raises(ValueError):
        build_expander("multi", None)               # an LLM is required for any expansion mode