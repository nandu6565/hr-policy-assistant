"""Tests for prompt building and excerpt formatting."""
from langchain_core.messages import HumanMessage, SystemMessage   # to assert each message's role

from app.rag.prompts import (
    NOT_FOUND_MESSAGE,     # refusal text that must appear inside the system prompt
    RAG_SYSTEM_PROMPT,     # the rules sent to the LLM
    build_messages,        # builds [system, user] messages
    format_context,        # renders numbered excerpts
)
from tests.rag.conftest import CASUAL, SICK   # two ready-made sample chunks


def test_excerpts_are_numbered_from_one_with_labels():
    text = format_context([SICK, CASUAL])
    # Numbering must start at 1, or every citation would map to the wrong chunk.
    assert text.startswith("[1] (leave_policy.md › Sick Leave)\n## Sick Leave")
    assert "[2] (leave_policy.md › Casual Leave)" in text


def test_system_prompt_contains_exact_refusal_sentence():
    # The sentence the LLM is told to use must be the one the parser detects.
    assert NOT_FOUND_MESSAGE in RAG_SYSTEM_PROMPT


def test_messages_put_rules_in_system_and_data_in_user():
    system, user = build_messages("How many sick days?", [SICK])
    assert isinstance(system, SystemMessage) and isinstance(user, HumanMessage)

    # Message content may be str OR a list (multimodal). We only ever send text, so assert it.
    # This also NARROWS the type for Pylance: after this line it knows content is a str.
    assert isinstance(user.content, str)

    assert "12 days of paid sick leave" in user.content                    # excerpt is in the data
    assert user.content.rstrip().endswith("Question: How many sick days?")   # question comes last