import os

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from app.llm import ask_llm


def test_returns_model_answer():
    fake = FakeListChatModel(responses=["You get 12 casual leaves per year."])
    assert ask_llm("How many casual leaves?", llm=fake) == "You get 12 casual leaves per year."


def test_answer_is_stripped():
    fake = FakeListChatModel(responses=["   Hello!  \n"])
    assert ask_llm("hi", llm=fake) == "Hello!"


@pytest.mark.parametrize("bad_question", ["", "   ", "\n\t"])
def test_empty_question_rejected(bad_question):
    fake = FakeListChatModel(responses=["unused"])
    with pytest.raises(ValueError):
        ask_llm(bad_question, llm=fake)


@pytest.mark.skipif(os.getenv("RUN_LIVE_TESTS") != "1",
                    reason="set RUN_LIVE_TESTS=1 to call the real Groq API")
def test_live_groq_call():
    answer = ask_llm("Reply with exactly one word: pong")
    assert "pong" in answer.lower()