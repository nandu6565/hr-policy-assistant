"""Tool loop in the pipeline: a fetched section is cited as evidence, and the round limit forces an answer."""
from typing import Any  # loose types for the scripted model's overridden method

import pytest  # fixtures
from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel  # replays scripted replies in order
from langchain_core.messages import AIMessage  # a model reply, optionally carrying tool calls

from app.rag.pipeline import RagPipeline  # class under test
from app.retrieval.parent.store import ParentStore  # loads the docs folder for the policy lookup
from app.tools.policy_lookup import PolicyLookup  # section lookups the model may call
from tests.rag.conftest import SICK, FakeRetriever  # retrieved chunk and retriever double


class ScriptedLLM(FakeMessagesListChatModel):
    """Replays scripted replies in order. bind_tools accepts the schemas and changes nothing: the script decides."""

    def bind_tools(self, tools: Any, **kwargs: Any) -> Any:  # the fake ignores the tool definitions
        return self


def tool_call(section: str, call_id: str) -> AIMessage:
    """A model reply that asks for one section."""
    return AIMessage(
        content="",
        tool_calls=[{"name": "get_policy_section", "args": {"source": "leave_policy.md", "section": section}, "id": call_id}],
    )


@pytest.fixture
def policy(tmp_path) -> PolicyLookup:
    """A docs folder with the sick leave section the tests fetch."""
    (tmp_path / "leave_policy.md").write_text(
        "# Leave Policy\n\n## Sick Leave\n\nEmployees receive 12 days of paid sick leave per year.\n",
        encoding="utf-8",
    )
    return PolicyLookup(ParentStore.from_dir(tmp_path))


def test_fetched_section_is_cited_as_evidence(policy: PolicyLookup) -> None:
    llm = ScriptedLLM(responses=[
        tool_call("Sick Leave", "call_1"),  # round 1: ask for the section
        AIMessage(content="You get 12 days of paid sick leave [1][2]."),  # then answer from both passages
    ])
    pipe = RagPipeline(retriever=FakeRetriever([SICK]), llm=llm, policy=policy)
    result = pipe.answer("How many sick days do I get?")
    assert result.grounded
    assert [c.number for c in result.citations] == [1, 2]  # [2] is the fetched section
    assert result.citations[1].chunk.section == "Sick Leave"


def test_round_limit_forces_an_answer(policy: PolicyLookup) -> None:
    llm = ScriptedLLM(responses=[
        tool_call("Sick Leave", "call_1"),  # round 1
        tool_call("Sick Leave", "call_2"),  # round 2: the limit is reached after this
        AIMessage(content="You get 12 days of paid sick leave [1]."),  # forced answer, with no tools offered
    ])
    pipe = RagPipeline(retriever=FakeRetriever([SICK]), llm=llm, policy=policy, max_tool_rounds=2)
    result = pipe.answer("How many sick days do I get?")
    assert result.answer == "You get 12 days of paid sick leave [1]."
    assert result.grounded