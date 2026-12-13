"""Test doubles shared by RAG and API tests."""
from typing import Any   # type for **kwargs in _generate's signature

from langchain_core.callbacks import CallbackManagerForLLMRun   # type of the run_manager argument
                                                                # LangChain passes to _generate
from langchain_core.language_models.chat_models import BaseChatModel   # base class of every LangChain
                                                                       # chat model (Groq, OpenAI...);
                                                                       # subclassing it = a REAL model type
from langchain_core.messages import AIMessage, BaseMessage   # AIMessage: the model's reply;
                                                             # BaseMessage: type of the prompt messages
from langchain_core.outputs import ChatGeneration, ChatResult   # wrappers _generate must return

from app.retrieval import RetrievedChunk   # build realistic chunks without Chroma or a model


def make_chunk(n: int, text: str, section: str, source: str = "leave_policy.md") -> RetrievedChunk:
    """Build a retrieved chunk directly (no vector DB needed)."""
    return RetrievedChunk(chunk_id=f"leave_policy-{n:03d}", text=text, source=source,
                          title="Leave Policy", section=section, score=0.8)


# Two realistic excerpts reused across tests.
SICK = make_chunk(2, "## Sick Leave\nEmployees receive 12 days of paid sick leave per year.", "Sick Leave")
CASUAL = make_chunk(1, "## Casual Leave\nEmployees receive 12 days of casual leave per year.", "Casual Leave")


class FakeRetriever:
    """Satisfies the Retriever protocol; returns fixed chunks and records calls."""

    def __init__(self, results: list[RetrievedChunk]):
        self.results = results                                            # what retrieve() returns
        self.calls: list[tuple[str, list[str] | None, int | None]] = []   # recorded arguments

    def retrieve(self, query: str, sources: list[str] | None = None,
                 top_k: int | None = None) -> list[RetrievedChunk]:
        self.calls.append((query, sources, top_k))   # record arguments for assertions
        return self.results


class SpyLLM(BaseChatModel):
    """A real LangChain chat model for tests: fixed reply + records what it received.

    Create it with a keyword argument:  SpyLLM(reply="12 days [1].")
    (BaseChatModel is a pydantic model: its fields become keyword-only constructor args.)
    """

    reply: str                                  # text the "model" answers with
    calls: int = 0                              # how many times the model was called
    messages: list[BaseMessage] | None = None   # last prompt received ([system, user])

    @property
    def _llm_type(self) -> str:
        """Required by BaseChatModel: a short identifier for logs/tracing."""
        return "spy"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        """Required by BaseChatModel: invoke() calls this with the prompt messages."""
        self.calls += 1
        self.messages = list(messages)   # keep a copy of exactly what the pipeline sent
        # Wrap the reply the same way a real provider integration does.
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=self.reply))])

    @property
    def last_prompt(self) -> str:
        """Text of the last user message (the excerpts + question) the model received."""
        if not self.messages:
            raise AssertionError("SpyLLM was never called")
        return str(self.messages[-1].content)   # [-1] = user message; str() gives Pylance a str type


class FailingLLM(BaseChatModel):
    """A real LangChain chat model that always raises the given exception (e.g. Groq errors).

    Create it with a keyword argument:  FailingLLM(error=groq.RateLimitError(...))
    """

    error: Exception   # the exception to raise on every call

    @property
    def _llm_type(self) -> str:
        return "failing"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        # LangChain's invoke() re-raises this exact exception to the caller,
        # so the API's global Groq error handler sees the real exception type.
        raise self.error