"""Pipeline spans: one root span per question, a retrieve child, no LLM span when the question is refused, and no question text in attributes."""
from langchain_core.language_models.fake_chat_models import FakeListChatModel  # a real BaseChatModel subclass that returns canned replies

from app.rag.pipeline import RagPipeline  # the pipeline under test
from app.rag.prompts import NOT_FOUND_MESSAGE  # the refusal text the pipeline must return when nothing is retrieved
from app.retrieval.schemas import RetrievedChunk  # the type the retriever returns, used in the annotation below


class EmptyRetriever:
    """Matches the Retriever protocol: same parameter names, and it returns nothing."""

    def retrieve(
        self,
        query: str,  # the protocol names this parameter query
        sources: list[str] | None = None,  # optional file filter
        top_k: int | None = None,  # optional result count
    ) -> list[RetrievedChunk]:
        return []  # no chunks cleared the threshold


def _pipeline() -> RagPipeline:
    """A pipeline whose LLM must never be used. Its reply is a sentinel, so any use would show up in the answer."""
    unused_llm = FakeListChatModel(responses=["this reply must never be used"])  # a real chat model, so the type checks
    return RagPipeline(EmptyRetriever(), unused_llm)


def test_refusal_produces_root_and_retrieve_spans_only(spans) -> None:
    result = _pipeline().answer("What is the stock price?")
    names = [s.name for s in spans.get_finished_spans()]  # names of every span that finished
    assert result.grounded is False
    assert result.answer == NOT_FOUND_MESSAGE  # the sentinel reply never reached the answer
    assert "rag.answer" in names  # the root span
    assert "rag.retrieve" in names  # the retrieval child
    assert not any("gen_ai.operation.name" in s.attributes for s in spans.get_finished_spans())  # no LLM span on the refusal path


def test_question_text_is_never_recorded(spans) -> None:
    question = "my personal question about my salary"  # distinctive text that must not appear in any span
    _pipeline().answer(question)
    for finished in spans.get_finished_spans():
        for value in finished.attributes.values():  # every attribute on every span
            assert question not in str(value)  # the text never appears in any attribute