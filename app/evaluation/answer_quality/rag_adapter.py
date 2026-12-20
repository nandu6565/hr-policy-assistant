"""Bridge between the LangGraph workflow and RAGAS.

RAGAS needs three things per question: the question, the answer, and the context
strings the answer was built from. The contexts here are the text of the chunks the
answer cites. Uncited chunks that the generator saw are not included.
"""

# AnswerWithContexts: the record this adapter returns, defined in answer_types so the eval side can import it alone.
from app.evaluation.answer_quality.answer_types import AnswerWithContexts
# run_workflow: the Step 17 entry point. Routes a question through classify, then RAG or a canned reply.
from app.workflow.factory import run_workflow


def answer_with_workflow(question: str) -> AnswerWithContexts:
    """Run one question through the real workflow and extract the answer and cited contexts."""
    # Execute the full LangGraph path: classify, then policy RAG or canned reply.
    result = run_workflow(question)

    # Canned replies (greeting, meta, escalate) never call retrieval, so there are no contexts to score.
    if result.rag is None:
        return AnswerWithContexts(answer=result.answer, contexts=())

    # Map each cited chunk_id to its text. A dict keeps first-citation order and counts a
    # chunk once even when the answer cites it more than once.
    cited_text: dict[str, str] = {}
    for citation in result.rag.citations:
        chunk = citation.chunk  # the RetrievedChunk that [n] pointed to
        if chunk.chunk_id not in cited_text:
            cited_text[chunk.chunk_id] = chunk.text

    # An ungrounded answer has no citations, so this is an empty tuple and the CLI counts it.
    return AnswerWithContexts(answer=result.answer, contexts=tuple(cited_text.values()))