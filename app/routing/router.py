"""Adaptive routing: classify the question, then send it down the path that fits its type."""
import logging                                # one log line per routed question
from collections.abc import Callable          # type of the injected policy handler

from app.classification import QueryType, classify_query   # the Step 13 classifier and labels
from app.rag.schemas import RagAnswer                      # the RAG result type
from app.routing.responses import CANNED_REPLIES           # fixed replies for non-policy labels
from app.routing.schemas import RoutedAnswer               # result type

logger = logging.getLogger(__name__)   # logger named "app.routing.router"

# Anything that takes a question and returns a RAG result. The real one is the RAG pipeline.
PolicyHandler = Callable[[str], RagAnswer]


def route_question(question: str, policy_handler: PolicyHandler) -> RoutedAnswer:
    """Classify `question` and answer it by the path that matches its label."""
    classification = classify_query(question)   # raises ValueError on blank input
    query_type = classification.query_type

    # Policy questions are the only ones that need retrieval and the LLM.
    if query_type is QueryType.POLICY:
        rag_result = policy_handler(question)   # the full RAG pipeline runs here, and only here
        logger.info("Route | type=policy handled_by=rag grounded=%s", rag_result.grounded)
        return RoutedAnswer(query_type, rag_result.answer, "rag", rag_result)

    # Every other label gets its fixed reply: no retrieval, no LLM call.
    logger.info("Route | type=%s handled_by=canned", query_type.value)
    return RoutedAnswer(query_type, CANNED_REPLIES[query_type], "canned", None)