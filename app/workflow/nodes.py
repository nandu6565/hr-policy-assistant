"""Node functions. Each takes the state and returns a dict of only the keys it changes."""
import logging                                              # log each node's decision
from typing import Any, Callable                       # Any: node updates mix value types; Callable: injected function types

from app.classification import classify_query              # the Step 13 classifier (the default)
from app.classification.schemas import Classification, QueryType   # classifier result and categories
from app.rag.schemas import RagAnswer                        # RAG result type
from app.routing.responses import CANNED_REPLIES            # canned replies for non-policy types (Step 14)
from app.routing.router import PolicyHandler                # the callable that answers policy questions (Step 14)
from app.routing.schemas import RoutedAnswer                # the final output contract
from app.workflow.state import WorkflowState                # the shared state shape

logger = logging.getLogger(__name__)                        # logger named "app.workflow.nodes"

Classifier = Callable[[str], Classification]                # any function that maps a question to a Classification
NodeOutput = dict[str, Any]                            # a node returns a partial state update: string keys, mixed values


def make_classify_node(classify: Classifier):          # no return annotation: Pylance infers the inner function's signature
    """Build the node that decides the category. The classifier is injected so tests can replace it."""

    def classify_node(state: WorkflowState) -> NodeOutput:   # keyword-compatible parameter named "state"
        classification = classify(state["question"])           # the Step 13 rules decide the category
        logger.info("Workflow | classify type=%s", classification.query_type.value)
        return {"query_type": classification.query_type, "path": ["classify"]}

    return classify_node

def make_policy_node(handler: PolicyHandler):          # no return annotation, for the same reason
    """Build the node that answers policy questions with the RAG pipeline."""

    def answer_policy_node(state: WorkflowState) -> NodeOutput:
        rag: RagAnswer = handler(state["question"])            # the full RAG pipeline; errors propagate
        return {
            "rag": rag,
            "answer": rag.answer,
            "handled_by": "rag",
            "path": ["answer_policy"],
        }

    return answer_policy_node

def answer_canned_node(state: WorkflowState) -> NodeOutput:   # was: -> dict
    """Answer a non-policy question with its fixed reply. No retrieval and no LLM call."""
    reply = CANNED_REPLIES[state["query_type"]]               # every non-policy type has a reply (Step 14 test)
    return {
        "answer": reply,
        "handled_by": "canned",
        "rag": None,                                           # no RAG result for canned replies
        "path": ["answer_canned"],
    }


def finalize_node(state: WorkflowState) -> NodeOutput:        # was: -> dict
    """Build the RoutedAnswer contract from whichever answer node ran."""
    result = RoutedAnswer(
        query_type=state["query_type"],
        answer=state["answer"],
        handled_by=state["handled_by"],
        rag=state.get("rag"),                                  # .get: canned replies have no rag key set
    )
    return {"result": result, "path": ["finalize"]}