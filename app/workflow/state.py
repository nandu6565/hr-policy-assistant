"""Shared state for the workflow graph: every node reads from it and returns only the keys it changes."""
import operator                                       # add(): the reducer that appends to the path list
from typing import Annotated, Literal, Required, TypedDict, cast   # cast: tells the checker the partial input is a WorkflowState

from app.classification.schemas import QueryType      # the five query categories (Step 13)
from app.rag.schemas import RagAnswer                 # the RAG result type
from app.routing.schemas import RoutedAnswer          # the final output contract (Step 14)

HandledBy = Literal["rag", "canned"]   # the only two branches; matches RoutedAnswer.handled_by

class WorkflowState(TypedDict, total=False):   # total=False: nodes return partial updates, so most keys are optional by default
    question: Required[str]                    # set at the start of every run
    query_type: Required[QueryType]            # set by classify, before the router reads it
    answer: Required[str]                      # set by an answer node, before finalize reads it
    handled_by: Required[HandledBy]            # set by an answer node, before finalize reads it
    rag: RagAnswer | None                      # optional: canned replies never set it, and finalize uses .get()
    path: Required[Annotated[list[str], operator.add]]   # the invoke input always starts it as []
    result: RoutedAnswer                       # optional: only set by finalize, and nothing reads it inside the graph
    
def initial_state(question: str) -> WorkflowState:
    """Build the input for graph.invoke(). Only question and path are supplied; the graph sets the rest before any node reads them."""
    # cast: the dict is a partial state. The Required keys are filled in by the classify node
    # before anything reads them, which is a graph-order guarantee the type checker can't verify.
    return cast(WorkflowState, {"question": question, "path": []})