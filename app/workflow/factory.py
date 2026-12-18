"""Factory: the cached graph for production use, and the one-call runner that returns the RoutedAnswer."""
from functools import lru_cache                          # build the graph once per process

from app.rag.factory import get_rag_pipeline             # the production RAG pipeline (Steps 4–12)
from app.routing.schemas import RoutedAnswer             # the output contract
from app.workflow.graph import build_graph               # the graph builder
from app.workflow.state import initial_state             # builds the invoke() input in one place


@lru_cache(maxsize=1)                                    # one compiled graph, reused for every request
def get_workflow():
    """Return the production graph. The RAG pipeline is fetched lazily, on the first policy question."""
    return build_graph(policy_handler=lambda question: get_rag_pipeline().answer(question))


def run_workflow(question: str, graph=None) -> RoutedAnswer:
    """Run one question through the graph and return the RoutedAnswer. Pass a graph to test with fakes."""
    question = question.strip()                          # trim surrounding whitespace
    if not question:
        raise ValueError("question must not be empty")   # reject blank input before any work starts
    active = graph if graph is not None else get_workflow()   # use the injected graph, or the cached one
    state = active.invoke(initial_state(question))       # the helper supplies the initial state
    return state["result"]                               # the finalize node set this key