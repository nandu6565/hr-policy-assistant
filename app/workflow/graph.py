"""Graph wiring: the nodes, the edges between them, and the router that chooses the branch."""
from langgraph.graph import END, START, StateGraph        # StateGraph builds the graph; START and END mark its ends

from app.classification import classify_query            # the default classifier (Step 13)
from app.classification.schemas import QueryType         # category values for the router
from app.routing.router import PolicyHandler             # type of the injected policy handler (Step 14)
from app.workflow.nodes import (                         # the node factories and plain node functions
    Classifier,
    answer_canned_node,
    finalize_node,
    make_classify_node,
    make_policy_node,
)
from app.workflow.state import WorkflowState             # the shared state shape


def route_after_classify(state: WorkflowState) -> str:
    """Return the name of the next node: policy questions go to RAG, everything else to the canned path."""
    if state["query_type"] == QueryType.POLICY:          # == compares enum values
        return "answer_policy"
    return "answer_canned"


def build_graph(policy_handler: PolicyHandler, classify: Classifier = classify_query):
    """Assemble and compile the graph. Pass fakes for both arguments to test without models or the LLM."""
    builder = StateGraph(WorkflowState)                  # the builder starts from the state shape

    # ---- nodes: the work each step does ----
    builder.add_node("classify", make_classify_node(classify))
    builder.add_node("answer_policy", make_policy_node(policy_handler))
    builder.add_node("answer_canned", answer_canned_node)
    builder.add_node("finalize", finalize_node)

    # ---- edges: the order of steps ----
    builder.add_edge(START, "classify")                  # every run starts by classifying
    builder.add_conditional_edges(                       # the router picks one of the two branches
        "classify",
        route_after_classify,
        {"answer_policy": "answer_policy", "answer_canned": "answer_canned"},
    )
    builder.add_edge("answer_policy", "finalize")        # both branches meet at finalize
    builder.add_edge("answer_canned", "finalize")
    builder.add_edge("finalize", END)                    # finalize ends the run

    return builder.compile()                             # compile() validates the graph and returns a runnable