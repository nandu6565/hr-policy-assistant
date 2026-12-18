"""CLI: run one question through the workflow and show the path it took."""
import argparse                                         # parse the question and the optional flags

from app.workflow.factory import get_workflow, run_workflow   # the cached graph and the runner
from app.workflow.state import initial_state             # builds the invoke() input, same as the runner


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a question through the LangGraph workflow.")
    parser.add_argument("question", nargs="?", help="the question to ask")   # optional so --diagram works alone
    parser.add_argument("--diagram", action="store_true", help="print the graph as Mermaid and exit")
    args = parser.parse_args()

    graph = get_workflow()                              # the same cached graph the API will use
    if args.diagram:
        print(graph.get_graph().draw_mermaid())         # Mermaid text: paste into any Mermaid viewer
        return
    if not args.question:
        parser.error("a question is required unless --diagram is given")

    # Run the graph directly so the path is visible; run_workflow would return only the answer.
    state = graph.invoke(initial_state(args.question.strip()))   # the helper supplies the initial state
    print("path=" + " -> ".join(state["path"]))        # the nodes that actually ran, in order
    result = state["result"]
    print(f"type={result.query_type.value} handled_by={result.handled_by}")
    print(f"A: {result.answer}")


if __name__ == "__main__":
    main()