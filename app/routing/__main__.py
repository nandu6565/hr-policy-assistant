"""CLI: route one question end to end, e.g. python -m app.routing "hi"."""
import argparse             # parse the question from the command line

from app.routing import get_router   # the app-wide router under test


def main() -> None:
    """Parse the question, route it, and print the label, the path and the answer."""
    parser = argparse.ArgumentParser(description="Route a question to the right path and print the answer.")
    parser.add_argument("question", help="the message to route (quote it in PowerShell)")
    args = parser.parse_args()

    route = get_router()                    # cheap: nothing heavy loads yet
    result = route(args.question)           # classify, then answer by the matching path

    print(f"type={result.query_type.value}  handled_by={result.handled_by}")
    print(f"A: {result.answer}")
    if result.rag is not None:              # only policy answers carry a RAG result
        print(f"grounded={result.rag.grounded}")


if __name__ == "__main__":   # run only when executed as `python -m app.routing`
    main()