"""CLI: ask the RAG assistant from the terminal.

    python -m app.rag "How many sick leaves do I get?"
    python -m app.rag                     # interactive mode
    python -m app.rag "carry forward" --source leave_policy.md
"""
import argparse   # parse command-line arguments: optional question, --source filter

from app.core import get_settings, setup_logging   # log level from .env + log formatting
from app.rag import RagAnswer, get_rag_pipeline    # result type (for show()) + the wired pipeline


def show(result: RagAnswer) -> None:
    """Print the answer, its sources and the grounding flag (what a chat UI would render)."""
    print(f"\nA: {result.answer}")
    if result.citations:
        print("\nSources:")
        for citation in result.citations:
            # [n] label (retrieval score) - lets you see how strong each supporting match was
            print(f"  [{citation.number}] {citation.label}  (score={citation.chunk.score:.2f})")
    print(f"\n(grounded={result.grounded}, excerpts_used={result.retrieved})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask the HR policy assistant.")
    # nargs="?" -> the question is optional; without it we start interactive mode.
    parser.add_argument("question", nargs="?", help="omit for interactive mode")
    # action="append" -> repeat --source to pass several files.
    parser.add_argument("--source", action="append", default=None, help="restrict to a file")
    args = parser.parse_args()

    setup_logging(get_settings().log_level)
    pipeline = get_rag_pipeline()   # loads model + opens DB + creates Groq client (once)

    # One-shot mode.
    if args.question:
        show(pipeline.answer(args.question, sources=args.source))
        return

    # Interactive mode: keep asking until the user enters an empty line.
    print("Ask about HR policies - empty line to quit.")
    while question := input("\nQ> ").strip():   # walrus: read + test in one expression
        show(pipeline.answer(question, sources=args.source))


if __name__ == "__main__":
    main()