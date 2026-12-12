"""CLI to inspect retrieval results.

    python -m app.retrieval "How many sick leaves do I get?"
    python -m app.retrieval "carry forward" --source leave_policy.md -k 2
    python -m app.retrieval --min-score 0       # interactive mode, no threshold
"""
import argparse

from app.core import get_settings, setup_logging
from app.retrieval import RetrievedChunk, VectorRetriever, get_retriever
from app.retrieval.base import Retriever
from app.vectorstore import get_vector_store


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Search the HR policy index.")
    parser.add_argument("question", nargs="?", help="question to search (omit for interactive mode)")
    parser.add_argument("-k", "--top-k", type=int, default=None, help="number of results")
    parser.add_argument("--source", action="append", default=None,
                        help="restrict to a file; repeat for several")
    parser.add_argument("--min-score", type=float, default=None,
                        help="override the score threshold (e.g. 0 to see everything)")
    return parser.parse_args()


def build_retriever(min_score: float | None) -> Retriever:
    """Use the app's retriever, or a custom one if the threshold is overridden."""
    if min_score is None:
        return get_retriever()
    settings = get_settings()
    return VectorRetriever(get_vector_store(), settings.retrieval_top_k, min_score)


def show(question: str, results: list[RetrievedChunk]) -> None:
    print(f"\nQ: {question}")
    if not results:
        print("   (no chunk above the score threshold - likely out of scope)")
    for rank, chunk in enumerate(results, start=1):
        preview = chunk.text.replace("\n", " ")[:90]
        print(f"   {rank}. score={chunk.score:.3f}  {chunk.citation}")
        print(f"      {preview}...")


def main() -> None:
    args = parse_args()
    setup_logging(get_settings().log_level)
    retriever = build_retriever(args.min_score)

    if args.question:                                 # one-shot mode
        show(args.question, retriever.retrieve(args.question, args.source, args.top_k))
        return

    print("Interactive retrieval - empty line to quit.")
    while question := input("\nQ> ").strip():         # loop until an empty line
        show(question, retriever.retrieve(question, args.source, args.top_k))


if __name__ == "__main__":
    main()