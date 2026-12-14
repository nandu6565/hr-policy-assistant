"""CLI to inspect and compare retrieval results.

    python -m app.retrieval "POSH Act"                    # uses RETRIEVAL_MODE from .env
    python -m app.retrieval "POSH Act" --mode bm25
    python -m app.retrieval "AC 2-tier train" --mode both  # vector vs bm25 side by side
    python -m app.retrieval --mode both                    # interactive comparison
"""
import argparse   # command-line arguments: question, --mode, -k, --source, --min-score

from app.core import get_settings, setup_logging                 # settings + log formatting
from app.retrieval import RetrievedChunk, create_retriever       # result type + retriever builder
from app.retrieval.base import Retriever                         # type hint for built retrievers
from app.vectorstore import get_vector_store                     # shared Chroma store (both modes)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Search the HR policy index.")
    parser.add_argument("question", nargs="?", help="omit for interactive mode")
    parser.add_argument("--mode", choices=["vector", "bm25", "both"], default=None,
                        help="retriever to use (default: RETRIEVAL_MODE from .env)")
    parser.add_argument("-k", "--top-k", type=int, default=None, help="number of results")
    parser.add_argument("--source", action="append", default=None,
                        help="restrict to a file; repeat for several")
    parser.add_argument("--min-score", type=float, default=None,
                        help="override the threshold of the chosen mode")
    return parser.parse_args()


def build(mode: str, min_score: float | None) -> Retriever:
    """Build one retriever; --min-score overrides only that mode's threshold."""
    s = get_settings()
    return create_retriever(
        mode=mode,  # type: ignore[arg-type]   # argparse 'choices' already restricts the value
        store=get_vector_store(),
        top_k=s.retrieval_top_k,
        vector_min_score=min_score if (mode == "vector" and min_score is not None) else s.retrieval_min_score,
        bm25_min_score=min_score if (mode == "bm25" and min_score is not None) else s.bm25_min_score,
    )


def show(label: str, results: list[RetrievedChunk]) -> None:
    print(f"\n  [{label}]")
    if not results:
        print("     (no chunk above the threshold)")
    for rank, chunk in enumerate(results, start=1):
        preview = chunk.text.replace("\n", " ")[:80]
        print(f"     {rank}. score={chunk.score:<7.3f} {chunk.citation}")
        print(f"        {preview}...")


def main() -> None:
    args = parse_args()
    settings = get_settings()
    setup_logging(settings.log_level)

    # Which modes to run: one, or both for side-by-side comparison.
    mode = args.mode or settings.retrieval_mode
    modes = ["vector", "bm25"] if mode == "both" else [mode]
    retrievers = {m: build(m, args.min_score) for m in modes}

    def run(question: str) -> None:
        print(f"\nQ: {question}")
        for name, retriever in retrievers.items():
            show(name, retriever.retrieve(question, args.source, args.top_k))

    if args.question:                                  # one-shot mode
        run(args.question)
        return

    print("Interactive retrieval - empty line to quit.")
    while question := input("\nQ> ").strip():           # loop until an empty line
        run(question)


if __name__ == "__main__":
    main()