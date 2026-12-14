"""CLI to inspect and compare retrieval results.

    python -m app.retrieval "POSH Act"                       # uses RETRIEVAL_MODE from .env
    python -m app.retrieval "POSH Act" --mode hybrid
    python -m app.retrieval "I'm unwell, paid days off?" --mode all   # vector vs bm25 vs hybrid
    python -m app.retrieval --mode all                       # interactive comparison
"""
import argparse   # command-line arguments: question, --mode, -k, --source, --min-score

from app.core import get_settings, setup_logging             # settings + log formatting
from app.retrieval import RetrievedChunk, create_retriever   # result type + retriever builder
from app.retrieval.base import Retriever                     # type hint for built retrievers
from app.vectorstore import get_vector_store                 # shared Chroma store (all modes)

ALL_MODES = ["vector", "bm25", "hybrid"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Search the HR policy index.")
    parser.add_argument("question", nargs="?", help="omit for interactive mode")
    parser.add_argument("--mode", choices=[*ALL_MODES, "all"], default=None,
                        help="retriever to use; 'all' compares every mode (default: RETRIEVAL_MODE)")
    parser.add_argument("-k", "--top-k", type=int, default=None, help="number of results")
    parser.add_argument("--source", action="append", default=None,
                        help="restrict to a file; repeat for several")
    parser.add_argument("--min-score", type=float, default=None,
                        help="override the threshold of vector or bm25 mode (ignored for hybrid)")
    return parser.parse_args()


def build(mode: str, min_score: float | None) -> Retriever:
    """Build one retriever from settings; --min-score overrides only that mode's threshold."""
    s = get_settings()
    return create_retriever(
        mode=mode,  # type: ignore[arg-type]   # argparse 'choices' already restricts the value
        store=get_vector_store(),
        top_k=s.retrieval_top_k,
        vector_min_score=min_score if (mode == "vector" and min_score is not None) else s.retrieval_min_score,
        bm25_min_score=min_score if (mode == "bm25" and min_score is not None) else s.bm25_min_score,
        candidate_k=s.hybrid_candidate_k,
        rrf_k=s.rrf_k,
        vector_weight=s.hybrid_vector_weight,
        bm25_weight=s.hybrid_bm25_weight,
    )


def show(label: str, results: list[RetrievedChunk]) -> None:
    print(f"\n  [{label}]")
    if not results:
        print("     (no chunk above the threshold)")
    for rank, chunk in enumerate(results, start=1):
        found = f"  found_by={'+'.join(chunk.found_by)}" if chunk.found_by else ""
        print(f"     {rank}. score={chunk.score:<9.4f} {chunk.citation}{found}")


def main() -> None:
    args = parse_args()
    settings = get_settings()
    setup_logging(settings.log_level)

    mode = args.mode or settings.retrieval_mode
    modes = ALL_MODES if mode == "all" else [mode]
    retrievers = {m: build(m, args.min_score) for m in modes}   # built once, reused per question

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