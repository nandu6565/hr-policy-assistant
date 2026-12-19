"""CLI: score the active retrieval configuration against the labelled question set."""
import argparse                                          # parse --dataset, --k and --misses
import sys                                               # exit with status 1 when the dataset has bad labels
from pathlib import Path                                 # default dataset location

from app.core import BASE_DIR, get_settings              # project root and the settings object
from app.evaluation.dataset import known_section_names, load_dataset, unknown_sections   # load and check labels
from app.evaluation.runner import EvalReport, evaluate   # runs the retriever and aggregates the metrics
from app.retrieval.factory import get_retriever          # the production retriever (same code the API uses)
from app.retrieval.parent.store import ParentStore       # the docs' sections, used to check the labels

DEFAULT_DATASET = BASE_DIR / "eval" / "policy_questions.jsonl"   # the labelled set, committed to the repo


def config_label(settings) -> str:
    """Describe the active configuration, so reports from different runs can be compared side by side."""
    return (
        f"mode={settings.retrieval_mode} rerank={settings.rerank_enabled} "
        f"compress={settings.compression_enabled} parent={settings.parent_child_enabled} "
        f"bm25_weight={settings.hybrid_bm25_weight} expand={settings.query_expansion}"
    )


def print_report(report: EvalReport, label: str) -> None:
    """Print the summary table, the out-of-scope count, and optionally the misses."""
    print(f"Config: {label}")
    print(f"Questions: {len(report.cases)} in scope, {report.out_of_scope} out of scope")
    print(f"{'k':>4} {'Recall':>8} {'nDCG':>8}")
    for k in report.ks:
        print(f"{k:>4} {report.mean_recall(k):>8.3f} {report.mean_ndcg(k):>8.3f}")
    print(f"MRR  {report.mean_reciprocal_rank():.3f}")
    print(f"Out-of-scope questions that still returned chunks: "
          f"{report.out_of_scope_returned} of {report.out_of_scope}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Score retrieval against the labelled question set.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET, help="JSONL file of labelled questions")
    parser.add_argument("--k", default="1,3,5,10", help="comma-separated cut-offs for recall and nDCG")
    parser.add_argument("--misses", action="store_true", help="list in-scope questions missed at the largest k")
    parser.add_argument("--show-out-of-scope", action="store_true",
                        help="list out-of-scope questions that still returned chunks, with the sections they matched")
    args = parser.parse_args()

    settings = get_settings()
    ks = sorted({int(part) for part in args.k.split(",")})   # "1,3,5" -> [1, 3, 5]
    cases = load_dataset(args.dataset)

    # Check every label against the docs before spending time on retrieval.
    known = known_section_names(ParentStore.from_dir(settings.docs_dir).parents)
    bad = unknown_sections(cases, known)
    if bad:
        for question, section in bad:
            print(f"unknown section {section!r} in question {question!r}")
        sys.exit(1)

    retriever = get_retriever()                          # the production configuration, as set by the environment
    report = evaluate(lambda question, depth: retriever.retrieve(question, top_k=depth), cases, ks)
    print_report(report, config_label(settings))

    if args.show_out_of_scope:
        for question, sections in report.out_of_scope_hits:
            print(f"OUT-OF-SCOPE RETURNED {question!r} top={list(sections)}")

    if args.misses:
        largest = report.ks[-1]
        for case in report.cases:
            if case.recall[largest] < 1.0:               # at least one correct section missing at the largest k
                print(f"MISS {case.question!r} expected={list(case.relevant)} top={list(case.ranked[:5])}")


if __name__ == "__main__":
    main()