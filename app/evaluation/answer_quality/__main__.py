"""CLI: python -m app.evaluation.answer_quality [--limit N] [--judge-model M] [--out PATH]"""

# argparse: standard command-line parsing with --help output.
import argparse
# json: writes the full report so runs can be compared later.
import json
# Path: cross-platform paths that work the same in PowerShell.
from pathlib import Path
# sys: exit code, so shells and CI can see success or failure.
import sys

# get_settings: cached Settings from Step 1.
from app.core.config import get_settings
# load_dataset: JSONL loader from Step 18, returns a list of EvalCase.
from app.evaluation.dataset import load_dataset
# Judge factories from judges.py.
from app.evaluation.answer_quality.judges import build_judge_embeddings, build_judge_llm
# The real-workflow answer function.
from app.evaluation.answer_quality.rag_adapter import answer_with_workflow
# Sample builder that skips out-of-scope questions.
from app.evaluation.answer_quality.samples import build_samples
# QualityReport: the result type, used to type print_report. Scoring entry point and run settings follow.
from app.evaluation.answer_quality.scoring import (
    QualityReport,
    default_run_config,
    score_samples,
)

# parents[3] is the project root: __main__.py -> answer_quality -> evaluation -> app -> root.
DEFAULT_DATASET = Path(__file__).resolve().parents[3] / "eval" / "policy_questions.jsonl"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line options. argv=None means read from sys.argv."""
    parser = argparse.ArgumentParser(description="Score RAG answers with RAGAS (reference-free).")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET,
                        help="JSONL eval file, same format as Step 18.")
    parser.add_argument("--limit", type=int, default=None,
                        help="Only the first N cases. Use for cheap smoke runs.")
    parser.add_argument("--judge-model", default=None,
                        help="Groq model for the judge. Defaults to GROQ_MODEL.")
    parser.add_argument("--out", type=Path, default=None,
                        help="Write the full JSON report to this path.")
    return parser.parse_args(argv)


def print_report(report: QualityReport, skipped: int) -> None:
    """Print a readable summary table. Failure counts sit next to each mean."""
    print(f"Scored questions: {len(report.rows)}  (out-of-scope skipped: {skipped})")
    print(f"{'metric':<40}{'mean':>8}{'failed':>8}")
    for name, value in report.means.items():
        print(f"{name:<40}{value:>8.3f}{report.failures[name]:>8}")


def main(argv: list[str] | None = None) -> int:
    """Run the evaluation and return a process exit code."""
    args = parse_args(argv)
    settings = get_settings()

    # Load the dataset and apply --limit before any LLM calls happen.
    cases = load_dataset(args.dataset)
    if args.limit is not None:
        cases = cases[: args.limit]

    # Judge model defaults to the generator model unless overridden.
    judge_model = args.judge_model or settings.groq_model
    llm = build_judge_llm(settings, model=judge_model)
    embeddings = build_judge_embeddings(settings)

    # Answer every in-scope question through the real workflow. This is the slow step.
    samples, skipped = build_samples(cases, answer_with_workflow)
    if not samples:
        print("No in-scope cases to score.")
        return 1

    # Count in-scope questions that retrieved nothing. Those are the most important failures to see.
    zero_context = sum(1 for sample in samples if not sample.retrieved_contexts)

    report = score_samples(samples, llm, embeddings, default_run_config())

    print(f"Judge model: {judge_model}")
    print_report(report, skipped)
    print(f"In-scope questions with no cited contexts: {zero_context}")

    if args.out is not None:
        # Create the reports folder if needed, then write a JSON file.
        args.out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "judge_model": judge_model,
            "skipped_out_of_scope": skipped,
            "means": report.means,
            "failures": report.failures,
            "rows": report.rows,
        }
        # default=str turns numpy scalars into text so json.dumps doesn't fail on them.
        args.out.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
        print(f"Report written to {args.out}")

    return 0


# Run only when executed as a module, not when imported by tests.
if __name__ == "__main__":
    sys.exit(main())