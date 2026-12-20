"""Run RAGAS metrics over samples and summarise them without hiding failures."""

# Postpones evaluation of annotations, so type hints can name RAGAS classes that are not imported at runtime.
from __future__ import annotations

# math: isnan detects NaN scores, which RAGAS uses for failed metric evaluations.
import math
# dataclass and field: immutable report record with a default for the rows list.
from dataclasses import dataclass, field
# TYPE_CHECKING: True only for type checkers, so the imports in its block never run at runtime.
# Any: type of per-question rows, which mix string and float values.
from typing import TYPE_CHECKING, Any

# Imports used only in type hints. Runtime code imports RAGAS inside the functions that need it.
if TYPE_CHECKING:
    # SingleTurnSample: one question, answer and context record. Type hint only.
    # SingleTurnSampleOrMultiTurnSample: the element type EvaluationDataset declares. Type hint only.
    from ragas.dataset_schema import SingleTurnSample, SingleTurnSampleOrMultiTurnSample
    # LangchainEmbeddingsWrapper: judge embeddings adapter. Type hint only.
    from ragas.embeddings import LangchainEmbeddingsWrapper
    # LangchainLLMWrapper: judge LLM adapter. Type hint only.
    from ragas.llms import LangchainLLMWrapper
    # RunConfig: parallelism, timeout and retry settings. Type hint only.
    from ragas.run_config import RunConfig


@dataclass(frozen=True)
class QualityReport:
    """Mean score per metric, failure counts, and per-question rows."""

    # Mean of each metric over questions that produced a real number. NaN if none did.
    means: dict[str, float]
    # Count of NaN, None or unreadable scores per metric. Kept visible so failures are never averaged away.
    failures: dict[str, int]
    # One row per question: the question text plus each metric's score.
    rows: list[dict[str, Any]] = field(default_factory=list)


def default_run_config() -> RunConfig:
    """Conservative settings for a rate-limited judge."""

    # Lazy import under a module alias. Importing RunConfig under its own name here would shadow
    # the TYPE_CHECKING import above, which linters report as a redefinition.
    from ragas import run_config as ragas_run_config

    return ragas_run_config.RunConfig(
        max_workers=2,    # at most two parallel judge calls, to stay under Groq's rate limit
        timeout=120,      # seconds per call before giving up
        max_retries=3,    # retry transient failures
        max_wait=60,      # longest back-off between retries, in seconds
    )


def summarise(
    rows: list[dict[str, Any]],
    names: list[str],
) -> tuple[dict[str, float], dict[str, int]]:
    """Calculate metric means while counting missing and NaN scores."""

    means: dict[str, float] = {}
    failures: dict[str, int] = {}

    for name in names:
        # Scores that are real numbers for this metric.
        values: list[float] = []
        # Scores that are missing, None, non-numeric or NaN.
        failed = 0

        for row in rows:
            value = row.get(name)

            # Missing and None values are failures.
            if value is None:
                failed += 1
                continue

            # Handle unexpected non-numeric values safely.
            try:
                numeric_value = float(value)
            except (TypeError, ValueError, OverflowError):
                failed += 1
                continue

            # NaN values represent failed RAGAS metric evaluations.
            if math.isnan(numeric_value):
                failed += 1
            else:
                values.append(numeric_value)

        # Never represent an entirely failed metric as zero.
        # With no valid scores, the mean is NaN rather than a division by zero.
        means[name] = (
            sum(values) / len(values)  # average of the real scores
            if values                  # at least one real score exists
            else float("nan")          # every score failed, so report NaN
        )
        # Store how many scores were missing or NaN for this metric.
        failures[name] = failed

    return means, failures


def score_samples(
    samples: list[SingleTurnSample],
    llm: LangchainLLMWrapper,
    embeddings: LangchainEmbeddingsWrapper,
    run_config: RunConfig,
) -> QualityReport:
    """Score every sample using three reference-free RAGAS metrics."""

    # Lazy imports: RAGAS is loaded only when scoring actually runs.
    # evaluate: runs the chosen metrics over a dataset.
    # EvaluationDataset: container that evaluate() consumes.
    from ragas import EvaluationDataset, evaluate
    # The three reference-free metrics. Each calls the judge LLM or the embeddings.
    from ragas.metrics import (
        AnswerRelevancy,
        Faithfulness,
        LLMContextPrecisionWithoutReference,
    )

    # Copy the samples into a list typed the way EvaluationDataset expects.
    typed_samples: list[SingleTurnSampleOrMultiTurnSample] = [
        sample for sample in samples
    ]

    dataset = EvaluationDataset(samples=typed_samples)

    # Create fresh metric instances for each evaluation.
    metrics = [
        Faithfulness(),
        AnswerRelevancy(),
        LLMContextPrecisionWithoutReference(),
    ]

    # Use each metric's own name as its result column, so no column string is hard-coded.
    names = [metric.name for metric in metrics]

    result = evaluate(
        dataset=dataset,
        metrics=metrics,
        llm=llm,                          # judge for faithfulness and context precision
        embeddings=embeddings,            # used by answer relevancy
        run_config=run_config,
        raise_exceptions=False,           # record a failed metric as NaN instead of aborting the run
        show_progress=True,               # progress bar, useful for a slow judge
    )

    # Convert RAGAS results into an ordinary pandas DataFrame.
    df = result.to_pandas()

    # Keep only the question and metric columns, as a list of dicts.
    raw_rows = df[["user_input", *names]].to_dict(
        orient="records"
    )

    # to_dict returns dict[Hashable, Any]. Convert keys to str to match list[dict[str, Any]].
    rows: list[dict[str, Any]] = [
        {
            str(key): value
            for key, value in row.items()
        }
        for row in raw_rows
    ]

    means, failures = summarise(rows, names)

    return QualityReport(
        means=means,
        failures=failures,
        rows=rows,
    )