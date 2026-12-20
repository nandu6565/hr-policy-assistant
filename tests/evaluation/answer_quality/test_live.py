
"""Live integration test for the RAGAS evaluation pipeline.

Opt-in test: requires Groq API access and embedding model downloads.
"""

import os

import pytest


pytestmark = pytest.mark.skipif(
    os.getenv("RUN_LIVE_TESTS") != "1",
    reason=(
        "Live test requires Groq and embedding models. "
        "Set RUN_LIVE_TESTS=1 to execute."
    ),
)


def test_scores_one_in_scope_question_end_to_end():
    # Import only when the live test actually executes.
    from app.core.config import get_settings
    from app.evaluation.dataset import EvalCase
    from app.evaluation.answer_quality.judges import (
        build_judge_embeddings,
        build_judge_llm,
    )
    from app.evaluation.answer_quality.rag_adapter import (
        answer_with_workflow,
    )
    from app.evaluation.answer_quality.samples import build_samples
    from app.evaluation.answer_quality.scoring import (
        default_run_config,
        score_samples,
    )

    settings = get_settings()

    cases = [
        EvalCase(
            question="How many days of paid sick leave do employees get?",
            relevant=("Leave Policy",),
        )
    ]

    llm = build_judge_llm(
        settings,
        model=settings.groq_model,
    )

    embeddings = build_judge_embeddings(settings)

    samples, skipped = build_samples(
        cases,
        answer_with_workflow,
    )

    assert skipped == 0
    assert len(samples) == 1

    report = score_samples(
        samples,
        llm,
        embeddings,
        default_run_config(),
    )

    assert len(report.means) == 3
    assert len(report.rows) == 1
