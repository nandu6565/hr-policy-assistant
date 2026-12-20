
"""Build RAGAS samples while skipping out-of-scope questions."""

from collections.abc import Iterable

from ragas import SingleTurnSample

from app.evaluation.dataset import EvalCase
# AnswerFn: the answering-function type, imported from answer_types so this module never loads the workflow.
from app.evaluation.answer_quality.answer_types import AnswerFn


def build_samples(
    cases: Iterable[EvalCase],
    answer_fn: AnswerFn,
) -> tuple[list[SingleTurnSample], int]:
    """Return evaluation samples and the number of skipped cases."""

    samples: list[SingleTurnSample] = []
    skipped = 0

    for case in cases:
        if not case.relevant:
            skipped += 1
            continue

        output = answer_fn(case.question)

        samples.append(
            SingleTurnSample(
                user_input=case.question,
                response=output.answer,
                retrieved_contexts=list(output.contexts),
            )
        )

    return samples, skipped
