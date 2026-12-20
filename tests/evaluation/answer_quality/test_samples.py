"""Tests for sample building: out-of-scope skipping and context pass-through."""

# EvalCase: the Step 18 dataclass, built here directly.
from app.evaluation.dataset import EvalCase
# AnswerWithContexts: the adapter's output type, reused as the fake's return value.
# AnswerWithContexts: imported from answer_types so this test does not load the workflow.
from app.evaluation.answer_quality.answer_types import AnswerWithContexts
# The function under test.
# Skip this module when RAGAS can't import, which is the case in the main .venv. It runs in .venv-eval.
import pytest  # test framework; importorskip below comes from it (skip this line if pytest is already imported at the top)
pytest.importorskip("ragas", reason="RAGAS runs in .venv-eval only; see requirements-eval.txt")
from app.evaluation.answer_quality.samples import build_samples


def test_out_of_scope_cases_are_skipped_and_never_answered():
    # Records every question the fake answer function receives.
    calls: list[str] = []

    def fake_answer(question: str) -> AnswerWithContexts:
        calls.append(question)
        return AnswerWithContexts(answer="an answer", contexts=("a context",))

    cases = [
        EvalCase(question="in scope?", relevant=("Leave Policy",)),  # has a relevant section
        EvalCase(question="cricket?", relevant=()),                  # out of scope: no relevant section
    ]

    samples, skipped = build_samples(cases, fake_answer)

    # The out-of-scope question must never reach the workflow, so no LLM call is spent on it.
    assert calls == ["in scope?"]
    assert skipped == 1
    assert len(samples) == 1


def test_sample_carries_question_answer_and_contexts():
    def fake_answer(question: str) -> AnswerWithContexts:
        return AnswerWithContexts(answer="ans", contexts=("ctx one", "ctx two"))

    samples, _ = build_samples([EvalCase(question="q?", relevant=("Leave Policy",))], fake_answer)

    # Check each field maps to the matching RAGAS attribute.
    assert samples[0].user_input == "q?"
    assert samples[0].response == "ans"
    assert samples[0].retrieved_contexts == ["ctx one", "ctx two"]