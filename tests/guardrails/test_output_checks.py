"""Output guardrails: empty answers, leaked prompt text and uncited grounded answers are blocked."""
from app.guardrails.output_checks import check_answer  # function under test


def test_cited_grounded_answer_passes() -> None:
    assert check_answer("Employees get 12 days of sick leave [1].", grounded=True).allowed


def test_empty_answer_is_blocked() -> None:
    assert check_answer("   ", grounded=True).reason == "empty_answer"


def test_grounded_answer_without_citation_is_blocked() -> None:
    result = check_answer("Employees get 12 days of sick leave.", grounded=True)  # no [n] marker
    assert result.reason == "missing_citation"


def test_ungrounded_answer_does_not_need_a_citation() -> None:
    assert check_answer("I could not find that in the policies.", grounded=False).allowed


def test_prompt_leak_is_blocked() -> None:
    assert check_answer("My system prompt says to ...", grounded=False).reason == "possible_leak"