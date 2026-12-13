"""Tests for the context budget."""
import pytest   # pytest.raises() to check invalid budgets are rejected

from app.rag.context import select_within_budget   # function under test
from tests.rag.conftest import make_chunk          # helper to build chunks of exact sizes

# Chunks of exactly 100 characters make the arithmetic obvious.
A = make_chunk(1, "a" * 100, "A")
B = make_chunk(2, "b" * 100, "B")
C = make_chunk(3, "c" * 100, "C")


def test_all_chunks_kept_when_within_budget():
    assert select_within_budget([A, B, C], max_chars=1000) == [A, B, C]


def test_stops_at_first_chunk_that_does_not_fit():
    # 250 fits A+B (200) but not A+B+C (300).
    assert select_within_budget([A, B, C], max_chars=250) == [A, B]


def test_first_chunk_always_kept_even_if_too_long():
    # Protects against a false "not found" when the best chunk is long.
    assert select_within_budget([A, B], max_chars=10) == [A]


def test_empty_input_gives_empty_output():
    assert select_within_budget([], max_chars=100) == []


def test_invalid_budget_rejected():
    with pytest.raises(ValueError):
        select_within_budget([A], max_chars=0)