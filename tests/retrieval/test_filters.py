"""Tests for source-filter helpers."""
import pytest   # parametrize

from app.retrieval import build_source_filter, normalize_sources   # functions under test


@pytest.mark.parametrize("sources", [None, [], ["", "  "]])
def test_nothing_to_filter(sources):
    assert normalize_sources(sources) == []
    assert build_source_filter(sources) is None


def test_normalize_trims_dedupes_and_keeps_order():
    assert normalize_sources(["b.md", " a.md ", "b.md"]) == ["b.md", "a.md"]


def test_single_source_uses_equality():
    assert build_source_filter(["leave_policy.md"]) == {"source": "leave_policy.md"}


def test_many_sources_use_in_operator():
    assert build_source_filter(["a.md", " b.md ", "a.md"]) == {"source": {"$in": ["a.md", "b.md"]}}