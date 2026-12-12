import pytest

from app.retrieval import build_source_filter


@pytest.mark.parametrize("sources", [None, [], ["", "  "]])
def test_no_sources_means_no_filter(sources):
    assert build_source_filter(sources) is None


def test_single_source_uses_equality():
    assert build_source_filter(["leave_policy.md"]) == {"source": "leave_policy.md"}


def test_many_sources_use_in_operator_and_dedupe():
    assert build_source_filter(["a.md", " b.md ", "a.md"]) == {"source": {"$in": ["a.md", "b.md"]}}