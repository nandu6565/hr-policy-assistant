"""Tests for the metric functions, with hand-worked values (no models, no files)."""
import math                                              # log2 for the expected nDCG values

import pytest                                            # approx() and raises()

from app.evaluation.metrics import distinct_sections, ndcg_at_k, recall_at_k, reciprocal_rank   # code under test
from app.retrieval.schemas import RetrievedChunk         # chunk type for the section test


def chunk(cid: str, section: str) -> RetrievedChunk:
    """Build a chunk with only the fields the metrics read."""
    return RetrievedChunk(chunk_id=cid, text="t", source="s.md", title="T",
                          section=section, score=0.5, found_by=("hybrid",))


def test_recall_rises_only_when_the_section_appears():
    ranked = ["a", "b", "c"]
    assert recall_at_k(ranked, {"c"}, k=1) == 0.0       # "c" is third, outside the top 1
    assert recall_at_k(ranked, {"c"}, k=3) == 1.0       # inside the top 3


def test_recall_is_the_fraction_of_correct_sections_found():
    assert recall_at_k(["a", "b", "c"], {"a", "c"}, k=1) == pytest.approx(0.5)   # only "a" is in the top 1


def test_reciprocal_rank_uses_the_first_hit():
    assert reciprocal_rank(["a", "b", "c"], {"c"}) == pytest.approx(1 / 3)


def test_reciprocal_rank_is_zero_when_nothing_is_found():
    assert reciprocal_rank(["a", "b"], {"z"}) == 0.0


def test_ndcg_discounts_later_hits():
    # One correct section at rank 2: DCG = 1/log2(3), and the ideal is 1/log2(2) = 1.
    assert ndcg_at_k(["a", "c", "b"], {"c"}, k=3) == pytest.approx(1 / math.log2(3))


def test_ndcg_is_one_for_a_perfect_ranking():
    assert ndcg_at_k(["a", "c", "b"], {"a", "c"}, k=2) == pytest.approx(1.0)


def test_ndcg_with_two_relevant_sections_and_one_gap():
    # "a" at rank 1 and "c" at rank 3, with "b" in between.
    dcg = 1 + 1 / math.log2(4)
    ideal = 1 + 1 / math.log2(3)
    assert ndcg_at_k(["a", "b", "c"], {"a", "c"}, k=3) == pytest.approx(dcg / ideal)


def test_distinct_sections_keeps_first_occurrence_and_normalises():
    chunks = [chunk("1", "Sick Leave"), chunk("2", "sick leave "), chunk("3", "Hotels"), chunk("4", "")]
    assert distinct_sections(chunks) == ["sick leave", "hotels"]


def test_empty_relevant_set_is_rejected():
    with pytest.raises(ValueError):
        reciprocal_rank(["a"], set())                    # out-of-scope questions must be excluded earlier


def test_invalid_k_is_rejected():
    with pytest.raises(ValueError):
        recall_at_k(["a"], {"a"}, k=0)