import pytest

from app.embeddings import cosine_similarity, rank_by_similarity


def test_identical_vectors_score_one():
    assert cosine_similarity([1, 2, 3], [1, 2, 3]) == pytest.approx(1.0)


def test_orthogonal_vectors_score_zero():
    assert cosine_similarity([1, 0], [0, 1]) == pytest.approx(0.0)


def test_opposite_vectors_score_minus_one():
    assert cosine_similarity([1, 1], [-1, -1]) == pytest.approx(-1.0)


def test_scale_does_not_matter():
    assert cosine_similarity([1, 2], [10, 20]) == pytest.approx(1.0)


def test_zero_vector_rejected():
    with pytest.raises(ValueError):
        cosine_similarity([0, 0], [1, 1])


def test_dimension_mismatch_rejected():
    with pytest.raises(ValueError, match="dimension"):
        cosine_similarity([1, 2, 3], [1, 2])


def test_rank_returns_best_first_and_respects_top_k():
    query = [1.0, 0.0]
    candidates = [[0.0, 1.0], [1.0, 0.1], [0.7, 0.7]]
    ranked = rank_by_similarity(query, candidates, top_k=2)
    assert [i for i, _ in ranked] == [1, 2]
    assert ranked[0][1] > ranked[1][1]