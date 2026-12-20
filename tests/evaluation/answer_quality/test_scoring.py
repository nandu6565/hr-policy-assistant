"""Tests for score summarising. These check the NaN handling that matters most in production."""

# math: used to assert that an all-failed mean is NaN.
import math

# The pure function under test. It needs no judge and no network.
from app.evaluation.answer_quality.scoring import summarise


def test_nan_scores_are_excluded_from_mean_and_counted():
    rows = [{"faithfulness": 1.0}, {"faithfulness": float("nan")}, {"faithfulness": 0.5}]

    means, failures = summarise(rows, ["faithfulness"])

    # The NaN row is excluded: mean of 1.0 and 0.5 is 0.75, not 0.5.
    assert means["faithfulness"] == 0.75
    assert failures["faithfulness"] == 1


def test_all_failed_gives_nan_mean_not_zero():
    means, failures = summarise([{"m": float("nan")}], ["m"])

    # No valid scores: the mean must be NaN, not a misleading 0.0.
    assert math.isnan(means["m"])
    assert failures["m"] == 1


def test_missing_key_counts_as_failure():
    # A metric column that is absent entirely is a failure, not a zero.
    means, failures = summarise([{}], ["m"])

    assert failures["m"] == 1
    assert math.isnan(means["m"])