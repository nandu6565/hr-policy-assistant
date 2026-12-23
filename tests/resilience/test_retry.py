"""Retry: transient errors are retried with growing delays; other errors and the last failure surface immediately."""
import pytest  # raises assertions and parametrize
from app.resilience.retry import call_with_retry  # function under test


class TransientError(Exception):
    """Stands in for a rate-limit or timeout error from the provider."""


class PermanentError(Exception):
    """Stands in for an error that retrying cannot fix, such as a bad request."""


def test_succeeds_after_transient_failures() -> None:
    calls = {"n": 0}  # counter the closure can update
    delays: list[float] = []  # records every sleep so we can check the backoff

    def flaky() -> str:
        calls["n"] += 1
        if calls["n"] < 3:  # fail the first two attempts
            raise TransientError()
        return "ok"

    result = call_with_retry(
        flaky, retry_on=(TransientError,), attempts=3, sleep=delays.append, rng=lambda: 0.5
    )
    assert result == "ok"
    assert calls["n"] == 3  # the third attempt succeeded
    assert len(delays) == 2  # one sleep before each retry


def test_delays_grow_exponentially_and_are_capped() -> None:
    delays: list[float] = []

    def always_fails() -> str:
        raise TransientError()

    with pytest.raises(TransientError):  # the last failure is re-raised
        call_with_retry(
            always_fails,
            retry_on=(TransientError,),
            attempts=5,
            base_delay=1.0,
            max_delay=3.0,
            sleep=delays.append,
            rng=lambda: 0.5,  # jitter factor becomes exactly 1.0, so the curve is visible
        )
    assert delays == [1.0, 2.0, 3.0, 3.0]  # doubles, then capped at 3


def test_non_transient_error_is_not_retried() -> None:
    calls = {"n": 0}

    def bad_request() -> str:
        calls["n"] += 1
        raise PermanentError()

    with pytest.raises(PermanentError):
        call_with_retry(bad_request, retry_on=(TransientError,), attempts=3, sleep=lambda _: None)
    assert calls["n"] == 1  # called once, never retried


def test_rejects_zero_attempts() -> None:
    with pytest.raises(ValueError):
        call_with_retry(lambda: "x", retry_on=(TransientError,), attempts=0)