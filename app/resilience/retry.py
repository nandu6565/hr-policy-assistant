"""Retry with exponential backoff and jitter for transient failures such as rate limits and timeouts."""
import logging  # log each retry so slow requests are explainable
import random  # jitter, so many clients do not retry at the same instant
import time  # real sleeping between attempts
from collections.abc import Callable  # type of the wrapped call and the injectable helpers
from typing import TypeVar  # generic return type of the wrapped call

T = TypeVar("T")  # whatever the wrapped call returns
logger = logging.getLogger(__name__)  # logger named "app.resilience.retry"


def call_with_retry(
    fn: Callable[[], T],  # zero-argument call to retry
    *,  # everything after this must be passed by name
    retry_on: tuple[type[BaseException], ...],  # only these exceptions are retried
    attempts: int = 3,  # total tries, including the first
    base_delay: float = 0.5,  # seconds before the first retry; doubles each time
    max_delay: float = 4.0,  # cap so one request cannot stall for long
    sleep: Callable[[float], None] = time.sleep,  # injectable so tests do not wait
    rng: Callable[[], float] = random.random,  # injectable for deterministic jitter in tests
) -> T:
    """Call fn, retrying transient failures. The last failure is re-raised for the caller to handle."""
    if attempts < 1:  # zero attempts would never call fn
        raise ValueError("attempts must be at least 1")
    for attempt in range(1, attempts + 1):  # attempt numbers start at 1 for readable logs
        try:
            return fn()  # success returns immediately
        except retry_on as exc:  # only the listed transient errors reach this branch
            if attempt == attempts:  # out of attempts: re-raise so the caller can fall back
                raise
            delay = min(max_delay, base_delay * (2 ** (attempt - 1)))  # exponential growth, capped
            delay = delay * (0.5 + rng())  # jitter: between 50% and 150% of the delay
            logger.warning(  # log the error class, not its message, which may contain user text
                "Retry | attempt=%d/%d delay=%.2fs error=%s",
                attempt,
                attempts,
                delay,
                type(exc).__name__,
            )
            sleep(delay)  # wait before the next attempt
    raise RuntimeError("unreachable")  # the loop always returns or raises; this satisfies the type checker