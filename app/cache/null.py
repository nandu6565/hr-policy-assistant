"""No-op cache, used when caching is switched off in settings."""
from typing import Any  # the stored value is a plain dict


class NullAnswerCache:
    """Same interface as the Redis cache, but it stores nothing, so every request misses."""

    def get(self, key: str) -> dict[str, Any] | None:
        """Always a miss."""
        return None  # the route then runs the pipeline

    def set(self, key: str, value: dict[str, Any]) -> None:
        """Accept the write and drop it."""
        return None  # nothing is stored