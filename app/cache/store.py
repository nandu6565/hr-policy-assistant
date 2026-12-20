"""Answer cache with a Redis backend. A cache failure is treated as a miss and never fails a request."""

# json: encodes cached answers as text and decodes them on the way out.
import json
# logging: records cache failures so an outage is visible without breaking requests.
import logging
# Any: type of the cached dict values. Protocol: lets tests and other backends stand in for Redis.
from typing import Any, Protocol

# redis: the client library. RedisError is the base class for connection and command failures.
import redis

# Module logger. Its name appears in every log line, so cache messages are easy to filter.
logger = logging.getLogger(__name__)


class KeyValueClient(Protocol):
    """The two Redis calls the cache makes. redis.Redis satisfies this, and so can a test double.

    The parameter names match redis-py, because a Protocol match checks names as well as types.
    """

    def get(self, name: str) -> Any:
        """Return the stored value for name, or None if the key is missing."""
        ...

    def set(self, name: str, value: str, ex: int | None = None) -> Any:
        """Store value under name, optionally expiring after ex seconds."""
        ...


class AnswerCache(Protocol):
    """What the chat route needs from a cache. Any object with these two methods works."""

    def get(self, key: str) -> dict[str, Any] | None:
        """Return the cached value, or None on a miss."""
        ...

    def set(self, key: str, value: dict[str, Any]) -> None:
        """Store a value under the key."""
        ...


class RedisAnswerCache:
    """Redis-backed cache. Redis errors are logged and swallowed."""

    def __init__(self, client: KeyValueClient, ttl_seconds: int) -> None:
        # A TTL below 1 would make Redis reject the write or expire the entry at once.
        if ttl_seconds < 1:
            raise ValueError("ttl_seconds must be at least 1")
        self._client = client
        self._ttl = ttl_seconds

    def get(self, key: str) -> dict[str, Any] | None:
        """Fetch and decode one entry. Any failure returns None."""
        try:
            raw = self._client.get(key)
        except redis.RedisError:
            # Redis is unreachable or timed out. Serve the request without the cache.
            logger.warning("Answer cache read failed; treating as a miss", exc_info=True)
            return None

        # A miss comes back as None. Anything that isn't text or bytes is unexpected and is ignored.
        # The isinstance check also narrows the type, so json.loads receives a str or bytes.
        if not isinstance(raw, (str, bytes)):
            return None

        try:
            decoded = json.loads(raw)
        except json.JSONDecodeError:
            # A corrupt entry is ignored. It is overwritten on the next successful answer.
            logger.warning("Corrupt answer cache entry ignored", exc_info=True)
            return None

        # Only a JSON object is a valid cached answer. A list, number or string means a foreign or corrupt entry.
        if not isinstance(decoded, dict):
            logger.warning("Answer cache entry is not a JSON object; ignored")
            return None

        return decoded

    def set(self, key: str, value: dict[str, Any]) -> None:
        """Store one entry with an expiry. A failed write is logged, and the answer is still returned."""
        try:
            # ex= sets the expiry in seconds, so entries age out without a cleanup job.
            self._client.set(key, json.dumps(value), ex=self._ttl)
        except redis.RedisError:
            logger.warning("Answer cache write failed; continuing without caching", exc_info=True)