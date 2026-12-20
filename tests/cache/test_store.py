"""Tests for the Redis answer cache, run against fakeredis so no server is needed."""

# fakeredis: an in-memory implementation of the Redis protocol for tests.
import fakeredis
# pytest: test runner and the raises helper.
import pytest
# redis: used to raise the same exception type the real client would raise.
import redis

# The class under test. It is defined in app/cache/store.py, not in this file.
from app.cache.store import RedisAnswerCache


def make_cache(ttl: int = 60) -> tuple[fakeredis.FakeRedis, RedisAnswerCache]:
    """Return the fake client and a cache built on it, so tests can inspect Redis directly."""
    client = fakeredis.FakeRedis(decode_responses=True)
    return client, RedisAnswerCache(client, ttl_seconds=ttl)


class _BrokenClient:
    """A client whose every call fails the way a dead Redis would.

    The parameter names match redis-py, so this satisfies the KeyValueClient Protocol.
    """

    def get(self, name: str) -> None:
        raise redis.ConnectionError("redis is down")

    def set(self, name: str, value: str, ex: int | None = None) -> None:
        raise redis.ConnectionError("redis is down")


def test_round_trip_returns_the_stored_value() -> None:
    _, cache = make_cache()
    cache.set("k", {"answer": "12 days", "grounded": True})

    assert cache.get("k") == {"answer": "12 days", "grounded": True}


def test_missing_key_is_a_miss() -> None:
    _, cache = make_cache()

    assert cache.get("nope") is None


def test_entries_expire_after_the_ttl() -> None:
    client, cache = make_cache(ttl=120)
    cache.set("k", {"x": 1})

    remaining = client.ttl("k")
    # redis-py types ttl() loosely, so narrow to int before comparing.
    assert isinstance(remaining, int)
    # Remaining lifetime in seconds must be positive and no more than the TTL (120).
    assert 0 < remaining <= 120


def test_corrupt_entry_is_ignored() -> None:
    client, cache = make_cache()
    # Write something that isn't JSON directly into Redis.
    client.set("k", "not json")

    assert cache.get("k") is None


def test_non_object_entry_is_ignored() -> None:
    client, cache = make_cache()
    # Valid JSON, but not an object, so it cannot be a cached answer.
    client.set("k", "[1, 2, 3]")

    assert cache.get("k") is None


def test_redis_outage_is_a_miss_not_an_error() -> None:
    cache = RedisAnswerCache(_BrokenClient(), ttl_seconds=60)

    # Neither call may raise: a Redis outage must never fail a chat request.
    assert cache.get("k") is None
    cache.set("k", {"x": 1})


def test_non_positive_ttl_is_rejected() -> None:
    with pytest.raises(ValueError):
        RedisAnswerCache(_BrokenClient(), ttl_seconds=0)