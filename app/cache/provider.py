"""FastAPI dependencies that build the answer cache and the configuration scope its keys are built from."""
from functools import lru_cache  # build the Redis client once per process, not once per request
from typing import Annotated  # Annotated[Type, Depends(...)]: type hint + dependency in one

from fastapi import Depends  # dependency injection for the providers below

from app.cache.client import build_redis_client  # the redis-py client with short timeouts
from app.cache.fingerprint import settings_fingerprint  # settings that change the answer, as one string
from app.cache.index_version import compute_index_version  # hash of the policy documents
from app.cache.null import NullAnswerCache  # used when caching is off in settings
from app.cache.store import AnswerCache, RedisAnswerCache  # the cache interface and its Redis implementation
from app.core import Settings, get_settings  # typed settings and the provider that reads them


@lru_cache(maxsize=1)  # one Redis connection pool for the whole process
def _redis_cache(url: str, ttl_seconds: int) -> AnswerCache:
    """Build the Redis-backed cache from the URL and TTL in settings."""
    return RedisAnswerCache(build_redis_client(url), ttl_seconds)  # wrap the client with the cache logic


def get_answer_cache(settings: Annotated[Settings, Depends(get_settings)]) -> AnswerCache:
    """The cache the route uses: Redis when enabled, otherwise a no-op."""
    if not settings.cache_enabled:  # switched off in settings or the environment
        return NullAnswerCache()  # every request misses and nothing is stored
    return _redis_cache(settings.redis_url, settings.cache_ttl_seconds)  # reused across requests


def get_cache_scope(settings: Annotated[Settings, Depends(get_settings)]) -> str:
    """The part of every cache key that depends on configuration and documents, not on the question."""
    index_version = compute_index_version(str(settings.docs_dir))  # ASSUMPTION: settings.docs_dir
    return settings_fingerprint(settings, index_version)  # model, retrieval settings, and index version