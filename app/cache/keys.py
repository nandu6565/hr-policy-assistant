"""Deterministic cache keys for RAG answers."""

# hashlib: SHA-256 turns a long fingerprint plus question into a fixed-length key.
import hashlib
# Mapping: type hint for the configuration dict passed to config_fingerprint.
from collections.abc import Mapping

# Bump this when the cached value's shape changes, so old entries are ignored rather than misread.
CACHE_VERSION = "v1"
# Namespace prefix so these keys can't collide with other data in the same Redis database.
KEY_PREFIX = "rag:answer"


def normalise_question(question: str) -> str:
    """Lower-case and collapse whitespace so trivially different phrasings share one entry."""
    # split() with no arguments splits on any run of whitespace and drops empty parts.
    return " ".join(question.lower().split())


def config_fingerprint(values: Mapping[str, object]) -> str:
    """Turn every setting that changes the answer into one stable string."""
    # sorted() makes the result independent of the order the dict was built in.
    return "|".join(f"{key}={values[key]}" for key in sorted(values))


def answer_cache_key(question: str, fingerprint: str) -> str:
    """Build a key from the configuration that produced the answer and the normalised question."""
    # Fingerprint first, so the two inputs can't run together into an ambiguous string.
    raw = f"{fingerprint}\n{normalise_question(question)}"
    # A fixed-length digest keeps keys short and avoids surprises with long keys.
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    return f"{KEY_PREFIX}:{CACHE_VERSION}:{digest}"