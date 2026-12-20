"""Tests for cache keys. They guard against stale answers and needless cache misses."""

# The key functions under test.
from app.cache.keys import answer_cache_key, config_fingerprint


def test_case_and_spacing_do_not_change_the_key():
    # Trivially different phrasings should share one cache entry.
    first = answer_cache_key("How many  sick days?", "fp")
    second = answer_cache_key("  how many sick days? ", "fp")

    assert first == second


def test_punctuation_changes_the_key():
    # A question mark can change meaning, so it must not be normalised away.
    assert answer_cache_key("sick leave?", "fp") != answer_cache_key("sick leave", "fp")


def test_different_configuration_gives_different_key():
    # The same question under another configuration must not reuse the cached answer.
    assert answer_cache_key("q", "fp1") != answer_cache_key("q", "fp2")


def test_fingerprint_ignores_insertion_order():
    # Building the same settings in a different order must give the same fingerprint.
    assert config_fingerprint({"a": 1, "b": 2}) == config_fingerprint({"b": 2, "a": 1})


def test_key_is_versioned_and_namespaced():
    # The prefix and version let future changes ignore old entries cleanly.
    assert answer_cache_key("q", "fp").startswith("rag:answer:v1:")