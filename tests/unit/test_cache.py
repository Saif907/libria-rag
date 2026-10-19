"""
Unit tests for the thread-safe in-process TTL cache.
Verifies security key isolation, hit/miss tracking, TTL expiration, and LRU eviction.
"""

import time
from app.core.cache import InMemoryTTLCache, build_cache_key


def test_build_cache_key_isolation():
    """Verifies that security flags, book versions, and budgets alter the cache key."""
    base_key = build_cache_key(
        book_id="deep_work",
        source_version="v1",
        query="How to focus?",
        allow_personal_context=False,
        token_budget=2500,
    )

    # 1. Security isolation: Personal context flag must produce a distinct key
    personal_key = build_cache_key(
        book_id="deep_work",
        source_version="v1",
        query="How to focus?",
        allow_personal_context=True,
        token_budget=2500,
    )
    assert base_key != personal_key

    # 2. Book version invalidation: Different version must produce a distinct key
    version2_key = build_cache_key(
        book_id="deep_work",
        source_version="v2",
        query="How to focus?",
        allow_personal_context=False,
        token_budget=2500,
    )
    assert base_key != version2_key

    # 3. Budget mismatch: Different token budget must produce a distinct key
    budget_key = build_cache_key(
        book_id="deep_work",
        source_version="v1",
        query="How to focus?",
        allow_personal_context=False,
        token_budget=4000,
    )
    assert base_key != budget_key


def test_cache_get_set_hit_miss():
    """Verifies basic set, get, hit count, and miss count operations."""
    cache = InMemoryTTLCache(default_ttl_seconds=60, max_size=10)

    # Initial miss
    assert cache.get("key1") is None
    stats = cache.get_stats()
    assert stats["misses"] == 1
    assert stats["hits"] == 0

    # Set and hit
    cache.set("key1", {"chunks": ["chunk1", "chunk2"]})
    retrieved = cache.get("key1")
    assert retrieved == {"chunks": ["chunk1", "chunk2"]}

    stats = cache.get_stats()
    assert stats["hits"] == 1
    assert stats["size"] == 1


def test_cache_ttl_expiration():
    """Verifies that items automatically expire after their TTL duration."""
    cache = InMemoryTTLCache(default_ttl_seconds=60, max_size=10)

    # Set item with short 0.05 second TTL
    cache.set("temp_key", "temp_value", ttl_seconds=0.05)
    assert cache.get("temp_key") == "temp_value"

    # Wait for TTL to expire
    time.sleep(0.08)

    # Item should be expired and return None
    assert cache.get("temp_key") is None


def test_cache_lru_eviction():
    """Verifies that capacity limits trigger LRU eviction when cache exceeds max_size."""
    cache = InMemoryTTLCache(default_ttl_seconds=60, max_size=3)

    cache.set("k1", "val1")
    cache.set("k2", "val2")
    cache.set("k3", "val3")
    assert cache.get_stats()["size"] == 3

    # Touch k2 and k3 so k1 is the least recently accessed
    cache.get("k2")
    cache.get("k3")

    # Adding 4th item should trigger eviction
    cache.set("k4", "val4")

    # Eviction caps size
    assert cache.get_stats()["size"] <= 3
    # k4 should exist
    assert cache.get("k4") == "val4"


def test_cache_delete_and_clear():
    """Verifies deletion and full clearing of the cache."""
    cache = InMemoryTTLCache(default_ttl_seconds=60, max_size=10)

    cache.set("a", 1)
    cache.set("b", 2)
    assert cache.delete("a") is True
    assert cache.get("a") is None

    cache.clear()
    assert cache.get_stats()["size"] == 0
    assert cache.get_stats()["hits"] == 0
