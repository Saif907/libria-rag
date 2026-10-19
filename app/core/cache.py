# Cache placeholder.
"""
Thread-safe, in-process TTL cache with composite key generation.
Prevents cross-tenant context leaks and stale book version reuse.
"""

import hashlib
import json
import threading
import time
from typing import Any, NamedTuple


def build_cache_key(
    book_id: str,
    source_version: str,
    query: str,
    allow_personal_context: bool = False,
    allow_web_search: bool = False,
    filters: dict[str, Any] | None = None,
    token_budget: int | None = None,
) -> str:
    """
    Builds an isolated cache key.
    Includes book version, security flags, query hash, and budgets
    so private, budget-mismatched, or stale context is never reused.
    """
    query_hash = hashlib.sha256(query.strip().lower().encode("utf-8")).hexdigest()[:16]
    normalized_filters = json.dumps(filters or {}, sort_keys=True)

    key_payload = (
        f"book={book_id}:v={source_version}:q={query_hash}:"
        f"personal={allow_personal_context}:web={allow_web_search}:"
        f"filters={normalized_filters}:budget={token_budget or 'none'}"
    )
    return hashlib.sha256(key_payload.encode("utf-8")).hexdigest()


class CacheItem(NamedTuple):
    value: Any
    expires_at: float
    last_accessed: float


class InMemoryTTLCache:
    """Thread-safe in-memory cache with TTL and maximum size eviction."""

    def __init__(self, default_ttl_seconds: int = 300, max_size: int = 1000) -> None:
        self._default_ttl = default_ttl_seconds
        self._max_size = max_size
        self._store: dict[str, CacheItem] = {}
        self._lock = threading.Lock()
        self._hits = 0
        self._misses = 0

    def get(self, key: str) -> Any :
        now = time.monotonic()
        with self._lock:
            item = self._store.get(key)
            if item is None:
                self._misses += 1
                return None

            if item.expires_at <= now:
                del self._store[key]
                self._misses += 1
                return None

            # Update access time for LRU tracking
            self._store[key] = CacheItem(
                value=item.value,
                expires_at=item.expires_at,
                last_accessed=now,
            )
            self._hits += 1
            return item.value

    def set(self, key: str, value: Any, ttl_seconds: int | None = None) -> None:
        now = time.monotonic()
        ttl = ttl_seconds if ttl_seconds is not None else self._default_ttl
        expires_at = now + ttl

        with self._lock:
            # Evict expired entries if approaching max size
            if len(self._store) >= self._max_size:
                self._evict_expired_or_lru(now)

            self._store[key] = CacheItem(
                value=value,
                expires_at=expires_at,
                last_accessed=now,
            )

    def delete(self, key: str) -> bool:
        with self._lock:
            return self._store.pop(key, None) is not None

    def clear(self) -> None:
        with self._lock:
            self._store.clear()
            self._hits = 0
            self._misses = 0

    def get_stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "size": len(self._store),
                "max_size": self._max_size,
                "hits": self._hits,
                "misses": self._misses,
            }

    def _evict_expired_or_lru(self, now: float) -> None:
        """Evicts expired items first, then oldest accessed items if still full."""
        expired_keys = [k for k, v in self._store.items() if v.expires_at <= now]
        for k in expired_keys:
            del self._store[k]

        if len(self._store) >= self._max_size:
            sorted_by_lru = sorted(self._store.items(), key=lambda item: item[1].last_accessed)
            items_to_drop = max(1, len(self._store) // 10)
            for k, _ in sorted_by_lru[:items_to_drop]:
                del self._store[k]


# Global in-process cache singleton
cache = InMemoryTTLCache(default_ttl_seconds=300, max_size=1000)
