"""Response caching with in-memory LRU + optional Redis backend.

Selected via environment variable ``ACM_ICL_CACHE_BACKEND``:
  * ``memory`` (default) — ``functools.lru_cache``-style LRU in-process.
  * ``redis`` — persistent distributed cache via ``redis-py``.

The cache key is a SHA-256 digest of ``(role, prompt, max_tokens, temperature)``
so identical requests under the same decoding params return the same answer
without re-running vLLM.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections import OrderedDict
from typing import Protocol


class CacheBackend(Protocol):
    def get(self, key: str) -> str | None: ...
    def set(self, key: str, value: str) -> None: ...
    @property
    def backend_name(self) -> str: ...


def make_key(role: str | None, prompt: str, max_tokens: int, temperature: float) -> str:
    payload = json.dumps(
        {"role": role or "", "prompt": prompt, "mt": max_tokens, "t": temperature},
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode()).hexdigest()


class LRUMemoryCache:
    """Bounded in-process LRU cache. Thread-safe enough for single-worker uvicorn."""

    def __init__(self, capacity: int = 2048):
        self.capacity = capacity
        self._store: OrderedDict[str, str] = OrderedDict()

    def get(self, key: str) -> str | None:
        if key not in self._store:
            return None
        self._store.move_to_end(key)
        return self._store[key]

    def set(self, key: str, value: str) -> None:
        if key in self._store:
            self._store.move_to_end(key)
        self._store[key] = value
        if len(self._store) > self.capacity:
            self._store.popitem(last=False)

    @property
    def backend_name(self) -> str:
        return "memory"


class RedisCache:
    """Distributed Redis-backed cache. Lazy-imports redis so the module
    is safe to import without redis-py installed."""

    def __init__(self, url: str, ttl_seconds: int = 3600):
        try:
            import redis  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "redis backend requested but redis-py is not installed. "
                "Install with: pip install redis"
            ) from exc
        self._client = redis.Redis.from_url(url, decode_responses=True)
        self._ttl = ttl_seconds

    def get(self, key: str) -> str | None:
        return self._client.get(key)

    def set(self, key: str, value: str) -> None:
        self._client.set(key, value, ex=self._ttl)

    @property
    def backend_name(self) -> str:
        return "redis"


def build_cache_from_env() -> CacheBackend:
    backend = os.getenv("ACM_ICL_CACHE_BACKEND", "memory").lower()
    if backend == "redis":
        url = os.getenv("ACM_ICL_REDIS_URL", "redis://localhost:6379/0")
        ttl = int(os.getenv("ACM_ICL_REDIS_TTL", "3600"))
        return RedisCache(url, ttl_seconds=ttl)
    capacity = int(os.getenv("ACM_ICL_LRU_CAPACITY", "2048"))
    return LRUMemoryCache(capacity=capacity)
