"""Bounded, model-local prefix cache for inference-only reuse."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any, Sequence

import mlx.core as mx


def make_model_cache(model: Any) -> list[Any]:
    """Use MLX-LM's public cache factory, including its default KVCache path."""
    if hasattr(model, "make_cache"):
        return model.make_cache()
    from mlx_lm.models.cache import make_prompt_cache

    return make_prompt_cache(model)


def clone_cache(model: Any, source: Sequence[Any]) -> list[Any]:
    """Clone MLX-LM cache state, including nested/composite cache metadata."""
    target = make_model_cache(model)

    def clone_state(value: Any) -> Any:
        if isinstance(value, mx.array):
            return mx.array(value)
        if isinstance(value, tuple):
            return tuple(clone_state(item) for item in value)
        if isinstance(value, list):
            return [clone_state(item) for item in value]
        if isinstance(value, dict):
            return {key: clone_state(item) for key, item in value.items()}
        return value

    for dst, src in zip(target, source, strict=True):
        # MLX-LM exposes the complete restorable cache representation through
        # `state`. This matters for CacheList, whose nested entries include
        # state tuples and class names, and ArraysCache, whose state contains
        # a list of optional tensors plus length metadata.
        dst.state = clone_state(src.state)
    return target


@dataclass
class _Entry:
    tokens: tuple[int, ...]
    semantic_key: str | None
    cache: list[Any]
    nbytes: int


class PrefixCache:
    """Small exact-token prefix cache with longest-prefix lookup.

    Entries own immutable snapshots. A clone is returned to every caller so
    generation cannot mutate the stored state. Entries use longest-prefix
    lookup and least-recently-used eviction under a byte limit. Lookup is
    process-local and linear in entry count; persistence, trie indexing, and
    storage tiers remain separate work.
    """

    def __init__(self, model: Any, max_bytes: int) -> None:
        self.model = model
        self.max_bytes = max(0, max_bytes)
        self._entries: list[_Entry] = []
        self._bytes = 0
        self._lock = threading.RLock()
        self.hits = 0
        self.misses = 0
        self.stores = 0

    @staticmethod
    def _cache_nbytes(cache: Sequence[Any]) -> int:
        return sum(int(getattr(item, "nbytes", 0)) for item in cache)

    def lookup(
        self,
        tokens: Sequence[int],
        *,
        semantic_key: str | None = None,
    ) -> tuple[int, list[Any]] | None:
        token_tuple = tuple(int(token) for token in tokens)
        with self._lock:
            candidates = [
                entry
                for entry in self._entries
                if entry.semantic_key == semantic_key
                and len(entry.tokens) < len(token_tuple)
                and token_tuple[: len(entry.tokens)] == entry.tokens
            ]
            if not candidates:
                self.misses += 1
                return None
            entry = max(candidates, key=lambda item: len(item.tokens))
            # Keep most recently used snapshots at the end of the LRU list.
            self._entries = [candidate for candidate in self._entries if candidate is not entry]
            self._entries.append(entry)
            self.hits += 1
            return len(entry.tokens), clone_cache(self.model, entry.cache)

    def put(
        self,
        tokens: Sequence[int],
        cache: Sequence[Any],
        *,
        semantic_key: str | None = None,
    ) -> None:
        if self.max_bytes <= 0:
            return
        token_tuple = tuple(int(token) for token in tokens)
        snapshot = clone_cache(self.model, cache)
        nbytes = self._cache_nbytes(snapshot)
        if nbytes > self.max_bytes:
            return
        with self._lock:
            replaced_bytes = sum(
                entry.nbytes
                for entry in self._entries
                if (entry.tokens, entry.semantic_key) == (token_tuple, semantic_key)
            )
            retained = [
                entry
                for entry in self._entries
                if (entry.tokens, entry.semantic_key) != (token_tuple, semantic_key)
            ]
            self._bytes -= replaced_bytes
            self._entries = retained
            self._entries.append(_Entry(token_tuple, semantic_key, snapshot, nbytes))
            self._bytes += nbytes
            self.stores += 1
            while self._bytes > self.max_bytes and self._entries:
                evicted = self._entries.pop(0)
                self._bytes -= evicted.nbytes

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._bytes = 0

    @property
    def bytes(self) -> int:
        with self._lock:
            return self._bytes

    def stats(self) -> tuple[int, int, int, int]:
        with self._lock:
            return self.hits, self.misses, self.stores, self._bytes
