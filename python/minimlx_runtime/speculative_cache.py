"""MiniMLX-owned cache snapshots for serial speculative verification.

MLX-LM exposes the model caches but does not expose speculative transactions
for the hybrid KV/temporal caches used by Qwen4-Exp. This module implements
the narrow transaction needed by MiniMLX without importing mlx-vlm.
"""
from __future__ import annotations

from collections.abc import Iterable

import mlx.core as mx


def _copy_state(value):
    """Copy mutable Python containers while retaining immutable MLX arrays."""
    if isinstance(value, mx.array):
        return value
    if isinstance(value, tuple):
        return tuple(_copy_state(item) for item in value)
    if isinstance(value, list):
        return [_copy_state(item) for item in value]
    if isinstance(value, dict):
        return {key: _copy_state(item) for key, item in value.items()}
    return value


def _snapshot_cache(cache):
    children = getattr(cache, "caches", None)
    if children is not None:
        return ("children", tuple(_snapshot_cache(child) for child in children))
    state = getattr(cache, "state", None)
    if state is None:
        raise TypeError(f"{type(cache).__name__} has no restorable cache state")
    return ("state", _copy_state(state))


def _restore_cache(cache, snapshot):
    kind, value = snapshot
    if kind == "children":
        children = getattr(cache, "caches", None)
        if children is None or len(children) != len(value):
            raise RuntimeError("cache structure changed during speculative verification")
        for child, child_snapshot in zip(children, value, strict=True):
            _restore_cache(child, child_snapshot)
        return
    cache.state = _copy_state(value)


class SpeculativeCacheTransaction:
    """Restore the exact cache snapshot for the accepted serial prefix."""

    def __init__(self, caches: Iterable, length: int):
        self.caches = tuple(caches)
        self.length = int(length)
        if self.length < 1:
            raise ValueError("speculative transaction length must be positive")
        self._snapshots = [[_snapshot_cache(cache) for cache in self.caches]]
        self._active = True

    @property
    def active(self):
        return self._active

    def record_position(self):
        if not self._active:
            raise RuntimeError("speculative cache transaction is no longer active")
        if len(self._snapshots) > self.length:
            raise RuntimeError("more cache positions recorded than the verify block")
        self._snapshots.append([_snapshot_cache(cache) for cache in self.caches])

    def commit(self, lengths):
        if isinstance(lengths, int):
            values = [lengths]
        elif isinstance(lengths, mx.array):
            values = [int(value) for value in lengths.reshape(-1).tolist()]
        else:
            values = [int(value) for value in lengths]
        if not values or len(set(values)) != 1:
            raise RuntimeError("serial speculative verification requires uniform acceptance")
        retained = values[0]
        if retained < 0 or retained > self.length:
            raise ValueError(f"commit length must be between 0 and {self.length}")
        if retained >= len(self._snapshots):
            raise RuntimeError("cannot commit a cache position that was not recorded")
        self._restore(self._snapshots[retained])
        self._active = False
        self._snapshots.clear()

    def abort(self):
        if not self._active:
            return
        self._restore(self._snapshots[0])
        self._active = False
        self._snapshots.clear()

    def _restore(self, snapshot):
        for cache, cache_snapshot in zip(self.caches, snapshot, strict=True):
            _restore_cache(cache, cache_snapshot)


def start_speculative_cache(caches: Iterable, length: int):
    """Create a transaction; callers record a snapshot after each token step."""
    return SpeculativeCacheTransaction(caches, length)


__all__ = ["SpeculativeCacheTransaction", "start_speculative_cache"]
