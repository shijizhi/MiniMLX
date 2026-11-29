"""Small model-local LRU for projected vision features."""
from __future__ import annotations

import hashlib
from collections import OrderedDict
from pathlib import Path
from typing import Any


class VisionFeatureCache:
    """Cache vision-tower outputs by stable source identity.

    The cache is deliberately count-bounded, matching the existing Qwen3.5
    setting. It is cleared with the model adapter lifecycle.
    """

    def __init__(self, max_size: int = 20) -> None:
        self.max_size = max(0, int(max_size))
        self._cache: OrderedDict[str, Any] = OrderedDict()
        self._hits = 0
        self._misses = 0
        self._stores = 0

    @classmethod
    def _key(cls, source: Any) -> str:
        if isinstance(source, (list, tuple)):
            parts = [cls._key(item) for item in source]
            return "list:" + hashlib.sha256("\0".join(parts).encode()).hexdigest()
        if isinstance(source, Path):
            source = str(source)
        if isinstance(source, str):
            return "source:" + source
        tobytes = getattr(source, "tobytes", None)
        if callable(tobytes):
            return "content:" + hashlib.sha256(tobytes()).hexdigest()
        return f"object:{type(source).__qualname__}:{id(source)}"

    def get(self, source: Any) -> Any | None:
        key = self._key(source)
        value = self._cache.get(key)
        if value is not None:
            self._hits += 1
            self._cache.move_to_end(key)
        else:
            self._misses += 1
        return value

    def put(self, source: Any, features: Any) -> None:
        if self.max_size <= 0:
            return
        key = self._key(source)
        self._cache[key] = features
        self._cache.move_to_end(key)
        self._stores += 1
        while len(self._cache) > self.max_size:
            self._cache.popitem(last=False)

    def clear(self) -> None:
        self._cache.clear()
        self._hits = 0
        self._misses = 0
        self._stores = 0

    def metrics(self) -> dict[str, int]:
        return {
            "hits": self._hits,
            "misses": self._misses,
            "stores": self._stores,
            "entries": len(self._cache),
        }

    def __len__(self) -> int:
        return len(self._cache)
