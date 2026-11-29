"""Session-local token-prefix state for multimodal generation backends."""

from __future__ import annotations

from typing import Any


class SessionPromptCacheState:
    """Keep the last prompt/cache pair and find its common token prefix.

    Generation backends own cache construction, trimming, and validity checks.
    This class only stores the per-session state and reports the shared prefix.
    """

    def __init__(self, shared_cache: Any | None = None) -> None:
        self.cache: list[Any] | None = None
        self.token_ids: list[int] | None = None
        self.semantic_key: str | None = None
        self._cache_semantic_key: str | None = None
        self._shared_cache = shared_cache

    def set_semantic_key(self, semantic_key: str | None) -> None:
        """Prevent token-identical prompts with different media from sharing KV."""
        if self._cache_semantic_key != semantic_key:
            self.cache = None
            self.token_ids = None
            self._cache_semantic_key = semantic_key
        self.semantic_key = semantic_key

    def find_prefix_length(self, new_ids: list[int]) -> int:
        if self.token_ids is not None and self.cache is not None:
            max_len = min(len(self.token_ids), len(new_ids))
            for index in range(max_len):
                if self.token_ids[index] != new_ids[index]:
                    if index:
                        return index
                    break
            else:
                if max_len:
                    return max_len
        if self._shared_cache is not None and self.semantic_key is not None:
            hit = self._shared_cache.lookup(
                new_ids, semantic_key=self.semantic_key
            )
            if hit is not None:
                prefix_length, cache = hit
                self.cache = cache
                self.token_ids = list(new_ids[:prefix_length])
                self._cache_semantic_key = self.semantic_key
                return prefix_length
        return 0

    def update(self, token_ids: list[int], kv_cache: list[Any]) -> None:
        self.token_ids = list(token_ids)
        self.cache = kv_cache
        self._cache_semantic_key = self.semantic_key
        if self._shared_cache is not None and self.semantic_key is not None:
            self._shared_cache.put(
                token_ids, kv_cache, semantic_key=self.semantic_key
            )
