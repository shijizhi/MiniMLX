"""MLX-LM Qwen3.5 target facade and cache transaction for MTP rounds."""
from __future__ import annotations

from types import SimpleNamespace
from typing import Any



def _mlx_core():
    """Import MLX only when speculative tensor operations are requested."""
    import mlx.core as mx

    return mx


def _cache_snapshot(cache):
    # Qwen3.5 GDN stores its two temporal arrays in MLX-LM ArraysCache and
    # replaces each slot on every forward. KVCache instead mutates its backing
    # buffers, so only its append cursor is transactional.
    if hasattr(cache, "cache") and isinstance(cache.cache, list):
        return ("arrays", tuple(cache.cache), cache.left_padding, cache.lengths)
    if hasattr(cache, "offset"):
        return ("append", int(cache.offset))
    raise TypeError(f"unsupported Qwen3.5 MTP cache entry: {type(cache).__name__}")


def _restore_cache(cache, snapshot):
    kind, *state = snapshot
    if kind == "arrays":
        cache.cache, cache.left_padding, cache.lengths = list(state[0]), state[1], state[2]
        return
    initial_offset = int(state[0])
    current_offset = int(cache.offset)
    if current_offset < initial_offset:
        raise RuntimeError("Qwen3.5 MTP target cache moved behind its transaction")
    trim = getattr(cache, "trim", None)
    if current_offset > initial_offset and callable(trim):
        trim(current_offset - initial_offset)
    elif current_offset != initial_offset:
        raise RuntimeError(f"{type(cache).__name__} cannot roll back MTP verification")


class Qwen35MLXMTPTransaction:
    """Retain exactly the accepted prefix of a sequential target verification."""

    def __init__(self, caches):
        self.caches = tuple(caches)
        self.snapshots = [tuple(_cache_snapshot(cache) for cache in self.caches)]
        self.active = True

    def record_position(self):
        if not self.active:
            raise RuntimeError("Qwen3.5 MTP cache transaction is closed")
        self.snapshots.append(tuple(_cache_snapshot(cache) for cache in self.caches))

    def commit(self, retained: int):
        if not self.active:
            raise RuntimeError("Qwen3.5 MTP cache transaction is closed")
        retained = int(retained)
        if retained < 0 or retained >= len(self.snapshots):
            raise ValueError("accepted target prefix is outside the verified block")
        for cache, snapshot in zip(self.caches, self.snapshots[retained], strict=True):
            _restore_cache(cache, snapshot)
        self.active = False
        self.snapshots.clear()

    def abort(self):
        if not self.active:
            return
        for cache, snapshot in zip(self.caches, self.snapshots[0], strict=True):
            _restore_cache(cache, snapshot)
        self.active = False
        self.snapshots.clear()


class Qwen35MLXMTPVerifyResult:
    def __init__(self, hidden, target_tokens, transaction):
        self.hidden = hidden
        self.target_tokens = target_tokens
        self.shared_kv_states = {}
        self.rollback_state = transaction

    def commit(self, _model, _caches, accepted, _block_size):
        self.rollback_state.commit(int(accepted) + 1)

    def abort(self):
        self.rollback_state.abort()


class Qwen35MLXMTPTarget:
    """Expose MLX-LM's Qwen3.5 text model through a small MTP target API."""

    def __init__(self, model):
        self.base_model = model
        self._initial_language_model = model.model.language_model
        self.args = model.args.text
        self.tokenizer = None
        self.lm_head = getattr(model, "lm_head", None)

    @property
    def model(self):
        # The image path can install MiniMLX's position-aware facade after the
        # MTP target is constructed. Resolve the active language model lazily
        # so MTP prefill and verify use that facade for MRoPE positions.
        current = self.base_model.model.language_model
        return current if current is not None else self._initial_language_model

    def make_cache(self):
        # MLX-LM exposes Qwen3.5's cache factory on the outer Model. The
        # nested Qwen3_5TextModel (``model.model.language_model``) only runs
        # transformer layers and intentionally has no make_cache method.
        # Keep using the outer factory so cache types/order stay aligned with
        # the installed MLX-LM implementation and its mixed GDN/KV layers.
        return self.base_model.make_cache()

    def _logits(self, hidden):
        if self.lm_head is not None:
            return self.lm_head(hidden)
        return self.model.embed_tokens.as_linear(hidden)

    def speculative_logits_from_hidden(self, hidden):
        return self._logits(hidden)

    def speculative_argmax_from_hidden(self, hidden):
        mx = _mlx_core()
        return mx.argmax(self._logits(hidden), axis=-1)

    def __call__(
        self,
        inputs,
        *,
        cache=None,
        return_hidden=False,
        skip_logits=False,
        input_embeddings=None,
        **kwargs,
    ):
        del kwargs
        hidden = self.model(
            inputs,
            cache=cache,
            input_embeddings=input_embeddings,
        )
        logits = None if skip_logits else self._logits(hidden)
        return SimpleNamespace(
            logits=logits,
            hidden_states=[hidden] if return_hidden else [],
            shared_kv_states={},
            gdn_states=None,
        )

    def speculative_verify_hidden(self, inputs, cache):
        mx = _mlx_core()
        transaction = Qwen35MLXMTPTransaction(cache)
        try:
            hidden_steps = []
            for position in range(inputs.shape[1]):
                output = self(
                    inputs[:, position : position + 1],
                    cache=cache,
                    return_hidden=True,
                    skip_logits=True,
                )
                hidden_steps.append(output.hidden_states[-1])
                transaction.record_position()
            hidden = mx.concatenate(hidden_steps, axis=1)
            target_tokens = self.speculative_argmax_from_hidden(hidden)
            return Qwen35MLXMTPVerifyResult(hidden, target_tokens, transaction)
        except BaseException:
            transaction.abort()
            raise


__all__ = [
    "Qwen35MLXMTPTarget",
    "Qwen35MLXMTPTransaction",
    "Qwen35MLXMTPVerifyResult",
]
