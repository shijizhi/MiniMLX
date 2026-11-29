"""Qwen4-Exp MRoPE facade over the locked MLX-LM target.

The upstream MLX-LM target owns the model weights and hybrid KV/linear caches.
MiniMLX supplies the missing three-axis position input and position-aware QSA
selection required by multimodal prompts.
"""

from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.layers.attention import scaled_dot_product_attention
from mlx_lm.models.cache import ArraysCache, CacheList

from .qwen4_mrope import validate_qwen4_mrope_shape
from .qwen35_mrope_runtime import apply_qwen35_mrope


@dataclass(frozen=True)
class _PositionCall:
    position_ids: Any
    multimodal: bool


_ACTIVE_POSITION_CALL: ContextVar[_PositionCall | None] = ContextVar(
    "minimlx_qwen4_position_call", default=None
)


class Qwen4MRoPEAttention(nn.Module):
    """Use loaded MLX-LM Qwen4 weights with caller-provided three-axis RoPE."""

    def __init__(self, upstream: nn.Module, text_args: Any):
        super().__init__()
        self.upstream = upstream
        self.rotary_dim = int(upstream.head_dim * text_args.partial_rotary_factor)
        self.rope_theta = float(text_args.rope_theta)
        self.mrope_section = tuple(text_args.rope_parameters["mrope_section"])
        # MLX-LM's QSAIndexer also derives this from args.head_dim, not its
        # larger indexer.head_dim. This keeps QSA's rotary width aligned with
        # the configured MRoPE sections (e.g. 64 for a 256-dim head at 0.25).
        self.index_rotary_dim = int(
            text_args.head_dim * text_args.partial_rotary_factor
        )

    def __call__(self, x, mask=None, cache=None):
        position_call = _ACTIVE_POSITION_CALL.get()
        if position_call is None:
            if cache is not None and isinstance(cache[1], CacheList):
                cache = CacheList(cache[0], cache[1][0])
            return self.upstream(x, mask=mask, cache=cache)

        source = self.upstream
        batch, length, _ = x.shape
        kv_cache, index_cache = (
            (cache[0], cache[1]) if cache is not None else (None, None)
        )
        if position_call.multimodal:
            sparse = _position_aware_qsa_mask(
                source.indexer,
                x,
                index_cache,
                position_call.position_ids,
                rotary_dim=self.index_rotary_dim,
                rope_theta=self.rope_theta,
                mrope_section=self.mrope_section,
            )
        else:
            # Position-aware models use a nested, stock MLX-LM CacheList for
            # the indexer's KV state and position sidecar. Ordinary text keeps
            # the upstream indexer unchanged.
            if index_cache is not None and isinstance(index_cache, CacheList):
                index_cache = index_cache[0]
            sparse = source.indexer(x, index_cache)
        if sparse is not None:
            mask = sparse

        q_projection = source.q_proj(x)
        queries, gate = mx.split(
            q_projection.reshape(batch, length, source.n_heads, -1), 2, axis=-1
        )
        gate = gate.reshape(batch, length, -1)
        keys = source.k_proj(x)
        values = source.v_proj(x)
        queries = source.q_norm(queries).transpose(0, 2, 1, 3)
        keys = source.k_norm(
            keys.reshape(batch, length, source.n_kv_heads, -1)
        ).transpose(0, 2, 1, 3)
        values = values.reshape(
            batch, length, source.n_kv_heads, -1
        ).transpose(0, 2, 1, 3)
        queries, keys = apply_qwen35_mrope(
            queries,
            keys,
            position_call.position_ids,
            rotary_dim=self.rotary_dim,
            rope_theta=self.rope_theta,
            mrope_section=self.mrope_section,
        )
        if kv_cache is not None:
            keys, values = kv_cache.update_and_fetch(keys, values)
        output = scaled_dot_product_attention(
            queries,
            keys,
            values,
            cache=kv_cache,
            scale=source.scale,
            mask=mask,
        )
        output = output.transpose(0, 2, 1, 3).reshape(batch, length, -1)
        return source.o_proj(output * mx.sigmoid(gate))


def _position_aware_qsa_mask(
    indexer,
    hidden_states,
    cache,
    position_ids,
    *,
    rotary_dim: int,
    rope_theta: float,
    mrope_section: tuple[int, int, int],
):
    """Run MLX-LM QSA projections with Qwen4's three-axis RoPE positions.

    ``cache`` is a stock MLX-LM CacheList containing the raw index KV cache and
    an ArraysCache position sidecar. Both states therefore participate in
    normal MLX-LM serialization and MiniMLX speculative rollback.
    """
    batch, seq_len, _ = hidden_states.shape
    if cache is None:
        index_cache = position_cache = None
    elif isinstance(cache, CacheList) and len(cache.caches) == 3:
        index_cache, position_cache, block_cache = cache[0], cache[1], cache[2]
    else:
        raise TypeError("Qwen4 multimodal QSA requires its position-aware cache")
    if cache is None:
        block_cache = None

    if position_ids.ndim == 2:
        position_ids = mx.broadcast_to(position_ids[None], (3, *position_ids.shape))
    validate_qwen4_mrope_shape(position_ids.shape, batch, seq_len)

    qk = indexer.index_qk_proj(hidden_states)
    split = indexer.n_heads * indexer.head_dim
    query = qk[..., :split].reshape(
        batch, seq_len, indexer.n_heads, indexer.head_dim
    )
    raw_keys = qk[..., split:].reshape(batch, seq_len, indexer.head_dim)
    query = indexer.q_layernorm(query).transpose(0, 2, 1, 3)

    if index_cache is not None:
        raw_keys, _ = index_cache.update_and_fetch(
            raw_keys[:, None], mx.zeros_like(raw_keys[:, None])
        )
        # MLX-LM's standard QSA index cache does not use values. Keep its normal
        # zero-value invariant while the position sidecar is stored separately.
        index_cache.values = mx.zeros_like(index_cache.keys)
        raw_keys = raw_keys[:, 0]
    if position_cache is not None:
        previous_positions = position_cache[0]
        full_positions = (
            position_ids
            if previous_positions is None
            else mx.concatenate((previous_positions, position_ids), axis=2)
        )
        position_cache[0] = full_positions
    else:
        full_positions = position_ids

    key_len = raw_keys.shape[1]
    if key_len <= indexer.token_budget:
        return None

    ratio = indexer.compress_ratio
    complete_blocks = key_len // ratio
    if seq_len == 1 and complete_blocks <= indexer.block_topk:
        return None
    cached_blocks = block_cache[0] if block_cache is not None else None
    can_reuse = (
        cached_blocks is not None
        and cached_blocks.ndim == 4
        and cached_blocks.shape[0] == batch
        and cached_blocks.shape[1] == 1
        and cached_blocks.shape[-1] == indexer.head_dim
        and cached_blocks.shape[2] <= complete_blocks
    )
    first_new_block = cached_blocks.shape[2] if can_reuse else 0
    if complete_blocks > first_new_block:
        first_new_token = first_new_block * ratio
        complete_key_len = complete_blocks * ratio
        new_blocks = raw_keys[:, first_new_token:complete_key_len].reshape(
            batch,
            complete_blocks - first_new_block,
            ratio,
            indexer.head_dim,
        )
        new_blocks = new_blocks.astype(mx.float32).mean(axis=2).astype(raw_keys.dtype)
        new_blocks = indexer.k_layernorm(new_blocks)
        block_positions = full_positions[
            :, :, first_new_block * ratio:complete_key_len:ratio
        ]
        new_blocks, _ = apply_qwen35_mrope(
            new_blocks[:, None],
            new_blocks[:, None],
            block_positions,
            rotary_dim=rotary_dim,
            rope_theta=rope_theta,
            mrope_section=mrope_section,
        )
        pooled = (
            mx.concatenate((cached_blocks, new_blocks), axis=2)
            if can_reuse
            else new_blocks
        )
    elif can_reuse:
        pooled = cached_blocks
    else:
        pooled = mx.zeros(
            (batch, 1, 0, indexer.head_dim), dtype=raw_keys.dtype
        )
    if block_cache is not None:
        block_cache[0] = pooled
    query, _ = apply_qwen35_mrope(
        query,
        query,
        position_ids,
        rotary_dim=rotary_dim,
        rope_theta=rope_theta,
        mrope_section=mrope_section,
    )
    pooled = pooled[:, 0]

    scores = mx.einsum(
        "bhsd,bnd->bsnh", query.astype(mx.float32), pooled.astype(mx.float32)
    )
    scores = mx.maximum(scores, 0).sum(axis=-1) / (indexer.head_dim**0.5)
    past_len = key_len - seq_len
    query_ends = past_len + mx.arange(seq_len, dtype=mx.int32) + 1
    complete_counts = query_ends // ratio
    block_ids = mx.arange(complete_blocks, dtype=mx.int32)
    visible = block_ids[None, None, :] < complete_counts[None, :, None]
    scores = mx.where(visible, scores, -mx.inf)

    top_k = min(indexer.block_topk, complete_blocks)
    if top_k == 0:
        return None
    selected = mx.argpartition(scores, kth=-top_k, axis=-1)[..., -top_k:].astype(
        mx.int32
    )
    selected_valid = selected < complete_counts[None, :, None]
    selected = mx.where(selected_valid, selected, -1)
    token_indices = selected[..., None] * ratio + mx.arange(ratio, dtype=mx.int32)
    token_valid = (selected[..., None] >= 0) & (token_indices < key_len)
    token_indices = mx.where(token_valid, token_indices, key_len)
    token_indices = token_indices.reshape(batch, seq_len, -1)
    token_valid = token_valid.reshape(batch, seq_len, -1)
    selected_tokens = mx.put_along_axis(
        mx.zeros((batch, seq_len, key_len + 1), dtype=mx.bool_),
        token_indices,
        token_valid,
        axis=-1,
    )[..., :key_len]

    columns = mx.arange(key_len)
    tail_start = complete_counts * ratio
    tail = (columns[None, None, :] >= tail_start[None, :, None]) & (
        columns[None, None, :] < query_ends[None, :, None]
    )
    causal = columns[None, None, :] < query_ends[None, :, None]
    use_sparse = complete_counts > indexer.block_topk
    selected_tokens = mx.where(use_sparse[None, :, None], selected_tokens | tail, causal)
    return selected_tokens[:, None]


class Qwen4PositionAwareTarget(nn.Module):
    """Wrap the official MLX-LM Qwen4 text target without replacing its layers."""

    def __init__(self, upstream: nn.Module, text_args: Any):
        super().__init__()
        self.upstream = upstream
        self._pending_positions = None
        self._position_cursor = 0
        self._rope_deltas = None
        self._multimodal_active = False
        self._original_attention_modules = []
        for layer in self.upstream.layers:
            if layer.layer_type != "linear_attention" and not isinstance(
                layer.self_attn, Qwen4MRoPEAttention
            ):
                original = layer.self_attn
                self._original_attention_modules.append((layer, original))
                layer.self_attn = Qwen4MRoPEAttention(original, text_args)

    def make_cache(self):
        """Build upstream caches with a serializable three-axis QSA sidecar."""
        factory = getattr(self, "_outer_original_make_cache", None)
        if factory is not None:
            caches = factory()
        elif callable(getattr(self.upstream, "make_cache", None)):
            caches = self.upstream.make_cache()
        else:
            raise RuntimeError("Qwen4 upstream cache factory is unavailable")
        for layer, cache in zip(self.upstream.layers, caches, strict=True):
            if layer.layer_type == "full_attention" and isinstance(cache, CacheList):
                if len(cache.caches) == 2:
                    cache.caches = (
                        cache[0],
                        CacheList(
                            cache[1],
                            ArraysCache(size=1),
                            ArraysCache(size=1),
                        ),
                    )
        return caches

    def __getattr__(self, name: str) -> Any:
        try:
            return object.__getattribute__(self, name)
        except AttributeError:
            values = object.__getattribute__(self, "__dict__")
            if name in values:
                return values[name]
            # MLX nn.Module is a dict subclass and stores child modules in its
            # mapping via __setattr__, rather than in __dict__.
            mapped_value = dict.get(self, name)
            if mapped_value is not None:
                return mapped_value
            upstream = dict.get(self, "upstream", values.get("upstream"))
            if upstream is None:
                raise
            return getattr(upstream, name)

    def set_multimodal_positions(self, position_ids, rope_deltas) -> None:
        positions = mx.array(position_ids)
        deltas = mx.array(rope_deltas)
        if positions.ndim != 3 or positions.shape[0] != 3:
            raise ValueError("Qwen4 position_ids must have shape [3, batch, sequence]")
        if deltas.ndim == 1:
            deltas = deltas[:, None]
        if deltas.ndim != 2 or deltas.shape[0] != positions.shape[1]:
            raise ValueError("Qwen4 rope_deltas must contain one row per batch item")
        self._pending_positions = positions
        self._position_cursor = 0
        self._rope_deltas = deltas
        self._multimodal_active = True

    def clear_multimodal_positions(self) -> None:
        self._pending_positions = None
        self._position_cursor = 0
        self._rope_deltas = None
        self._multimodal_active = False

    def uninstall(self, model) -> None:
        self.clear_multimodal_positions()
        for layer, original in self._original_attention_modules:
            layer.self_attn = original
        self._original_attention_modules.clear()
        original_make_cache = getattr(self, "_outer_original_make_cache", None)
        if original_make_cache is not None:
            model.make_cache = original_make_cache
            self._outer_original_make_cache = None
        if model.model is self:
            model.model = self.upstream

    def _positions_for_call(self, batch: int, length: int, cache, has_embeddings: bool):
        if self._pending_positions is not None:
            if not has_embeddings:
                raise RuntimeError(
                    "Qwen4 multimodal positions require the matching input_embeddings"
                )
            start = self._position_cursor
            stop = start + length
            if stop > self._pending_positions.shape[-1]:
                raise ValueError("generation exceeded prepared Qwen4 positions")
            positions = self._pending_positions[:, :, start:stop]
            self._position_cursor = stop
            if stop == self._pending_positions.shape[-1]:
                self._pending_positions = None
                self._position_cursor = 0
            return positions

        offset = 0
        if cache is not None:
            attention_cache = cache[self.upstream.first_attention]
            kv_cache = attention_cache[0] if attention_cache is not None else None
            offset = getattr(kv_cache, "offset", 0)
        if isinstance(offset, mx.array):
            if offset.ndim:
                base = offset[:batch, None].astype(mx.int64) + mx.arange(
                    length, dtype=mx.int64
                )[None]
            else:
                base = mx.arange(
                    int(offset.item()), int(offset.item()) + length, dtype=mx.int64
                )[None]
                base = mx.broadcast_to(base, (batch, length))
        else:
            base = mx.arange(int(offset), int(offset) + length, dtype=mx.int64)[None]
            base = mx.broadcast_to(base, (batch, length))
        if self._rope_deltas is not None:
            base = base + self._rope_deltas[:batch]
        return mx.broadcast_to(base[None, ...], (3, batch, length))

    def forward_before_mixer(self, inputs, cache=None, input_embeddings=None):
        """Run official Qwen4 layers and return the pre-mixer hidden state.

        MiniMLX's exact MTP verifier uses this method so a multimodal target
        call follows the same position-aware attention wrappers as ordinary
        generation. The MTP loop still needs an embedding-aware visual prefill
        handoff before image MTP can be enabled end to end.
        """
        from mlx_lm.layers.attention import create_attention_mask
        from mlx_lm.layers.recurrent import create_ssm_mask

        upstream = self.upstream
        hidden = (
            input_embeddings
            if input_embeddings is not None
            else upstream.embed_tokens(inputs)
        )
        batch, length, _ = hidden.shape
        if cache is None:
            cache = [None] * len(upstream.layers)
        positions = None
        token = None
        if self._multimodal_active:
            positions = self._positions_for_call(
                batch, length, cache, input_embeddings is not None
            )
            token = _ACTIVE_POSITION_CALL.set(
                _PositionCall(positions, True)
            )
        try:
            attention_cache = cache[upstream.first_attention]
            mask = create_attention_mask(
                hidden,
                cache=attention_cache[0] if attention_cache is not None else None,
            )
            conv_mask = create_ssm_mask(hidden, cache[upstream.first_linear])
            hidden = mx.tile(hidden, (1, 1, upstream.hc))
            for layer, layer_cache in zip(upstream.layers, cache, strict=True):
                hidden = layer(
                    hidden,
                    mask=mask,
                    conv_mask=conv_mask,
                    cache=layer_cache,
                    ids=inputs,
                )
            return hidden
        finally:
            if token is not None:
                _ACTIVE_POSITION_CALL.reset(token)

    def __call__(self, inputs, cache=None, input_embeddings=None):
        batch, length = (
            input_embeddings.shape[:2]
            if input_embeddings is not None
            else inputs.shape[:2]
        )
        if cache is None:
            cache = [None] * len(self.upstream.layers)
        if not self._multimodal_active:
            return self.upstream(inputs, cache, input_embeddings)

        positions = self._positions_for_call(
            batch, length, cache, input_embeddings is not None
        )
        call = _PositionCall(positions, True)
        token = _ACTIVE_POSITION_CALL.set(call)
        try:
            return self.upstream(inputs, cache, input_embeddings)
        finally:
            _ACTIVE_POSITION_CALL.reset(token)


def install_qwen4_position_aware_target(model) -> Qwen4PositionAwareTarget:
    """Install MRoPE on one loaded MLX-LM Qwen4 model, retaining its weights."""
    current = model.model
    if isinstance(current, Qwen4PositionAwareTarget):
        return current
    target = Qwen4PositionAwareTarget(current, model.args.text)
    target._outer_original_make_cache = model.make_cache
    model.model = target
    # MLX-LM's public generation helpers call make_cache on the outer model,
    # while the Qwen4 implementation constructs the per-layer cache there.
    # Route that existing entry point through the wrapped inner target so its
    # QSA position sidecars are always present (including MTP verification).
    model.make_cache = target.make_cache
    return target


def uninstall_qwen4_position_aware_target(model, target=None) -> None:
    current = target or getattr(model, "model", None)
    if isinstance(current, Qwen4PositionAwareTarget):
        current.uninstall(model)


__all__ = [
    "Qwen4MRoPEAttention",
    "Qwen4PositionAwareTarget",
    "install_qwen4_position_aware_target",
    "uninstall_qwen4_position_aware_target",
]
