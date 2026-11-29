"""Position-aware Qwen2.5-VL text target built from MLX-LM Qwen2 layers."""

from __future__ import annotations

import contextvars
from dataclasses import dataclass
from typing import Any

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.layers.attention import create_attention_mask, scaled_dot_product_attention

from .qwen25_mrope import qwen25_mrope_axis_selector


@dataclass(frozen=True)
class _PositionState:
    positions: Any | None
    cursor: int
    rope_deltas: Any | None


def _rotate_half(value):
    first, second = mx.split(value, 2, axis=-1)
    return mx.concatenate((-second, first), axis=-1)


def apply_qwen25_mrope(
    queries,
    keys,
    position_ids,
    *,
    rotary_dim: int,
    rope_theta: float,
    mrope_section,
):
    """Apply Qwen2.5 chunked MRoPE to `[batch, heads, seq, head_dim]` arrays."""
    if position_ids.ndim == 2:
        position_ids = mx.broadcast_to(position_ids[None, ...], (3, *position_ids.shape))
    if position_ids.ndim != 3 or position_ids.shape[0] != 3:
        raise ValueError("Qwen2.5 position_ids must have shape [3, batch, sequence]")
    if position_ids.shape[1] != queries.shape[0] or position_ids.shape[2] != queries.shape[2]:
        raise ValueError("Qwen2.5 position_ids do not match query batch/sequence")
    if rotary_dim > queries.shape[-1] or rotary_dim > keys.shape[-1] or rotary_dim % 2:
        raise ValueError("invalid Qwen2.5 rotary dimension")
    frequency_count = rotary_dim // 2
    selector = qwen25_mrope_axis_selector(mrope_section, frequency_count)
    inv_freq = 1.0 / (
        rope_theta
        ** (mx.arange(0, rotary_dim, 2, dtype=mx.float32) / rotary_dim)
    )
    selected = mx.take(
        position_ids, mx.array(selector, dtype=mx.int32), axis=0
    ).transpose(1, 2, 0)
    frequencies = selected.astype(mx.float32) * inv_freq
    angles = mx.concatenate((frequencies, frequencies), axis=-1)
    cos = mx.expand_dims(mx.cos(angles).astype(queries.dtype), axis=1)
    sin = mx.expand_dims(mx.sin(angles).astype(queries.dtype), axis=1)

    q_rot, q_pass = queries[..., :rotary_dim], queries[..., rotary_dim:]
    k_rot, k_pass = keys[..., :rotary_dim], keys[..., rotary_dim:]
    q_rot = q_rot * cos + _rotate_half(q_rot) * sin
    k_rot = k_rot * cos + _rotate_half(k_rot) * sin
    if q_pass.shape[-1]:
        q_rot = mx.concatenate((q_rot, q_pass), axis=-1)
    if k_pass.shape[-1]:
        k_rot = mx.concatenate((k_rot, k_pass), axis=-1)
    return q_rot.astype(queries.dtype), k_rot.astype(keys.dtype)


class Qwen25MRoPEAttention(nn.Module):
    """Retain MLX-LM Qwen2 projections while replacing scalar RoPE with MRoPE."""

    def __init__(self, attention: nn.Module, text_args: Any):
        super().__init__()
        self.upstream = attention
        self.n_heads = attention.n_heads
        self.n_kv_heads = attention.n_kv_heads
        self.head_dim = attention.q_proj.weight.shape[0] // self.n_heads
        self.scale = attention.scale
        self.rotary_dim = self.head_dim
        self.rope_theta = float(text_args.rope_theta)
        rope_scaling = getattr(text_args, "rope_scaling", None) or {}
        self.mrope_section = tuple(rope_scaling.get("mrope_section", ()))
        if not self.mrope_section:
            raise ValueError("Qwen2.5-VL text config is missing rope_scaling.mrope_section")

    def __call__(self, hidden, mask=None, cache=None, *, position_ids):
        batch, length, _ = hidden.shape
        source = self.upstream
        queries = source.q_proj(hidden).reshape(
            batch, length, self.n_heads, self.head_dim
        ).transpose(0, 2, 1, 3)
        keys = source.k_proj(hidden).reshape(
            batch, length, self.n_kv_heads, self.head_dim
        ).transpose(0, 2, 1, 3)
        values = source.v_proj(hidden).reshape(
            batch, length, self.n_kv_heads, self.head_dim
        ).transpose(0, 2, 1, 3)
        queries, keys = apply_qwen25_mrope(
            queries,
            keys,
            position_ids,
            rotary_dim=self.rotary_dim,
            rope_theta=self.rope_theta,
            mrope_section=self.mrope_section,
        )
        if cache is not None:
            keys, values = cache.update_and_fetch(keys, values)
        output = scaled_dot_product_attention(
            queries, keys, values, cache=cache, scale=self.scale, mask=mask
        )
        output = output.transpose(0, 2, 1, 3).reshape(batch, length, -1)
        return source.o_proj(output)


class Qwen25PositionAwareTextModel(nn.Module):
    """Wrap an MLX-LM Qwen2Model and provide precomputed multimodal positions."""

    def __init__(self, upstream_model: nn.Module, text_args: Any):
        super().__init__()
        self.upstream = upstream_model
        self._position_state: contextvars.ContextVar[_PositionState | None] = (
            contextvars.ContextVar(
                f"qwen25_position_state_{id(self)}", default=None
            )
        )
        self._original_attention_modules = []
        for layer in self.upstream.layers:
            if not isinstance(layer.self_attn, Qwen25MRoPEAttention):
                original = layer.self_attn
                self._original_attention_modules.append((layer, original))
                layer.self_attn = Qwen25MRoPEAttention(original, text_args)

    @property
    def layers(self):
        return self.upstream.layers

    @property
    def embed_tokens(self):
        return self.upstream.embed_tokens

    def set_multimodal_positions(self, position_ids, rope_deltas) -> None:
        positions = mx.array(position_ids)
        deltas = mx.array(rope_deltas)
        if positions.ndim != 3 or positions.shape[0] != 3:
            raise ValueError("multimodal positions must have shape [3, batch, sequence]")
        self._position_state.set(_PositionState(positions, 0, deltas))

    def clear_multimodal_positions(self) -> None:
        self._position_state.set(None)

    def uninstall(self, model) -> None:
        self.clear_multimodal_positions()
        for layer, original in self._original_attention_modules:
            layer.self_attn = original
        self._original_attention_modules.clear()
        if model.model.language_model is self:
            model.model.language_model = self.upstream

    def _positions_for_call(self, batch, length, cache, has_embeddings):
        state = self._position_state.get()
        if has_embeddings and state is not None and state.positions is not None:
            start = state.cursor
            stop = start + length
            if stop > state.positions.shape[-1]:
                raise ValueError("generation exceeded prepared Qwen2.5 position sequence")
            positions = state.positions[:, :, start:stop]
            if stop == state.positions.shape[-1]:
                self._position_state.set(
                    _PositionState(None, 0, state.rope_deltas)
                )
            else:
                self._position_state.set(
                    _PositionState(state.positions, stop, state.rope_deltas)
                )
            return positions

        offset = 0
        if cache and cache[0] is not None:
            offset = cache[0].offset
            if isinstance(offset, mx.array):
                if offset.ndim > 0:
                    if (
                        state is not None
                        and state.positions is None
                        and bool(mx.all(offset == 0).item())
                    ):
                        state = _PositionState(None, 0, None)
                        self._position_state.set(state)
                    base = offset[:batch, None] + mx.arange(length)[None, :]
                    if state is not None and state.rope_deltas is not None:
                        base = base + state.rope_deltas[:batch]
                    return mx.broadcast_to(base[None], (3, batch, length))
                offset = int(offset.item())
        if state is not None and state.positions is None and int(offset) == 0:
            state = _PositionState(None, 0, None)
            self._position_state.set(state)
        base = mx.arange(int(offset), int(offset) + length)[None, :]
        base = mx.broadcast_to(base, (batch, length))
        if state is not None and state.rope_deltas is not None:
            base = base + state.rope_deltas[:batch]
        return mx.broadcast_to(base[None], (3, batch, length))

    def __call__(self, inputs, cache=None, input_embeddings=None):
        upstream = self.upstream
        hidden = (
            input_embeddings
            if input_embeddings is not None
            else upstream.embed_tokens(inputs)
        )
        batch, length, _ = hidden.shape
        if cache is None:
            cache = [None] * len(upstream.layers)
        positions = self._positions_for_call(
            batch, length, cache, input_embeddings is not None
        )
        mask = create_attention_mask(hidden, cache[0])
        for layer, layer_cache in zip(upstream.layers, cache, strict=True):
            residual = layer.self_attn(
                layer.input_layernorm(hidden),
                mask=mask,
                cache=layer_cache,
                position_ids=positions,
            )
            hidden = hidden + residual
            hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))
        return upstream.norm(hidden)


def install_qwen25_position_aware_target(model) -> Qwen25PositionAwareTextModel:
    """Wrap the loaded Qwen2-VL text model without replacing its parameters."""
    language_model = model.model.language_model
    if isinstance(language_model, Qwen25PositionAwareTextModel):
        return language_model
    wrapped = Qwen25PositionAwareTextModel(language_model, model.args.text)
    model.model.language_model = wrapped
    return wrapped


def uninstall_qwen25_position_aware_target(model, target=None) -> None:
    target = target or getattr(model.model, "language_model", None)
    if isinstance(target, Qwen25PositionAwareTextModel):
        target.uninstall(model)


__all__ = [
    "Qwen25MRoPEAttention",
    "Qwen25PositionAwareTextModel",
    "apply_qwen25_mrope",
    "install_qwen25_position_aware_target",
    "uninstall_qwen25_position_aware_target",
]
