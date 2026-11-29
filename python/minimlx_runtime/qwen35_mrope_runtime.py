"""Position-aware Qwen3.5 text target built from MLX-LM layers.

The locked MLX-LM Qwen3.5 implementation has the right projections, mixed
GDN/full-attention layer layout, MoE blocks and cache objects, but its text
attention only accepts scalar RoPE offsets. This adapter retains those loaded
modules and adds the multimodal position input required by Qwen3.5 images.
"""

from __future__ import annotations

from typing import Any

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.layers.attention import create_attention_mask, scaled_dot_product_attention
from mlx_lm.layers.recurrent import create_ssm_mask

from .qwen35_mrope import qwen35_mrope_axis_selector


def _rotate_half(value):
    first, second = mx.split(value, 2, axis=-1)
    return mx.concatenate((-second, first), axis=-1)


def apply_qwen35_mrope(
    queries,
    keys,
    position_ids,
    *,
    rotary_dim: int,
    rope_theta: float,
    mrope_section: tuple[int, int, int] | list[int],
):
    """Apply Qwen3.5 interleaved MRoPE to ``[B,H,S,D]`` query/key arrays."""
    if position_ids.ndim == 2:
        position_ids = mx.broadcast_to(
            position_ids[None, ...], (3, *position_ids.shape)
        )
    if position_ids.ndim != 3 or position_ids.shape[0] != 3:
        raise ValueError("Qwen3.5 position_ids must have shape [3, batch, sequence]")
    if position_ids.shape[1] != queries.shape[0] or position_ids.shape[2] != queries.shape[2]:
        raise ValueError("Qwen3.5 position_ids do not match the query batch/sequence shape")
    if len(mrope_section) != 3 or sum(mrope_section) * 2 != rotary_dim:
        raise ValueError("mrope_section must sum to half of rotary_dim")
    if rotary_dim > queries.shape[-1] or rotary_dim > keys.shape[-1]:
        raise ValueError("rotary_dim exceeds the attention head dimension")

    freq_count = rotary_dim // 2
    inv_freq = 1.0 / (
        rope_theta
        ** (mx.arange(0, rotary_dim, 2, dtype=mx.float32) / rotary_dim)
    )
    # Qwen's interleaved layout selects temporal/height/width axes at
    # frequency indices 1/2 modulo 3, bounded by each configured section.
    selector = qwen35_mrope_axis_selector(mrope_section, freq_count)
    selected_positions = mx.take(
        position_ids, mx.array(selector, dtype=mx.int32), axis=0
    ).transpose(1, 2, 0)
    frequencies = selected_positions.astype(mx.float32) * inv_freq
    angles = mx.concatenate((frequencies, frequencies), axis=-1)
    # Keep the trigonometric factors in FP32 through the rotation. The former
    # mlx-vlm MRoPE path computes cos/sin from FP32 frequencies and only casts
    # the rotated Q/K back to the activation dtype; rounding cos/sin to BF16 or
    # FP16 first changes this transform and compounds across attention layers.
    cos = mx.expand_dims(mx.cos(angles), axis=1)
    sin = mx.expand_dims(mx.sin(angles), axis=1)

    q_rot, q_pass = queries[..., :rotary_dim], queries[..., rotary_dim:]
    k_rot, k_pass = keys[..., :rotary_dim], keys[..., rotary_dim:]
    q_rot = q_rot.astype(mx.float32)
    k_rot = k_rot.astype(mx.float32)
    q_rot = (q_rot * cos + _rotate_half(q_rot) * sin).astype(queries.dtype)
    k_rot = (k_rot * cos + _rotate_half(k_rot) * sin).astype(keys.dtype)
    if q_pass.shape[-1]:
        q_rot = mx.concatenate((q_rot, q_pass), axis=-1)
    if k_pass.shape[-1]:
        k_rot = mx.concatenate((k_rot, k_pass), axis=-1)
    return q_rot.astype(queries.dtype), k_rot.astype(keys.dtype)


class Qwen35MRoPEAttention(nn.Module):
    """Apply MRoPE while retaining MLX-LM's already-loaded attention weights."""

    def __init__(self, attention: nn.Module, text_args: Any):
        super().__init__()
        self.upstream = attention
        self.num_attention_heads = attention.num_attention_heads
        self.num_key_value_heads = attention.num_key_value_heads
        self.head_dim = attention.head_dim
        self.scale = attention.scale
        self.rotary_dim = int(self.head_dim * text_args.partial_rotary_factor)
        self.rope_theta = float(text_args.rope_theta)
        self.mrope_section = tuple(text_args.rope_parameters["mrope_section"])

    def __call__(self, x, mask=None, cache=None, *, position_ids):
        batch, length, _ = x.shape
        source = self.upstream
        q_projection = source.q_proj(x)
        queries, gate = mx.split(
            q_projection.reshape(batch, length, self.num_attention_heads, -1),
            2,
            axis=-1,
        )
        gate = gate.reshape(batch, length, -1)
        keys = source.k_proj(x)
        values = source.v_proj(x)
        queries = source.q_norm(queries).transpose(0, 2, 1, 3)
        keys = source.k_norm(
            keys.reshape(batch, length, self.num_key_value_heads, -1)
        ).transpose(0, 2, 1, 3)
        values = values.reshape(batch, length, self.num_key_value_heads, -1).transpose(
            0, 2, 1, 3
        )
        queries, keys = apply_qwen35_mrope(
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
        return source.o_proj(output * mx.sigmoid(gate))


class Qwen35PositionAwareTextModel(nn.Module):
    """Wrap MLX-LM Qwen3.5 layers and feed image-aware positions to FA layers."""

    def __init__(self, upstream_model: nn.Module, text_args: Any):
        super().__init__()
        self.upstream = upstream_model
        self._pending_positions = None
        self._position_cursor = 0
        self._rope_deltas = None
        self._original_attention_modules = []
        for layer in self.upstream.layers:
            if not layer.is_linear and not isinstance(
                layer.self_attn, Qwen35MRoPEAttention
            ):
                original = layer.self_attn
                self._original_attention_modules.append((layer, original))
                layer.self_attn = Qwen35MRoPEAttention(original, text_args)

    @property
    def layers(self):
        return self.upstream.layers

    @property
    def embed_tokens(self):
        return self.upstream.embed_tokens

    @property
    def pipeline_layers(self):
        return self.upstream.pipeline_layers

    @property
    def start_idx(self):
        return self.upstream.start_idx

    @property
    def end_idx(self):
        return self.upstream.end_idx

    def pipeline(self, group, split=None):
        return self.upstream.pipeline(group, split=split)

    def make_cache(self, *args, **kwargs):
        return self.upstream.make_cache(*args, **kwargs)

    def set_multimodal_positions(self, position_ids, rope_deltas) -> None:
        position_ids = mx.array(position_ids)
        rope_deltas = mx.array(rope_deltas)
        if position_ids.ndim != 3 or position_ids.shape[0] != 3:
            raise ValueError("multimodal positions must have shape [3, batch, sequence]")
        self._pending_positions = position_ids
        self._position_cursor = 0
        self._rope_deltas = rope_deltas

    def clear_multimodal_positions(self) -> None:
        self._pending_positions = None
        self._position_cursor = 0
        self._rope_deltas = None

    def uninstall(self, model) -> None:
        self.clear_multimodal_positions()
        for layer, attention in self._original_attention_modules:
            layer.self_attn = attention
        self._original_attention_modules.clear()
        if model.model.language_model is self:
            model.model.language_model = self.upstream

    def _position_slice(self, batch: int, length: int, cache, is_embedding_prefill: bool):
        if is_embedding_prefill and self._pending_positions is not None:
            start = self._position_cursor
            stop = start + length
            if stop > self._pending_positions.shape[-1]:
                raise ValueError("generation consumed beyond the prepared Qwen3.5 positions")
            positions = self._pending_positions[:, :, start:stop]
            self._position_cursor = stop
            return positions

        offset = 0
        fa_cache = cache[self.upstream.fa_idx] if cache is not None else None
        if fa_cache is not None:
            offset = fa_cache.offset
        if isinstance(offset, mx.array) and offset.ndim > 0:
            base = offset[:batch, None] + mx.arange(length)[None, :]
        elif isinstance(offset, (list, tuple)):
            base = mx.array(offset[:batch])[:, None] + mx.arange(length)[None, :]
        else:
            if isinstance(offset, mx.array):
                offset = int(offset.item())
            base = mx.arange(int(offset), int(offset) + length)[None, :]
            base = mx.broadcast_to(base, (batch, length))
        if self._rope_deltas is not None:
            base = base + self._rope_deltas[:batch]
        return mx.broadcast_to(base[None, ...], (3, batch, length))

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
        positions = self._position_slice(
            batch, length, cache, input_embeddings is not None
        )
        full_mask = create_attention_mask(hidden, cache[upstream.fa_idx])
        ssm_mask = create_ssm_mask(hidden, cache[upstream.ssm_idx])
        for layer, layer_cache in zip(upstream.layers, cache, strict=True):
            normalized = layer.input_layernorm(hidden)
            if layer.is_linear:
                residual = layer.linear_attn(
                    normalized, ssm_mask, layer_cache
                )
            else:
                residual = layer.self_attn(
                    normalized,
                    full_mask,
                    layer_cache,
                    position_ids=positions,
                )
            hidden = hidden + residual
            hidden = hidden + layer.mlp(layer.post_attention_layernorm(hidden))
        return upstream.norm(hidden)


def install_qwen35_position_aware_target(model) -> Qwen35PositionAwareTextModel:
    """Replace only the loaded model's text-forward facade; retain its weights."""
    language_model = model.model.language_model
    if isinstance(language_model, Qwen35PositionAwareTextModel):
        return language_model
    text_args = model.args.text
    wrapped = Qwen35PositionAwareTextModel(language_model, text_args)
    model.model.language_model = wrapped
    return wrapped


def uninstall_qwen35_position_aware_target(model, target=None) -> None:
    target = target or getattr(model.model, "language_model", None)
    if isinstance(target, Qwen35PositionAwareTextModel):
        target.uninstall(model)


__all__ = [
    "Qwen35MRoPEAttention",
    "Qwen35PositionAwareTextModel",
    "apply_qwen35_mrope",
    "install_qwen35_position_aware_target",
    "uninstall_qwen35_position_aware_target",
]
