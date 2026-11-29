"""MiniMLX-owned Qwen3.5 vision tower and selective checkpoint loader.

The transformer/text target is kept on MLX-LM. This module implements only
Qwen3-VL's vision tower contract used by Qwen3.5, with MLX operators and no
mlx-vlm imports. The checkpoint loader reads only ``vision_tower.*`` tensors
from each safetensors shard.
"""

from __future__ import annotations

import json
from itertools import accumulate
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .qwen35_vision_checkpoint import (
    SafeTensorRawReader,
    inspect_qwen35_vision_checkpoint,
)


@mx.compile
def _fused_vision_sdpa(query, key, value, scale):
    """Match mlx-vlm's fused SDPA head-dimension padding for Qwen vision."""
    fused_dims = (64, 80, 128)
    head_dim = query.shape[-1]
    target_dim = next((candidate for candidate in fused_dims if head_dim <= candidate), head_dim)
    if target_dim != head_dim:
        pad = [(0, 0)] * (query.ndim - 1) + [(0, target_dim - head_dim)]
        query = mx.pad(query, pad)
        key = mx.pad(key, pad)
        value = mx.pad(value, pad)
    output = mx.fast.scaled_dot_product_attention(
        query, key, value, scale=scale
    )
    return output[..., :head_dim]


def _field(config: Any, name: str, default=None):
    if isinstance(config, dict):
        return config.get(name, default)
    return getattr(config, name, default)


def rotate_half(value):
    left = value[..., : value.shape[-1] // 2]
    right = value[..., value.shape[-1] // 2 :]
    return mx.concatenate((-right, left), axis=-1)


def apply_vision_rotary(value, frequencies):
    dtype = value.dtype
    cos = mx.tile(mx.expand_dims(mx.cos(frequencies), axis=1), (1, 1, 2))
    sin = mx.tile(mx.expand_dims(mx.sin(frequencies), axis=1), (1, 1, 2))
    cos = mx.expand_dims(cos, axis=0)
    sin = mx.expand_dims(sin, axis=0)
    return (value * cos + rotate_half(value) * sin).astype(dtype)


class VisionRotaryEmbedding(nn.Module):
    def __init__(self, dim: int, theta: float = 10000.0):
        super().__init__()
        self.dim = dim
        self.theta = theta

    def __call__(self, sequence_length: int):
        inv_freq = 1.0 / (
            self.theta
            ** (mx.arange(0, self.dim, 2, dtype=mx.float32) / self.dim)
        )
        return mx.outer(mx.arange(sequence_length, dtype=inv_freq.dtype), inv_freq)


class PatchEmbed(nn.Module):
    def __init__(self, config: Any):
        super().__init__()
        self.patch_size = int(_field(config, "patch_size"))
        self.temporal_patch_size = int(_field(config, "temporal_patch_size"))
        self.in_channels = int(_field(config, "in_channels", 3))
        self.hidden_size = int(_field(config, "hidden_size"))
        kernel = [self.temporal_patch_size, self.patch_size, self.patch_size]
        self.proj = nn.Conv3d(
            self.in_channels,
            self.hidden_size,
            kernel_size=kernel,
            stride=kernel,
            bias=True,
        )

    def __call__(self, pixel_values):
        patches = pixel_values.reshape(
            -1,
            self.in_channels,
            self.temporal_patch_size,
            self.patch_size,
            self.patch_size,
        ).moveaxis(1, 4)
        return self.proj(patches).reshape(-1, self.hidden_size)


class PatchMerger(nn.Module):
    def __init__(self, config: Any, *, postshuffle_norm: bool = False):
        super().__init__()
        hidden = int(_field(config, "hidden_size"))
        merge = int(_field(config, "spatial_merge_size"))
        self.merged_hidden_size = hidden * merge**2
        self.postshuffle_norm = postshuffle_norm
        self.norm = nn.LayerNorm(
            self.merged_hidden_size if postshuffle_norm else hidden, eps=1e-6
        )
        self.linear_fc1 = nn.Linear(self.merged_hidden_size, self.merged_hidden_size)
        self.act = nn.GELU()
        self.linear_fc2 = nn.Linear(
            self.merged_hidden_size, int(_field(config, "out_hidden_size"))
        )

    def __call__(self, hidden):
        if self.postshuffle_norm:
            hidden = hidden.reshape(-1, self.merged_hidden_size)
        hidden = self.norm(hidden).reshape(-1, self.merged_hidden_size)
        return self.linear_fc2(self.act(self.linear_fc1(hidden)))


class VisionAttention(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.scale = self.head_dim**-0.5
        self.qkv = nn.Linear(hidden_size, hidden_size * 3, bias=True)
        self.proj = nn.Linear(hidden_size, hidden_size)

    def __call__(self, hidden, cu_seqlens, rotary_pos_emb):
        length = hidden.shape[0]
        qkv = self.qkv(hidden).reshape(
            length, 3, self.num_heads, self.head_dim
        ).transpose(1, 0, 2, 3)
        query, key, value = mx.split(qkv, 3)
        query = apply_vision_rotary(mx.expand_dims(query, 0), rotary_pos_emb)[0]
        key = apply_vision_rotary(mx.expand_dims(key, 0), rotary_pos_emb)[0]
        query = query.transpose(0, 2, 1, 3)
        key = key.transpose(0, 2, 1, 3)
        value = value.transpose(0, 2, 1, 3)

        boundaries = [int(value) for value in cu_seqlens.tolist()]
        attended = []
        for start, end in zip(boundaries[:-1], boundaries[1:], strict=True):
            attended.append(
                _fused_vision_sdpa(
                    query[:, :, start:end, :],
                    key[:, :, start:end, :],
                    value[:, :, start:end, :],
                    self.scale,
                )
            )
        output = mx.concatenate(attended, axis=2)
        output = output.transpose(0, 2, 1, 3).reshape(length, -1)
        return self.proj(output)


class VisionMLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.linear_fc1 = nn.Linear(hidden_size, intermediate_size, bias=True)
        self.linear_fc2 = nn.Linear(intermediate_size, hidden_size, bias=True)
        self.act = nn.GELU(approx="tanh")

    def __call__(self, hidden):
        return self.linear_fc2(self.act(self.linear_fc1(hidden)))


class VisionBlock(nn.Module):
    def __init__(self, config: Any):
        super().__init__()
        hidden = int(_field(config, "hidden_size"))
        self.norm1 = nn.LayerNorm(hidden, eps=1e-6)
        self.norm2 = nn.LayerNorm(hidden, eps=1e-6)
        self.attn = VisionAttention(hidden, int(_field(config, "num_heads")))
        self.mlp = VisionMLP(hidden, int(_field(config, "intermediate_size")))

    def __call__(self, hidden, cu_seqlens, rotary_pos_emb):
        hidden = hidden + self.attn(self.norm1(hidden), cu_seqlens, rotary_pos_emb)
        return hidden + self.mlp(self.norm2(hidden))


class Qwen35VisionTower(nn.Module):
    """Qwen3.5 image/video encoder using the checkpoint's ``vision_tower`` keys."""

    def __init__(self, config: Any):
        super().__init__()
        self.config = config
        self.spatial_merge_size = int(_field(config, "spatial_merge_size"))
        hidden = int(_field(config, "hidden_size"))
        self.patch_embed = PatchEmbed(config)
        head_dim = hidden // int(_field(config, "num_heads"))
        self.rotary_pos_emb = VisionRotaryEmbedding(head_dim // 2)
        positions = int(_field(config, "num_position_embeddings"))
        self.pos_embed = nn.Embedding(positions, hidden)
        self.num_grid_per_side = int(positions**0.5)
        self.blocks = [
            VisionBlock(config) for _ in range(int(_field(config, "depth")))
        ]
        self.merger = PatchMerger(config)
        self.deepstack_visual_indexes = list(
            _field(config, "deepstack_visual_indexes", ()) or ()
        )
        if self.deepstack_visual_indexes:
            raise ValueError("Qwen3.5 deepstack vision is not supported by this tower")

    def rot_pos_emb(self, grid_thw):
        merge = self.spatial_merge_size
        max_hw = int(mx.max(grid_thw[:, 1:]).item())
        frequencies = self.rotary_pos_emb(max_hw)
        coordinates = []
        for frames, height, width in grid_thw.tolist():
            frames, height, width = int(frames), int(height), int(width)
            merged_h, merged_w = height // merge, width // merge
            block_rows = mx.arange(merged_h)
            block_cols = mx.arange(merged_w)
            intra = mx.arange(merge)
            rows = block_rows[:, None, None, None] * merge + intra[None, None, :, None]
            cols = block_cols[None, :, None, None] * merge + intra[None, None, None, :]
            rows = mx.broadcast_to(rows, (merged_h, merged_w, merge, merge)).reshape(-1)
            cols = mx.broadcast_to(cols, (merged_h, merged_w, merge, merge)).reshape(-1)
            coords = mx.stack((rows, cols), axis=-1)
            if frames > 1:
                coords = mx.tile(coords, (frames, 1))
            coordinates.append(coords)
        coordinates = mx.concatenate(coordinates, axis=0)
        height_freq = frequencies[coordinates[:, 0]]
        width_freq = frequencies[coordinates[:, 1]]
        return mx.concatenate((height_freq, width_freq), axis=-1)

    def interpolate_pos_embed(self, grid_thw):
        grid_values = grid_thw.tolist()
        all_indices = [[] for _ in range(4)]
        all_weights = [[] for _ in range(4)]
        side = self.num_grid_per_side
        for frames, height, width in grid_values:
            height, width = int(height), int(width)
            h = mx.linspace(0, side - 1, height)
            w = mx.linspace(0, side - 1, width)
            h0, w0 = h.astype(mx.int32), w.astype(mx.int32)
            h1 = mx.minimum(h0 + 1, side - 1)
            w1 = mx.minimum(w0 + 1, side - 1)
            dh = h - h0.astype(mx.float32)
            dw = w - w0.astype(mx.float32)
            base0, base1 = h0[:, None] * side, h1[:, None] * side
            indices = (
                (base0 + w0[None, :]).flatten(),
                (base0 + w1[None, :]).flatten(),
                (base1 + w0[None, :]).flatten(),
                (base1 + w1[None, :]).flatten(),
            )
            weights = (
                ((1 - dh)[:, None] * (1 - dw)[None, :]).flatten(),
                ((1 - dh)[:, None] * dw[None, :]).flatten(),
                (dh[:, None] * (1 - dw)[None, :]).flatten(),
                (dh[:, None] * dw[None, :]).flatten(),
            )
            for index in range(4):
                all_indices[index].extend(indices[index].tolist())
                all_weights[index].extend(weights[index].tolist())

        index_tensor = mx.array(all_indices, dtype=mx.int32)
        weight_tensor = mx.array(all_weights, dtype=self.pos_embed.weight.dtype)
        embeddings = self.pos_embed(index_tensor) * weight_tensor[:, :, None]
        pos = embeddings[0] + embeddings[1] + embeddings[2] + embeddings[3]
        splits = [int(height * width) for _, height, width in grid_values]
        split_pos = mx.split(pos, list(accumulate(splits[:-1])), axis=0) if len(splits) > 1 else [pos]
        reordered = []
        merge = self.spatial_merge_size
        for pos_embed, (frames, height, width) in zip(split_pos, grid_values, strict=True):
            frames, height, width = int(frames), int(height), int(width)
            pos_embed = mx.tile(pos_embed, (frames, 1)).reshape(frames, height, width, -1)
            pos_embed = (
                pos_embed.reshape(
                    frames,
                    height // merge,
                    merge,
                    width // merge,
                    merge,
                    pos_embed.shape[-1],
                )
                .transpose(0, 1, 3, 2, 4, 5)
                .reshape(-1, pos_embed.shape[-1])
            )
            reordered.append(pos_embed)
        return mx.concatenate(reordered, axis=0)

    def __call__(self, pixel_values, grid_thw):
        hidden = self.patch_embed(pixel_values)
        hidden = hidden + self.interpolate_pos_embed(grid_thw)
        rotary = self.rot_pos_emb(grid_thw)
        length = hidden.shape[0]
        rotary = rotary.reshape(length, -1)
        segments = []
        for frames, height, width in grid_thw.tolist():
            segment = int(height) * int(width)
            segments.extend([segment] * int(frames))
        cu_seqlens = mx.pad(
            mx.cumsum(mx.array(segments, dtype=mx.int32)),
            (1, 0),
            mode="constant",
            constant_values=0,
        )
        for block in self.blocks:
            hidden = block(hidden, cu_seqlens, rotary)
        return self.merger(hidden), []


def load_qwen35_vision_tower(model_dir: str | Path, config: Any) -> Qwen35VisionTower:
    """Load only vision parameters from an MLX checkpoint, without reading text weights."""
    root = Path(model_dir).expanduser().resolve()
    inspect_qwen35_vision_checkpoint(root, config)
    index_path = root / "model.safetensors.index.json"
    if not index_path.is_file():
        raise FileNotFoundError(f"model weight index not found: {index_path}")
    weight_map = json.loads(index_path.read_text()).get("weight_map", {})
    vision_map = {
        key: shard for key, shard in weight_map.items() if key.startswith("vision_tower.")
    }
    tower = Qwen35VisionTower(config)
    from mlx.utils import tree_flatten

    expected_flat = {
        f"vision_tower.{key}": value
        for key, value in tree_flatten(tower.parameters(), destination={}).items()
    }
    if set(vision_map) != set(expected_flat):
        missing = sorted(set(expected_flat) - set(vision_map))
        extra = sorted(set(vision_map) - set(expected_flat))
        raise ValueError(
            f"Qwen3.5 vision checkpoint keys do not match tower (missing={missing[:8]}, extra={extra[:8]})"
        )

    loaded = []
    by_shard: dict[str, list[str]] = {}
    for key, shard in vision_map.items():
        by_shard.setdefault(shard, []).append(key)
    for shard, keys in by_shard.items():
        shard_path = root / shard
        if not shard_path.is_file():
            raise FileNotFoundError(f"Qwen3.5 vision shard is missing: {shard_path}")
        with SafeTensorRawReader(shard_path) as handle:
            for key in keys:
                dtype, shape, payload = handle.read_tensor(key)
                if shape != tuple(expected_flat[key].shape):
                    raise ValueError(
                        f"vision tensor {key} has shape {shape}; expected {expected_flat[key].shape}"
                    )
                numpy_dtypes = {
                    "BOOL": np.bool_,
                    "U8": np.uint8,
                    "I8": np.int8,
                    "I16": np.int16,
                    "U16": np.uint16,
                    "I32": np.int32,
                    "U32": np.uint32,
                    "I64": np.int64,
                    "U64": np.uint64,
                    "F16": np.float16,
                    "F32": np.float32,
                    "F64": np.float64,
                    "BF16": np.uint16,
                }
                numpy_dtype = numpy_dtypes.get(dtype)
                if numpy_dtype is None:
                    raise ValueError(f"unsupported Qwen3.5 vision tensor dtype {dtype!r}")
                host_array = np.frombuffer(payload, dtype=numpy_dtype).reshape(shape).copy()
                tensor = mx.array(host_array)
                if dtype == "BF16":
                    tensor = tensor.view(mx.bfloat16)
                loaded.append((key.removeprefix("vision_tower."), tensor))
    tower.load_weights(loaded, strict=True)
    mx.eval(tower.parameters())
    return tower


__all__ = [
    "Qwen35VisionTower",
    "load_qwen35_vision_tower",
]
