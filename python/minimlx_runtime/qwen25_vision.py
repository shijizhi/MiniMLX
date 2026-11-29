"""MiniMLX-owned Qwen2.5-VL vision tower and selective checkpoint loader."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import mlx.core as mx
import mlx.nn as nn
from safetensors import safe_open

from .qwen25_vision_checkpoint import inspect_qwen25_vision_checkpoint
from .qwen25_vision_windowing import qwen25_window_index


def _field(config: Any, name: str, default=None):
    return config.get(name, default) if isinstance(config, dict) else getattr(config, name, default)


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

    def __call__(self, sequence_length):
        inv_freq = 1.0 / (
            self.theta ** (mx.arange(0, self.dim, 2, dtype=mx.float32) / self.dim)
        )
        return mx.outer(mx.arange(sequence_length, dtype=inv_freq.dtype), inv_freq)


class PatchEmbed(nn.Module):
    def __init__(self, config: Any):
        super().__init__()
        self.patch_size = int(_field(config, "patch_size"))
        self.temporal_patch_size = int(_field(config, "temporal_patch_size"))
        self.in_channels = int(_field(config, "in_channels", _field(config, "in_chans", 3)))
        self.hidden_size = int(_field(config, "hidden_size"))
        kernel = [self.temporal_patch_size, self.patch_size, self.patch_size]
        self.proj = nn.Conv3d(
            self.in_channels,
            self.hidden_size,
            kernel_size=kernel,
            stride=kernel,
            bias=False,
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

        boundaries = [int(position) for position in cu_seqlens.tolist()]
        attended = []
        for start, end in zip(boundaries[:-1], boundaries[1:], strict=True):
            attended.append(
                mx.fast.scaled_dot_product_attention(
                    query[:, :, start:end, :],
                    key[:, :, start:end, :],
                    value[:, :, start:end, :],
                    scale=self.scale,
                )
            )
        output = mx.concatenate(attended, axis=2)
        output = output.transpose(0, 2, 1, 3).reshape(length, -1)
        return self.proj(output)


class VisionMLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size)
        self.up_proj = nn.Linear(hidden_size, intermediate_size)
        self.down_proj = nn.Linear(intermediate_size, hidden_size)

    def __call__(self, hidden):
        return self.down_proj(nn.silu(self.gate_proj(hidden)) * self.up_proj(hidden))


class VisionBlock(nn.Module):
    def __init__(self, config: Any):
        super().__init__()
        hidden = int(_field(config, "hidden_size"))
        self.norm1 = nn.RMSNorm(hidden, eps=float(_field(config, "rms_norm_eps", 1e-6)))
        self.norm2 = nn.RMSNorm(hidden, eps=float(_field(config, "rms_norm_eps", 1e-6)))
        self.attn = VisionAttention(hidden, int(_field(config, "num_heads")))
        self.mlp = VisionMLP(hidden, int(_field(config, "intermediate_size")))

    def __call__(self, hidden, cu_seqlens, rotary_pos_emb):
        hidden = hidden + self.attn(self.norm1(hidden), cu_seqlens, rotary_pos_emb)
        return hidden + self.mlp(self.norm2(hidden))


class PatchMerger(nn.Module):
    def __init__(self, config: Any):
        super().__init__()
        hidden = int(_field(config, "hidden_size"))
        merge = int(_field(config, "spatial_merge_size"))
        self.merged_hidden_size = hidden * merge**2
        self.ln_q = nn.RMSNorm(hidden, eps=1e-6)
        self.mlp = [
            nn.Linear(self.merged_hidden_size, self.merged_hidden_size),
            nn.GELU(),
            nn.Linear(self.merged_hidden_size, int(_field(config, "out_hidden_size"))),
        ]

    def __call__(self, hidden):
        hidden = self.ln_q(hidden).reshape(-1, self.merged_hidden_size)
        for layer in self.mlp:
            hidden = layer(hidden)
        return hidden


class Qwen25VisionTower(nn.Module):
    """Qwen2.5-VL vision encoder with local-window and selected global layers."""

    def __init__(self, config: Any):
        super().__init__()
        self.config = config
        self.spatial_merge_size = int(_field(config, "spatial_merge_size"))
        self.patch_size = int(_field(config, "patch_size"))
        self.window_size = int(_field(config, "window_size"))
        self.fullatt_block_indexes = tuple(
            int(index) for index in _field(config, "fullatt_block_indexes", ())
        )
        hidden = int(_field(config, "hidden_size"))
        num_heads = int(_field(config, "num_heads"))
        if hidden % num_heads:
            raise ValueError("vision hidden_size must be divisible by num_heads")
        self.spatial_merge_unit = self.spatial_merge_size**2
        self.patch_embed = PatchEmbed(config)
        self.rotary_pos_emb = VisionRotaryEmbedding(hidden // num_heads // 2)
        self.blocks = [VisionBlock(config) for _ in range(int(_field(config, "depth")))]
        if any(index < 0 or index >= len(self.blocks) for index in self.fullatt_block_indexes):
            raise ValueError("fullatt_block_indexes contains an out-of-range layer")
        self.merger = PatchMerger(config)

    def rot_pos_emb(self, grid_thw):
        merge = self.spatial_merge_size
        coordinates = []
        for frames, height, width in grid_thw.tolist():
            frames, height, width = int(frames), int(height), int(width)
            rows = mx.repeat(mx.expand_dims(mx.arange(height), 1), width, axis=1)
            rows = rows.reshape(height // merge, merge, width // merge, merge)
            rows = mx.transpose(rows, (0, 2, 1, 3)).flatten()
            cols = mx.repeat(mx.expand_dims(mx.arange(width), 0), height, axis=0)
            cols = cols.reshape(height // merge, merge, width // merge, merge)
            cols = mx.transpose(cols, (0, 2, 1, 3)).flatten()
            coords = mx.stack((rows, cols), axis=-1)
            coordinates.append(mx.tile(coords, (frames, 1)))

        positions = mx.concatenate(coordinates, axis=0)
        max_grid = int(mx.max(grid_thw[:, 1:]).item())
        frequencies = self.rotary_pos_emb(max_grid)
        return frequencies[positions].reshape(positions.shape[0], -1)

    def _full_attention_lengths(self, grid_thw):
        segments = []
        for frames, height, width in grid_thw.tolist():
            segments.extend([int(height) * int(width)] * int(frames))
        lengths = mx.array(segments, dtype=mx.int32)
        return mx.pad(
            mx.cumsum(lengths), (1, 0), mode="constant", constant_values=0
        )

    def __call__(self, pixel_values, grid_thw, output_hidden_states: bool = False):
        hidden = self.patch_embed(pixel_values)
        rotary = self.rot_pos_emb(grid_thw)
        window_index, window_lengths = qwen25_window_index(
            grid_thw.tolist(),
            window_size=self.window_size,
            spatial_merge_size=self.spatial_merge_size,
            patch_size=self.patch_size,
        )
        window_index = mx.array(window_index, dtype=mx.int32)
        window_lengths = mx.array(window_lengths, dtype=mx.int32)
        full_lengths = self._full_attention_lengths(grid_thw)

        length = hidden.shape[0]
        hidden = hidden.reshape(length // self.spatial_merge_unit, self.spatial_merge_unit, -1)
        hidden = hidden[window_index].reshape(length, -1)
        rotary = rotary.reshape(length // self.spatial_merge_unit, self.spatial_merge_unit, -1)
        rotary = rotary[window_index].reshape(length, -1)

        hidden_states = [hidden] if output_hidden_states else None
        for layer_index, block in enumerate(self.blocks):
            boundaries = (
                full_lengths
                if layer_index in self.fullatt_block_indexes
                else window_lengths
            )
            hidden = block(hidden, boundaries, rotary)
            if output_hidden_states:
                hidden_states.append(hidden)

        hidden = self.merger(hidden)
        hidden = hidden[mx.argsort(window_index, axis=0)]
        if output_hidden_states:
            return hidden, hidden_states
        return hidden


def load_qwen25_vision_tower(model_dir: str | Path, config: Any) -> Qwen25VisionTower:
    """Load only Qwen2.5-VL vision tensors, after validating the checkpoint schema."""
    root = Path(model_dir).expanduser().resolve()
    inspect_qwen25_vision_checkpoint(root, config)
    index_path = root / "model.safetensors.index.json"
    weight_map = json.loads(index_path.read_text()).get("weight_map", {})
    vision_map = {
        key: shard for key, shard in weight_map.items() if key.startswith("vision_tower.")
    }
    tower = Qwen25VisionTower(config)
    from mlx.utils import tree_flatten

    expected_flat = {
        f"vision_tower.{key}": value
        for key, value in tree_flatten(tower.parameters(), destination={}).items()
    }
    if set(vision_map) != set(expected_flat):
        missing = sorted(set(expected_flat) - set(vision_map))
        extra = sorted(set(vision_map) - set(expected_flat))
        raise ValueError(
            "Qwen2.5-VL vision checkpoint keys do not match tower "
            f"(missing={missing[:8]}, extra={extra[:8]})"
        )

    loaded = []
    by_shard: dict[str, list[str]] = {}
    for key, shard in vision_map.items():
        by_shard.setdefault(shard, []).append(key)
    for shard, keys in by_shard.items():
        shard_path = root / shard
        if not shard_path.is_file():
            raise FileNotFoundError(f"Qwen2.5-VL vision shard is missing: {shard_path}")
        with safe_open(shard_path, framework="mlx") as handle:
            for key in keys:
                tensor = handle.get_tensor(key)
                if tensor.shape != expected_flat[key].shape:
                    raise ValueError(
                        f"vision tensor {key} has shape {tensor.shape}; "
                        f"expected {expected_flat[key].shape}"
                    )
                loaded.append((key.removeprefix("vision_tower."), tensor))
    tower.load_weights(loaded, strict=True)
    mx.eval(tower.parameters())
    return tower


__all__ = ["Qwen25VisionTower", "load_qwen25_vision_tower"]
