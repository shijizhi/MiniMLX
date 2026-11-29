"""CPU-only Qwen3.5 vision checkpoint key/shape inspection."""

from __future__ import annotations

import json
import math
import struct
from pathlib import Path
from typing import Any

from safetensors import safe_open


class SafeTensorRawReader:
    """Read individual safetensors payloads without NumPy BF16 conversion."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._file = None
        self._header = None
        self._payload_start = 0

    def __enter__(self):
        self._file = self.path.open("rb")
        try:
            prefix = self._file.read(8)
            if len(prefix) != 8:
                raise ValueError(f"invalid safetensors header: {self.path}")
            header_length = struct.unpack("<Q", prefix)[0]
            header_bytes = self._file.read(header_length)
            if len(header_bytes) != header_length:
                raise ValueError(f"truncated safetensors header: {self.path}")
            self._header = json.loads(header_bytes)
        except json.JSONDecodeError as exc:
            self._file.close()
            self._file = None
            raise ValueError(f"invalid safetensors header: {self.path}") from exc
        except BaseException:
            self._file.close()
            self._file = None
            raise
        self._payload_start = 8 + header_length
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        if self._file is not None:
            self._file.close()
        self._file = None
        self._header = None

    def read_tensor(self, name: str) -> tuple[str, tuple[int, ...], bytes]:
        if self._file is None or self._header is None:
            raise RuntimeError("SafeTensorRawReader must be used as a context manager")
        info = self._header.get(name)
        if not isinstance(info, dict):
            raise KeyError(f"tensor not found in {self.path}: {name}")
        dtype, shape, offsets = info.get("dtype"), info.get("shape"), info.get("data_offsets")
        if (
            not isinstance(dtype, str)
            or not isinstance(shape, list)
            or not all(isinstance(dim, int) and dim >= 0 for dim in shape)
            or not isinstance(offsets, list)
            or len(offsets) != 2
            or not all(isinstance(offset, int) and offset >= 0 for offset in offsets)
            or offsets[1] < offsets[0]
        ):
            raise ValueError(f"invalid safetensors tensor metadata: {name}")
        item_sizes = {
            "BOOL": 1,
            "U8": 1,
            "I8": 1,
            "I16": 2,
            "U16": 2,
            "F16": 2,
            "BF16": 2,
            "I32": 4,
            "U32": 4,
            "F32": 4,
            "I64": 8,
            "U64": 8,
            "F64": 8,
        }
        item_size = item_sizes.get(dtype)
        if item_size is None or offsets[1] - offsets[0] != math.prod(shape) * item_size:
            raise ValueError(f"invalid safetensors tensor byte length: {name}")
        self._file.seek(0, 2)
        payload_size = self._file.tell() - self._payload_start
        if offsets[1] > payload_size:
            raise ValueError(f"safetensors payload is truncated: {name}")
        self._file.seek(self._payload_start + offsets[0])
        payload = self._file.read(offsets[1] - offsets[0])
        if len(payload) != offsets[1] - offsets[0]:
            raise ValueError(f"safetensors payload is truncated: {name}")
        return dtype, tuple(shape), payload


def _field(config: Any, name: str, default=None):
    return config.get(name, default) if isinstance(config, dict) else getattr(config, name, default)


def qwen35_vision_tensor_shapes(config: Any) -> dict[str, tuple[int, ...]]:
    """Build expected MLX parameter names/shapes from the checkpoint config."""
    hidden = int(_field(config, "hidden_size"))
    intermediate = int(_field(config, "intermediate_size"))
    depth = int(_field(config, "depth"))
    patch = int(_field(config, "patch_size"))
    temporal = int(_field(config, "temporal_patch_size"))
    channels = int(_field(config, "in_channels", 3))
    heads = int(_field(config, "num_heads"))
    merge = int(_field(config, "spatial_merge_size"))
    positions = int(_field(config, "num_position_embeddings"))
    output = int(_field(config, "out_hidden_size"))
    if hidden % heads:
        raise ValueError("vision hidden_size must be divisible by num_heads")
    shapes: dict[str, tuple[int, ...]] = {
        "vision_tower.patch_embed.proj.weight": (
            hidden, temporal, patch, patch, channels
        ),
        "vision_tower.patch_embed.proj.bias": (hidden,),
        "vision_tower.pos_embed.weight": (positions, hidden),
    }
    for layer in range(depth):
        prefix = f"vision_tower.blocks.{layer}"
        shapes.update(
            {
                f"{prefix}.norm1.weight": (hidden,),
                f"{prefix}.norm1.bias": (hidden,),
                f"{prefix}.norm2.weight": (hidden,),
                f"{prefix}.norm2.bias": (hidden,),
                f"{prefix}.attn.qkv.weight": (3 * hidden, hidden),
                f"{prefix}.attn.qkv.bias": (3 * hidden,),
                f"{prefix}.attn.proj.weight": (hidden, hidden),
                f"{prefix}.attn.proj.bias": (hidden,),
                f"{prefix}.mlp.linear_fc1.weight": (intermediate, hidden),
                f"{prefix}.mlp.linear_fc1.bias": (intermediate,),
                f"{prefix}.mlp.linear_fc2.weight": (hidden, intermediate),
                f"{prefix}.mlp.linear_fc2.bias": (hidden,),
            }
        )
    merged = hidden * merge**2
    shapes.update(
        {
            "vision_tower.merger.norm.weight": (hidden,),
            "vision_tower.merger.norm.bias": (hidden,),
            "vision_tower.merger.linear_fc1.weight": (merged, merged),
            "vision_tower.merger.linear_fc1.bias": (merged,),
            "vision_tower.merger.linear_fc2.weight": (output, merged),
            "vision_tower.merger.linear_fc2.bias": (output,),
        }
    )
    return shapes


def inspect_qwen35_vision_checkpoint(
    model_dir: str | Path, config: Any
) -> dict[str, Any]:
    """Validate vision key names/shapes from safetensors headers, loading no tensors."""
    root = Path(model_dir).expanduser().resolve()
    index_path = root / "model.safetensors.index.json"
    if not index_path.is_file():
        raise FileNotFoundError(f"model weight index not found: {index_path}")
    weight_map = json.loads(index_path.read_text()).get("weight_map", {})
    actual = {key: shard for key, shard in weight_map.items() if key.startswith("vision_tower.")}
    expected = qwen35_vision_tensor_shapes(config)
    if set(actual) != set(expected):
        missing = sorted(set(expected) - set(actual))
        extra = sorted(set(actual) - set(expected))
        raise ValueError(
            f"Qwen3.5 vision checkpoint key mismatch (missing={missing[:8]}, extra={extra[:8]})"
        )

    by_shard: dict[str, list[str]] = {}
    for key, shard in actual.items():
        by_shard.setdefault(shard, []).append(key)
    dtype_counts: dict[str, int] = {}
    total_bytes = 0
    for shard, keys in by_shard.items():
        path = root / shard
        if not path.is_file():
            raise FileNotFoundError(f"Qwen3.5 vision shard is missing: {path}")
        with safe_open(path, framework="np") as handle:
            for key in keys:
                tensor = handle.get_slice(key)
                shape = tuple(tensor.get_shape())
                if shape != expected[key]:
                    raise ValueError(
                        f"Qwen3.5 vision tensor {key} has shape {shape}; expected {expected[key]}"
                    )
                dtype = tensor.get_dtype()
                dtype_counts[dtype] = dtype_counts.get(dtype, 0) + 1
                width = {
                    "BOOL": 1,
                    "U8": 1,
                    "I8": 1,
                    "F16": 2,
                    "BF16": 2,
                    "I16": 2,
                    "F32": 4,
                    "I32": 4,
                    "F64": 8,
                    "I64": 8,
                }.get(dtype)
                if width is None:
                    raise ValueError(f"unsupported Qwen3.5 vision tensor dtype {dtype!r}")
                count = 1
                for dimension in shape:
                    count *= dimension
                total_bytes += count * width
    return {
        "tensor_count": len(actual),
        "shards": tuple(sorted(by_shard)),
        "dtype_counts": dtype_counts,
        "total_bytes": total_bytes,
    }


__all__ = [
    "SafeTensorRawReader",
    "inspect_qwen35_vision_checkpoint",
    "qwen35_vision_tensor_shapes",
]
