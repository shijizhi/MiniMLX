"""CPU-side schema validation for Qwen2.5-VL vision checkpoints."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from safetensors import safe_open


def _field(config: Any, name: str, default=None):
    return config.get(name, default) if isinstance(config, dict) else getattr(config, name, default)


def qwen25_vision_tensor_shapes(config: Any) -> dict[str, tuple[int, ...]]:
    """Return the MLX-layout tensor schema used by mlx-vlm's Qwen2.5-VL tower."""
    hidden = int(_field(config, "hidden_size"))
    intermediate = int(_field(config, "intermediate_size"))
    depth = int(_field(config, "depth"))
    patch = int(_field(config, "patch_size"))
    temporal = int(_field(config, "temporal_patch_size"))
    channels = int(_field(config, "in_channels", _field(config, "in_chans", 3)))
    heads = int(_field(config, "num_heads"))
    merge = int(_field(config, "spatial_merge_size"))
    output = int(_field(config, "out_hidden_size"))
    if hidden % heads:
        raise ValueError("vision hidden_size must be divisible by num_heads")
    merged = hidden * merge**2
    shapes: dict[str, tuple[int, ...]] = {
        "vision_tower.patch_embed.proj.weight": (
            hidden,
            temporal,
            patch,
            patch,
            channels,
        ),
    }
    for layer in range(depth):
        prefix = f"vision_tower.blocks.{layer}"
        shapes.update(
            {
                f"{prefix}.norm1.weight": (hidden,),
                f"{prefix}.norm2.weight": (hidden,),
                f"{prefix}.attn.qkv.weight": (3 * hidden, hidden),
                f"{prefix}.attn.qkv.bias": (3 * hidden,),
                f"{prefix}.attn.proj.weight": (hidden, hidden),
                f"{prefix}.attn.proj.bias": (hidden,),
                f"{prefix}.mlp.gate_proj.weight": (intermediate, hidden),
                f"{prefix}.mlp.gate_proj.bias": (intermediate,),
                f"{prefix}.mlp.up_proj.weight": (intermediate, hidden),
                f"{prefix}.mlp.up_proj.bias": (intermediate,),
                f"{prefix}.mlp.down_proj.weight": (hidden, intermediate),
                f"{prefix}.mlp.down_proj.bias": (hidden,),
            }
        )
    shapes.update(
        {
            "vision_tower.merger.ln_q.weight": (hidden,),
            "vision_tower.merger.mlp.0.weight": (merged, merged),
            "vision_tower.merger.mlp.0.bias": (merged,),
            "vision_tower.merger.mlp.2.weight": (output, merged),
            "vision_tower.merger.mlp.2.bias": (output,),
        }
    )
    return shapes


def inspect_qwen25_vision_checkpoint(
    model_dir: str | Path, config: Any
) -> dict[str, Any]:
    """Validate vision keys/shapes from safetensors headers without loading tensors."""
    root = Path(model_dir).expanduser().resolve()
    index_path = root / "model.safetensors.index.json"
    if not index_path.is_file():
        raise FileNotFoundError(f"model weight index not found: {index_path}")
    weight_map = json.loads(index_path.read_text()).get("weight_map", {})
    actual = {
        key: shard for key, shard in weight_map.items() if key.startswith("vision_tower.")
    }
    expected = qwen25_vision_tensor_shapes(config)
    if set(actual) != set(expected):
        missing = sorted(set(expected) - set(actual))
        extra = sorted(set(actual) - set(expected))
        raise ValueError(
            "Qwen2.5-VL vision checkpoint key mismatch "
            f"(missing={missing[:8]}, extra={extra[:8]})"
        )

    by_shard: dict[str, list[str]] = {}
    for key, shard in actual.items():
        by_shard.setdefault(shard, []).append(key)
    dtype_counts: dict[str, int] = {}
    total_bytes = 0
    widths = {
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
    }
    for shard, keys in by_shard.items():
        path = root / shard
        if not path.is_file():
            raise FileNotFoundError(f"Qwen2.5-VL vision shard is missing: {path}")
        with safe_open(path, framework="np") as handle:
            for key in keys:
                tensor = handle.get_slice(key)
                shape = tuple(tensor.get_shape())
                if shape != expected[key]:
                    raise ValueError(
                        f"Qwen2.5-VL vision tensor {key} has shape {shape}; "
                        f"expected {expected[key]}"
                    )
                dtype = tensor.get_dtype()
                dtype_counts[dtype] = dtype_counts.get(dtype, 0) + 1
                width = widths.get(dtype)
                if width is None:
                    raise ValueError(f"unsupported Qwen2.5-VL vision dtype {dtype!r}")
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


__all__ = ["inspect_qwen25_vision_checkpoint", "qwen25_vision_tensor_shapes"]
