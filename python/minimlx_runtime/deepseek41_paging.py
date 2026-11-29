"""MiniMLX-owned DeepSeek V4.1 expert-store preparation.

The builder reuses MLX-LM's official DeepSeek checkpoint sanitizer, then
writes only routed experts into a MiniMLX per-expert safetensors store. The
original model directory remains the source for all resident model weights.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace


_RAW_EXPERT_KEY = re.compile(
    r"^layers\.(?P<layer>\d+)\.ffn\.experts\.(?P<expert>\d+)\."
    r"(?P<projection>w[123])\.(?P<field>weight|scale|weight_scale_inv)$"
)
_PROJECTIONS = {"w1": "gate_proj", "w2": "down_proj", "w3": "up_proj"}
_PAGED_FIELDS = {"weight": "weight", "scale": "scales"}


class DeepSeekPagingFormatError(ValueError):
    """The source checkpoint cannot be represented by MiniMLX's expert pager."""


def _config_values(model_dir: Path) -> tuple[dict, int, int]:
    try:
        config = json.loads((model_dir / "config.json").read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise DeepSeekPagingFormatError(f"Cannot read model config: {exc}") from exc
    text = config.get("text_config", config)
    if not isinstance(text, dict):
        raise DeepSeekPagingFormatError("DeepSeek text_config must be an object")
    if config.get("model_type") not in {"deepseek_v41", "deepseek_v41_text"}:
        raise DeepSeekPagingFormatError("Checkpoint is not a recognized DeepSeek V4.1 model")
    if text.get("engram_layer_ids"):
        raise DeepSeekPagingFormatError(
            "MLX-LM's DeepSeek V4.1 sanitizer cannot process Engram checkpoints"
        )
    try:
        n_experts = int(text["n_routed_experts"])
        o_groups = int(text["o_groups"])
    except (KeyError, TypeError, ValueError) as exc:
        raise DeepSeekPagingFormatError(
            "DeepSeek config must declare n_routed_experts and o_groups"
        ) from exc
    if n_experts <= 0 or o_groups <= 0:
        raise DeepSeekPagingFormatError("DeepSeek expert configuration is invalid")
    return config, n_experts, o_groups


def _weight_map(model_dir: Path) -> dict[str, str]:
    index = model_dir / "model.safetensors.index.json"
    if index.is_file():
        try:
            mapping = json.loads(index.read_text())["weight_map"]
        except (OSError, json.JSONDecodeError, KeyError, TypeError) as exc:
            raise DeepSeekPagingFormatError(f"Invalid safetensors index: {exc}") from exc
        if not isinstance(mapping, dict) or not mapping:
            raise DeepSeekPagingFormatError("Safetensors index has an empty weight_map")
        return {str(key): str(value) for key, value in mapping.items()}

    try:
        from safetensors import safe_open
    except ImportError as exc:
        raise DeepSeekPagingFormatError("safetensors is required to inspect this checkpoint") from exc
    mapping = {}
    for shard in sorted(model_dir.glob("*.safetensors")):
        if shard.is_symlink() or not shard.is_file():
            continue
        with safe_open(str(shard), framework="numpy") as handle:
            for key in handle.keys():
                if key in mapping:
                    raise DeepSeekPagingFormatError(f"Duplicate checkpoint tensor: {key}")
                mapping[key] = shard.name
    if not mapping:
        raise DeepSeekPagingFormatError("No safetensors checkpoint shards found")
    return mapping


def discover_deepseek_experts(model_dir: str | Path) -> tuple[dict, dict[int, dict]]:
    """Validate all per-expert raw tensors and return config and layer mapping.

    We require weight and scale for every expert projection because the
    MiniMLX pager only supports quantized routed-expert tables.
    """
    root = Path(model_dir).expanduser().resolve()
    config, n_experts, _ = _config_values(root)
    mapping = _weight_map(root)
    layers: dict[int, dict[tuple[int, str, str], tuple[str, str]]] = defaultdict(dict)
    for name, shard in mapping.items():
        match = _RAW_EXPERT_KEY.fullmatch(name)
        if match is None:
            continue
        layer = int(match["layer"])
        expert = int(match["expert"])
        if expert >= n_experts:
            raise DeepSeekPagingFormatError(
                f"Expert id {expert} at layer {layer} exceeds configured count {n_experts}"
            )
        field = "scale" if match["field"] == "weight_scale_inv" else match["field"]
        tensor = (expert, match["projection"], field)
        if tensor in layers[layer]:
            raise DeepSeekPagingFormatError(f"Duplicate expert tensor at layer {layer}: {name}")
        layers[layer][tensor] = (shard, name)

    if not layers:
        raise DeepSeekPagingFormatError(
            "No raw DeepSeek expert keys matching layers.N.ffn.experts.E.w[123] were found"
        )
    for layer, tensors in layers.items():
        expected = {
            (expert, projection, field)
            for expert in range(n_experts)
            for projection in _PROJECTIONS
            for field in _PAGED_FIELDS
        }
        missing = expected.difference(tensors)
        extra = set(tensors).difference(expected)
        if missing or extra:
            sample = sorted(missing)[:4]
            raise DeepSeekPagingFormatError(
                f"Layer {layer} has incomplete expert tensors: "
                f"missing={len(missing)} {sample}, extra={len(extra)}"
            )
    return config, dict(layers)


def _source_fingerprint(root: Path, config: dict, layers: dict[int, dict]) -> str:
    shards = sorted(
        {shard for tensors in layers.values() for shard, _source_key in tensors.values()}
    )
    facts = []
    for name in shards:
        stat = (root / name).stat()
        facts.append((name, stat.st_size, stat.st_mtime_ns))
    payload = json.dumps(
        {"config": config, "expert_shards": facts}, sort_keys=True, separators=(",", ":")
    ).encode()
    return hashlib.sha256(payload).hexdigest()


def _sidecar_is_complete(output: Path, layers: dict[int, dict], n_experts: int) -> bool:
    try:
        from safetensors import safe_open
    except ImportError:
        return False
    for layer in layers:
        shard = output / "experts" / f"layer_{layer:04d}.safetensors"
        if not shard.is_file() or shard.is_symlink():
            return False
        try:
            with safe_open(str(shard), framework="numpy") as handle:
                keys = set(handle.keys())
                for projection in _PROJECTIONS.values():
                    for field in _PAGED_FIELDS.values():
                        name = (
                            f"model.layers.{layer}.mlp.experts.switch_mlp."
                            f"{projection}.{field}"
                        )
                        if name not in keys:
                            return False
                        shape = tuple(handle.get_slice(name).get_shape())
                        if not shape or shape[0] != n_experts:
                            return False
        except (OSError, ValueError):
            return False
    return True


def build_deepseek_expert_store(
    model_dir: str | Path, output_dir: str | Path | None = None
) -> Path:
    """Convert routed experts using MLX-LM's official sanitizer.

    Output is created atomically inside the model directory by default, so
    deleting the model directory also deletes the generated paging store.
    Existing completed stores are reused; incomplete stores are never treated
    as valid.
    """
    root = Path(model_dir).expanduser().resolve()
    config, layers = discover_deepseek_experts(root)
    source_fingerprint = _source_fingerprint(root, config, layers)
    output = (
        Path(output_dir).expanduser().resolve()
        if output_dir is not None
        else root / ".minimlx-deepseek41-mlx-lm-experts"
    )
    if not output.is_relative_to(root):
        raise DeepSeekPagingFormatError(
            "MiniMLX expert stores must live inside the model directory so model deletion cleans them up"
        )
    manifest = output / "minimlx_expert_store.json"
    if manifest.is_file():
        try:
            current = json.loads(manifest.read_text())
        except (OSError, json.JSONDecodeError):
            current = None
        if (
            current
            and current.get("format") == "minimlx-deepseek-v41-mlx-lm-experts-v2"
            and current.get("layers") == sorted(layers)
            and current.get("num_experts") == int(
                config.get("text_config", config)["n_routed_experts"]
            )
            and current.get("source_fingerprint") == source_fingerprint
        ):
            if _sidecar_is_complete(
                output,
                layers,
                int(config.get("text_config", config)["n_routed_experts"]),
            ):
                return output
            raise DeepSeekPagingFormatError(
                f"Existing MiniMLX expert store is incomplete or corrupt: {output}"
            )
    if output.exists():
        raise DeepSeekPagingFormatError(
            f"Refusing to overwrite incomplete expert store: {output}"
        )

    try:
        import mlx.core as mx
        from mlx_lm.models.deepseek_v41.checkpoint import sanitize
        from safetensors import safe_open
    except (ImportError, ModuleNotFoundError) as exc:
        raise RuntimeError(
            "DeepSeek SSD store preparation requires the installed MLX-LM and MLX runtimes"
        ) from exc

    text = config.get("text_config", config)
    sanitizer_model = SimpleNamespace(
        args=SimpleNamespace(
            n_routed_experts=int(text["n_routed_experts"]),
            o_groups=int(text["o_groups"]),
        )
    )
    weight_map = _weight_map(root)
    staging = Path(tempfile.mkdtemp(prefix=".minimlx-deepseek41-build-", dir=root))
    try:
        (staging / "experts").mkdir()
        (staging / "config.json").write_text(json.dumps(config, indent=2) + "\n")
        for layer in sorted(layers):
            raw = {}
            for (expert, projection, field), (shard_name, source_key) in layers[layer].items():
                key = f"layers.{layer}.ffn.experts.{expert}.{projection}.{field}"
                shard = root / shard_name
                with safe_open(str(shard), framework="numpy") as handle:
                    raw[key] = mx.array(handle.get_tensor(source_key))
            converted = sanitize(sanitizer_model, raw)
            paged = {}
            for projection in _PROJECTIONS:
                mlx_projection = _PROJECTIONS[projection]
                base = (
                    f"model.layers.{layer}.mlp.experts.switch_mlp.{mlx_projection}"
                )
                for sanitized_field, output_field in _PAGED_FIELDS.items():
                    key = f"{base}.{sanitized_field if sanitized_field == 'weight' else 'scales'}"
                    tensor = converted.get(key)
                    if tensor is None or tensor.shape[0] != sanitizer_model.args.n_routed_experts:
                        raise DeepSeekPagingFormatError(
                            f"MLX-LM sanitizer did not produce complete {key}"
                        )
                    target_key = (
                        f"model.layers.{layer}.mlp.experts.switch_mlp."
                        f"{mlx_projection}.{output_field}"
                    )
                    paged[target_key] = tensor
            mx.eval(list(paged.values()))
            temp_file = staging / "experts" / f"layer_{layer:04d}.safetensors.tmp"
            final_file = staging / "experts" / f"layer_{layer:04d}.safetensors"
            mx.save_safetensors(str(temp_file), paged, metadata={"format": "mlx"})
            os.replace(temp_file, final_file)
            del raw, converted, paged
            mx.clear_cache()

        (staging / "minimlx_expert_store.json").write_text(
            json.dumps(
                {
                    "format": "minimlx-deepseek-v41-mlx-lm-experts-v2",
                    "layers": sorted(layers),
                    "num_experts": sanitizer_model.args.n_routed_experts,
                    "source_model_type": config.get("model_type"),
                    "source_fingerprint": source_fingerprint,
                },
                indent=2,
            )
            + "\n"
        )
        output.parent.mkdir(parents=True, exist_ok=True)
        os.replace(staging, output)
    except BaseException:
        import shutil

        shutil.rmtree(staging, ignore_errors=True)
        raise
    return output


__all__ = [
    "DeepSeekPagingFormatError",
    "build_deepseek_expert_store",
    "discover_deepseek_experts",
]
