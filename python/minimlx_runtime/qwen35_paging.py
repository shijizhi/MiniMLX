"""MiniMLX-owned Qwen3.5 MoE checkpoint paging and MLX-LM loader."""
from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
from pathlib import Path

from .qwen4_paging import _copy_ranges, _tensor_header


_EXPERT = re.compile(
    r"^language_model\.model\.layers\.(\d+)\.mlp\.switch_mlp\."
    r"(gate_proj|up_proj|down_proj)\.(weight|scales|biases)$"
)
_PROJECTIONS = {"gate_proj", "up_proj", "down_proj"}


def qwen35_expert_checkpoint_prefix(store, path: str) -> str:
    """Map the MLX-LM Qwen3.5 module path to its checkpoint expert prefix.

    MLX-LM exposes the routed layers below ``model.language_model.layers``;
    the native checkpoint and MiniMLX pager retain
    ``language_model.model.layers``. Legacy VLM model-tree aliases are not
    accepted by this production mapping.
    """
    model_prefix = "model.language_model.layers."
    if path.startswith(model_prefix):
        checkpoint_path = "language_model.model.layers." + path.removeprefix(
            model_prefix
        )
        if store.has(checkpoint_path + ".gate_proj.weight"):
            return checkpoint_path
    return path


def _weight_records(source: Path) -> tuple[dict, dict]:
    index_path = source / "model.safetensors.index.json"
    index = json.loads(index_path.read_text())
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError("Qwen3.5 checkpoint has no safetensors weight map")
    headers: dict[str, tuple[int, dict]] = {}
    records = {}
    for name, filename in weight_map.items():
        relative = Path(filename)
        shard = (source / relative).resolve(strict=True)
        if relative.is_absolute() or not shard.is_relative_to(source):
            raise ValueError(f"weight shard escapes checkpoint directory: {filename!r}")
        if filename not in headers:
            headers[filename] = _tensor_header(shard)
        payload_start, header = headers[filename]
        info = header.get(name)
        if not isinstance(info, dict):
            raise ValueError(f"tensor missing from safetensors shard: {name}")
        offsets, shape = info.get("data_offsets"), info.get("shape")
        if (
            not isinstance(offsets, list) or len(offsets) != 2
            or not all(isinstance(value, int) and value >= 0 for value in offsets)
            or offsets[1] < offsets[0] or not isinstance(shape, list)
        ):
            raise ValueError(f"invalid safetensors tensor metadata: {name}")
        length = offsets[1] - offsets[0]
        if shard.stat().st_size < payload_start + offsets[1]:
            raise ValueError(f"tensor byte range exceeds source shard: {name}")
        records[name] = (info, shard, payload_start + offsets[0], length)
    return index, records


def prepare_qwen35_ssd_checkpoint(source: str | Path) -> Path:
    """Create a copy with resident tensors and per-layer stacked expert tables."""
    source = Path(source).expanduser().resolve(strict=True)
    destination = source / ".minimlx-ssd"
    if destination.exists():
        raise FileExistsError(f"SSD copy already exists: {destination}")
    config = json.loads((source / "config.json").read_text())
    text_config = config.get("text_config") or config
    if config.get("model_type") != "qwen3_5_moe" or int(text_config.get("num_experts", 0)) <= 0:
        raise ValueError("MiniMLX Qwen3.5 paging requires a Qwen3.5 MoE checkpoint")

    index, records = _weight_records(source)
    expert_layers: dict[int, list[tuple[str, tuple]]] = {}
    resident = []
    for name, record in records.items():
        match = _EXPERT.fullmatch(name)
        if match:
            expert_layers.setdefault(int(match.group(1)), []).append((name, record))
        else:
            resident.append((name, *record))
    if not expert_layers:
        raise ValueError("no stacked Qwen3.5 switch_mlp expert tensors were found")

    num_experts = int(text_config["num_experts"])
    for layer, tensors in expert_layers.items():
        seen = set()
        for name, (info, _shard, _offset, _length) in tensors:
            match = _EXPERT.fullmatch(name)
            key = (match.group(2), match.group(3))
            if key in seen or not info.get("shape") or int(info["shape"][0]) != num_experts:
                raise ValueError(f"invalid expert stack at Qwen3.5 layer {layer}: {name}")
            seen.add(key)
        for projection in _PROJECTIONS:
            if (projection, "weight") not in seen:
                raise ValueError(f"Qwen3.5 layer {layer} is missing {projection}.weight")

    required_bytes = sum(record[3] for _name, *record in resident)
    required_bytes += sum(record[3] for tensors in expert_layers.values() for _name, record in tensors)
    if shutil.disk_usage(source).free < int(required_bytes * 1.02):
        raise OSError(
            "Insufficient free disk space for the managed Qwen3.5 SSD checkpoint "
            f"({required_bytes / 1e9:.1f} GB of tensor data required)."
        )

    staging = Path(tempfile.mkdtemp(prefix=".minimlx-ssd-preparing-", dir=source))
    try:
        resident_files = []
        weight_map = {}
        batch, batch_bytes, resident_number = [], 0, 0

        def flush_resident() -> None:
            nonlocal batch, batch_bytes, resident_number
            if not batch:
                return
            resident_number += 1
            filename = f"model-resident-{resident_number:04d}.safetensors"
            _copy_ranges(staging / filename, batch)
            resident_files.append(filename)
            for name, *_record in batch:
                weight_map[name] = filename
            batch, batch_bytes = [], 0

        for entry in resident:
            if batch and batch_bytes + entry[4] > 5 * 1024**3:
                flush_resident()
            batch.append(entry)
            batch_bytes += entry[4]
        flush_resident()

        for layer, tensors in sorted(expert_layers.items()):
            filename = f"model-experts-layer-{layer:04d}.safetensors"
            _copy_ranges(
                staging / filename,
                [(name, *record) for name, record in tensors],
            )
            for name, _record in tensors:
                weight_map[name] = filename
        for item in source.iterdir():
            if item.is_symlink():
                raise ValueError(f"unexpected symbolic link in checkpoint: {item}")
            if item.is_file() and item.suffix != ".safetensors" and item.name != "model.safetensors.index.json":
                shutil.copy2(item, staging / item.name)
            elif item.is_dir() and not item.name.startswith("."):
                shutil.copytree(item, staging / item.name, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        (staging / "offload_index.json").write_text(json.dumps({
            "layers": sorted(expert_layers), "num_experts": num_experts,
        }, indent=2) + "\n")
        (staging / "model.safetensors.index.json").write_text(json.dumps({
            "metadata": {"total_size": required_bytes},
            "weight_map": weight_map,
        }, indent=2) + "\n")
        (staging / ".minimlx-ssd-manifest.json").write_text(json.dumps({
            "version": 2, "resident": resident_files,
            "expert_layers": sorted(expert_layers), "num_experts": num_experts,
            "source_index_bytes": (source / "model.safetensors.index.json").stat().st_size,
        }, indent=2) + "\n")
        os.rename(staging, destination)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return destination
