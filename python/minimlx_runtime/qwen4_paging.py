"""MiniMLX-owned, streaming repacker for Qwen4-Exp SSD expert paging."""
from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
from pathlib import Path
from typing import Iterable


_EXPERT = re.compile(
    r"^(?:language_model\.)?model\.layers\.(\d+)\.mlp\.switch_mlp\."
    r"(gate_proj|up_proj|down_proj)\.(weight|scales|biases)$"
)
_PROJECTIONS = {"gate_proj", "up_proj", "down_proj"}


def _tensor_header(shard: Path) -> tuple[int, dict]:
    with shard.open("rb") as stream:
        length_bytes = stream.read(8)
        if len(length_bytes) != 8:
            raise ValueError(f"truncated safetensors header: {shard}")
        length = int.from_bytes(length_bytes, "little")
        if not 0 < length <= 100 * 1024 * 1024:
            raise ValueError(f"invalid safetensors header length: {shard}")
        header = json.loads(stream.read(length))
    if not isinstance(header, dict):
        raise ValueError(f"invalid safetensors header: {shard}")
    return 8 + length, header


def _copy_ranges(
    output: Path,
    tensors: Iterable[tuple[str, dict, Path, int, int]],
) -> None:
    """Write a valid safetensors shard by copying source ranges in bounded chunks."""
    entries = list(tensors)
    header: dict[str, dict] = {"__metadata__": {"format": "mlx"}}
    cursor = 0
    for name, info, _source, _offset, length in entries:
        if length < 0 or name in header:
            raise ValueError(f"invalid or duplicate output tensor: {name}")
        header[name] = {
            "dtype": info["dtype"],
            "shape": info["shape"],
            "data_offsets": [cursor, cursor + length],
        }
        cursor += length
    encoded = json.dumps(header, separators=(",", ":")).encode("utf-8")
    encoded += b" " * ((-len(encoded)) % 8)
    with output.open("wb") as destination:
        destination.write(len(encoded).to_bytes(8, "little"))
        destination.write(encoded)
        for _name, _info, source, offset, length in entries:
            with source.open("rb") as stream:
                stream.seek(offset)
                remaining = length
                while remaining:
                    chunk = stream.read(min(8 * 1024 * 1024, remaining))
                    if not chunk:
                        raise ValueError(f"unexpected end of safetensors shard: {source}")
                    destination.write(chunk)
                    remaining -= len(chunk)


def prepare_qwen4_ssd_checkpoint(source: str | Path) -> Path:
    """Build a managed SSD view without importing mlx-vlm or materializing weights."""
    source = Path(source).expanduser().resolve(strict=True)
    destination = source / ".minimlx-ssd"
    if destination.exists():
        raise FileExistsError(f"SSD copy already exists: {destination}")
    config = json.loads((source / "config.json").read_text())
    if config.get("model_type") not in {"qwen4_exp", "qwen4_moe"}:
        raise ValueError("MiniMLX Qwen4 repacking requires model_type=qwen4_exp")
    index_path = source / "model.safetensors.index.json"
    index = json.loads(index_path.read_text())
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError("Qwen4 checkpoint has no safetensors weight map")

    headers: dict[str, tuple[int, dict]] = {}
    records = {}
    source_size = 0
    for name, filename in weight_map.items():
        shard_name = Path(filename)
        shard = (source / shard_name).resolve(strict=True)
        if shard_name.is_absolute() or not shard.is_relative_to(source):
            raise ValueError(f"weight shard escapes checkpoint directory: {filename!r}")
        if filename not in headers:
            headers[filename] = _tensor_header(shard)
        payload_start, header = headers[filename]
        info = header.get(name)
        if not isinstance(info, dict):
            raise ValueError(f"tensor missing from safetensors shard: {name}")
        offsets = info.get("data_offsets")
        shape = info.get("shape")
        if (
            not isinstance(offsets, list)
            or len(offsets) != 2
            or not all(isinstance(value, int) and value >= 0 for value in offsets)
            or offsets[1] < offsets[0]
            or not isinstance(shape, list)
        ):
            raise ValueError(f"invalid safetensors tensor metadata: {name}")
        byte_length = offsets[1] - offsets[0]
        if shard.stat().st_size < payload_start + offsets[1]:
            raise ValueError(f"tensor byte range exceeds source shard: {name}")
        records[name] = (
            info,
            shard,
            payload_start + offsets[0],
            byte_length,
        )
        source_size += byte_length

    expert_layers: dict[int, dict[tuple[str, str], tuple]] = {}
    resident = []
    for name, record in records.items():
        match = _EXPERT.fullmatch(name)
        if match:
            layer, projection, parameter = int(match.group(1)), match.group(2), match.group(3)
            expert_layers.setdefault(layer, {})[(projection, parameter)] = record
        elif ".ngram_embedding." not in name:
            resident.append((name, *record))
    if not expert_layers:
        raise ValueError("no Qwen4-Exp stacked switch_mlp expert tensors were found")
    has_ple = any(".ngram_embedding." in name for name in records)
    if has_ple:
        # The managed checkpoint omits these large tensors from resident
        # shards. Refuse to produce a model that would silently run with an
        # uninitialized PLE table when its quantization layout is unsupported.
        from .ple_offload import supports_paged_ple

        if not supports_paged_ple(destination):
            raise ValueError(
                "Qwen4 PLE paging supports only the validated 4-bit affine and "
                "NVFP4 layouts; refusing to drop unsupported PLE tensors."
            )

    expert_counts = set()
    for layer, tensors in expert_layers.items():
        for projection in _PROJECTIONS:
            record = tensors.get((projection, "weight"))
            if record is None or not record[0].get("shape"):
                raise ValueError(f"layer {layer} is missing {projection}.weight")
            expert_counts.add(int(record[0]["shape"][0]))
    if len(expert_counts) != 1:
        raise ValueError("expert tensor stacks disagree on the expert count")
    num_experts = expert_counts.pop()
    if num_experts <= 0:
        raise ValueError("Qwen4-Exp checkpoint declares an empty expert stack")

    estimated_bytes = sum(record[3] for _name, *record in resident)
    estimated_bytes += sum(record[3] for tensors in expert_layers.values() for record in tensors.values())
    if shutil.disk_usage(source).free < int(estimated_bytes * 1.02):
        raise OSError(
            "Insufficient free disk space for the managed SSD checkpoint "
            f"({estimated_bytes / 1e9:.1f} GB of tensor data required)."
        )

    staging = Path(tempfile.mkdtemp(prefix=".minimlx-ssd-preparing-", dir=source))
    try:
        resident_budget = 5 * 1024**3
        resident_batch = []
        resident_bytes = 0
        resident_files = []
        resident_weight_map: dict[str, str] = {}
        resident_tensor_bytes = 0
        resident_number = 0

        def flush_resident() -> None:
            nonlocal resident_batch, resident_bytes, resident_number
            nonlocal resident_tensor_bytes
            if not resident_batch:
                return
            resident_number += 1
            filename = f"resident-{resident_number:04d}.safetensors"
            _copy_ranges(staging / filename, resident_batch)
            resident_files.append(filename)
            for name, _info, _shard, _offset, length in resident_batch:
                if name in resident_weight_map:
                    raise ValueError(f"duplicate resident tensor: {name}")
                resident_weight_map[name] = filename
                resident_tensor_bytes += length
            resident_batch = []
            resident_bytes = 0

        for name, info, shard, offset, length in resident:
            if resident_batch and resident_bytes + length > resident_budget:
                flush_resident()
            resident_batch.append((name, info, shard, offset, length))
            resident_bytes += length
        flush_resident()

        expert_dir = staging / "experts"
        expert_dir.mkdir()
        for layer, tensors in sorted(expert_layers.items()):
            output_tensors = []
            for expert in range(num_experts):
                for projection in sorted(_PROJECTIONS):
                    for parameter in ("weight", "scales", "biases"):
                        record = tensors.get((projection, parameter))
                        if record is None:
                            continue
                        info, shard, offset, length = record
                        shape = info["shape"]
                        if not shape or int(shape[0]) != num_experts or length % num_experts:
                            raise ValueError(
                                f"invalid stacked expert tensor layout: layer {layer} {projection}.{parameter}"
                            )
                        row_length = length // num_experts
                        expert_info = {**info, "shape": shape[1:]}
                        output_tensors.append((
                            f"e{expert}.{projection}.{parameter}",
                            expert_info,
                            shard,
                            offset + expert * row_length,
                            row_length,
                        ))
            _copy_ranges(
                expert_dir / f"layer_{layer:04d}.safetensors",
                output_tensors,
            )

        for item in source.iterdir():
            if item.is_symlink():
                raise ValueError(f"unexpected symbolic link in checkpoint: {item}")
            if item.is_file() and item.suffix != ".safetensors" and item.name != index_path.name:
                shutil.copy2(item, staging / item.name)
            elif item.is_dir() and not item.name.startswith("."):
                shutil.copytree(
                    item,
                    staging / item.name,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
                )

        # The Qwen4 vision adapter and MLX-LM processor helpers use the
        # standard index to locate resident visual tensors. Keep only tensors
        # physically present in this paged view; experts and PLE shards are
        # intentionally absent and are served by their separate stores.
        (staging / "model.safetensors.index.json").write_text(json.dumps({
            "metadata": {"total_size": resident_tensor_bytes},
            "weight_map": resident_weight_map,
        }, indent=2) + "\n")

        (staging / "offload_index.json").write_text(json.dumps({
            "layers": sorted(expert_layers), "num_experts": num_experts,
        }, indent=2) + "\n")
        (staging / ".minimlx-ssd-manifest.json").write_text(json.dumps({
            "version": 2,
            "resident": resident_files,
            "expert_layers": sorted(expert_layers),
            "num_experts": num_experts,
            "source_index_bytes": index_path.stat().st_size,
        }, indent=2) + "\n")
        os.rename(staging, destination)
        return destination
    finally:
        if staging.exists():
            shutil.rmtree(staging)
