"""Create a managed, hard-linked view with Qwen4 PLE rows read from SSD."""
from __future__ import annotations

import json
import math
import mmap
import os
import shutil
import struct
import tempfile
import threading
from collections import OrderedDict
from pathlib import Path

import numpy as np

PLE_MARKER = ".ple.ple_embedding.ngram_embedding."
_DTYPES = {"U32": np.dtype("<u4"), "BF16": np.dtype("<u2"), "U8": np.dtype("u1")}
_PLE_LAYOUTS = {
    (4, 64, "affine"): (("weight", "U32"), ("scales", "BF16"), ("biases", "BF16")),
    (4, 32, "affine"): (("weight", "U32"), ("scales", "BF16"), ("biases", "BF16")),
    (4, 16, "nvfp4"): (("weight", "U32"), ("scales", "U8")),
}


def build_quantized_ple_manifest(
    model_path: str | Path, output_path: str | Path, *, cache_rows: int = 0
):
    """Index supported Qwen4 PLE tensors using MiniMLX-owned metadata handling."""
    model_path = Path(model_path).resolve(strict=True)
    output_path = Path(output_path).resolve()
    index = json.loads((model_path / "model.safetensors.index.json").read_text())
    config = json.loads((model_path / "config.json").read_text())
    weight_map = index.get("weight_map") or {}
    prefixes = {
        key.rsplit(".", 1)[0] for key in weight_map if PLE_MARKER in key
    }
    if not prefixes:
        raise ValueError("checkpoint contains no Qwen4-Exp PLE shards")

    headers = {}

    def tensor_descriptor(key):
        filename = weight_map[key]
        if filename not in headers:
            path = (model_path / filename).resolve(strict=True)
            if not path.is_relative_to(model_path):
                raise ValueError(
                    f"PLE shard escapes the checkpoint directory: {filename!r}"
                )
            with path.open("rb") as stream:
                header_size = struct.unpack("<Q", stream.read(8))[0]
                if not 0 < header_size <= 100 * 1024 * 1024:
                    raise ValueError(f"invalid safetensors header size: {filename!r}")
                headers[filename] = (
                    8 + header_size,
                    json.loads(stream.read(header_size)),
                )
        payload_start, header = headers[filename]
        try:
            info = header[key]
            start, end = (int(value) for value in info["data_offsets"])
            if start < 0 or end < start:
                raise ValueError
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"invalid safetensors entry for PLE tensor {key!r}") from exc
        if (model_path / filename).stat().st_size < payload_start + end:
            raise ValueError(f"PLE tensor {key!r} exceeds its safetensors shard")
        return {
            "file": filename,
            "offset": payload_start + start,
            "dtype": info["dtype"],
            "shape": info["shape"],
        }

    quantization = config.get("quantization_config") or config.get("quantization", {})
    shards = []
    row_start = 0
    manifest_quantization = None
    tensor_layout = None
    for prefix in sorted(prefixes, key=lambda value: int(value.rsplit(".", 1)[1])):
        params = quantization.get(prefix, quantization)
        current_quantization = {
            key: params.get(key) for key in ("bits", "group_size", "mode")
        }
        layout_key = tuple(
            current_quantization[key] for key in ("bits", "group_size", "mode")
        )
        try:
            current_layout = _PLE_LAYOUTS[layout_key]
        except KeyError as exc:
            raise ValueError(
                f"unsupported PLE quantization: {current_quantization}"
            ) from exc
        if manifest_quantization is None:
            manifest_quantization = current_quantization
            tensor_layout = current_layout
        elif current_quantization != manifest_quantization:
            raise ValueError("all PLE shards must use the same quantization")

        tensors = {
            name: tensor_descriptor(f"{prefix}.{name}")
            for name, _ in tensor_layout
        }
        if any(tensors[name]["dtype"] != dtype for name, dtype in tensor_layout):
            raise ValueError(f"PLE tensor {prefix!r} has an invalid Q4 dtype layout")
        weight = tensors["weight"]
        shape = weight["shape"]
        if len(shape) != 2 or int(shape[1]) % 4:
            raise ValueError(f"PLE tensor {prefix!r} has an invalid Q4 shape layout")
        count = int(shape[0])
        row_width = int(shape[1]) * 8
        groups = row_width // int(current_quantization["group_size"])
        if any(
            tensors[name]["shape"] != [count, groups]
            for name, _ in tensor_layout
            if name != "weight"
        ):
            raise ValueError(f"PLE tensor {prefix!r} has an invalid Q4 shape layout")
        shards.append({"row_start": row_start, "row_count": count, **tensors})
        row_start += count

    manifest = {
        "version": 2,
        "source_root": os.path.relpath(model_path, output_path.parent),
        "layout": "safetensors_ranges",
        "row_width": int(shards[0]["weight"]["shape"][1]) * 8,
        "row_count": row_start,
        "quantization": manifest_quantization,
        "cache_rows": int(cache_rows),
        "shards": shards,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def supports_paged_ple(paged: str | Path) -> bool:
    """Check whether the source PLE tensors use a row-store-supported layout."""
    try:
        paged = Path(paged)
        source = paged.parent
        config = json.loads((source / "config.json").read_text())
        index = json.loads((source / "model.safetensors.index.json").read_text())
        if config.get("model_type") not in {"qwen4_exp", "qwen4_moe"}:
            return False
        prefixes = {name.rsplit(".", 1)[0] for name in index["weight_map"] if PLE_MARKER in name}
        if not prefixes:
            return False
        quant = config.get("quantization_config") or config.get("quantization", {})
        layouts = {
            (params.get("bits"), params.get("group_size"), params.get("mode"))
            for prefix in prefixes
            for params in [quant.get(prefix, quant)]
        }
        return bool(layouts) and len(layouts) == 1 and all(layout in _PLE_LAYOUTS for layout in layouts)
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        return False


class QuantizedPLEStore:
    """Read quantized PLE rows from safetensors ranges on demand."""

    def __init__(self, manifest_path: str | Path):
        manifest_path = Path(manifest_path).resolve(strict=True)
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("version") != 2 or manifest.get("layout") != "safetensors_ranges":
            raise ValueError("unsupported MiniMLX PLE manifest")
        quant = manifest["quantization"]
        layout_key = tuple(quant.get(key) for key in ("bits", "group_size", "mode"))
        try:
            self._tensor_layout = _PLE_LAYOUTS[layout_key]
        except KeyError as exc:
            raise ValueError(f"unsupported PLE quantization: {quant}") from exc
        self._tensor_names = tuple(name for name, _ in self._tensor_layout)
        self._group_size = int(quant["group_size"])
        self.row_width = int(manifest["row_width"])
        self.row_count = int(manifest["row_count"])
        self.cache_rows = max(0, int(manifest.get("cache_rows", 0)))
        if self.row_width <= 0 or self.row_width % self._group_size:
            raise ValueError("invalid PLE row width")
        self._cache = OrderedDict()
        self._lock = threading.RLock()
        self._maps: dict[Path, mmap.mmap] = {}
        self._shards = []
        source_root = Path(manifest["source_root"])
        if not source_root.is_absolute():
            source_root = (manifest_path.parent / source_root).resolve()
        expected_start = 0
        try:
            for entry in manifest["shards"]:
                start, count = int(entry["row_start"]), int(entry["row_count"])
                if start != expected_start or count <= 0:
                    raise ValueError("PLE shards must be positive, contiguous, and ordered")
                arrays = {}
                for name, expected_dtype in self._tensor_layout:
                    tensor = entry[name]
                    if tensor["dtype"] != expected_dtype:
                        raise ValueError(f"unexpected {name} dtype: {tensor['dtype']}")
                    filename = Path(tensor["file"])
                    if filename.is_absolute() or filename.name != str(filename):
                        raise ValueError("PLE tensor files must be filenames under source_root")
                    path = (source_root / filename).resolve(strict=True)
                    if not path.is_relative_to(source_root):
                        raise ValueError("PLE tensor path escapes source_root")
                    offset = int(tensor["offset"])
                    shape = tuple(int(dim) for dim in tensor["shape"])
                    if not shape or shape[0] != count or any(dim < 0 for dim in shape):
                        raise ValueError(f"invalid {name} tensor shape")
                    dtype = _DTYPES[expected_dtype]
                    byte_count = math.prod(shape) * dtype.itemsize
                    if offset < 0 or path.stat().st_size < offset + byte_count:
                        raise ValueError(f"{name} byte range exceeds {path}")
                    if path not in self._maps:
                        with path.open("rb") as stream:
                            self._maps[path] = mmap.mmap(
                                stream.fileno(), 0, access=mmap.ACCESS_READ
                            )
                    arrays[name] = np.ndarray(
                        shape, dtype=dtype, buffer=self._maps[path], offset=offset
                    )
                if arrays["weight"].shape[1] * 8 != self.row_width:
                    raise ValueError("packed PLE weight width does not match row_width")
                groups = self.row_width // self._group_size
                if any(
                    arrays[name].shape[1:] != (groups,)
                    for name in self._tensor_names
                    if name != "weight"
                ):
                    raise ValueError("PLE auxiliary tensor shape does not match group size")
                self._shards.append((start, start + count, arrays))
                expected_start += count
            if expected_start != self.row_count:
                raise ValueError("PLE manifest row_count does not match its shards")
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        with self._lock:
            self._cache.clear()
            self._shards.clear()
            for mapped in self._maps.values():
                mapped.close()
            self._maps.clear()

    def _read_rows(self, row_ids):
        ids = np.asarray(row_ids, dtype=np.int64).reshape(-1)
        rows = [None] * len(ids)
        missing_ids = []
        missing_positions = []
        for position, row_id in enumerate(ids.tolist()):
            cached = self._cache.get(row_id)
            if cached is None:
                missing_ids.append(row_id)
                missing_positions.append(position)
            else:
                self._cache.move_to_end(row_id)
                rows[position] = cached

        if missing_ids:
            missing = np.asarray(missing_ids, dtype=np.int64)
            loaded = [None] * len(missing)
            for start, end, arrays in self._shards:
                selected = np.flatnonzero((missing >= start) & (missing < end))
                if not selected.size:
                    continue
                local = missing[selected] - start
                columns = [np.array(arrays[name][local], copy=True) for name in self._tensor_names]
                for out_index, row in zip(selected.tolist(), zip(*columns)):
                    loaded[out_index] = tuple(row)
            if any(row is None for row in loaded):
                raise IndexError("PLE row is outside the mmap table")
            for position, row_id, row in zip(missing_positions, missing_ids, loaded):
                rows[position] = row
                if self.cache_rows:
                    self._cache[row_id] = row
                    self._cache.move_to_end(row_id)
                    while len(self._cache) > self.cache_rows:
                        self._cache.popitem(last=False)
        return tuple(np.stack([row[index] for row in rows]) for index in range(len(self._tensor_layout)))

    def __call__(self, row_ids):
        import mlx.core as mx

        ids = np.asarray(row_ids).astype(np.int64, copy=False)
        if ids.size and (ids.min() < 0 or ids.max() >= self.row_count):
            raise IndexError("PLE row is outside the mmap table")
        if not ids.size:
            return mx.zeros((*ids.shape, self.row_width), dtype=mx.bfloat16)
        with self._lock:
            unique, inverse = np.unique(ids.reshape(-1), return_inverse=True)
            rows = self._read_rows(unique)
        packed = mx.array(rows[0], dtype=mx.uint32)
        if self._tensor_layout[1][1] == "U8":
            scales = mx.array(rows[1], dtype=mx.uint8)
            values = mx.dequantize(
                packed, scales, group_size=16, bits=4, mode="nvfp4"
            )
        else:
            scales = mx.array(
                (rows[1].astype(np.uint32) << 16).view(np.float32)
            ).astype(mx.bfloat16)
            biases = mx.array(
                (rows[2].astype(np.uint32) << 16).view(np.float32)
            ).astype(mx.bfloat16)
            values = mx.dequantize(
                packed, scales, biases, group_size=self._group_size, bits=4
            )
        values = values[mx.array(inverse, dtype=mx.int64)]
        return values.reshape(*ids.shape, self.row_width)


class _PagedPLEHead:
    def __init__(self, store: QuantizedPLEStore, row_offset: int, row_count: int):
        self.store = store
        self.row_offset = int(row_offset)
        self.row_count = int(row_count)

    def __call__(self, row_ids):
        return self.store(np.asarray(row_ids) + self.row_offset)


def install_paged_ple_embeddings(model, manifest_path: str | Path) -> QuantizedPLEStore:
    """Replace Qwen4-Exp resident embedding modules with row-backed callables."""
    layers = getattr(getattr(model, "model", model), "layers", ())
    stores = []
    try:
        for layer in layers:
            ple = getattr(layer, "ple", None)
            if ple is None:
                continue
            embedding = ple.ple_embedding
            store = QuantizedPLEStore(manifest_path)
            sizes = [int(size) for size in embedding.head_vocab_sizes]
            if sum(sizes) > store.row_count or len(sizes) != len(embedding.ngram_embedding):
                store.close()
                raise ValueError("PLE manifest layout does not match MLX-LM Qwen4 head sizes")
            heads = []
            offset = 0
            for size in sizes:
                heads.append(_PagedPLEHead(store, offset, size))
                offset += size
            object.__setattr__(embedding, "ngram_embedding", heads)
            stores.append(store)
        if not stores:
            raise ValueError("MLX-LM Qwen4 model has no PLE layer to page")
        if len(stores) != 1:
            # Each current manifest represents one PLE layer. Fail closed if
            # future Qwen4 configs add more layers rather than sharing wrong rows.
            raise ValueError("one PLE manifest per layer is required")
        return stores[0]
    except BaseException:
        for store in stores:
            store.close()
        raise


def prepare_paged_ple_view(paged: str | Path) -> Path:
    """Build metadata and hard links only; never rewrite checkpoint payloads."""
    paged = Path(paged).resolve(strict=True)
    source = paged.parent
    view = paged / ".minimlx-ple-view"
    if view.is_symlink():
        raise RuntimeError("PLE view must not be a symbolic link")
    if (view / ".minimlx-ple-ready").is_file():
        return view
    if view.exists():
        raise RuntimeError(f"Incomplete PLE view: {view}")

    config = json.loads((paged / "config.json").read_text())
    index = json.loads((source / "model.safetensors.index.json").read_text())
    if config.get("model_type") not in {"qwen4_exp", "qwen4_moe"} or not any(
        PLE_MARKER in name for name in index.get("weight_map", {})
    ):
        raise ValueError("Checkpoint does not contain supported Qwen4 PLE weights")
    staging = Path(tempfile.mkdtemp(prefix=".minimlx-ple-preparing-", dir=paged))
    try:
        build_quantized_ple_manifest(source, staging / "ple-store.json", cache_rows=8192)
        for item in paged.iterdir():
            if item.is_symlink():
                raise ValueError(f"Unexpected symlink in paged checkpoint: {item}")
            if item.name == "experts":
                (staging / "experts").mkdir()
                for expert in item.iterdir():
                    if expert.is_symlink() or not expert.is_file():
                        raise ValueError(f"Invalid expert file: {expert}")
                    os.link(expert, staging / "experts" / expert.name)
            elif item.is_file() and item.name.startswith("resident-") and item.suffix == ".safetensors":
                os.link(item, staging / item.name)
            elif item.is_file() and item.name not in {"config.json", "model.safetensors.index.json"} and item.suffix != ".safetensors":
                shutil.copy2(item, staging / item.name)

        if not list(staging.glob("resident-*.safetensors")) or not (staging / "offload_index.json").is_file():
            raise ValueError("Incomplete paged model: missing resident weights or expert index")
        config.setdefault("text_config", {})["ple_storage"] = {
            "manifest": "ple-store.json", "cache_rows": 8192,
        }
        for field in ("quantization", "quantization_config"):
            if isinstance(config.get(field), dict):
                config[field] = {key: value for key, value in config[field].items() if PLE_MARKER not in key}
        (staging / "config.json").write_text(json.dumps(config, indent=2) + "\n")
        (staging / ".minimlx-ple-ready").write_text("1\n")
        try:
            os.rename(staging, view)
        except OSError:
            if view.is_symlink() or not (view / ".minimlx-ple-ready").is_file():
                raise
        return view
    finally:
        if staging.exists():
            shutil.rmtree(staging)
