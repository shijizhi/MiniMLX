"""Headless storage contracts for DeepSeek V4.1 Flash 1017.

This module deliberately stops at tensor layout and cache management.  The
MLX executor is family-specific and must not be inferred from Qwen3.8 code.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from .offload import Qwen38OffloadSession


@dataclass(frozen=True)
class DeepSeek41TensorLayout:
    encoder: tuple[str, ...] = ()
    decoder: tuple[str, ...] = ()
    routed_experts: tuple[str, ...] = ()
    engram: tuple[str, ...] = ()
    sparse_indexer: tuple[str, ...] = ()
    hyper_connections: tuple[str, ...] = ()
    dspark: tuple[str, ...] = ()
    other: tuple[str, ...] = ()

    @classmethod
    def from_tensor_names(cls, names: Iterable[str]) -> "DeepSeek41TensorLayout":
        groups: dict[str, list[str]] = {
            "encoder": [],
            "decoder": [],
            "routed_experts": [],
            "engram": [],
            "sparse_indexer": [],
            "hyper_connections": [],
            "dspark": [],
            "other": [],
        }
        for name in sorted(set(names)):
            lowered = name.lower()
            if "engram" in lowered or "ngram" in lowered:
                group = "engram"
            elif any(token in lowered for token in ("indexer", "sparse_attention", "mla")):
                group = "sparse_indexer"
            elif any(token in lowered for token in ("hyper", "hc_", "hyper_connection")):
                group = "hyper_connections"
            elif any(token in lowered for token in ("dspark", "draft", "mtp")):
                group = "dspark"
            elif ".experts." in lowered or ".expert." in lowered:
                group = "routed_experts"
            elif "encoder" in lowered:
                group = "encoder"
            elif "decoder" in lowered or ".layers." in lowered:
                group = "decoder"
            else:
                group = "other"
            groups[group].append(name)
        return cls(**{key: tuple(value) for key, value in groups.items()})

    @classmethod
    def from_safetensors_index(cls, index_path: str | Path) -> "DeepSeek41TensorLayout":
        index = json.loads(Path(index_path).read_text())
        weight_map = index.get("weight_map") if isinstance(index, dict) else None
        if not isinstance(weight_map, dict):
            raise ValueError("safetensors index must contain a weight_map object")
        return cls.from_tensor_names(weight_map.keys())


@dataclass(frozen=True)
class DeepSeek41CacheBudget:
    """Separate budgets because Engram and compressed KV have different access patterns."""

    resident_bytes: int
    encoder_bytes: int
    decoder_kv_bytes: int
    engram_page_bytes: int

    def __post_init__(self) -> None:
        if min(
            self.resident_bytes,
            self.encoder_bytes,
            self.decoder_kv_bytes,
            self.engram_page_bytes,
        ) < 0:
            raise ValueError("DeepSeek cache budgets must be non-negative")
        if self.encoder_bytes + self.decoder_kv_bytes + self.engram_page_bytes > self.resident_bytes:
            raise ValueError("DeepSeek cache budgets exceed resident budget")


class EngramPageStore:
    """Page-oriented access to one or more indexed Engram tensors."""

    def __init__(
        self,
        session: Qwen38OffloadSession,
        tensors: tuple[str, ...],
        *,
        page_rows: int = 4096,
    ) -> None:
        if not tensors:
            raise ValueError("EngramPageStore requires at least one tensor")
        if page_rows <= 0:
            raise ValueError("page_rows must be positive")
        self.session = session
        self.tensors = tensors
        self.page_rows = page_rows

    def read_page(self, tensor: str, page: int):
        if tensor not in self.tensors:
            raise KeyError(f"tensor is not an Engram tensor: {tensor}")
        if page < 0:
            raise ValueError("page must be non-negative")
        region = self.session.store.region(tensor)
        if not region.shape:
            raise ValueError(f"Engram tensor has no shape metadata: {tensor}")
        rows = region.shape[0]
        start = page * self.page_rows
        if start >= rows:
            raise ValueError(f"Engram page is outside tensor: {tensor} page={page}")
        count = min(self.page_rows, rows - start)
        row_bytes = region.length // rows
        return self.session.read_array_slice(
            tensor,
            offset=start * row_bytes,
            length=count * row_bytes,
            shape=(count, *region.shape[1:]),
        )

    def read_rows(self, tensor: str, rows):
        """Read selected first-axis rows, coalescing adjacent row indices.

        Engram hashes address a sparse set of rows in tables too large to
        materialize.  Sorting only the I/O plan (not the returned result)
        lets the mmap-backed session combine neighboring rows into fewer
        reads while preserving the caller's order and duplicate indices.
        """
        import numpy as np

        if tensor not in self.tensors:
            raise KeyError(f"tensor is not an Engram tensor: {tensor}")
        region = self.session.store.region(tensor)
        if not region.shape:
            raise ValueError(f"Engram tensor has no shape metadata: {tensor}")
        row_count = int(region.shape[0])
        raw_requested = np.asarray(rows)
        if raw_requested.ndim != 1 or raw_requested.dtype.kind not in "iu":
            raise ValueError("Engram row indices must be a one-dimensional sequence")
        if raw_requested.dtype.kind == "u" and raw_requested.size and np.any(
            raw_requested >= row_count
        ):
            raise ValueError("Engram row index is outside the tensor")
        requested = raw_requested.astype(np.int64, copy=False)
        if requested.size == 0:
            dtype = np.uint8 if str(region.dtype).startswith("F8_") else None
            if dtype is None:
                # Ask the session for its canonical dtype mapping without
                # reading model data; empty results are uncommon in decode.
                dtype = self.session.read_array_slice(
                    tensor, offset=0, length=0,
                    shape=(0, *region.shape[1:]),
                ).dtype
            return np.empty((0, *region.shape[1:]), dtype=dtype)
        if np.any(requested < 0) or np.any(requested >= row_count):
            raise ValueError("Engram row index is outside the tensor")
        row_bytes, remainder = divmod(int(region.length), row_count)
        if remainder:
            raise ValueError("Engram tensor byte length is not divisible by row count")

        unique_sorted = np.unique(requested)
        runs: list[tuple[int, int]] = []
        run_start = previous = int(unique_sorted[0])
        for value in unique_sorted[1:]:
            current = int(value)
            if current != previous + 1:
                runs.append((run_start, previous + 1))
                run_start = current
            previous = current
        runs.append((run_start, previous + 1))

        pieces = []
        for start, stop in runs:
            pieces.append(
                self.session.read_array_slice(
                    tensor,
                    offset=start * row_bytes,
                    length=(stop - start) * row_bytes,
                    shape=(stop - start, *region.shape[1:]),
                )
            )
        selected_rows = np.concatenate(pieces, axis=0)
        unique_to_output = {
            int(row): index for index, row in enumerate(unique_sorted)
        }
        sorted_positions = np.fromiter(
            (unique_to_output[int(row)] for row in requested),
            dtype=np.intp,
            count=requested.size,
        )
        return selected_rows[sorted_positions]
