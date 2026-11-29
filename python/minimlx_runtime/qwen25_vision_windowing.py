"""CPU-only Qwen2.5-VL visual window permutation helpers."""

from __future__ import annotations

from typing import Iterable

import numpy as np


def qwen25_window_index(
    grid_thw: Iterable[Iterable[int]],
    *,
    window_size: int,
    spatial_merge_size: int,
    patch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Match Qwen2.5-VL's merged-patch window ordering and cumulative lengths.

    The index addresses groups of ``spatial_merge_size ** 2`` patch tokens,
    exactly as the vision tower applies it before flattening those groups.
    """
    if window_size <= 0 or spatial_merge_size <= 0 or patch_size <= 0:
        raise ValueError("window_size, spatial_merge_size and patch_size must be positive")
    merge_unit = spatial_merge_size**2
    window_unit = window_size // spatial_merge_size // patch_size
    if window_unit <= 0:
        raise ValueError("window_size must cover at least one merged spatial patch")

    rows: list[np.ndarray] = []
    cumulative_lengths = [0]
    group_offset = 0
    for item in grid_thw:
        if len(item) != 3:
            raise ValueError("each Qwen2.5-VL grid entry must be (t, h, w)")
        frames, height, width = (int(value) for value in item)
        if min(frames, height, width) <= 0:
            raise ValueError("Qwen2.5-VL grid dimensions must be positive")
        if height % spatial_merge_size or width % spatial_merge_size:
            raise ValueError("Qwen2.5-VL spatial grid must be divisible by merge size")

        merged_h, merged_w = height // spatial_merge_size, width // spatial_merge_size
        indices = np.arange(frames * merged_h * merged_w, dtype=np.int64).reshape(
            frames, merged_h, merged_w
        )
        # Keep upstream's padding convention, including a full window when
        # the dimension is already divisible by the window unit.
        pad_h = window_unit - merged_h % window_unit
        pad_w = window_unit - merged_w % window_unit
        num_windows_h = (merged_h + pad_h) // window_unit
        num_windows_w = (merged_w + pad_w) // window_unit
        padded = np.pad(
            indices,
            ((0, 0), (0, pad_h), (0, pad_w)),
            mode="constant",
            constant_values=-1,
        )
        partitioned = padded.reshape(
            frames,
            num_windows_h,
            window_unit,
            num_windows_w,
            window_unit,
        ).transpose(0, 1, 3, 2, 4)
        flat = partitioned.reshape(-1)
        valid = flat[flat >= 0]
        rows.append(valid + group_offset)

        counts = np.sum(partitioned >= 0, axis=(3, 4)).reshape(-1)
        for count in counts:
            cumulative_lengths.append(
                cumulative_lengths[-1] + int(count) * merge_unit
            )
        group_offset += frames * merged_h * merged_w

    if not rows:
        raise ValueError("at least one Qwen2.5-VL grid is required")
    ordered_groups = np.concatenate(rows)
    # Empty padded windows produce repeated offsets; upstream removes duplicate
    # cumulative values while retaining their first occurrence.
    unique = np.asarray(list(dict.fromkeys(cumulative_lengths)), dtype=np.int32)
    return ordered_groups, unique


def qwen25_inverse_window_index(window_index: np.ndarray) -> np.ndarray:
    """Return the inverse permutation used to restore original patch order."""
    index = np.asarray(window_index, dtype=np.int64)
    if index.ndim != 1 or not np.array_equal(np.sort(index), np.arange(index.size)):
        raise ValueError("window_index must be a permutation of 0..N-1")
    return np.argsort(index)


__all__ = ["qwen25_inverse_window_index", "qwen25_window_index"]
