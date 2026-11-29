"""DeepSeek V4.1 image-aware local-attention index construction.

The returned indices are consumed by MLX-LM DeepSeek ``Attention``. They
encode the visibility used by mlx-vlm's DeepSeek image mask without carrying a
VLM mask object through the target model.
"""

from __future__ import annotations

import numpy as np


def deepseek41_image_window_indices(
    input_ids,
    *,
    vocab_size: int,
    window_size: int,
    max_image_tokens: int,
) -> np.ndarray:
    """Build compact per-query key indices for one image-bearing prefill.

    Indices address the full ``LayerCache.update_window`` return value for an
    empty cache. The construction mirrors mlx-vlm's ``get_image_visible`` and
    ``create_image_attention_mask`` semantics; in particular, it preserves
    their behavior for every query row in an image-bearing sample. ``-1`` pads
    rows to a common width and is already understood by MLX-LM sparse attention.

    DeepSeek V4 requires image sentinels to be included in a single cold
    prefill, so callers must not use this helper for a populated cache.
    """
    tokens = np.asarray(input_ids)
    if tokens.ndim != 2:
        raise ValueError("input_ids must have shape [batch, sequence]")
    if vocab_size <= 0 or window_size <= 0 or max_image_tokens <= 0:
        raise ValueError("vocab_size, window_size and max_image_tokens must be positive")

    batch, length = tokens.shape
    if length == 0:
        return np.empty((batch, 0, 0), dtype=np.int32)

    rows: list[list[list[int]]] = []
    max_width = 0
    image_start_id = int(vocab_size)
    image_end_id = int(vocab_size) + 4

    positions = np.arange(length, dtype=np.int64)
    for sample in tokens:
        has_image = bool(np.any(sample >= vocab_size))
        starts_mask = sample == image_start_id
        ends_mask = sample == image_end_id
        valid = (np.cumsum(starts_mask) > np.cumsum(ends_mask)) | ends_mask
        starts = np.maximum.accumulate(np.where(starts_mask, positions, 0))
        left = np.minimum((positions - starts) * valid, max_image_tokens - 1)
        ends = np.where(ends_mask, positions, length)
        ends = np.minimum.accumulate(ends[::-1])[::-1]
        right = np.minimum((ends - positions) * valid, max_image_tokens)
        sample_rows: list[list[int]] = []
        for query in range(length):
            if not has_image:
                start, end = max(0, query - window_size + 1), query
            else:
                left_extension = max(int(left[query]) - (window_size - 1), 0)
                start = max(query - (window_size - 1) - left_extension, 0)
                end = min(query + int(right[query]), length - 1)
            visible = list(range(start, end + 1))
            sample_rows.append(visible)
            max_width = max(max_width, len(visible))
        rows.append(sample_rows)

    output = np.full((batch, length, max_width), -1, dtype=np.int32)
    for sample_idx, sample_rows in enumerate(rows):
        for query, visible in enumerate(sample_rows):
            output[sample_idx, query, : len(visible)] = visible
    return output


def deepseek41_image_window_indices_mx(
    input_ids,
    *,
    vocab_size: int,
    window_size: int,
    max_image_tokens: int,
):
    """MLX version for the DeepSeek MLX-LM target's sparse attention input.

    This is only valid for a cold prefill. Callers enforce that the target
    cache has offset zero before using image sentinels.
    """
    import mlx.core as mx

    batch, length = input_ids.shape
    if length == 0:
        return mx.zeros((batch, 0, 0), dtype=mx.int32)

    positions = mx.arange(length, dtype=mx.int32)[None, :]
    starts_mask = input_ids == vocab_size
    ends_mask = input_ids == vocab_size + 4
    valid = (mx.cumsum(starts_mask, axis=1) > mx.cumsum(ends_mask, axis=1)) | ends_mask
    starts = mx.cummax(mx.where(starts_mask, positions, 0), axis=1)
    left = mx.minimum((positions - starts) * valid, max_image_tokens - 1)
    ends = mx.where(ends_mask, positions, length)
    ends = mx.cummin(ends[:, ::-1], axis=1)[:, ::-1]
    right = mx.minimum((ends - positions) * valid, max_image_tokens)
    left_extension = mx.maximum(left - (window_size - 1), 0)
    image_start = mx.maximum(positions - (window_size - 1) - left_extension, 0)
    image_end = mx.minimum(positions + right, length - 1)

    # A valid image row spans no more than this many local keys. The bound
    # includes the maximum left extension and maximum right visibility.
    width = min(length, max(window_size, window_size + 2 * max_image_tokens))
    slots = mx.arange(width, dtype=mx.int32)[None, None, :]
    image_indices = image_start[..., None] + slots
    image_indices = mx.where(image_indices <= image_end[..., None], image_indices, -1)

    end = positions
    causal_start = mx.maximum(end - window_size + 1, 0)
    causal_indices = causal_start[..., None] + slots
    causal_indices = mx.where(causal_indices <= end[..., None], causal_indices, -1)
    is_image_row = mx.any(input_ids >= vocab_size, axis=1)[:, None, None]
    return mx.where(is_image_row, image_indices, causal_indices).astype(mx.int32)


__all__ = ["deepseek41_image_window_indices", "deepseek41_image_window_indices_mx"]
