"""MLX-native operations used by the PP-DocLayoutV3 inference port."""

from __future__ import annotations

from typing import Tuple

import mlx.core as mx


def inverse_sigmoid(x: mx.array, eps: float = 1e-5) -> mx.array:
    x = mx.clip(x, 0.0, 1.0)
    return mx.log(mx.clip(x, eps, 1.0) / mx.clip(1.0 - x, eps, 1.0))


def generate_anchors(
    spatial_shapes: Tuple[Tuple[int, int], ...],
    grid_size: float = 0.05,
    dtype: mx.Dtype = mx.float32,
):
    anchors_per_level = []
    for level, (height, width) in enumerate(spatial_shapes):
        gy, gx = mx.meshgrid(
            mx.arange(height, dtype=dtype),
            mx.arange(width, dtype=dtype),
            indexing="ij",
        )
        xy = mx.stack([gx, gy], axis=-1)[None, ...] + 0.5
        xy = xy / mx.array([width, height], dtype=dtype)[None, None, None, :]
        wh = mx.ones_like(xy) * grid_size * (2.0**level)
        anchors_per_level.append(
            mx.concatenate([xy, wh], axis=-1).reshape(1, height * width, 4)
        )
    anchors = mx.concatenate(anchors_per_level, axis=1)
    valid = ((anchors > 1e-2) & (anchors < 1 - 1e-2)).all(axis=-1, keepdims=True)
    logits = mx.log(anchors / (1 - anchors))
    logits = mx.where(valid, logits, mx.array(mx.finfo(dtype).max, dtype=dtype))
    return logits, valid


def grid_sample(x: mx.array, grid: mx.array) -> mx.array:
    """Bilinear NHWC sampling with zero padding and align_corners=False."""
    if x.ndim != 4 or grid.ndim != 4 or grid.shape[-1] != 2:
        raise ValueError("grid_sample expects NHWC input and BxHxWx2 grid")
    batch, height, width, channels = x.shape
    if grid.shape[0] != batch:
        raise ValueError("grid_sample input and grid batches must match")
    points = grid.reshape(batch, -1, 2).astype(mx.float32)
    px = ((points[..., 0] + 1) * width - 1) * 0.5
    py = ((points[..., 1] + 1) * height - 1) * 0.5
    x0, y0 = mx.floor(px), mx.floor(py)
    x1, y1 = x0 + 1, y0 + 1
    wx, wy = px - x0, py - y0
    flat = x.reshape(batch, height * width, channels)

    def gather(ix, iy):
        valid = (ix >= 0) & (ix < width) & (iy >= 0) & (iy < height)
        idx = (mx.clip(iy, 0, height - 1) * width + mx.clip(ix, 0, width - 1))
        idx = mx.broadcast_to(idx[..., None], (batch, idx.shape[1], channels))
        values = mx.take_along_axis(flat, idx.astype(mx.int32), axis=1)
        return values * valid[..., None].astype(values.dtype)

    out = (
        gather(x0, y0) * ((1 - wx) * (1 - wy))[..., None]
        + gather(x1, y0) * (wx * (1 - wy))[..., None]
        + gather(x0, y1) * ((1 - wx) * wy)[..., None]
        + gather(x1, y1) * (wx * wy)[..., None]
    )
    return out.reshape(batch, grid.shape[1], grid.shape[2], channels)
