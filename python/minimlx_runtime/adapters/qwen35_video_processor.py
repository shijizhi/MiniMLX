"""Torch-free Qwen3-VL video preprocessing primitives for Qwen3.5.

The resize geometry, temporal grouping, and patch layout follow the public
Transformers Qwen3VLVideoProcessor contract (Apache-2.0); this module is an
independent NumPy/PIL implementation and does not import that Torch processor.
"""

from __future__ import annotations

import math
from typing import Any, Iterable

import numpy as np
from PIL import Image


def select_video_processor_config(
    processor_config: dict[str, Any],
    video_preprocessor_config: dict[str, Any],
    preprocessor_config: dict[str, Any],
) -> dict[str, Any]:
    """Match Transformers' config priority: nested, video file, image fallback."""
    nested = processor_config.get("video_processor")
    if isinstance(nested, dict):
        return dict(nested)
    if video_preprocessor_config:
        return dict(video_preprocessor_config)
    nested = preprocessor_config.get("video_processor")
    if isinstance(nested, dict):
        return dict(nested)
    return dict(preprocessor_config)


def smart_resize_video(
    num_frames: int,
    height: int,
    width: int,
    *,
    temporal_factor: int = 2,
    factor: int = 28,
    min_pixels: int = 128 * 32 * 32,
    max_pixels: int = 32 * 32 * 768,
    round_frames_up: bool = False,
) -> tuple[int, int]:
    """Match Transformers' Qwen3VLVideoProcessor smart-resize geometry."""
    if min(num_frames, height, width, temporal_factor, factor) <= 0:
        raise ValueError("video dimensions and resize factors must be positive")
    if num_frames < temporal_factor:
        raise ValueError(
            f"video needs at least {temporal_factor} frames, got {num_frames}"
        )
    if height < factor or width < factor:
        scale = max(factor / height, factor / width)
        height, width = int(height * scale), int(width * scale)
    if max(height, width) / min(height, width) > 200:
        raise ValueError("video frame aspect ratio must be smaller than 200")

    rounded_frames = (
        math.ceil(num_frames / temporal_factor) * temporal_factor
        if round_frames_up
        else round(num_frames / temporal_factor) * temporal_factor
    )
    resized_height = round(height / factor) * factor
    resized_width = round(width / factor) * factor
    total_pixels = rounded_frames * resized_height * resized_width
    if total_pixels > max_pixels:
        scale = math.sqrt((num_frames * height * width) / max_pixels)
        resized_height = max(factor, math.floor(height / scale / factor) * factor)
        resized_width = max(factor, math.floor(width / scale / factor) * factor)
    elif total_pixels < min_pixels:
        scale = math.sqrt(min_pixels / (num_frames * height * width))
        resized_height = math.ceil(height * scale / factor) * factor
        resized_width = math.ceil(width * scale / factor) * factor
    return resized_height, resized_width


def patchify_video_frames(
    frames: Iterable[Any],
    vision_config: dict[str, Any],
    processor_config: dict[str, Any] | None = None,
    *,
    round_frames_up: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Resize RGB frames and return Qwen3-VL flattened video patches + grid.

    Output matches the Qwen3VLVideoProcessor contract:
    ``pixel_values_videos`` is ``[patch_count, channels * temporal * patch²]``
    and ``video_grid_thw`` is ``[1, grid_t, grid_h, grid_w]``.
    """
    frame_list = [np.asarray(frame.convert("RGB") if isinstance(frame, Image.Image) else frame) for frame in frames]
    if len(frame_list) < 2:
        raise ValueError("Qwen3.5 video processing requires at least two frames")
    if any(frame.ndim != 3 or frame.shape[-1] != 3 for frame in frame_list):
        raise ValueError("video frames must be RGB arrays with shape [height, width, 3]")
    if any(frame.dtype != np.uint8 for frame in frame_list):
        raise ValueError("video frame arrays must use uint8 RGB values")
    if len({frame.shape[:2] for frame in frame_list}) != 1:
        raise ValueError("video frames must have matching dimensions before patchification")

    processor_config = processor_config or {}
    patch = int(vision_config.get("patch_size", processor_config.get("patch_size", 16)))
    temporal = int(vision_config.get("temporal_patch_size", processor_config.get("temporal_patch_size", 2)))
    merge = int(vision_config.get("spatial_merge_size", processor_config.get("merge_size", 2)))
    factor = patch * merge
    size = processor_config.get("size", {}) or {}
    # HF video processor configs use both schemas: older files place pixel
    # budgets under ``size.shortest_edge/longest_edge``; newer nested
    # ``processor_config.video_processor`` entries expose ``min_pixels`` and
    # ``max_pixels`` at the top level. Honor either schema before defaults.
    min_pixels = int(size.get("shortest_edge", processor_config.get("min_pixels", 128 * 32 * 32)))
    max_pixels = int(size.get("longest_edge", processor_config.get("max_pixels", 32 * 32 * 768)))
    if processor_config.get("cap_pixels_per_frame"):
        frame_cap = int(processor_config.get("max_video_tokens", 768)) * factor**2
        pixels_per_frame = max(
            min(frame_cap, max_pixels // len(frame_list)),
            int(min_pixels * 1.05),
        )
        max_pixels = pixels_per_frame * len(frame_list)
    height, width = frame_list[0].shape[:2]
    resized_height, resized_width = smart_resize_video(
        len(frame_list), height, width, temporal_factor=temporal,
        factor=factor, min_pixels=min_pixels, max_pixels=max_pixels,
        round_frames_up=round_frames_up,
    )

    mean = np.asarray(processor_config.get("image_mean", (0.5, 0.5, 0.5)), dtype=np.float32)
    std = np.asarray(processor_config.get("image_std", (0.5, 0.5, 0.5)), dtype=np.float32)
    if mean.shape != (3,) or std.shape != (3,) or np.any(std == 0):
        raise ValueError("video image_mean/image_std must contain three valid channels")
    rescale = bool(processor_config.get("do_rescale", True))
    normalize = bool(processor_config.get("do_normalize", True))
    scale = float(processor_config.get("rescale_factor", 1 / 255))

    resized = []
    for frame in frame_list:
        image = Image.fromarray(frame).resize(
            (resized_width, resized_height), Image.Resampling.BICUBIC
        )
        pixels = np.asarray(image, dtype=np.float32)
        if rescale:
            pixels *= scale
        if normalize:
            pixels = (pixels - mean) / std
        resized.append(pixels.transpose(2, 0, 1))  # C,H,W
    video = np.stack(resized, axis=0)  # T,C,H,W
    if remainder := len(video) % temporal:
        video = np.concatenate((video, np.repeat(video[-1:], temporal - remainder, axis=0)))

    frame_count, channels, _, _ = video.shape
    grid_t = frame_count // temporal
    grid_h, grid_w = resized_height // patch, resized_width // patch
    patches = video.reshape(
        grid_t, temporal, channels,
        grid_h // merge, merge, patch,
        grid_w // merge, merge, patch,
    )
    patches = patches.transpose(0, 3, 6, 4, 7, 2, 1, 5, 8)
    flattened = patches.reshape(
        grid_t * grid_h * grid_w, channels * temporal * patch * patch
    )
    return flattened.astype(np.float32, copy=False), np.asarray(
        [[grid_t, grid_h, grid_w]], dtype=np.int64
    )


def video_frame_timestamps(
    frame_indices: Iterable[int], fps: float, temporal_patch_size: int = 2
) -> list[float]:
    """Calculate the midpoint timestamp for each temporal patch."""
    indices = [int(index) for index in frame_indices]
    if not indices or any(index < 0 for index in indices):
        raise ValueError("frame_indices must contain non-negative indices")
    if fps <= 0 or temporal_patch_size <= 0:
        raise ValueError("fps and temporal_patch_size must be positive")
    remainder = len(indices) % temporal_patch_size
    if remainder:
        indices.extend([indices[-1]] * (temporal_patch_size - remainder))
    timestamps = [index / fps for index in indices]
    return [
        (timestamps[start] + timestamps[start + temporal_patch_size - 1]) / 2
        for start in range(0, len(timestamps), temporal_patch_size)
    ]


def video_placeholder(
    *,
    grid_thw: Iterable[int],
    timestamps: Iterable[float],
    video_token: str = "<|video_pad|>",
    vision_start_token: str = "<|vision_start|>",
    vision_end_token: str = "<|vision_end|>",
    spatial_merge_size: int = 2,
) -> str:
    """Render Qwen3-VL's timestamped frame-token sequence for one video."""
    grid_t, grid_h, grid_w = (int(value) for value in grid_thw)
    if min(grid_t, grid_h, grid_w, spatial_merge_size) <= 0:
        raise ValueError("video grid and spatial_merge_size must be positive")
    if grid_h % spatial_merge_size or grid_w % spatial_merge_size:
        raise ValueError("video grid must be divisible by spatial_merge_size")
    times = list(timestamps)
    if len(times) != grid_t:
        raise ValueError(f"expected {grid_t} timestamps for video grid, got {len(times)}")
    frame_tokens = (grid_h // spatial_merge_size) * (grid_w // spatial_merge_size)
    marker = vision_start_token + video_token * frame_tokens + vision_end_token
    return "".join(f"<{timestamp:.1f} seconds>{marker}" for timestamp in times)


__all__ = [
    "patchify_video_frames",
    "select_video_processor_config",
    "smart_resize_video",
    "video_frame_timestamps",
    "video_placeholder",
]
