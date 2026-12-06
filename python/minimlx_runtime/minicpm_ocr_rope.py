# Adapted from mlx-vlm/models/qwen3_5/language.py.
# Copyright © 2025 Prince Canuma; MIT License. See LICENSE and NOTICE.
"""Qwen3.5 multimodal rotary positions for MiniCPM-OCR, using MLX primitives."""

from __future__ import annotations

import mlx.core as mx

from .qwen35_mrope_runtime import apply_qwen35_mrope


def build_position_ids(input_ids, image_bound, tgt_sizes, *, downsample_mode: str, patch_size: int):
    """Build MiniCPM-OCR's sequential positions for text and image tokens.

    MiniCPM-V 4.6/OCR injects visual embeddings into the token sequence and
    does not assign image-grid coordinates. Qwen3.5's three M-RoPE channels
    therefore all receive the same monotonically increasing 1D position.
    The image spans and patch grids are still validated so processor/model
    mismatches fail before generation.
    """
    if downsample_mode not in ("4x", "16x"):
        raise ValueError("downsample_mode must be '4x' or '16x'")
    tokens = input_ids.tolist()
    if tokens and isinstance(tokens[0], list):
        if len(tokens) != 1:
            raise ValueError("MiniCPM-OCR currently supports one image request at a time")
        tokens = tokens[0]
    spans = image_bound[0] if image_bound and len(image_bound) else []
    targets = tgt_sizes[0] if tgt_sizes and len(tgt_sizes) else []
    if len(spans) != len(targets):
        raise ValueError("MiniCPM-OCR image spans and patch grids do not match")

    divisor = 2 if downsample_mode == "4x" else 4
    previous_end = 0
    for (start, end), (patch_h, patch_w) in zip(spans, targets):
        start, end = int(start), int(end)
        patch_h, patch_w = int(patch_h), int(patch_w)
        if (
            patch_h <= 0
            or patch_w <= 0
            or patch_h % divisor
            or patch_w % divisor
        ):
            raise ValueError("MiniCPM-OCR patch grid is invalid for the selected downsample mode")
        grid_h, grid_w = patch_h // divisor, patch_w // divisor
        if start < previous_end or end <= start or end > len(tokens):
            raise ValueError("MiniCPM-OCR image spans are invalid or out of order")
        if grid_h * grid_w != end - start:
            raise ValueError("MiniCPM-OCR image span does not match its visual grid")
        previous_end = end
    sequential = mx.arange(len(tokens), dtype=mx.int32)
    positions = mx.broadcast_to(sequential[None, None, :], (3, 1, len(tokens)))
    return positions, 0


class MRoPERotary:
    """Adapt MLX-LM's RoPE call site to MiniMLX's shared Qwen MRoPE math."""

    def __init__(self, original_rope, sections, *, rope_theta: float):
        self.original_rope = original_rope
        self.dims = int(original_rope.dims)
        self.sections = tuple(int(value) for value in sections)
        if sum(self.sections) != self.dims // 2:
            raise ValueError(
                f"mrope_section {self.sections} must sum to half the rotary width {self.dims // 2}"
            )
        self.rope_theta = float(rope_theta)
        self._position_ids = None
        self._rope_delta = 0

    def set_positions(self, positions, rope_delta: int):
        self._position_ids = positions
        self._rope_delta = int(rope_delta)

    def __call__(self, x, offset=0):
        batch, _, length, _ = x.shape
        if hasattr(offset, "item"):
            offset = int(offset.item())
        offset = int(offset)
        if self._position_ids is not None and offset < self._position_ids.shape[-1]:
            if offset + length <= self._position_ids.shape[-1]:
                position = self._position_ids[..., offset : offset + length]
            else:
                prefix = self._position_ids[..., offset:]
                tail_len = length - prefix.shape[-1]
                tail = mx.arange(
                    offset + self._rope_delta,
                    offset + self._rope_delta + tail_len,
                    dtype=mx.int32,
                )
                tail = mx.broadcast_to(tail[None, None, :], (3, batch, tail_len))
                position = mx.concatenate([prefix, tail], axis=-1)
        else:
            scalar = mx.arange(
                offset + self._rope_delta,
                offset + self._rope_delta + length,
                dtype=mx.int32,
            )
            position = mx.broadcast_to(scalar[None, None, :], (3, batch, length))

        position = position[:, :, :length]
        rotated, _ = apply_qwen35_mrope(
            x,
            x,
            position,
            rotary_dim=self.dims,
            rope_theta=self.rope_theta,
            mrope_section=self.sections,
        )
        return rotated
