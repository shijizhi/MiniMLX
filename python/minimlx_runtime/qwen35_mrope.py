"""Qwen3.5 multimodal position-index construction.

This module contains only the token/grid bookkeeping. The actual rotary math
and attention remain a separate runtime layer so text-only MLX-LM execution is
not altered while the image path is being migrated.
"""

from __future__ import annotations

from typing import Iterable, Sequence


Grid = tuple[int, int, int]


def qwen35_image_context_window(
    input_ids: Sequence[int],
    image_grid_thw: Iterable[Sequence[int]],
    *,
    limit: int | None,
    image_token_id: int,
    vision_start_token_id: int,
    spatial_merge_size: int,
) -> tuple[int, list[Grid]]:
    """Choose a suffix window without cutting through a Qwen image-token block.

    The returned start index applies to both input token IDs and embeddings.
    Image grids for fully truncated images are removed so the caller can
    recompute MRoPE positions against the retained prompt.
    """
    tokens = [int(token) for token in input_ids]
    grids = _grid_rows(image_grid_thw, expand_time=False)
    if limit is None:
        return 0, grids
    limit = int(limit)
    if limit <= 0:
        raise ValueError("context limits must be positive")
    start = max(0, len(tokens) - limit)
    if start == 0 or not grids:
        return start, grids
    if spatial_merge_size <= 0:
        raise ValueError("spatial_merge_size must be positive")

    image_spans: list[tuple[int, int, Grid]] = []
    grid_index = 0
    cursor = 0
    while cursor + 1 < len(tokens):
        if (
            tokens[cursor] == vision_start_token_id
            and tokens[cursor + 1] == image_token_id
        ):
            if grid_index >= len(grids):
                raise ValueError("image markers do not match image_grid_thw")
            t, h, w = grids[grid_index]
            if h % spatial_merge_size or w % spatial_merge_size:
                raise ValueError("image grid is not divisible by spatial_merge_size")
            visual_length = t * (h // spatial_merge_size) * (w // spatial_merge_size)
            visual_start = cursor + 1
            visual_end = visual_start + visual_length
            if visual_end > len(tokens) or any(
                token != image_token_id for token in tokens[visual_start:visual_end]
            ):
                raise ValueError("image token span does not match image_grid_thw")
            image_spans.append((cursor, visual_end, grids[grid_index]))
            grid_index += 1
            cursor = visual_end
        else:
            cursor += 1
    if grid_index != len(grids):
        raise ValueError("image_grid_thw contains entries without matching image markers")

    retained: list[Grid] = []
    for marker_start, visual_end, grid in image_spans:
        if marker_start < start < visual_end:
            raise ValueError(
                "context limit would truncate an image token block; increase the limit"
            )
        if start <= marker_start:
            retained.append(grid)
    return start, retained


def qwen35_mrope_axis_selector(
    mrope_section: Sequence[int], frequency_count: int
) -> list[int]:
    """Return Qwen's interleaved temporal/height/width axis per RoPE frequency."""
    if len(mrope_section) != 3 or any(int(section) < 0 for section in mrope_section):
        raise ValueError("mrope_section must contain three non-negative values")
    if frequency_count < 0:
        raise ValueError("frequency_count must be non-negative")
    selector = [0] * frequency_count
    for axis, section_index in ((1, 1), (2, 2)):
        stop = min(int(mrope_section[section_index]) * 3, frequency_count)
        for index in range(axis, stop, 3):
            selector[index] = axis
    return selector


def _grid_rows(grids: Iterable[Sequence[int]], *, expand_time: bool) -> list[Grid]:
    rows: list[Grid] = []
    for values in grids:
        t, h, w = (int(value) for value in values)
        if min(t, h, w) <= 0:
            raise ValueError(f"vision grid dimensions must be positive, got {(t, h, w)}")
        if expand_time and t > 1:
            rows.extend([(1, h, w)] * t)
        else:
            rows.append((t, h, w))
    return rows


def qwen35_mrope_positions(
    input_ids: Sequence[Sequence[int]],
    *,
    image_grid_thw: Iterable[Sequence[int]] = (),
    video_grid_thw: Iterable[Sequence[int]] = (),
    attention_mask: Sequence[Sequence[int]] | None = None,
    image_token_id: int,
    video_token_id: int,
    vision_start_token_id: int,
    spatial_merge_size: int,
) -> tuple[list[list[list[int]]], list[list[int]]]:
    """Return Qwen3.5 positions ``[3, batch, sequence]`` and rope deltas.

    The processor's repeated image/video marker slots represent the visual
    patches. ``*_grid_thw`` supplies their merged temporal/spatial coordinates.
    The implementation is plain Python so shape and marker logic can be tested
    without initializing an MLX/Metal device; callers convert the result to an
    MLX array at the model boundary.
    """
    rows = [list(map(int, row)) for row in input_ids]
    if not rows:
        raise ValueError("input_ids must contain at least one batch row")
    seq_len = len(rows[0])
    if any(len(row) != seq_len for row in rows):
        raise ValueError("input_ids must be rectangular")
    if spatial_merge_size <= 0:
        raise ValueError("spatial_merge_size must be positive")

    masks = (
        [list(map(int, row)) for row in attention_mask]
        if attention_mask is not None
        else [[1] * seq_len for _ in rows]
    )
    if len(masks) != len(rows) or any(len(row) != seq_len for row in masks):
        raise ValueError("attention_mask must have the same batch and sequence shape as input_ids")

    images = _grid_rows(image_grid_thw, expand_time=False)
    videos = _grid_rows(video_grid_thw, expand_time=True)
    image_cursor = video_cursor = 0
    positions_by_batch: list[list[list[int]]] = []
    deltas: list[list[int]] = []

    for tokens, mask in zip(rows, masks, strict=True):
        active = [(token, index) for index, (token, keep) in enumerate(zip(tokens, mask, strict=True)) if keep]
        compact_tokens = [token for token, _ in active]
        visual_markers = [
            compact_tokens[index + 1]
            for index, token in enumerate(compact_tokens[:-1])
            if token == vision_start_token_id
        ]
        n_images = sum(token == image_token_id for token in visual_markers)
        n_videos = sum(token == video_token_id for token in visual_markers)
        remaining_images, remaining_videos = n_images, n_videos
        compact_positions: list[list[int]] = [[], [], []]
        cursor = 0

        for _ in range(n_images + n_videos):
            next_image = (
                compact_tokens.index(image_token_id, cursor)
                if remaining_images and image_token_id in compact_tokens[cursor:]
                else len(compact_tokens) + 1
            )
            next_video = (
                compact_tokens.index(video_token_id, cursor)
                if remaining_videos and video_token_id in compact_tokens[cursor:]
                else len(compact_tokens) + 1
            )
            is_image = next_image < next_video
            marker = next_image if is_image else next_video
            if is_image:
                if image_cursor >= len(images):
                    raise ValueError("input contains more image markers than image_grid_thw entries")
                t, h, w = images[image_cursor]
                image_cursor += 1
                remaining_images -= 1
            else:
                if video_cursor >= len(videos):
                    raise ValueError("input contains more video markers than video_grid_thw entries")
                t, h, w = videos[video_cursor]
                video_cursor += 1
                remaining_videos -= 1

            if h % spatial_merge_size or w % spatial_merge_size:
                raise ValueError("vision grid height and width must be divisible by spatial_merge_size")
            grid_t, grid_h, grid_w = t, h // spatial_merge_size, w // spatial_merge_size
            visual_len = grid_t * grid_h * grid_w
            if marker < cursor or marker + visual_len > len(compact_tokens):
                raise ValueError("vision grid expands beyond the provided input token sequence")

            text_len = marker - cursor
            start_position = max((max(axis) for axis in compact_positions if axis), default=-1) + 1
            for axis in range(3):
                compact_positions[axis].extend(start_position + offset for offset in range(text_len))

            temporal = [index for index in range(grid_t) for _ in range(grid_h * grid_w)]
            vertical = [index for _ in range(grid_t) for index in range(grid_h) for _ in range(grid_w)]
            horizontal = [index for _ in range(grid_t) for _ in range(grid_h) for index in range(grid_w)]
            for axis, values in enumerate((temporal, vertical, horizontal)):
                compact_positions[axis].extend(text_len + start_position + value for value in values)
            cursor = marker + visual_len

        if cursor < len(compact_tokens):
            start_position = max((max(axis) for axis in compact_positions if axis), default=-1) + 1
            trailing = len(compact_tokens) - cursor
            for axis in range(3):
                compact_positions[axis].extend(start_position + offset for offset in range(trailing))

        if not compact_tokens:
            compact_positions = [[], [], []]
            delta = 0
        else:
            delta = max((max(axis) for axis in compact_positions), default=-1) + 1 - len(compact_tokens)

        padded_positions = [[1] * seq_len for _ in range(3)]
        for compact_index, (_, original_index) in enumerate(active):
            for axis in range(3):
                padded_positions[axis][original_index] = compact_positions[axis][compact_index]
        positions_by_batch.append(padded_positions)
        deltas.append([delta])

    if image_cursor != len(images):
        raise ValueError("image_grid_thw contains entries without matching image markers")
    if video_cursor != len(videos):
        raise ValueError("video_grid_thw contains entries without matching video markers")
    positions = [
        [positions_by_batch[batch][axis] for batch in range(len(rows))]
        for axis in range(3)
    ]
    return positions, deltas


__all__ = ["qwen35_mrope_axis_selector", "qwen35_mrope_positions"]
