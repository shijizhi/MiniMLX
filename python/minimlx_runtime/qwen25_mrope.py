"""Torch/MLX-independent Qwen2.5-VL MRoPE position construction."""

from __future__ import annotations

from typing import Iterable, Sequence


def qwen25_mrope_axis_selector(
    mrope_section: Sequence[int], frequency_count: int
) -> list[int]:
    """Return Qwen2.5's chunked temporal/height/width frequency selector."""
    sections = [int(value) for value in mrope_section]
    if len(sections) != 3 or any(value < 0 for value in sections):
        raise ValueError("mrope_section must contain three non-negative values")
    if frequency_count < 0 or sum(sections) != frequency_count:
        raise ValueError("mrope_section must sum to the rotary frequency count")
    return [axis for axis, size in enumerate(sections) for _ in range(size)]


def qwen25_mrope_positions(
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
    """Create ``[3,batch,sequence]`` MRoPE positions and position deltas.

    This follows the Qwen2.5-VL position contract. Unlike Qwen3.5's video
    helper, temporal grid coordinates are preserved as 0..T-1 per video.
    """
    tokens_by_row = [list(map(int, row)) for row in input_ids]
    if not tokens_by_row:
        raise ValueError("input_ids must contain at least one batch row")
    sequence_length = len(tokens_by_row[0])
    if any(len(row) != sequence_length for row in tokens_by_row):
        raise ValueError("input_ids must be rectangular")
    if spatial_merge_size <= 0:
        raise ValueError("spatial_merge_size must be positive")
    masks = (
        [list(map(int, row)) for row in attention_mask]
        if attention_mask is not None
        else [[1] * sequence_length for _ in tokens_by_row]
    )
    if len(masks) != len(tokens_by_row) or any(
        len(row) != sequence_length for row in masks
    ):
        raise ValueError("attention_mask must match input_ids batch and sequence shape")

    images = [tuple(map(int, grid)) for grid in image_grid_thw]
    videos = [tuple(map(int, grid)) for grid in video_grid_thw]
    if any(len(grid) != 3 or min(grid) <= 0 for grid in images + videos):
        raise ValueError("each image/video grid must contain positive (t,h,w) values")
    image_cursor = video_cursor = 0
    result: list[list[list[int]]] = []
    deltas: list[list[int]] = []

    for tokens, row_mask in zip(tokens_by_row, masks, strict=True):
        active = [
            (token, column)
            for column, (token, keep) in enumerate(zip(tokens, row_mask, strict=True))
            if keep == 1
        ]
        compact = [token for token, _ in active]
        markers = [
            compact[index + 1]
            for index, token in enumerate(compact[:-1])
            if token == vision_start_token_id
        ]
        image_count = markers.count(image_token_id)
        video_count = markers.count(video_token_id)
        if any(token not in (image_token_id, video_token_id) for token in markers):
            raise ValueError("vision_start must be followed by an image or video marker")
        remaining_images, remaining_videos = image_count, video_count
        positions = [[], [], []]
        cursor = 0

        for _ in range(image_count + video_count):
            next_image = (
                compact.index(image_token_id, cursor)
                if remaining_images and image_token_id in compact[cursor:]
                else len(compact) + 1
            )
            next_video = (
                compact.index(video_token_id, cursor)
                if remaining_videos and video_token_id in compact[cursor:]
                else len(compact) + 1
            )
            is_image = next_image < next_video
            marker = next_image if is_image else next_video
            if is_image:
                if image_cursor >= len(images):
                    raise ValueError("image marker has no image_grid_thw entry")
                t, height, width = images[image_cursor]
                image_cursor += 1
                remaining_images -= 1
            else:
                if video_cursor >= len(videos):
                    raise ValueError("video marker has no video_grid_thw entry")
                t, height, width = videos[video_cursor]
                video_cursor += 1
                remaining_videos -= 1
            if height % spatial_merge_size or width % spatial_merge_size:
                raise ValueError("vision grid height/width must be divisible by merge size")
            grid_h, grid_w = height // spatial_merge_size, width // spatial_merge_size
            visual_length = t * grid_h * grid_w
            if marker < cursor or marker + visual_length > len(compact):
                raise ValueError("vision grid exceeds the visual marker token span")

            text_length = marker - cursor
            base = max((max(axis) for axis in positions if axis), default=-1) + 1
            for axis in range(3):
                positions[axis].extend(base + index for index in range(text_length))
            temporal = [time for time in range(t) for _ in range(grid_h * grid_w)]
            vertical = [row for _ in range(t) for row in range(grid_h) for _ in range(grid_w)]
            horizontal = [col for _ in range(t) for _ in range(grid_h) for col in range(grid_w)]
            for axis, coordinates in enumerate((temporal, vertical, horizontal)):
                positions[axis].extend(base + text_length + coord for coord in coordinates)
            cursor = marker + visual_length

        if cursor < len(compact):
            base = max((max(axis) for axis in positions if axis), default=-1) + 1
            tail_length = len(compact) - cursor
            for axis in range(3):
                positions[axis].extend(base + index for index in range(tail_length))

        padded = [[1] * sequence_length for _ in range(3)]
        for compact_index, (_, source_index) in enumerate(active):
            for axis in range(3):
                padded[axis][source_index] = positions[axis][compact_index]
        result.append(padded)
        maximum = max((max(axis) for axis in positions if axis), default=-1)
        deltas.append([maximum + 1 - len(compact)])

    if image_cursor != len(images) or video_cursor != len(videos):
        raise ValueError("visual grid entries remain without matching prompt markers")
    axes = [
        [result[batch][axis] for batch in range(len(result))]
        for axis in range(3)
    ]
    return axes, deltas


__all__ = ["qwen25_mrope_axis_selector", "qwen25_mrope_positions"]
