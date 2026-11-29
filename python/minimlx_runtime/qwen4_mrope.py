"""Pure-Python validation helpers for Qwen4 multimodal positions."""

from __future__ import annotations


def validate_qwen4_mrope_shape(position_shape, batch: int, sequence: int) -> tuple[int, int, int]:
    """Require Qwen4's [three axes, batch, sequence] position layout."""
    shape = tuple(int(value) for value in position_shape)
    expected = (3, int(batch), int(sequence))
    if shape != expected:
        raise ValueError(
            f"Qwen4 position_ids must have shape {expected}, received {shape}"
        )
    return shape


__all__ = ["validate_qwen4_mrope_shape"]
