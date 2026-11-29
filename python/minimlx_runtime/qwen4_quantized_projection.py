"""Qwen4 quantized projection compatibility for MLX-LM modules.

The singleton fallback is adapted from
``mlx_vlm.models.quantized_verifier.singleton_quantized_linear``; the Metal
fast path lives in ``qwen4_affine_verifier.py``. Both are MIT-derived (see
``licenses/MLX-VLM-MIT.txt``). This module uses MLX only and does not import
or package mlx-vlm.

The old Qwen4 provider evaluates sequence-shaped quantized projections through
a Metal verifier kernel where supported, falling back to singleton quantized
rows. MLX-LM merges the low-rank and injection rows of Qwen4 hyper-connections;
this adapter restores the old projection boundary while keeping MLX-LM's model
and weights.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import mlx.nn as nn


_AFFINE_BITS = frozenset((2, 3, 4, 5, 6, 8))
_FIXED_FORMATS = {
    "mxfp4": (4, 32),
    "mxfp8": (8, 32),
    "nvfp4": (4, 16),
}


def _supports_quantized_projection(linear: Any) -> bool:
    if not isinstance(linear, nn.QuantizedLinear):
        return False
    if linear.mode == "affine":
        return linear.bits in _AFFINE_BITS and linear.group_size in (32, 64, 128)
    return (linear.bits, linear.group_size) == _FIXED_FORMATS.get(linear.mode)


def _singleton_quantized_projection(linear: Any, x: Any) -> Any | None:
    if (
        not _supports_quantized_projection(linear)
        or x.ndim != 3
        or x.shape[-1] != int(linear.scales.shape[-1]) * int(linear.group_size)
    ):
        return None
    if x.shape[1] <= 1:
        return linear(x)

    # Each time position is routed through the same quantized reduction used
    # for a single-token call. `gather_qmm` batches those row-wise projections
    # without changing the per-row reduction order.
    gather_qmm = getattr(mx, "gather_qmm", None)
    if gather_qmm is None:
        return mx.concatenate(
            [linear(mx.contiguous(x[:, i : i + 1])) for i in range(x.shape[1])],
            axis=1,
        )
    return _gather_quantized_rows(
        linear,
        x,
        slice(None),
    )


def _gather_quantized_rows(linear: Any, x: Any, row_slice: slice) -> Any:
    gather_qmm = getattr(mx, "gather_qmm", None)
    if gather_qmm is None:
        return None
    indices = mx.zeros((*x.shape[:2], 1), dtype=mx.int32)
    projected = mx.expand_dims(mx.contiguous(x), (-2, -3))
    weight = linear.weight[row_slice]
    scales = linear.scales[row_slice]
    biases = None if linear.biases is None else linear.biases[row_slice]
    output = gather_qmm(
        projected,
        weight[None],
        scales[None],
        None if biases is None else biases[None],
        rhs_indices=indices,
        transpose=True,
        group_size=linear.group_size,
        bits=linear.bits,
        mode=linear.mode,
        sorted_indices=False,
    ).squeeze(-2).squeeze(-2)
    if "bias" in linear:
        output = output + linear["bias"][row_slice]
    return output


def _qwen4_affine4_verify(linear: Any, x: Any) -> Any | None:
    from .qwen4_affine_verifier import qwen4_affine4_verify

    return qwen4_affine4_verify(linear, x)


class Qwen4BatchInvariantProjection(nn.Module):
    """Wrap one upstream linear and preserve token-row math on prefill."""

    def __init__(self, linear: Any, *, split_output_rows: tuple[int, int] | None = None):
        super().__init__()
        self.linear = linear
        self.split_output_rows = split_output_rows

    def __getattr__(self, name: str) -> Any:
        try:
            return object.__getattribute__(self, name)
        except AttributeError:
            values = object.__getattribute__(self, "__dict__")
            if name in values:
                return values[name]
            mapped_value = dict.get(self, name)
            if mapped_value is not None:
                return mapped_value
            linear = dict.get(self, "linear", values.get("linear"))
            if linear is None:
                raise
            return getattr(linear, name)

    def __call__(self, x):
        if self.split_output_rows is not None:
            down_rows, injection_rows = self.split_output_rows
            if self.linear.weight.shape[0] == down_rows + injection_rows:
                down = SimpleNamespace(
                    bits=self.linear.bits,
                    group_size=self.linear.group_size,
                    mode=self.linear.mode,
                    weight=self.linear.weight[:down_rows],
                    scales=self.linear.scales[:down_rows],
                    biases=(
                        None
                        if self.linear.biases is None
                        else self.linear.biases[:down_rows]
                    ),
                )
                down_output = _qwen4_affine4_verify(down, x)
                if down_output is not None:
                    inject_output = _gather_quantized_rows(
                        self.linear,
                        x,
                        slice(down_rows, down_rows + injection_rows),
                    )
                    if inject_output is not None:
                        return mx.concatenate((down_output, inject_output), axis=-1)

        optimized = _qwen4_affine4_verify(self.linear, x)
        if optimized is not None:
            if "bias" in self.linear:
                optimized = optimized + self.linear["bias"]
            return optimized
        output = _singleton_quantized_projection(self.linear, x)
        return self.linear(x) if output is None else output


def install_qwen4_batch_invariant_projections(model) -> int:
    """Wrap Qwen4 projections whose legacy verifier used row-wise reductions."""
    layers = getattr(model, "layers", None)
    if layers is None:
        inner = getattr(model, "model", None)
        layers = getattr(inner, "layers", None)
    if layers is None:
        raise TypeError("MLX-LM Qwen4 target does not expose decoder layers")

    wrapped = 0
    found = 0
    for layer in layers:
        for name in ("attn_hyper_connection", "mlp_hyper_connection"):
            hyper = getattr(layer, name, None)
            if hyper is None:
                continue
            down = getattr(hyper, "input_mix_weight_down", None)
            if down is not None:
                lowrank = int(getattr(hyper, "lowrank", 0))
                hc = int(getattr(hyper, "hc", 0))
                expected_width = down.weight.shape[0]
                split = (
                    (lowrank, hc)
                    if lowrank > 0 and hc > 0 and expected_width == lowrank + hc
                    else None
                )
                if not isinstance(down, Qwen4BatchInvariantProjection):
                    hyper.input_mix_weight_down = Qwen4BatchInvariantProjection(
                        down, split_output_rows=split
                    )
                    wrapped += 1
                found += 1
            up = getattr(hyper, "input_mix_weight_up", None)
            if up is not None:
                if not isinstance(up, Qwen4BatchInvariantProjection):
                    hyper.input_mix_weight_up = Qwen4BatchInvariantProjection(up)
                    wrapped += 1
                found += 1

        if getattr(layer, "layer_type", None) == "linear_attention":
            linear_attn = getattr(layer, "linear_attn", None)
            for name in ("in_proj_b", "in_proj_a"):
                projection = getattr(linear_attn, name, None)
                if projection is None:
                    raise TypeError(f"Qwen4 linear attention is missing {name}")
                found += 1
                if isinstance(projection, Qwen4BatchInvariantProjection):
                    continue
                else:
                    setattr(
                        linear_attn,
                        name,
                        Qwen4BatchInvariantProjection(projection),
                    )
                    wrapped += 1

        mlp = getattr(layer, "mlp", None)
        shared_gate = getattr(mlp, "shared_expert_gate", None)
        if shared_gate is not None:
            found += 1
            if not isinstance(shared_gate, Qwen4BatchInvariantProjection):
                mlp.shared_expert_gate = Qwen4BatchInvariantProjection(shared_gate)
                wrapped += 1

    if found == 0:
        raise TypeError("MLX-LM Qwen4 target exposed no compatible gate projections")
    return wrapped


__all__ = [
    "Qwen4BatchInvariantProjection",
    "install_qwen4_batch_invariant_projections",
]
