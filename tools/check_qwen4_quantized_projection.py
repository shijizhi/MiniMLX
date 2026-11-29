#!/usr/bin/env python3
"""Compare Qwen4 quantized projection routes with the legacy Metal verifier.

This check does not download or load a model checkpoint. The optional
legacy-kernel comparison allocates one synthetic Qwen4-shaped projection.
"""

from __future__ import annotations

import argparse

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from minimlx_runtime.qwen4_quantized_projection import (
    Qwen4BatchInvariantProjection,
    _singleton_quantized_projection,
)
from minimlx_runtime.qwen4_affine_verifier import qwen4_affine4_verify


def check_group_size(group_size: int, *, tolerance: float) -> float:
    rng = np.random.default_rng(1234 + group_size)
    source = nn.Linear(128, 8, bias=True)
    source.weight = mx.array(rng.normal(size=(8, 128)).astype(np.float32))
    source.bias = mx.array(rng.normal(size=(8,)).astype(np.float32))
    linear = nn.QuantizedLinear.from_linear(
        source, group_size=group_size, bits=4, mode="affine"
    )
    x = mx.array(rng.normal(size=(2, 4, 128)).astype(np.float32))

    token_rows = mx.concatenate(
        [linear(mx.contiguous(x[:, index : index + 1])) for index in range(x.shape[1])],
        axis=1,
    )
    batched = _singleton_quantized_projection(linear, x)
    if batched is None:
        raise RuntimeError("MiniMLX did not select the supported quantized path")
    mx.eval(token_rows, batched)

    max_abs_diff = mx.max(mx.abs(token_rows - batched)).item()
    if max_abs_diff > tolerance:
        raise AssertionError(
            f"group_size={group_size}: max_abs_diff={max_abs_diff} "
            f"exceeds tolerance={tolerance}"
        )
    return float(max_abs_diff)


def compare_legacy_hyper_projection(*, tolerance: float) -> None:
    """Compare the old optimized affine verifier with MiniMLX at Qwen4 shape."""
    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        raise RuntimeError(
            "--compare-legacy-kernel requires an Apple Metal GPU; no model is loaded"
        )
    try:
        from mlx_vlm.models.quantized_verifier import optimized_affine_linear
    except ImportError as exc:
        raise RuntimeError(
            "--compare-legacy-kernel requires the development mlx-vlm reference"
        ) from exc

    # Qwen4 hyper-connection input projection: old low-rank output is 320;
    # MLX-LM merges the 4-wide block injection, producing 324 outputs.
    # The old optimized affine kernel only accepts N divisible by 8, so compare
    # its 320-wide projection separately, matching the legacy module boundary.
    input_size, output_size, tokens = 10_240, 320, 128
    source = nn.Linear(input_size, output_size + 4, bias=False)
    source.weight = mx.random.normal(
        (output_size + 4, input_size)
    ).astype(mx.bfloat16)
    # The local Flash Next checkpoint's hyper-connection weights use group 32.
    group_size = 32
    merged_linear = nn.QuantizedLinear.from_linear(
        source, group_size=group_size, bits=4, mode="affine"
    )
    legacy_linear = nn.QuantizedLinear(
        input_size, output_size, bias=False,
        group_size=group_size, bits=4, mode="affine"
    )
    legacy_linear.update({
        "weight": merged_linear.weight[:output_size],
        "scales": merged_linear.scales[:output_size],
        "biases": merged_linear.biases[:output_size],
    })
    x = mx.random.normal((1, tokens, input_size)).astype(mx.bfloat16)

    legacy = optimized_affine_linear(legacy_linear, x)
    if legacy is None:
        raise RuntimeError(
            "legacy optimized affine kernel rejected the Qwen4-shaped projection"
        )
    minimlx_full = _singleton_quantized_projection(merged_linear, x)
    if minimlx_full is None:
        raise RuntimeError("MiniMLX gather_qmm path rejected the projection")
    minimlx = minimlx_full[..., :output_size]
    minimlx_fast = qwen4_affine4_verify(legacy_linear, x)
    if minimlx_fast is None:
        raise RuntimeError("MiniMLX affine verifier rejected the legacy projection")
    injection_linear = nn.QuantizedLinear(
        input_size, 4, bias=False, group_size=group_size, bits=4, mode="affine"
    )
    injection_linear.update(
        {
            "weight": merged_linear.weight[output_size:],
            "scales": merged_linear.scales[output_size:],
            "biases": merged_linear.biases[output_size:],
        }
    )
    split_adapter = Qwen4BatchInvariantProjection(
        merged_linear, split_output_rows=(output_size, 4)
    )
    minimlx_split = split_adapter(x)
    legacy_injection = _singleton_quantized_projection(injection_linear, x)
    if legacy_injection is None:
        raise RuntimeError("legacy singleton injection projection was unavailable")
    expected_split = mx.concatenate((legacy, legacy_injection), axis=-1)
    token_rows = mx.concatenate(
        [legacy_linear(mx.contiguous(x[:, i : i + 1])) for i in range(tokens)], axis=1
    )
    standard = merged_linear(x)[..., :output_size]
    mx.eval(
        legacy,
        minimlx,
        minimlx_fast,
        minimlx_split,
        expected_split,
        standard,
        token_rows,
    )

    failures = []
    for label, actual, expected in (
        ("standard merged Linear vs legacy kernel", standard, legacy),
        ("MiniMLX gather_qmm(324)[:320] vs legacy kernel", minimlx, legacy),
        ("MiniMLX affine4 verifier vs legacy kernel", minimlx_fast, legacy),
        ("MiniMLX 320+4 split adapter vs legacy split", minimlx_split, expected_split),
        ("legacy kernel vs token-row MLX", legacy, token_rows),
    ):
        delta = mx.abs(actual - expected)
        max_abs = float(mx.max(delta).item())
        rms = float(mx.sqrt(mx.mean(mx.square(delta))).item())
        exact = float(mx.mean((delta == 0).astype(mx.float32)).item())
        status = "within tolerance" if max_abs <= tolerance else "exceeds tolerance"
        print(
            f"{label}: max_abs={max_abs:.9g}, rms={rms:.9g}, "
            f"exact_fraction={exact:.6%} ({status}; tolerance={tolerance:g})"
        )
        if max_abs > tolerance:
            failures.append(label)
    if failures:
        raise AssertionError(
            "; ".join(failures) + f" exceed tolerance={tolerance:g}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tolerance",
        type=float,
        default=2e-5,
        help="generic group-size check tolerance (default: 2e-5)",
    )
    parser.add_argument(
        "--legacy-tolerance",
        type=float,
        default=1e-3,
        help="Qwen4 legacy-kernel comparison tolerance (default: 1e-3)",
    )
    parser.add_argument(
        "--compare-legacy-kernel",
        action="store_true",
        help="also compare old optimized Qwen4 affine kernel at a synthetic 320x10240 shape",
    )
    args = parser.parse_args()
    print(f"MLX device: {mx.default_device()}")
    for group_size in (32, 64, 128):
        difference = check_group_size(group_size, tolerance=args.tolerance)
        print(f"4-bit affine group_size={group_size}: max_abs_diff={difference:.9g}")
    if args.compare_legacy_kernel:
        mx.random.seed(12345)
        compare_legacy_hyper_projection(tolerance=args.legacy_tolerance)
    print("Qwen4 quantized projection kernel check passed; no model was loaded.")


if __name__ == "__main__":
    main()
