"""MiniMLX Qwen4 affine 4-bit batch-invariant projection.

The Metal arithmetic and two-token tile layout are adapted from
``mlx_vlm/models/quantized_verifier.py`` (mlx-vlm 0.7.2), Copyright © 2025
Prince Canuma, under the MIT License. See ``licenses/MLX-VLM-MIT.txt``.
Only the Qwen4-compatible affine 4-bit projection path is retained here; this
module imports MLX only and does not import or package mlx-vlm.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import mlx.core as mx


_HEADER = r"""
using namespace metal;

constant constexpr int SIMD_SIZE = 32;
constant constexpr int BITS = 4;
constant constexpr int GS = __GS__;
constant constexpr int PACK_FACTOR = 8;
constant constexpr int BYTES_PER_PACK = 4;
constant constexpr int PACKS_PER_THREAD = 2;
constant constexpr int VALUES_PER_THREAD = 16;
constant constexpr int BLOCK_SIZE = 512;
constant constexpr int SCALE_STEP_PER_THREAD = GS / VALUES_PER_THREAD;
constant constexpr int RESULTS_PER_SIMDGROUP = 4;
constant constexpr int NUM_SIMDGROUPS = 2;
constant constexpr int BN = 8;

template <typename T>
inline float load_vector_exact(const device T* x, thread float* x_thread) {
  float sum = 0.0f;
  for (int i = 0; i < VALUES_PER_THREAD; i += 4) {
    sum += x[i] + x[i + 1] + x[i + 2] + x[i + 3];
    x_thread[i] = x[i];
    x_thread[i + 1] = x[i + 1];
    x_thread[i + 2] = x[i + 2];
    x_thread[i + 3] = x[i + 3];
  }
  return sum;
}

inline float qdot_exact(
    const device uint8_t* w,
    const thread float* x_thread,
    float scale,
    float bias,
    float sum) {
  float accum = 0.0f;
  const device uint16_t* ws = (const device uint16_t*)w;
  for (int i = 0; i < (VALUES_PER_THREAD / 4); i++) {
    uint packed = ws[i];
    accum +=
        (x_thread[4 * i] * (packed & 0x000f) +
         x_thread[4 * i + 1] * ((packed >> 4) & 0x000f) +
         x_thread[4 * i + 2] * ((packed >> 8) & 0x000f) +
         x_thread[4 * i + 3] * ((packed >> 12) & 0x000f));
  }
  return scale * accum + sum * bias;
}
"""


_TOKEN_TILED_SOURCE = r"""
uint n_tile = threadgroup_position_in_grid.y;
uint token_tile = threadgroup_position_in_grid.z;
uint simd_gid = simdgroup_index_in_threadgroup;
uint simd_lid = thread_index_in_simdgroup;

constexpr int TOKEN_TILE = 2;
constexpr int NUM_TOKEN_TILES = (VERIFY_T + TOKEN_TILE - 1) / TOKEN_TILE;
int b_idx = int(token_tile) / NUM_TOKEN_TILES;
int token_tile_idx = int(token_tile) - b_idx * NUM_TOKEN_TILES;
int token_start = token_tile_idx * TOKEN_TILE;
int token_count = min(TOKEN_TILE, VERIFY_T - token_start);
int flat_token_start = b_idx * VERIFY_T + token_start;
int out_row = int(n_tile) * BN + int(simd_gid) * RESULTS_PER_SIMDGROUP;
int in_vec_size_w = K_SIZE * BYTES_PER_PACK / PACK_FACTOR;
int in_vec_size_g = K_SIZE / GS;

const device uint8_t* ws =
    (const device uint8_t*)w + out_row * in_vec_size_w +
    int(simd_lid) * PACKS_PER_THREAD * BYTES_PER_PACK;
const device T* sc =
    scales + out_row * in_vec_size_g + int(simd_lid) / SCALE_STEP_PER_THREAD;
const device T* bs =
    biases + out_row * in_vec_size_g + int(simd_lid) / SCALE_STEP_PER_THREAD;
const device T* xk =
    x + flat_token_start * K_SIZE + int(simd_lid) * VALUES_PER_THREAD;

float result[TOKEN_TILE][RESULTS_PER_SIMDGROUP];
float x_thread[TOKEN_TILE][VALUES_PER_THREAD];
for (int t = 0; t < TOKEN_TILE; ++t) {
  for (int row = 0; row < RESULTS_PER_SIMDGROUP; ++row) {
    result[t][row] = 0.0f;
  }
}

for (int k = 0; k < K_SIZE; k += BLOCK_SIZE) {
  float sums[TOKEN_TILE];
  for (int t = 0; t < token_count; ++t) {
    sums[t] = load_vector_exact<T>(xk + t * K_SIZE, x_thread[t]);
  }
  for (int row = 0; row < RESULTS_PER_SIMDGROUP; ++row) {
    const device uint8_t* wl = ws + row * in_vec_size_w;
    const device T* sl = sc + row * in_vec_size_g;
    const device T* bl = bs + row * in_vec_size_g;
    float s = float(sl[0]);
    float b = float(bl[0]);
    for (int t = 0; t < token_count; ++t) {
      result[t][row] += qdot_exact(wl, x_thread[t], s, b, sums[t]);
    }
  }
  ws += BLOCK_SIZE * BYTES_PER_PACK / PACK_FACTOR;
  sc += BLOCK_SIZE / GS;
  bs += BLOCK_SIZE / GS;
  xk += BLOCK_SIZE;
}

for (int row = 0; row < RESULTS_PER_SIMDGROUP; ++row) {
  int n = out_row + row;
  for (int t = 0; t < token_count; ++t) {
    float r = simd_sum(result[t][row]);
    if (simd_lid == 0) {
      y[(flat_token_start + t) * N_SIZE + n] = T(r);
    }
  }
}
"""


@lru_cache(maxsize=None)
def _kernel(dtype: Any, group_size: int, tokens: int, input_size: int, output_size: int):
    dtype_name = {mx.bfloat16: "bf16", mx.float16: "fp16"}.get(dtype, "unsupported")
    header = _HEADER.replace("__GS__", str(group_size))
    return mx.fast.metal_kernel(
        name=(
            f"minimlx_qwen4_affine4_gs{group_size}_verify_token_tiled_"
            f"t{tokens}_k{input_size}_n{output_size}_{dtype_name}"
        ),
        input_names=["x", "w", "scales", "biases"],
        output_names=["y"],
        header=header,
        source=_TOKEN_TILED_SOURCE,
    )


def supports_qwen4_affine4_verifier(linear: Any, x: Any) -> bool:
    """Check the exact shape/dtype/device contract used by the Metal kernel."""
    group_size = getattr(linear, "group_size", None)
    weight = getattr(linear, "weight", None)
    scales = getattr(linear, "scales", None)
    quant_biases = getattr(linear, "biases", None)
    if weight is None or scales is None or quant_biases is None:
        return False
    input_size = weight.shape[-1] * 8
    output_size = weight.shape[0]
    if (
        getattr(linear, "bits", None) != 4
        or group_size not in (32, 64, 128)
        or getattr(linear, "mode", None) != "affine"
        or getattr(x, "ndim", None) != 3
        or x.shape[-1] != input_size
        or x.dtype != scales.dtype
        or quant_biases.dtype != scales.dtype
        or scales.dtype not in (mx.bfloat16, mx.float16)
        or scales.shape != (output_size, input_size // group_size)
        or quant_biases.shape != scales.shape
        or output_size % 8 != 0
        or input_size % 512 != 0
        or input_size % group_size != 0
    ):
        return False
    return mx.metal.is_available() and mx.default_device() == mx.gpu


def qwen4_affine4_verify(linear: Any, x: Any) -> Any | None:
    """Run the legacy-compatible affine projection, or return ``None``."""
    if not supports_qwen4_affine4_verifier(linear, x):
        return None
    batch, tokens, _ = x.shape
    output_size = linear.weight.shape[0]
    input_size = linear.weight.shape[-1] * 8
    kernel = _kernel(x.dtype, linear.group_size, tokens, input_size, output_size)
    output = kernel(
        inputs=[mx.contiguous(x), linear.weight, linear.scales, linear.biases],
        template=[
            ("T", x.dtype),
            ("VERIFY_T", int(tokens)),
            ("K_SIZE", int(input_size)),
            ("N_SIZE", int(output_size)),
        ],
        grid=(32, 2 * (output_size // 8), batch * ((tokens + 1) // 2)),
        threadgroup=(32, 2, 1),
        output_shapes=[(batch, tokens, output_size)],
        output_dtypes=[x.dtype],
    )[0]
    if isinstance(linear, dict) and "bias" in linear:
        output = output + linear["bias"]
    return output


__all__ = ["qwen4_affine4_verify", "supports_qwen4_affine4_verifier"]
