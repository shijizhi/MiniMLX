# Upstream source

Official Apple MLX-LM Qwen4 implementation, PR #2140:
https://github.com/ml-explore/mlx-lm/pull/2140
Commit: `7b35ab57159442082a64f0a8282ea61b4940cd17`.

Files copied from `mlx_lm/models/qwen4_exp/` and
`mlx_lm/kernels/sparse_attention.py`. MIT license is included in LICENSE.
Only package-relative imports and this module description are changed.
The explicit loader hook keeps the existing Inkling-compatible MLX-LM pin.
This route accepts Qwen4-MoE text checkpoints, using ordinary loading.
