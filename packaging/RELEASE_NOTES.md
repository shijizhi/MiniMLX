# MiniMLX v0.1.4 — Qwen4-35B-A3B text support

Run Qwen4-35B-A3B locally on your Apple Silicon Mac with MiniMLX.

- Added ordinary-loading text inference for `mlx-community/Qwen4-35B-A3B-4bit-text`, using the official MLX-LM Qwen4 implementation.
- Corrected Qwen4 memory admission estimates: count checkpoint tensors separately from loader workspace and account for hybrid attention when estimating context cache memory.
- Updated the bundled MLX runtime to 0.32.5 while retaining the existing Inkling-compatible MLX-LM dependency.
- Added MiniCPM-OCR document recognition and optional layout-model configuration under advanced model settings. End-to-end OCR models keep their native page-level defaults.

## Getting started

Download the signed and Apple-notarized `MiniMLX-0.1.4-arm64.dmg`, open it, and drag MiniMLX into Applications. An Apple Silicon Mac is required; model weights are downloaded separately.

For Qwen4, download **mlx-community/Qwen4-35B-A3B-4bit-text** from Models. Start with a 4K context and 512 output tokens. For a short response, set chat template parameters to `{"enable_thinking": false}`.

This release adds **text inference with ordinary loading** for the new Qwen4-MoE identity. It does not yet enable its MTP, image/video input, or SSD paging. The text checkpoint contains about 29.1 GiB of weights; runtime and context memory are additional.

## Validation

Text routing and runtime contract tests passed. A reduced Qwen4 model passed Metal forward computation and cached-decoding consistency checks; memory-estimation regression tests and desktop compilation passed. Full-checkpoint inference and performance have not been independently validated in this release workflow, and no throughput claim is made.

## 中文

新增 Qwen4-35B-A3B 普通加载文本推理支持，请下载 `mlx-community/Qwen4-35B-A3B-4bit-text`。修正加载时内存开销与混合注意力缓存的预估，避免因过高估算阻止加载。此次支持范围为文本推理，暂不包含新模型的 MTP、视觉和 SSD 分页。
