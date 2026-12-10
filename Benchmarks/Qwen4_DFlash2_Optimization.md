# Qwen4 DFlash2 optimization · 2026-12-10

Apple M5 Pro, 64 GB; MLX 0.32.5; MLX-LM 0.32.3.dev28+ge2b5bbd3b.
Target: `mlx-community/Qwen4-35B-A3B-4bit-text`.
Draft: `RadixArk/Qwen4-35B-A3B-Dflash2`, BF16, block width 5.
Ordinary resident loading, 128 generated tokens, Python code corpus.

The reference already includes corrected next-layer taps, official final-token
prefill boundaries, and GDN/PLE/KV prefix commits without a full-target replay.
This comparison isolates pointwise fusions and asynchronous draft/commit
submission. It is not a comparison against plain autoregressive decoding.

Both paths were warmed; two alternating measurements used the same exact
prompt token IDs. Diagnostic traces were off. The full 128-token output SHA-256
matches between all paths at each context. Raw samples and prompt hashes are
in [Qwen4_DFlash2_Optimization.json](Qwen4_DFlash2_Optimization.json).

| Context | Reference decode tok/s | Optimized decode tok/s | Change | Prefill ms |
|---|---:|---:|---:|---:|
| 1024 | 72.76 | 80.53 | 10.7% | 537.2 → 502.4 |
| 8192 | 108.71 | 113.97 | 4.8% | 4204.2 → 3947.9 |

These are medians of two runs on two fixed prompts, not a universal speedup
claim. Existing UI benchmark reports use random prefix UUIDs, so they are not
identical prompts across separate runs even when corpus and context match.
The user's 8K result cannot be reproduced exactly from the old report alone.

## Kept

- Submit draft tensors asynchronously; build target verification graphs while
  GPU work is pending. MLX array dependencies on the same generation stream
  retain ordering. Submit cache commit state asynchronously, too.
- Pure MLX pointwise fusions for hyper-connection mixing, residual injection,
  gated outputs, and routed/shared expert result combination.
- Optional round traces distinguish synchronous completed-stage timings from
  asynchronous submit/combined timings; they do not mislabel CPU submission
  time as GPU execution time.

## Investigated but not enabled

- Sorting small expert batches: no consistent improvement on recorded real inputs.
- Confidence truncation: slowed both fixed prompts; removed from production code.
- Gathered SDPA in place of indexed attention: slower in the examined 8K case.
- Joined expert gate/up: no consistent microbenchmark improvement; not installed.
- 4-bit draft linears: improved the 1K sample, regressed the 8K sample. 8-bit was
  also inconsistent. The default draft remains BF16.

Cache verification checks all retained prefixes 1–5, compares valid cache rows
and GDN/PLE states to a reference prefix forward, and checks the next decode.
The full smoke script covers greedy acceptance/rejection, sampling, EOS,
generator close, Runtime loading, benchmarks and streaming in resident,
PLE-only and PLE+expert paging modes.

## Reproduce

```bash
PYTHONPATH=python .venv/bin/python tools/profile_qwen4_dflash.py \
  "$HOME/.minimlx/models/mlx-community--Qwen4-35B-A3B-4bit-text" \
  "$HOME/.minimlx/models/RadixArk--Qwen4-35B-A3B-Dflash2" \
  --output /private/tmp/qwen4-dflash-ab.json

PYTHONPATH=python .venv/bin/python tools/check_qwen4_dflash.py
```

No new model download is performed. The benchmark is intended for a machine
with enough free memory for the resident 35B model.
