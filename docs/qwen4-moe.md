# Qwen4-35B-A3B text support

Use `mlx-community/Qwen4-35B-A3B-4bit-text` for the initial ordinary-loading route.
Its model card reports approximately 32 GB peak memory for short generation.
Memory usage grows with context; MiniMLX's normal memory admission checks apply.

Download the model in **Models**, then load it and start the API from MiniMLX.
Start with a 4K context and 512 output tokens. Set chat template parameters to
`{"enable_thinking": false}` for a short smoke test, or use
`{"reasoning_effort": "low"}` to retain reasoning. These are model settings,
not tokenizer modifications. The model defaults to high reasoning effort.

This initial support uses the original `qwen4_moe` identity, ordinary loading,
and the official MLX-LM PR #2140 target implementation. MiniMLX retains its
existing MLX-LM dependency pin for Inkling compatibility and calls that loader
with the scoped upstream Qwen4 classes. MLX >=0.32.5 is required.

MTP and image/video input for this new identity are not enabled
by this route. Existing Qwen4-Exp implementations remain separate.
Do not use a multimodal or MTP checkpoint as a substitute for the text conversion.

For a direct development smoke test after downloading through the UI:

```bash
cd /Users/jizhishi/mycode/ai/minimlx
PYTHONPATH=python .venv/bin/python -m minimlx_runtime api \
  "$HOME/.minimlx/models/mlx-community--Qwen4-35B-A3B-4bit-text" \
  --port 18766 --max-context-tokens 4096 --max-tokens 512 \
  --chat-template-kwargs '{"enable_thinking": false}'
```

The alternate port permits testing without replacing the UI-managed service.
Full-weight inference and throughput must be checked on the downloaded model;
small synthetic checks verify routing and cache/loader behavior only.

Sources:
- https://huggingface.co/mlx-community/Qwen4-35B-A3B-4bit-text
- https://github.com/ml-explore/mlx-lm/pull/2140

## Automatic SSD loading

The desktop tries ordinary resident loading first. If the memory budget cannot
fit the full model, it prepares `.minimlx-ple`: hard links to the source shards
and a row-store manifest. The loader reads only non-PLE tensor ranges and fetches
quantized PLE rows on demand. Group-64 affine PLE tables are supported.

If that still cannot fit, it prepares the managed `.minimlx-ssd` expert store
and pages both the PLE table and routed experts. The Qwen4-MoE expert cache
defaults to 2 GiB for this low-memory path; the model's expert-cache setting
can override it. The memory guard includes the cache and macOS reserve and
refuses loading if the combined working set still does not fit. PLE-only
paging does not use an expert cache. These managed directories are excluded
from the model inventory and are removed with their parent model.

The original weights remain intact. PLE views consume little extra disk space;
expert repacking requires additional disk space for resident and expert tensors.

Run the small-model parity check without downloading any weights:

```bash
PYTHONPATH=python .venv/bin/python tools/check_qwen4_moe_paging.py
```

This checks strict quantized loading, PLE-only and combined paging, and cached
decoding. It does not establish full-model throughput on a low-memory Mac.

## DFlash2 draft selection

Download `RadixArk/Qwen4-35B-A3B-Dflash2` in Models. In the Qwen4 text
model settings, select this checkpoint under **Draft model**, save, and reload
the model/service before running a benchmark. Do not pair this target with the
Qwen3.8-27B draft. The default verification block width remains 5; the draft
checkpoint supports widths up to 8.

Selection uses architecture and dimensional metadata, with additional target
layer and mask-token checks at loading time. The draft's `model_type` is
`qwen3`, but its architecture is `DFlash2DraftModel`; it is not a standalone
chat model. Its BF16 weights are approximately 0.79 GB and do not need a
separate MLX conversion for this loader.

The checkpoint IDs refer to layer outputs. Its trained features are the next
layer's attention inputs after hyper-connection mixing: `[19,23,27,31,35]`
therefore taps physical layers `[20,24,28,32,36]` (zero based). Prefill retains
the final prompt token as a decode step, matching MLX-LM's generation boundary.
Only the last prompt position is projected into vocabulary logits.

Verification runs in blocks. A rejection trims KV/QSA caches, replays only the
GDN recurrence over recorded inputs, and slices PLE convolution/ngram history.
It does not rerun target attention, dense projections or experts. Both paging
modes use this same cache contract.

The default path submits draft and cache-commit work asynchronously on the MLX
generation stream. Target verification consumes the draft tensor through MLX's
normal dependencies; this overlaps Python graph construction with GPU work,
without predicting future branches or running two independent drafters.
Pure pointwise fusions cover hyper-connection mixing, residual injection and
expert result combination. They also shorten prefill. Developer A/B switches:
`MINIMLX_QWEN4_DFLASH_SYNCHRONOUS=1` and
`MINIMLX_QWEN4_FUSED_POINTWISE=0` restore the respective reference paths.

The draft remains BF16 and the default block width remains 5. Wider blocks,
lower draft precision and confidence-based truncation are not universally
faster on this hardware. Enabling a draft is not a throughput guarantee;
measure the actual model and workload. Ordinary loading still takes precedence
when memory is sufficient.

For a small regression check that exercises resident loading, both paging modes,
full acceptance/rejection, sampled generation, EOS, cancellation and Runtime
selection without downloading large target weights:

```bash
PYTHONPATH=python .venv/bin/python tools/check_qwen4_dflash.py
```

Draft-network math and sampling are adapted from the MIT-licensed `dflash`
0.1.0 `model_mlx.py` in `minimlx_runtime/dflash2_model.py`, with imports adjusted
to the pinned official MLX-LM layer packages. The upstream generic scheduler
and existing Qwen3.8 draft route remain separate. The MIT notice is shipped
as `minimlx_runtime/dflash2_LICENSE`.

- https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2
- https://github.com/z-lab/dflash

For optional per-round diagnostics, set `MINIMLX_QWEN4_DFLASH_TRACE` to a JSONL
file. It records accepted drafts, candidate confidence and round times. In
asynchronous mode, `draft_verify_ms` includes both GPU stages and Python graph
construction; the separate `draft_ms`, `verify_ms`, `commit_ms` fields are null.
Set the synchronous A/B switch only when separate completed-stage timings are
needed. Diagnostic confidence calculation/file I/O can affect throughput.

Fixed-prompt A/B results and reproduction instructions:
[Qwen4 DFlash2 optimization](../Benchmarks/Qwen4_DFlash2_Optimization.md).
