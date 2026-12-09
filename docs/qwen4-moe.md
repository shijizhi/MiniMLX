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
