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

MTP, image/video input, and SSD paging for this new identity are not enabled
by this initial route. Existing Qwen4-Exp implementations remain separate.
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
