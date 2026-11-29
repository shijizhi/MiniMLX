# Qwen3.8-27B DFlash2 baseline

Measured on 2026-11-04 using MiniMLX's current DFlash2 model and generation path. This is a single-request baseline for later optimization, not a comparison against another engine.

| Item | Value |
| --- | --- |
| Machine | Apple M5 Pro, 64 GB unified memory |
| macOS | 27.0.1 |
| MiniMLX revision | `f01ff18`, plus the baseline script |
| Target | `mlx-community/Qwen3.8-27B-4bit` |
| Draft | `z-lab/Qwen3.8-27B-DFlash2` |
| Packages | MLX 0.32.2, mlx-lm 0.31.4.dev132+g94cdcae13, dflash 0.1.0 |
| Prompt | First 1,024 tokenizer IDs of `Resources/BenchmarkCorpus/code_python.txt` |
| Generation | 128 tokens; greedy, EOS ignored; prefill step 2,048 |
| DFlash block | 5 total positions, capped by draft configuration (8) |
| Warm-up | Same prompt, 8 generated tokens |

- Corpus SHA-256: `59f6ec70e0b687ec49463dda575322348d7efe0d0770e69ff37b0e3ec6907aa1`
- Target config SHA-256: `14b65a0ee06517060a6bbd979bb1a8ff54e7b304b1a1f01d54344b88b8285e85`
- Draft config SHA-256: `873e3556509b0da06e29654ba00d4944888d4b5e8a33afde25f7eb27d321e980`

| Run | Generation tokens/s | Wall time | Verify rounds | Tokens per round, including bonus | Peak MLX memory |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 26.693 | 6.930 s | 48 | 2.646 | 19.477 GiB |
| 2 | 26.672 | 6.939 s | 48 | 2.646 | 19.477 GiB |
| 3 | 26.632 | 6.939 s | 48 | 2.646 | 19.477 GiB |

Median generation speed: **26.672 tokens/s**. All three greedy outputs matched one another. The per-round count is the number of output tokens, including the target's bonus token; it is not a draft-token acceptance percentage. Generation speed comes from the DFlash runtime and includes the initial generated token in its count. Wall time also includes prompt processing. Peak memory is MLX's reported peak, not total system memory.

Run from the repository root on an interactive macOS session with Metal access:

```bash
PYTHONPATH=python .venv/bin/python tools/benchmark_dflash2_baseline.py \
  "$HOME/.minimlx/models/mlx-community--Qwen3.8-27B-4bit" \
  "$HOME/.minimlx/models/z-lab--Qwen3.8-27B-DFlash2" --repeats 3
```

This measures one code prompt and one context length. Config hashes do not identify every weight shard; preserve the same downloaded model files for a comparison. Compare changes using the same inputs, output length, decoding settings, dependency versions and machine conditions, and check correctness separately.
