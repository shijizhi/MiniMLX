#!/usr/bin/env python3
"""Compare MiniMLX serial exact Qwen4 MTP with the MLX-LM greedy baseline."""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path


def context_prompt(corpus: str, tokenizer, context_tokens: int) -> str:
    """Build a bounded prompt suffix instead of tokenizing the whole corpus."""
    if context_tokens <= 0:
        raise ValueError("context_tokens must be positive")
    if not corpus:
        raise ValueError("benchmark corpus is empty")
    unit = corpus[-max(context_tokens * 8, 1):]
    candidate = unit
    while True:
        tokens = tokenizer.encode(candidate, add_special_tokens=False)
        if len(tokens) >= context_tokens:
            return tokenizer.decode(tokens[-context_tokens:])
        candidate += unit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", help="Original model or its .minimlx-ssd directory")
    parser.add_argument("--context", type=int, default=1024)
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument("--step", type=int, default=512)
    parser.add_argument("--mtp-first", action="store_true")
    parser.add_argument("--repeat-baseline", action="store_true")
    parser.add_argument(
        "--corpus",
        choices=("code_python", "code_mixed", "novel_en", "novel_ja", "novel_ko"),
        default="code_python",
    )
    parser.add_argument("--corpus-offset", type=int, default=0)
    args = parser.parse_args()
    if min(args.context, args.tokens, args.step) <= 0:
        parser.error("context, tokens and step must be positive")

    os.environ["MINIMLX_FORCE_TEXT_RUNTIME"] = "1"
    os.environ["MINIMLX_RAW_COMPLETION"] = "1"
    os.environ["MINIMLX_IGNORE_EOS"] = "1"
    os.environ.pop("MINIMLX_DISABLE_EMBEDDED_MTP", None)
    from minimlx_runtime.runtime import Runtime

    runtime = Runtime()
    path = Path(args.model).expanduser()
    paged = path / ".minimlx-ssd"
    if (paged / ".minimlx-ssd-manifest.json").is_file():
        path = paged
    print(f"Loading model: {path}", flush=True)
    runtime.load(str(path))
    adapter = runtime.adapter
    draft = getattr(adapter, "_qwen4_mtp_draft_model", None)
    if draft is None:
        raise RuntimeError("The model did not enable MiniMLX's Qwen4 MTP drafter")

    corpus = (
        Path(__file__).resolve().parents[1]
        / "Resources/BenchmarkCorpus"
        / f"{args.corpus}.txt"
    ).read_text()
    if not 0 <= args.corpus_offset < len(corpus):
        parser.error("corpus offset must be within the selected corpus")
    corpus = corpus[args.corpus_offset:]
    prompt = context_prompt(corpus, adapter.tokenizer, args.context)

    def run(use_mtp: bool, token_count: int):
        active_draft = adapter._qwen4_mtp_draft_model
        if not use_mtp:
            adapter._qwen4_mtp_draft_model = None
        store = getattr(adapter.model, "moe_offload_store", None)
        before = store.stats() if store is not None else None
        started = time.perf_counter()
        try:
            result = adapter.generate(
                prompt,
                context_tokens=args.context,
                max_tokens=token_count,
                prefill_step_size=args.step,
            )
        finally:
            adapter._qwen4_mtp_draft_model = active_draft
        elapsed = time.perf_counter() - started
        after = store.stats() if store is not None else None
        cache_delta = None
        if before is not None:
            cache_delta = {
                key: after[key] - before[key]
                for key in ("hits", "misses", "evictions")
            }
        generated = result[1]
        rounds = len(active_draft.accept_lens) if use_mtp else 0
        accepted = sum(active_draft.accept_lens) if use_mtp else 0
        drafted = sum(active_draft.draft_lens) if use_mtp else 0
        return result, elapsed, cache_delta, (rounds, accepted, drafted)

    print("Warming up autoregressive decoding...", flush=True)
    run(False, 8)
    print("Warming up serial exact MTP...", flush=True)
    run(True, 8)

    def measure_mtp():
        print("Measuring serial exact MTP...", flush=True)
        return run(True, args.tokens)

    def measure_baseline():
        print("Measuring autoregressive decoding...", flush=True)
        return run(False, args.tokens)

    if args.mtp_first:
        mtp, baseline = measure_mtp(), measure_baseline()
    else:
        baseline = measure_baseline()
        if args.repeat_baseline:
            repeated = measure_baseline()[0]
            baseline_tokens = baseline[0][1]
            repeat_tokens = repeated[1]
            mismatch = next(
                (i for i, (a, b) in enumerate(zip(baseline_tokens, repeat_tokens)) if a != b),
                None if len(baseline_tokens) == len(repeat_tokens) else min(len(baseline_tokens), len(repeat_tokens)),
            )
            print(f"autoregressive_repeat_match={mismatch is None} first_mismatch={mismatch}")
        mtp = measure_mtp()

    baseline_result, baseline_wall, baseline_cache, _ = baseline
    mtp_result, mtp_wall, mtp_cache, (rounds, accepted, drafted) = mtp
    reference = baseline_result[1]
    actual = mtp_result[1]
    mismatch = next(
        (i for i, (a, b) in enumerate(zip(reference, actual)) if a != b),
        None if len(reference) == len(actual) else min(len(reference), len(actual)),
    )
    baseline_decode_ms = baseline_result[4]
    mtp_decode_ms = mtp_result[4]
    print(
        f"corpus={args.corpus} offset={args.corpus_offset} context={args.context} "
        f"output_tokens={args.tokens} expert_cache_gb="
        f"{os.environ.get('MINIMLX_EXPERT_CACHE_GB') or '12 (default)'}"
    )
    print(
        f"autoregressive: wall={baseline_wall:.2f}s decode={baseline_decode_ms / 1000:.2f}s "
        f"tokens={len(reference)} tps={len(reference) * 1000 / baseline_decode_ms if baseline_decode_ms else 0:.2f}"
    )
    print(
        f"serial exact MTP: wall={mtp_wall:.2f}s decode={mtp_decode_ms / 1000:.2f}s "
        f"tokens={len(actual)} tps={len(actual) * 1000 / mtp_decode_ms if mtp_decode_ms else 0:.2f}"
    )
    print(f"expert cache: autoregressive={baseline_cache} serial_mtp={mtp_cache}")
    print(f"MTP rounds={rounds} drafted={drafted} accepted={accepted}")
    import mlx.core as mx

    print(f"mlx_peak_gib={mx.get_peak_memory() / (1024 ** 3):.2f}")
    print(f"greedy_tokens_match={mismatch is None} first_mismatch={mismatch}")
    if mismatch is not None:
        print(f"reference={reference[max(0, mismatch - 3):mismatch + 4]}")
        print(f"mtp={actual[max(0, mismatch - 3):mismatch + 4]}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
