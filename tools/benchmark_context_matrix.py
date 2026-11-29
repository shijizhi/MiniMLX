#!/usr/bin/env python3
"""Run the final MiniMLX context-length benchmark in one MLX process."""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
import uuid
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

from minimlx_runtime.runtime import Runtime
from minimlx_runtime.supervisor import install_parent_watchdog

install_parent_watchdog()


def apply_runtime_config(config: dict[str, object]) -> None:
    """Apply the same kernel switches that the Rust supervisor passes to its worker."""
    settings = {
        "MINIMLX_DISABLE_Q4_PREFILL_DENSE": config.get(
            "disable_q4_prefill_dense", False
        ),
        "MINIMLX_DISABLE_Q4_MLP_FUSION": config.get(
            "disable_q4_mlp_fusion", False
        ),
        "MINIMLX_ENABLE_Q4_NATIVE_PREFILL": config.get(
            "enable_q4_native_prefill", False
        ),
        "MINIMLX_ENABLE_NATIVE_FA256_PREFILL": config.get(
            "enable_native_fa256_prefill", False
        ),
        "MINIMLX_GREEDY_SKIP_LOGSUMEXP": config.get(
            "greedy_skip_logsumexp", False
        ),
        "MINIMLX_FULL_ATTENTION_DECODE_FORCE_FUSED": config.get(
            "full_attention_decode_force_fused", False
        ),
        "MINIMLX_FULL_ATTENTION_PREFILL_FORCE_FUSED": config.get(
            "full_attention_prefill_force_fused", False
        ),
        "MINIMLX_PREFILL_KEEP_ALLOCATOR_CACHE": config.get(
            "prefill_keep_allocator_cache", False
        ),
    }
    for name, enabled in settings.items():
        os.environ[name] = "1" if enabled else "0"
    os.environ["MINIMLX_FULL_ATTENTION_KV_CACHE_STEP"] = str(
        config.get("full_attention_kv_cache_step", 256)
    )


CORPUS_PROFILES = {
    "code_python": ("code_python.txt", 4.0, None),
    "code_mixed": ("code_mixed.txt", 3.5, None),
    "novel_ko": ("novel_ko.txt", 1.35, None),
    "novel_en": ("novel_en.txt", 4.0, "Call me Ishmael."),
    "novel_ja": ("novel_ja.txt", 1.6, None),
}


def make_omlx_aligned_prompt(tokenizer, max_context: int, profile: str, corpus_dir: Path) -> list[int]:
    """Build the exact token-ID prompt used by oMLX's corpus benchmark."""
    filename, chars_per_token, start_marker = CORPUS_PROFILES[profile]
    corpus = (corpus_dir / filename).read_text()
    if start_marker:
        marker_offset = corpus.find(start_marker)
        if marker_offset < 0:
            raise RuntimeError(f"benchmark corpus is missing start marker: {start_marker}")
        corpus = corpus[marker_offset:]
    if not corpus:
        raise RuntimeError(f"benchmark corpus is empty: {filename}")

    # Match oMLX's unique prefix and character-to-token sizing strategy. The final
    # tokenization check keeps each prompt at the requested context length.
    prefix = f"BENCH-{uuid.uuid4().hex} "
    target_chars = max(round(max_context * chars_per_token), 1)
    prompt_ids = None
    for _ in range(16):
        repeats = (target_chars + len(corpus) - 1) // len(corpus)
        body = (corpus * repeats)[:target_chars]
        token_ids = list(tokenizer.encode(prefix + body))
        if len(token_ids) >= max_context:
            prompt_ids = token_ids[:max_context]
            break
        if not token_ids:
            raise RuntimeError(f"benchmark corpus {profile} tokenized to 0 tokens")
        target_chars = max(
            target_chars + 1,
            (target_chars * max_context + len(token_ids) - 1) // len(token_ids) + 1,
        )
    if prompt_ids is None:
        raise RuntimeError(
            f"could not build an exact {max_context}-token {profile} prompt after 16 attempts"
        )
    return prompt_ids


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    config_path = root / "config" / "minimlx.local.json"
    config = json.loads(config_path.read_text()) if config_path.is_file() else {}
    apply_runtime_config(config)

    parser = argparse.ArgumentParser()
    parser.add_argument("model_dir", nargs="?", default=config.get("model_dir", ""))
    parser.add_argument(
        "prompt_file",
        nargs="?",
        default=str(root / config.get("prompt_file", "Resources/BenchmarkCorpus/code_python.txt")),
    )
    parser.add_argument("--warmup", type=int, default=config.get("warmup", 32))
    parser.add_argument("--max-tokens", type=int, default=config.get("max_tokens", 128))
    parser.add_argument(
        "--ignore-eos",
        action="store_true",
        help="force the decode to max_tokens; use for apples-to-apples throughput comparison",
    )
    parser.add_argument(
        "--omlx-aligned-prompt",
        action="store_true",
        help="use an oMLX corpus with token-aligned prompt length",
    )
    parser.add_argument("--context-profile", choices=CORPUS_PROFILES, default="code_python")
    parser.add_argument(
        "--text-only",
        action="store_true",
        help="force Qwen3.x text requests through the MLX-LM text backend",
    )
    parser.add_argument(
        "--mtp-draft-model",
        type=str,
        help=(
            "paired Qwen3.5 MTP draft checkpoint; enables MiniMLX's "
            "MLX-LM-backed MTP path"
        ),
    )
    parser.add_argument(
        "--dflash-draft-model",
        type=str,
        help="paired DFlash draft checkpoint; enables block-diffusion speculative decoding",
    )
    parser.add_argument(
        "--kv-bits",
        type=int,
        choices=(4, 8),
        help="opt-in KV cache quantization for long-context decode",
    )
    parser.add_argument(
        "--kv-start",
        type=int,
        default=512,
        help="token offset at which opt-in KV cache quantization begins",
    )
    parser.add_argument("--repeats", type=int, default=1, help="measured runs per context; report the median")
    parser.add_argument(
        "--step",
        type=int,
        default=config.get("benchmark_prefill_step_size", 2048),
    )
    parser.add_argument("--contexts", nargs="+", type=int, default=[1024, 4096, 8192, 16384])
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be at least 1")
    if args.ignore_eos:
        os.environ["MINIMLX_IGNORE_EOS"] = "1"
    if args.omlx_aligned_prompt:
        os.environ["MINIMLX_RAW_COMPLETION"] = "1"
    if args.text_only:
        os.environ["MINIMLX_FORCE_TEXT_RUNTIME"] = "1"
    if args.mtp_draft_model:
        os.environ["MINIMLX_MTP_DRAFT_MODEL"] = args.mtp_draft_model
        # The migrated Qwen3.5 MTP target/drafter run over MLX-LM. Keep the
        # text route selected even when the checkpoint advertises vision, so
        # this benchmark cannot silently fall back to the legacy VLM adapter.
        os.environ["MINIMLX_FORCE_TEXT_RUNTIME"] = "1"
    if args.dflash_draft_model:
        if args.mtp_draft_model:
            parser.error("choose either --mtp-draft-model or --dflash-draft-model")
        os.environ["MINIMLX_DFLASH_DRAFT_MODEL"] = args.dflash_draft_model
        os.environ["MINIMLX_FORCE_TEXT_RUNTIME"] = "1"
    if args.kv_bits is not None:
        os.environ["MINIMLX_KV_CACHE_BITS"] = str(args.kv_bits)
        os.environ["MINIMLX_QUANTIZED_KV_START"] = str(args.kv_start)
    os.environ.setdefault("MINIMLX_PREFILL_SKIP_LOGITS", "1")

    runtime = Runtime()
    runtime.load(args.model_dir)
    adapter = runtime.adapter
    if args.omlx_aligned_prompt:
        prompt = make_omlx_aligned_prompt(
            adapter_tokenizer := runtime.adapter.tokenizer,
            max(args.contexts),
            args.context_profile,
            root / "Resources/BenchmarkCorpus",
        )
        print(
            f"prompt protocol (oMLX-aligned corpus={args.context_profile}, "
            f"max_context_tokens={max(args.contexts)})"
        )
    else:
        prompt = Path(args.prompt_file).read_text()
        print("prompt protocol (corpus file)")
    prompt_text = adapter.tokenizer.decode(prompt) if isinstance(prompt, list) else prompt

    def timed_generate(prompt_tokens, **kwargs):
        start = time.perf_counter()
        if args.omlx_aligned_prompt and hasattr(adapter, "benchmark_generate_tokens"):
            result = adapter.benchmark_generate_tokens(
                prompt_tokens,
                max_tokens=kwargs["max_tokens"],
                prefill_step_size=kwargs["prefill_step_size"],
            )
        else:
            prompt_text = (
                prompt_tokens
                if isinstance(prompt_tokens, str)
                else adapter.tokenizer.decode(prompt_tokens)
            )
            result = runtime.generate(
                prompt_text,
                max_tokens=kwargs["max_tokens"],
                context_tokens=kwargs.get("context_tokens"),
                prefill_step_size=kwargs["prefill_step_size"],
            )
            result = replace(result, ttft_ms=result.prefill_ms)
        return result, (time.perf_counter() - start) * 1000.0

    print(
        "MiniMLX context matrix "
        f"(warmup_prompt={args.warmup} tokens, warmup_output=8, measured_runs={args.repeats}, step={args.step})"
    )
    print(
        "metric definitions (oMLX single-request fallback) "
        "(TTFT=request start to first generated token; "
        "PP_TPS=prompt_tokens/TTFT when prompt_tps is unavailable; "
        "decode interval=first to last generated-token timestamp; "
        "TPOT=decode_interval/(completion_tokens-1); "
        "TG_TPS=completion_tokens/decode_interval; "
        "E2E=benchmark call wall time)"
    )
    print(
        "runtime kernels "
        f"(q4_native={config.get('enable_q4_native_prefill', False)}, "
        f"fa256_native={config.get('enable_native_fa256_prefill', False)}, "
        f"q4_dense_disabled={config.get('disable_q4_prefill_dense', False) or os.environ.get('MINIMLX_ENABLE_Q4_NATIVE_PREFILL') == '1'}, "
        f"q4_mlp_fusion_disabled={config.get('disable_q4_mlp_fusion', False)})"
    )
    mtp_enabled = bool(getattr(adapter, "_mtp_enabled", False))
    dflash_enabled = bool(getattr(adapter, "_dflash_enabled", False))
    mtp_draft_path = os.environ.get("MINIMLX_MTP_DRAFT_MODEL")
    if mtp_draft_path and not mtp_enabled:
        raise RuntimeError(
            "MINIMLX_MTP_DRAFT_MODEL was set, but the loaded adapter did not "
            "enable MTP; refusing to report an autoregressive run as an MTP benchmark."
        )
    dflash_draft_path = os.environ.get("MINIMLX_DFLASH_DRAFT_MODEL")
    if dflash_draft_path and not dflash_enabled:
        raise RuntimeError(
            "MINIMLX_DFLASH_DRAFT_MODEL was set, but the loaded adapter did not "
            "enable DFlash; refusing to report an autoregressive run as a DFlash benchmark."
        )
    print(
        "decode backend "
        f"({'DFlash' if dflash_enabled else 'MTP' if mtp_enabled else 'autoregressive'}"
        + (
            f", draft={Path(dflash_draft_path).name}, "
            f"block_size={min(getattr(getattr(adapter._dflash_draft_model, 'config', None), 'block_size', 5), int(os.environ.get('MINIMLX_DFLASH_BLOCK_SIZE', '5')))}"
            if dflash_enabled and dflash_draft_path
            else f", draft={Path(mtp_draft_path).name}, "
            f"block_size={getattr(getattr(adapter._mtp_draft_model, 'config', None), 'block_size', 'default')}"
            if mtp_enabled and mtp_draft_path
            else ""
        )
        + ")"
    )
    print("runtime route (MLX-LM/MiniMLX)")
    verifier = getattr(adapter, "_mtp_verifier", None)
    if mtp_enabled and verifier:
        print(f"MTP verifier ({verifier})")
    expert_store = getattr(getattr(adapter, "model", None), "moe_offload_store", None)
    if expert_store is not None:
        cache_stats = expert_store.stats()
        print(
            "SSD expert paging "
            f"(cache_budget_gb={cache_stats['budget_bytes'] / 1e9:.2f}, "
            f"parallel_reads={getattr(adapter, '_parallel_expert_reads', None) is not None})"
        )
    print(
        "prefill/decode options ("
        f"skip_intermediate_logits_requested={os.environ.get('MINIMLX_PREFILL_SKIP_LOGITS') == '1'}, "
        f"kv_bits={os.environ.get('MINIMLX_KV_CACHE_BITS', 'off')}, "
        f"kv_start={os.environ.get('MINIMLX_QUANTIZED_KV_START', 'n/a')})"
    )
    raw_eos_ids = getattr(adapter.tokenizer, "eos_token_ids", ())
    if raw_eos_ids is None:
        raw_eos_ids = ()
    elif isinstance(raw_eos_ids, int):
        raw_eos_ids = (raw_eos_ids,)
    eos_ids = sorted(int(token) for token in raw_eos_ids)
    print(f"generation stop policy (ignore_eos={args.ignore_eos}, eos_ids={eos_ids})")
    # oMLX Quick warms with a 32-token prompt and 8 generated tokens.
    if args.omlx_aligned_prompt:
        warmup_prompt = make_omlx_aligned_prompt(
            adapter.tokenizer, args.warmup, args.context_profile,
            root / "Resources/BenchmarkCorpus",
        )
        timed_generate(warmup_prompt, max_tokens=8, prefill_step_size=args.step)
    else:
        runtime.generate(
            prompt_text,
            max_tokens=args.warmup,
            context_tokens=2048,
            prefill_step_size=args.step,
        )



    try:
        import mlx.core as mx
    except ImportError:
        mx = None
    context_peak_memory = []

    for context_index, context in enumerate(args.contexts):
        if args.omlx_aligned_prompt:
            # oMLX builds each context length independently from the corpus.
            prompt = make_omlx_aligned_prompt(
                adapter.tokenizer, context, args.context_profile,
                root / "Resources/BenchmarkCorpus",
            )
            prompt_text = adapter.tokenizer.decode(prompt)
        if mx is not None and hasattr(mx, "reset_peak_memory"):
            # Match oMLX's per-request memory reporting.  Keep model weights
            # resident as the baseline, but measure each context independently.
            mx.reset_peak_memory()




        measurements = []
        for repeat in range(args.repeats):
            mtp_draft_model = getattr(adapter, "_mtp_draft_model", None)
            mtp_accept_start = len(getattr(mtp_draft_model, "accept_lens", ()))
            mtp_draft_start = len(getattr(mtp_draft_model, "draft_lens", ()))
            result, e2e_ms = timed_generate(
                prompt,
                max_tokens=args.max_tokens,
                context_tokens=context,
                prefill_step_size=args.step,
            )
            mtp_round_stats = None
            if mtp_draft_model is not None:
                accepted_lens = getattr(mtp_draft_model, "accept_lens", ())
                drafted_lens = getattr(mtp_draft_model, "draft_lens", ())
                mtp_round_stats = (
                    len(accepted_lens) - mtp_accept_start,
                    sum(int(value) for value in accepted_lens[mtp_accept_start:]),
                    sum(int(value) for value in drafted_lens[mtp_draft_start:]),
                )
            generated_tokens = len(result.generated_tokens)
            if len(result.prompt_tokens) != context or not 0 < generated_tokens <= args.max_tokens:
                raise RuntimeError(
                    f"shape mismatch at context={context}, repeat={repeat + 1}: "
                    f"prompt={len(result.prompt_tokens)} "
                    f"generated={generated_tokens} max_tokens={args.max_tokens}"
                )
            measurements.append({
                "ttft": result.ttft_ms if result.ttft_ms is not None else result.prefill_ms,
                "decode": result.decode_ms,
                "tpot": result.decode_ms / (generated_tokens - 1) if generated_tokens > 1 else 0.0,
                "pp_tps": context * 1000.0 / result.prefill_ms if result.prefill_ms > 0 else 0.0,
                "tg_tps": generated_tokens * 1000.0 / result.decode_ms if result.decode_ms > 0 else 0.0,
                "generated": generated_tokens,
                "e2e": e2e_ms,
                "first_token": int(result.generated_tokens[0]),
                "first_token_text": adapter.tokenizer.decode(result.generated_tokens[:1]),
                "first_token_is_eos": int(result.generated_tokens[0]) in set(eos_ids),
            })
        median = {key: statistics.median(sample[key] for sample in measurements) for key in measurements[0]}
        print(
            f"context={context} TTFT={median['ttft']:.1f} ms "
            f"TPOT={median['tpot']:.2f} ms "
            f"PP_TPS={median['pp_tps']:.1f} "
            f"TG_TPS={median['tg_tps']:.2f} "
            f"generated={median['generated']}/{args.max_tokens} "
            f"first_token={median['first_token']} "
            f"first_token_is_eos={bool(median['first_token_is_eos'])} "
            f"E2E={median['e2e']:.1f} ms statistic=median"
        )
        print("  samples=" + "; ".join(
            f"{sample['ttft']:.1f}/{sample['tpot']:.2f}/{sample['pp_tps']:.1f}/{sample['tg_tps']:.2f}/{sample['e2e']:.1f}"
            for sample in measurements
        ) + " (TTFT ms / TPOT ms / PP TPS / TG TPS / E2E ms)")
        if mx is not None:
            active = getattr(mx, "get_active_memory", None)
            peak = getattr(mx, "get_peak_memory", None)
            if callable(active) and callable(peak):
                peak_bytes = peak()
                context_peak_memory.append(peak_bytes)
                print(
                    f"  memory active={active() / (1024**3):.3f} GiB "
                    f"peak={peak_bytes / (1024**3):.3f} GiB"
                )
        if mtp_enabled:
            trace = getattr(adapter, "_mtp_last_round_trace", ())
            rounds = len(trace)
            drafted = sum(int(row.get("drafted", 0)) for row in trace)
            accepted = sum(int(row.get("accepted", 0)) for row in trace)
            if not trace and mtp_round_stats is not None:
                rounds, accepted, drafted = mtp_round_stats
            acceptance_pct = 100.0 * accepted / drafted if drafted else 0.0
            print(
                f"  mtp rounds={rounds} drafted={drafted} accepted={accepted} "
                f"acceptance={acceptance_pct:.1f}%"
            )

    if expert_store is not None:
        cache_stats = expert_store.stats()
        print(
            "SSD expert cache totals "
            f"(hits={cache_stats['hits']}, misses={cache_stats['misses']}, "
            f"evictions={cache_stats['evictions']}, hit_rate={cache_stats['hit_rate']})"
        )

    try:
        import mlx.core as mx

        if context_peak_memory:
            suite_peak = max(context_peak_memory)
        else:
            suite_peak = mx.get_peak_memory()
        print(f"suite_peak_memory_gib={suite_peak / (1024**3):.3f}")
    except (ImportError, AttributeError):
        print("suite_peak_memory_gib=unavailable")


if __name__ == "__main__":
    main()
