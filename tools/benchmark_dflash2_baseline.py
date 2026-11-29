#!/usr/bin/env python3
"""Measure the current single-request DFlash2 decode path on a fixed corpus."""
import argparse
import json
import os
import statistics
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("draft")
    parser.add_argument("--context", type=int, default=1024)
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--trace", action="store_true", help="synchronize stage boundaries; perturbs throughput")
    args = parser.parse_args()
    if min(args.context, args.tokens, args.repeats) <= 0:
        parser.error("context, tokens and repeats must be positive")
    os.environ["MINIMLX_DFLASH_DRAFT_MODEL"] = str(Path(args.draft).expanduser())
    os.environ["MINIMLX_FORCE_TEXT_RUNTIME"] = "1"
    from minimlx_runtime.runtime import Runtime
    from dflash.model_mlx import DFlash2DraftModel, stream_generate
    import mlx.core as mx

    runtime = Runtime()
    print("Loading target and DFlash2 draft...", flush=True)
    runtime.load(str(Path(args.model).expanduser()))
    adapter = runtime.adapter
    draft = getattr(adapter, "_dflash_draft_model", None)
    if not isinstance(draft, DFlash2DraftModel):
        raise RuntimeError("DFlash2 draft was not loaded; refusing to report a baseline")
    block_size = min(int(draft.config.block_size), int(os.environ.get("MINIMLX_DFLASH_BLOCK_SIZE", "5")))
    corpus_path = Path(__file__).resolve().parents[1] / "Resources/BenchmarkCorpus/code_python.txt"
    source = corpus_path.read_text()
    prompt_ids = adapter.tokenizer.encode(source[:args.context * 8])[:args.context]
    if len(prompt_ids) != args.context:
        raise RuntimeError("corpus did not contain enough tokens")
    print(json.dumps({"target": str(Path(args.model).expanduser()), "draft": str(Path(args.draft).expanduser()),
                      "prompt": str(corpus_path), "context_tokens": len(prompt_ids), "output_tokens": args.tokens,
                      "block_size": block_size, "temperature": 0, "repeats": args.repeats}), flush=True)
    original_eos = adapter.tokenizer.eos_token_ids
    adapter.tokenizer.eos_token_ids = set()

    def run(count):
        started = time.perf_counter()
        responses = list(stream_generate(adapter.model, draft, adapter.tokenizer, prompt_ids,
                                         block_size=block_size, max_tokens=count, temperature=0.0,
                                         prefill_step_size=2048))
        tokens = [int(t) for response in responses for t in response.tokens]
        rounds = [int(response.accepted) for response in responses if response.accepted is not None]
        rates = [float(response.generation_tps) for response in responses if response.tokens and response.generation_tps]
        return tokens, rounds, rates[-1] if rates else 0.0, time.perf_counter() - started

    try:
        run(8)
        timings = {"prefill_ms": [], "draft_ms": [], "verify_ms": [], "rollback_ms": []}
        if args.trace:
            import dflash.model_mlx as dflash_module
            target_type = type(adapter.model)
            original_target = target_type.__call__
            original_draft = draft.propose
            original_rollback = dflash_module._GDNStateCapture.rollback
            original_prefill = dflash_module._prefill_target
            in_prefill = [False]

            def tracked_prefill(*a, **kw):
                in_prefill[0] = True
                try:
                    return original_prefill(*a, **kw)
                finally:
                    in_prefill[0] = False

            def timed_draft(*a, **kw):
                mx.synchronize()
                start = time.perf_counter()
                result = original_draft(*a, **kw)
                mx.eval(*[x for x in result if isinstance(x, mx.array)])
                timings["draft_ms"].append((time.perf_counter() - start) * 1000)
                return result

            def timed_target(instance, *a, **kw):
                if instance is not adapter.model:
                    return original_target(instance, *a, **kw)
                mx.synchronize()
                start = time.perf_counter()
                result = original_target(instance, *a, **kw)
                mx.eval(result)
                timings["prefill_ms" if in_prefill[0] else "verify_ms"].append((time.perf_counter() - start) * 1000)
                return result

            def timed_rollback(instance, *a, **kw):
                mx.synchronize()
                start = time.perf_counter()
                result = original_rollback(instance, *a, **kw)
                mx.synchronize()
                timings["rollback_ms"].append((time.perf_counter() - start) * 1000)
                return result

            draft.propose = timed_draft
            target_type.__call__ = timed_target
            dflash_module._GDNStateCapture.rollback = timed_rollback
            dflash_module._prefill_target = tracked_prefill
        results = []
        previous = None
        for i in range(args.repeats):
            mx.reset_peak_memory()
            tokens, rounds, tps, elapsed = run(args.tokens)
            if len(tokens) != args.tokens:
                raise RuntimeError(f"expected {args.tokens} output tokens, got {len(tokens)}")
            result = {"run": i + 1, "tokens": len(tokens), "generation_tps": round(tps, 3),
                      "wall_seconds": round(elapsed, 3), "verify_rounds": len(rounds),
                      "tokens_per_round_including_bonus": round(statistics.mean(rounds), 3) if rounds else None,
                      "round_lengths": rounds, "peak_gib": round(mx.get_peak_memory() / 1024**3, 3),
                      "matches_previous": previous is None or previous == tokens}
            print(json.dumps(result), flush=True)
            results.append(result)
            previous = tokens
        print(json.dumps({"median_generation_tps": statistics.median(x["generation_tps"] for x in results),
                          "min_generation_tps": min(x["generation_tps"] for x in results),
                          "max_generation_tps": max(x["generation_tps"] for x in results)}), flush=True)
        if args.trace:
            print(json.dumps({"trace_warning": "synchronized timings include host overhead and perturb throughput",
                              "stages": {k: {"count": len(v), "mean_ms": round(statistics.mean(v), 3) if v else None,
                                              "total_ms": round(sum(v), 3)} for k, v in timings.items()}}), flush=True)
    finally:
        adapter.tokenizer.eos_token_ids = original_eos


if __name__ == "__main__":
    main()
