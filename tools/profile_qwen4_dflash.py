"""Fixed-token A/B for Qwen4 DFlash scheduling; uses already downloaded weights."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from benchmark_context_matrix import make_omlx_aligned_prompt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("draft", type=Path)
    parser.add_argument("--contexts", type=int, nargs="+", default=[1024, 8192])
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(*args.contexts, args.max_tokens, args.repeats) < 1:
        parser.error("contexts, max-tokens and repeats must be positive")
    os.environ["MINIMLX_DFLASH_DRAFT_MODEL"] = str(args.draft.resolve(strict=True))
    os.environ["MINIMLX_IGNORE_EOS"] = "1"
    # This compares production throughput, not synchronous stage diagnostics.
    os.environ.pop("MINIMLX_QWEN4_DFLASH_TRACE", None)
    from minimlx_runtime.runtime import Runtime
    from minimlx_runtime import qwen4_pointwise

    runtime = Runtime()
    samples = []
    try:
        runtime.load(args.model)
        adapter = runtime.adapter
        if adapter.model.model_type != "qwen4_moe":
            raise ValueError("This A/B requires a Qwen4-MoE text model")
        corpus_dir = Path(__file__).resolve().parents[1] / "Resources/BenchmarkCorpus"
        for context in args.contexts:
            with patch("benchmark_context_matrix.uuid.uuid4", return_value=SimpleNamespace(
                hex="0123456789abcdef0123456789abcdef"
            )):
                prompt = make_omlx_aligned_prompt(adapter.tokenizer, context, "code_python", corpus_dir)
            prompt_hash = hashlib.sha256(json.dumps(prompt).encode()).hexdigest()
            for optimized in (False, True):
                qwen4_pointwise.ENABLED = optimized
                os.environ["MINIMLX_QWEN4_DFLASH_SYNCHRONOUS"] = "0" if optimized else "1"
                # Compile and initialize both paths before their measured runs.
                adapter.benchmark_generate_tokens(prompt, max_tokens=8, prefill_step_size=2048)
            for repeat in range(args.repeats):
                for optimized in (False, True):
                    qwen4_pointwise.ENABLED = optimized
                    os.environ["MINIMLX_QWEN4_DFLASH_SYNCHRONOUS"] = "0" if optimized else "1"
                    started = time.perf_counter()
                    result = adapter.benchmark_generate_tokens(
                        prompt, max_tokens=args.max_tokens, prefill_step_size=2048)
                    sample = {
                        "context": context, "repeat": repeat, "optimized": optimized,
                        "prompt_sha256": prompt_hash,
                        "output_sha256": hashlib.sha256(json.dumps(result.generated_tokens).encode()).hexdigest(),
                        "generated_tokens": len(result.generated_tokens),
                        "generation_tps": len(result.generated_tokens) * 1000 / result.decode_ms,
                        "prefill_ms": result.prefill_ms, "e2e_s": time.perf_counter() - started,
                    }
                    samples.append(sample)
                    print(json.dumps(sample), flush=True)
                    args.output.write_text(json.dumps(samples, indent=2) + "\n")
    finally:
        runtime.unload()


if __name__ == "__main__":
    main()
