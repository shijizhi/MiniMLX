#!/usr/bin/env python3
"""Fast, non-loading probe for MiniMLX's Qwen3.5 MTP runtime stack."""

from __future__ import annotations

import inspect
import importlib.metadata
import json
import sys
from pathlib import Path


def package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


def main() -> int:
    print("MiniMLX Qwen3.5 MTP runtime probe")
    for package in ("mlx", "mlx-lm", "transformers"):
        print(f"package.{package}={package_version(package)}")

    try:
        import mlx.core as mx

        print(f"metal_available={mx.metal.is_available()}")
        from minimlx_runtime.qwen35_mtp_drafter import (
            Qwen35MTPDraftModel,
            load_qwen35_mtp_drafter,
        )
        from minimlx_runtime.qwen35_mtp_target import (
            Qwen35MLXMTPTransaction,
            Qwen35MLXMTPTarget,
        )
    except Exception as exc:
        print(f"probe=FAIL error={type(exc).__name__}: {exc}")
        return 2

    print("mtp_drafter_loader=available")
    print(f"load_qwen35_mtp_signature={inspect.signature(load_qwen35_mtp_drafter)}")
    print(f"drafter_methods={','.join(name for name in ('reset', 'draft_block', 'accept_verified_tokens', 'make_cache') if callable(getattr(Qwen35MTPDraftModel, name, None)))}")
    print(f"target_methods={','.join(name for name in ('speculative_verify_hidden', 'speculative_logits_from_hidden', 'make_cache') if callable(getattr(Qwen35MLXMTPTarget, name, None)))}")
    print(f"cache_transaction_methods={','.join(name for name in ('record_position', 'commit', 'abort') if callable(getattr(Qwen35MLXMTPTransaction, name, None)))}")

    if len(sys.argv) > 1:
        model_dir = Path(sys.argv[1]).expanduser()
        config = json.loads((model_dir / "config.json").read_text())
        print(f"target_model_dir={model_dir}")
        print(f"target_architectures={json.dumps(config.get('architectures', []))}")
    print("probe=PASS (no weights loaded)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
