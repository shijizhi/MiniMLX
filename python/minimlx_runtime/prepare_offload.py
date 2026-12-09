"""Prepare a managed MiniMLX SSD expert store alongside its source checkpoint."""
from __future__ import annotations

import json
import sys
from pathlib import Path


def prepare(source: Path) -> Path:
    source = source.resolve(strict=True)
    destination = source / ".minimlx-ssd"
    if destination.exists():
        raise FileExistsError(f"SSD copy already exists: {destination}")
    config = json.loads((source / "config.json").read_text())
    text = config.get("text_config") or config
    qwen35_moe = (config.get("model_type") == "qwen3_5_moe"
                  and text.get("num_experts") == 256
                  and text.get("hidden_size") == 2048
                  and text.get("num_hidden_layers") == 40)
    if config.get("model_type") not in {"qwen4_exp", "qwen4_moe"} and not qwen35_moe:
        raise ValueError("SSD preparation supports Qwen Flash Next and Qwen3.5/3.6 35B-A3B MLX checkpoints")
    if config.get("model_type") in {"qwen4_exp", "qwen4_moe"}:
        from .qwen4_paging import prepare_qwen4_ssd_checkpoint

        return prepare_qwen4_ssd_checkpoint(source)
    from .qwen35_paging import prepare_qwen35_ssd_checkpoint

    return prepare_qwen35_ssd_checkpoint(source)


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))
