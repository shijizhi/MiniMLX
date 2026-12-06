"""Model-specific OCR defaults derived from checkpoint metadata."""

from __future__ import annotations

import json
from pathlib import Path


def layout_model_for(model_dir: str | Path) -> str | None:
    """Return an explicitly declared layout checkpoint, if the OCR config has one.

    Layout detection is never inferred from a broad OCR family. Checkpoints may
    opt in through a `minimlx_ocr.layout_model` entry in config.json. This keeps
    end-to-end OCR models such as MiniCPM-OCR on their native page-level path.
    """
    root = Path(model_dir).expanduser().resolve()
    try:
        config = json.loads((root / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(config, dict):
        return None
    defaults = config.get("minimlx_ocr")
    if not isinstance(defaults, dict):
        return None
    layout = defaults.get("layout_model")
    if not isinstance(layout, str) or not layout.strip():
        return None
    candidate = (root / layout).resolve()
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise ValueError("OCR layout model path must stay inside the OCR model directory") from exc
    if not candidate.is_dir():
        raise FileNotFoundError(f"The OCR checkpoint declares a layout model that is missing: {candidate}")
    return str(candidate)
