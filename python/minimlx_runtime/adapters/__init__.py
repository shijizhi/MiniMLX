"""Model adapters, imported only when a runtime provider requests them."""

from __future__ import annotations

from importlib import import_module
from typing import Any


_EXPORTS = {
    "DeepSeek41MLXLmAdapter": ".deepseek41_mlx_lm",
    "Gemma4UnifiedAdapter": ".gemma4_unified",
    "MLXLMVisionAdapter": ".mlx_lm_vision",
    "MiniCPMOCRAdapter": ".minicpm_ocr",
    "Qwen25VLAdapter": ".qwen25_vl",
    "Qwen35Adapter": ".qwen35",
    "Qwen4VLAdapter": ".qwen4_vl",
    "StandardTextAdapter": ".mlx_lm_standard",
}

__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    module_name = _EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = import_module(module_name, __name__)
    adapter = getattr(module, name)
    globals()[name] = adapter
    return adapter
