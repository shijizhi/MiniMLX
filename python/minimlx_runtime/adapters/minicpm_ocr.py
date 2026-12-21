"""MiniCPM-OCR family adapter built on MLX-LM and MiniMLX OCR components."""

from __future__ import annotations

import json
import threading
from pathlib import Path

from ..minicpm_ocr_processor import MiniCPMOCRProcessor
from ..types import ExecutionPlan, ModelDescriptor
from .mlx_lm_vision import MLXLMVisionAdapter


class MiniCPMOCRAdapter(MLXLMVisionAdapter):
    name = "minicpm-ocr-mlx-lm"
    requires_full_multimodal_prefill = True

    def __init__(self) -> None:
        super().__init__()
        # The OCR model carries request-specific M-RoPE positions through its
        # native MLX-LM attention layers. Serialize calls to avoid cross-request
        # position state leaking when the local API accepts concurrent requests.
        self._ocr_generation_lock = threading.RLock()

    def generate(self, *args, **kwargs):
        with self._ocr_generation_lock:
            if self.model is not None:
                self.model.clear_multimodal_positions()
            return super().generate(*args, **kwargs)

    def generate_multimodal(self, *args, **kwargs):
        with self._ocr_generation_lock:
            return super().generate_multimodal(*args, **kwargs)

    def stream_generate(self, *args, **kwargs):
        with self._ocr_generation_lock:
            if self.model is not None:
                self.model.clear_multimodal_positions()
            yield from super().stream_generate(*args, **kwargs)

    def stream_multimodal(self, *args, **kwargs):
        with self._ocr_generation_lock:
            yield from super().stream_multimodal(*args, **kwargs)

    @staticmethod
    def can_load(descriptor: ModelDescriptor) -> bool:
        if descriptor.model_type.lower() != "minicpm_ocr":
            return False
        root = Path(descriptor.model_dir)
        try:
            config = json.loads((root / "config.json").read_text())
        except (OSError, ValueError):
            return False
        return bool(
            isinstance(config.get("vision_config"), dict)
            and isinstance(config.get("text_config"), dict)
            and config.get("image_token_id") is not None
            and any(root.glob("model*.safetensors"))
        )

    def load(
        self, descriptor: ModelDescriptor, plan: ExecutionPlan | None = None
    ) -> "MiniCPMOCRAdapter":
        root = Path(descriptor.model_dir).expanduser().resolve()
        config = json.loads((root / "config.json").read_text())
        from ..api.memory import memory_reserve_bytes, read_system_memory

        memory = read_system_memory()
        weight_bytes = int(descriptor.metadata.get("total_weight_bytes") or 0)
        if weight_bytes <= 0:
            weight_bytes = sum(path.stat().st_size for path in root.glob("model*.safetensors"))
        if not weight_bytes:
            raise RuntimeError("MiniCPM-OCR checkpoint weights are unavailable")
        if memory.total_bytes is None or memory.available_bytes is None:
            raise RuntimeError("MiniMLX could not verify memory before loading MiniCPM-OCR")
        safe_available = max(0, memory.available_bytes - memory_reserve_bytes(memory.total_bytes))
        if int(weight_bytes * 1.25) > safe_available:
            raise RuntimeError(
                "MiniCPM-OCR does not fit the safe available memory budget. "
                "Close other apps or choose a smaller model."
            )

        try:
            from mlx_lm.utils import load_model, load_tokenizer
            from ..minicpm_ocr_model import model_classes
        except ImportError as exc:
            raise RuntimeError("MiniCPM-OCR requires the installed mlx-lm package") from exc

        self.descriptor = descriptor
        try:
            self.model, model_config = load_model(
                root,
                lazy=False,
                strict=True,
                get_model_classes=model_classes,
            )
            self.tokenizer = load_tokenizer(
                root, eos_token_ids=model_config.get("eos_token_id")
            )
            self.processor = MiniCPMOCRProcessor(root, self.tokenizer, config)
        except Exception:
            self.unload()
            raise
        return self
