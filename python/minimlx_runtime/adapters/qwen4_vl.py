"""Qwen4-Exp image path using the MLX-LM target and MiniMLX vision glue."""
from __future__ import annotations

import os
from typing import Any

from ..types import ExecutionPlan, ModelDescriptor
from ..vision_cache import VisionInputCache
from ..vision_feature_cache import VisionFeatureCache
from .mlx_lm_standard import StandardTextAdapter
from .qwen35_vision_backend import Qwen35VisionBackend


def require_qwen4_vision_tower_memory(memory, weight_bytes: int) -> None:
    """Refuse vision-weight allocation unless its estimated peak fits safely."""
    from ..api.memory import memory_reserve_bytes

    if memory.total_bytes is None or memory.available_bytes is None:
        raise RuntimeError(
            "Cannot verify available memory for the Qwen4 vision tower; "
            "the image request was stopped before loading vision weights."
        )
    safe_available = max(
        0, memory.available_bytes - memory_reserve_bytes(memory.total_bytes)
    )
    estimated_peak = int(weight_bytes * 1.25)
    if estimated_peak > safe_available:
        raise RuntimeError(
            "The Qwen4 vision tower does not fit in safe available memory, "
            "and its vision weights do not have an SSD paging path yet. "
            "The text target's SSD expert paging remains available."
        )


class Qwen4VisionBackend(Qwen35VisionBackend):
    """Reuse the audited Qwen3-VL processor/tower with Qwen4's target wrapper."""

    def _load_vision_tower(self, model_dir, vision_config):
        from ..api.memory import read_system_memory
        from ..qwen35_vision_checkpoint import inspect_qwen35_vision_checkpoint
        from ..qwen35_vision import load_qwen35_vision_tower

        checkpoint = inspect_qwen35_vision_checkpoint(model_dir, vision_config)
        memory = read_system_memory()
        require_qwen4_vision_tower_memory(memory, checkpoint["total_bytes"])
        return load_qwen35_vision_tower(model_dir, vision_config)

    def _install_position_target(self):
        from ..qwen4_mrope_runtime import install_qwen4_position_aware_target

        return install_qwen4_position_aware_target(self.model)

    def _uninstall_position_target(self, target):
        target.uninstall(self.model)


class Qwen4VLAdapter(StandardTextAdapter):
    """MLX-LM Qwen4-Exp target with MiniMLX-owned image/video input glue."""

    name = "qwen4-mlx-lm-vision"

    def __init__(self) -> None:
        super().__init__()
        self.processor = None
        self._vision_input_cache = VisionInputCache(
            int(os.environ.get("MINIMLX_VISION_INPUT_CACHE_MAX_BYTES", "0"))
        )
        self._vision_feature_cache = VisionFeatureCache(
            int(os.environ.get("MINIMLX_VISION_FEATURE_CACHE_MAX_ITEMS", "20"))
        )
        self._optimization_overlay = None
        self._minimlx_vision_active = False
        self._vision_backend: Qwen4VisionBackend | None = None

    @property
    def _mtp_enabled(self) -> bool:
        """Expose the selected Qwen4 MTP drafter to the shared vision backend."""
        return self._qwen4_mtp_draft_model is not None

    @staticmethod
    def can_load(descriptor: ModelDescriptor) -> bool:
        return bool(
            descriptor.model_type.lower() == "qwen4_exp"
            and descriptor.metadata.get("has_vision")
            and StandardTextAdapter.can_load(descriptor)
        )

    def load(
        self,
        descriptor: ModelDescriptor,
        plan: ExecutionPlan | None = None,
        *,
        lazy: bool = False,
        model_config: dict[str, Any] | None = None,
    ):
        super().load(
            descriptor, plan, lazy=lazy, model_config=model_config
        )
        self._vision_backend = Qwen4VisionBackend(self)
        self._minimlx_vision_active = True
        return self

    def unload(self) -> None:
        if self._vision_backend is not None:
            target = self._vision_backend._minimlx_position_target
            if target is not None:
                target.uninstall(self.model)
            self._vision_backend._minimlx_vision_tower = None
            self._vision_backend._minimlx_image_processor = None
        self._vision_backend = None
        self._minimlx_vision_active = False
        self._vision_feature_cache.clear()
        self._vision_input_cache.clear()
        super().unload()

    def generate_greedy(
        self,
        prompt_tokens,
        max_tokens,
        prefill_step_size,
        *,
        on_token=None,
        input_embeddings=None,
    ):
        if self._qwen4_mtp_draft_model is None:
            raise RuntimeError("Qwen4 MTP drafter is not loaded")
        from ..qwen4_mtp_runtime import generate_greedy

        generated, prefill_ms, decode_ms = generate_greedy(
            self.model,
            self._qwen4_mtp_draft_model,
            self.tokenizer,
            prompt_tokens,
            max_tokens,
            prefill_step_size,
            on_token=on_token,
            input_embeddings=input_embeddings,
        )
        return (
            list(prompt_tokens),
            generated,
            self.tokenizer.decode(generated),
            prefill_ms,
            decode_ms,
        )

    def stream_greedy(
        self,
        prompt_tokens,
        max_tokens,
        prefill_step_size,
        *,
        input_embeddings=None,
    ):
        """Yield MTP events on the request thread using the loaded MLX-LM target."""
        if self._qwen4_mtp_draft_model is None:
            raise RuntimeError("Qwen4 MTP drafter is not loaded")
        from ..qwen4_mtp_runtime import stream_greedy

        return stream_greedy(
            self.model,
            self._qwen4_mtp_draft_model,
            self.tokenizer,
            prompt_tokens,
            max_tokens,
            prefill_step_size,
            input_embeddings=input_embeddings,
        )

    def generate_multimodal(self, *args, **kwargs):
        if self._vision_backend is None:
            raise RuntimeError("Qwen4 MiniMLX vision backend is not loaded")
        return self._vision_backend.generate_mlx_image_request(*args, **kwargs)

    def stream_multimodal(self, *args, **kwargs):
        if self._vision_backend is None:
            raise RuntimeError("Qwen4 MiniMLX vision backend is not loaded")
        chunks = self._vision_backend.stream_mlx_image_request(*args, **kwargs)
        return (
            {"text": chunk["text"], "token_ids": chunk["token_ids"]}
            for chunk in chunks
            if chunk["event"] == "delta"
        )


__all__ = [
    "Qwen4VLAdapter",
    "Qwen4VisionBackend",
    "require_qwen4_vision_tower_memory",
]
