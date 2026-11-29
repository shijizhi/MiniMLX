"""DeepSeek V4.1 VLM adapter with MiniMLX-managed expert paging."""

from __future__ import annotations

import os
import json
import re
from pathlib import Path

from minimlx_runtime.api.memory import read_system_memory
from minimlx_runtime.offload import qwen38_should_use_ssd_offload
from minimlx_runtime.types import ExecutionPlan, ModelDescriptor
from tools.legacy_vlm_adapter import MLXVLMAdapter
from minimlx_runtime.deepseek41_processor import DeepSeek41Processor


def _legacy_deepseek_expert_checkpoint_path(module_path: str) -> str:
    """Map the legacy VLM module tree to its DeepSeek MLX-LM expert store."""
    match = re.fullmatch(r"language_model\.layers\.(\d+)\.ffn\.switch_mlp", module_path)
    if match:
        return f"model.layers.{match.group(1)}.mlp.experts.switch_mlp"
    return module_path


class DeepSeek41Adapter(MLXVLMAdapter):
    """Legacy DeepSeek V4.1 route, retained until its MLX-LM port is complete.

    MiniMLX owns image preprocessing, the vision/embedding merge, and expert
    paging. The model loader, language forward/generation, image-aware
    attention/routing, and checkpoint conversion still depend on mlx-vlm.
    The current mlx-vlm DeepSeek implementation does not provide the official
    V4.1 Engram path; do not treat this compatibility route as Engram support.
    """

    name = "deepseek41-mlx-vlm"

    def __init__(self) -> None:
        super().__init__()
        self._minimlx_processor: DeepSeek41Processor | None = None
        self.use_ssd_offload = False
        self._deepseek41_offload_active = False
        self._minimlx_expert_paging_requested = False

    @classmethod
    def can_load(cls, descriptor: ModelDescriptor) -> bool:
        if descriptor.metadata.get("deepseek41_text_compatible"):
            return False
        return bool(descriptor.metadata.get("is_deepseek41_flash"))

    def load(
        self, descriptor: ModelDescriptor, plan: ExecutionPlan | None = None
    ) -> "DeepSeek41Adapter":
        if plan is not None and plan.backend_adapter != "deepseek41-mlx-vlm-runtime":
            raise ValueError(f"DeepSeek41Adapter cannot load backend {plan.backend_adapter!r}")

        root = Path(descriptor.model_dir).expanduser().resolve()
        offload_mode = os.environ.get("MINIMLX_DEEPSEEK41_OFFLOAD", "auto").lower()
        if offload_mode not in {"auto", "0", "1", "true", "false"}:
            raise ValueError("MINIMLX_DEEPSEEK41_OFFLOAD must be auto, 0, 1, true, or false")
        snapshot = read_system_memory()
        auto_offload = qwen38_should_use_ssd_offload(
            int(descriptor.metadata.get("total_weight_bytes") or 0),
            total_memory_bytes=snapshot.total_bytes,
            available_memory_bytes=snapshot.available_bytes,
        )
        self.use_ssd_offload = offload_mode in {"1", "true"} or (
            offload_mode == "auto" and auto_offload
        )
        if not self.use_ssd_offload:
            super().load(descriptor, plan)
            self._install_minimlx_processor(descriptor)
            return self

        try:
            from minimlx_runtime.deepseek41_paging import (
                build_deepseek_expert_store,
            )

            expert_store = build_deepseek_expert_store(root)
            from minimlx_runtime.adapters.mlx_lm_standard import StandardTextAdapter

            decision = StandardTextAdapter._plan_deepseek41_offload(
                descriptor, plan, expert_store
            )
            if decision is None or not decision.use_offload:
                raise RuntimeError(
                    "MiniMLX could not find a safe DeepSeek V4.1 expert-cache budget"
                )
        except (OSError, ValueError, TypeError, KeyError, RuntimeError) as exc:
            self.unload()
            raise RuntimeError(f"DeepSeek V4.1 expert-store preparation failed: {exc}") from exc

        try:
            self._minimlx_expert_paging_requested = True
            super().load(descriptor, plan)
            self._minimlx_expert_paging_requested = False
            self._install_minimlx_processor(descriptor)
            from minimlx_runtime.omlx_kernels.moe_expert_offload import (
                apply_moe_expert_offload,
                materialize_offload_state,
            )

            wrapped = apply_moe_expert_offload(
                self.model,
                expert_store,
                resident_fraction=decision.resident_fraction,
                checkpoint_path_resolver=_legacy_deepseek_expert_checkpoint_path,
            )
            if wrapped <= 0:
                raise RuntimeError(
                    "DeepSeek V4.1 is below the full-load memory budget, but MiniMLX "
                    "could not attach its SSD pager to any routed expert layer."
                )
            materialize_offload_state(self.model)
            self._deepseek41_offload_active = True
            self.descriptor = descriptor
        except BaseException:
            self._minimlx_expert_paging_requested = False
            self.unload()
            raise
        return self

    def _install_minimlx_processor(self, descriptor: ModelDescriptor) -> None:
        from minimlx_runtime.deepseek41_vision import (
            DeepSeekV4Aligner,
            DeepSeekV4VisionTower,
            install_deepseek41_vision,
        )

        old_vision = getattr(self.model, "vision", None)
        old_aligner = getattr(self.model, "aligner", None)
        config = getattr(self.model, "config", None)
        source_blocks = getattr(old_vision, "blocks", None)
        if (
            old_vision is None
            or old_aligner is None
            or config is None
            or source_blocks is None
            or len(source_blocks) != int(config.vision_n_layers)
        ):
            raise RuntimeError(
                "DeepSeek V4.1 checkpoint did not expose the vision modules required "
                "by MiniMLX's vision backend"
            )
        install_deepseek41_vision(
            self.model,
            DeepSeekV4VisionTower(config, source=old_vision),
            DeepSeekV4Aligner(config, source=old_aligner),
        )
        config_path = Path(descriptor.model_dir) / "config.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        self._minimlx_processor = DeepSeek41Processor(self.tokenizer, config)

    def _prepare(
        self,
        messages,
        image_parts,
        video_parts=None,
        chat_template_kwargs=None,
    ):
        # DeepSeek V4.1's processor is now MiniMLX-owned. Keep the existing
        # video path untouched until that model family has a matching contract.
        if video_parts:
            return super()._prepare(
                messages, image_parts, video_parts, chat_template_kwargs
            )
        if self.model is None or self._minimlx_processor is None:
            raise RuntimeError("DeepSeek V4.1 model is not loaded")
        prompt = self._minimlx_processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            **(chat_template_kwargs or {}),
        )
        images = [self._image_input(part) for part in image_parts]
        batch = self._minimlx_processor(
            prompt,
            images=images or None,
            return_tensors="mlx",
        )
        input_ids = batch.pop("input_ids")
        pixel_values = batch.pop("pixel_values", None)
        attention_mask = batch.pop("attention_mask", None)
        return prompt, images, input_ids, pixel_values, attention_mask, batch

    def unload(self) -> None:
        model = self.model
        if model is not None and self._deepseek41_offload_active:
            try:
                from minimlx_runtime.omlx_kernels.moe_expert_offload import release_moe_offload_stores

                release_moe_offload_stores(model)
            except Exception:
                pass
        self._deepseek41_offload_active = False
        self._minimlx_expert_paging_requested = False
        self._minimlx_processor = None
        self.use_ssd_offload = False
        self._minimlx_processor = None
        super().unload()
