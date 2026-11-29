from __future__ import annotations

from pathlib import Path
import os
import re
import time
from queue import Queue
from threading import RLock, Thread
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from ..types import Acceleration, ExecutionPlan, ModelDescriptor
from ..vision_cache import VisionInputCache

_DFLASH_DRAFT_LOAD_LOCK = RLock()

if TYPE_CHECKING:
    from ..prompt_cache import PrefixCache

class Qwen35Adapter:
    """Qwen3.5 coordinator over MLX-LM text and MiniMLX vision backends."""

    name = "qwen35-mlx-lm"

    def __init__(self) -> None:
        self.model: Any | None = None
        self.tokenizer: Any | None = None
        self.processor: Any | None = None
        self.descriptor: ModelDescriptor | None = None
        self._baseline_adapter: Any | None = None
        self._optimization_overlay: Any | None = None
        self._optimization_active = False
        self._ane_projection: Any | None = None
        self._ane_gdn_stage: Any | None = None
        self._prefix_cache: PrefixCache | None = None
        self._session_prefix_caches: dict[str, PrefixCache] = {}
        self._shared_prefix_cache: PrefixCache | None = None
        self._greedy_skip_logsumexp = False
        self._qwen35_skip_logits_class: Any | None = None
        self._qwen35_skip_logits_original: Any | None = None
        self._prefill_keep_allocator_cache = False
        self._mtp_draft_model: Any | None = None
        self._mtp_enabled = False
        self._dflash_draft_model: Any | None = None
        self._dflash_enabled = False
        self._mtp_target_language_model: Any | None = None
        self._mtp_last_round_trace: list[dict[str, Any]] = []
        self._multimodal_enabled = False
        self._vision_input_cache = VisionInputCache(
            int(os.environ.get("MINIMLX_VISION_INPUT_CACHE_MAX_BYTES", "0"))
        )
        self._vision_backend: Any | None = None
        self._minimlx_vision_active = False
        self._mtp_backend: Any | None = None
        self._vision_feature_cache: Any | None = None

    def can_load(self, descriptor: ModelDescriptor) -> bool:
        value = f"{descriptor.model_type} {descriptor.architecture}".lower()
        return "qwen3" in value and "5" in value

    @staticmethod
    def _mtp_draft_path(plan: ExecutionPlan | None) -> str | None:
        if plan is None or Acceleration.MTP not in plan.accelerations:
            return None
        return plan.acceleration_components.get(Acceleration.MTP)

    @staticmethod
    def _dflash_draft_path(plan: ExecutionPlan | None) -> str | None:
        if plan is None or Acceleration.DFLASH not in plan.accelerations:
            return None
        return plan.acceleration_components.get(Acceleration.DFLASH)

    def load(
        self, descriptor: ModelDescriptor, plan: ExecutionPlan | None = None
    ) -> "Qwen35Adapter":
        selected_accelerations = {
            value if isinstance(value, Acceleration) else Acceleration(value)
            for value in (getattr(plan, "accelerations", None) or ())
        }
        if {Acceleration.MTP, Acceleration.DFLASH}.issubset(selected_accelerations):
            raise ValueError("MTP and DFlash are separate modes; select one acceleration")

        # Qwen3.5 checkpoints can advertise vision components on text-only
        # requests. Keep the selected plan's text baseline in that case.
        mtp_draft_path = self._mtp_draft_path(plan)
        model_root = Path(descriptor.model_dir).expanduser().resolve()
        source_root = model_root.parent if model_root.name == ".minimlx-ssd" else model_root
        has_source_weights = bool(
            (source_root / "model.safetensors.index.json").is_file()
            or list(source_root.glob("model*.safetensors"))
        )
        has_legacy_pager = (model_root / "offload_index.json").is_file()
        managed_only = has_legacy_pager and not has_source_weights
        if mtp_draft_path:
            offload_root = model_root if managed_only else source_root
            offload_decision = self._plan_qwen35_offload(
                offload_root,
                descriptor,
                dflash_draft_path=None,
                mtp_draft_path=mtp_draft_path,
            )
            if managed_only:
                if offload_decision is None:
                    raise RuntimeError(
                        "This managed Qwen3.5 SSD checkpoint requires expert paging; "
                        "enable paging or select the original model directory."
                    )
                if not offload_decision.use_offload:
                    from ..moe_offload_planner import MoEOffloadDecision

                    offload_decision = MoEOffloadDecision(
                        True,
                        1.0,
                        offload_decision.estimated_peak_bytes,
                        "managed checkpoint stores routed experts on SSD",
                    )
                mtp_descriptor = descriptor
            else:
                mtp_descriptor = (
                    replace(descriptor, model_dir=str(source_root))
                    if source_root != model_root
                    else descriptor
                )
                if offload_decision is None or not offload_decision.use_offload:
                    self._require_qwen35_mtp_memory(source_root, mtp_draft_path)
            loaded = self._load_mtp_backend(
                mtp_descriptor,
                mtp_draft_path,
                plan,
                offload_decision=offload_decision,
                offload_root=offload_root,
            )
            self._configure_optimization_overlay(plan)
            if descriptor.metadata.get("has_vision"):
                self._enable_minimlx_vision_path()
            return loaded
        dflash_draft_path = self._dflash_draft_path(plan)


        offload_decision = self._plan_qwen35_offload(
            model_root if managed_only else source_root,
            descriptor,
            dflash_draft_path=dflash_draft_path,
        )
        if managed_only:
            if offload_decision is None:
                raise RuntimeError(
                    "This managed Qwen3.5 SSD checkpoint requires expert paging; "
                    "enable paging or select the original model directory."
                )
            if not offload_decision.use_offload:
                from ..moe_offload_planner import MoEOffloadDecision

                offload_decision = MoEOffloadDecision(
                    True,
                    1.0,
                    offload_decision.estimated_peak_bytes,
                    "managed checkpoint stores routed experts on SSD",
                )
        from .mlx_lm_standard import StandardTextAdapter

        if managed_only:
            baseline = StandardTextAdapter().load(descriptor, plan, lazy=True)
        else:
            text_descriptor = (
                replace(descriptor, model_dir=str(source_root))
                if source_root != model_root
                else descriptor
            )
            baseline = StandardTextAdapter().load(
                text_descriptor,
                plan,
                lazy=bool(offload_decision and offload_decision.use_offload),
            )
        self._baseline_adapter = baseline
        self.model, self.tokenizer = baseline.model, baseline.tokenizer
        self.descriptor = descriptor
        if offload_decision and offload_decision.use_offload:
            wrapped = self._apply_qwen35_paging(
                self.model,
                model_root if managed_only else source_root,
                offload_decision,
            )
            if wrapped <= 0:
                baseline.unload()
                self._baseline_adapter = None
                self.model = None
                self.tokenizer = None
                raise RuntimeError(
                    "Qwen3.5/3.6 is short on memory, but its checkpoint has no "
                    "expert layout supported by MiniMLX SSD paging."
                )
        self._configure_optimization_overlay(plan)
        if dflash_draft_path:
            self._dflash_draft_model = baseline._dflash_draft_model
            if self._dflash_draft_model is None:
                baseline.unload()
                self._baseline_adapter = None
                self.model = None
                self.tokenizer = None
                raise RuntimeError("The MLX-LM baseline did not load the selected DFlash draft")
            self._dflash_enabled = True
        if self._optimization_active:
            self._optimization_overlay.install_text()
        if descriptor.metadata.get("has_vision"):
            self._enable_minimlx_vision_path()
        return self

    def _configure_optimization_overlay(self, plan: ExecutionPlan | None) -> None:
        self._optimization_active = bool(
            plan and "qwen35-performance-overlay" in plan.optimization_providers
        )
        from .qwen35_overlay import Qwen35PerformanceOverlay

        self._optimization_overlay = Qwen35PerformanceOverlay(self)

    def _enable_minimlx_vision_path(self) -> None:
        from .qwen35_vision_backend import Qwen35VisionBackend

        self._vision_backend = Qwen35VisionBackend(self)
        if self._optimization_active and self._optimization_overlay is not None:
            self._optimization_overlay.install_vision()
        self._minimlx_vision_active = True
        self._multimodal_enabled = True

    @staticmethod
    def _plan_qwen35_offload(
        model_root: Path,
        descriptor: ModelDescriptor,
        *,
        dflash_draft_path: str | None,
        mtp_draft_path: str | None = None,
    ):
        if descriptor.model_type.lower() != "qwen3_5_moe":
            return None
        mode = os.environ.get("MINIMLX_QWEN35_OFFLOAD", "auto").lower()
        if mode not in {"auto", "0", "1", "true", "false"}:
            raise ValueError("MINIMLX_QWEN35_OFFLOAD must be auto, 0, 1, or true/false")
        if mode in {"0", "false"}:
            return None

        from ..api.memory import memory_reserve_bytes, read_system_memory
        from ..moe_offload_planner import choose_resident_fraction

        snapshot = read_system_memory()
        weight_files = (
            model_root.rglob("*.safetensors")
            if model_root.name == ".minimlx-ssd"
            else model_root.glob("*.safetensors")
        )
        total_bytes = sum(path.stat().st_size for path in weight_files)
        if total_bytes <= 0:
            total_bytes = int(descriptor.metadata.get("total_weight_bytes") or 0)
        draft_bytes = 0
        for label, draft_path in (
            ("DFlash", dflash_draft_path),
            ("MTP", mtp_draft_path),
        ):
            if not draft_path:
                continue
            draft_root = Path(draft_path).expanduser().resolve()
            size = sum(path.stat().st_size for path in draft_root.glob("*.safetensors"))
            if size <= 0:
                raise RuntimeError(f"The selected {label} checkpoint has no local safetensors weights")
            draft_bytes += size
        safe_available = None
        if snapshot.total_bytes is not None and snapshot.available_bytes is not None:
            safe_available = max(
                0,
                snapshot.available_bytes - memory_reserve_bytes(snapshot.total_bytes),
            )
        full_peak = int((total_bytes + draft_bytes) * 1.25)
        if (
            mode == "auto"
            and safe_available is not None
            and full_peak <= safe_available
        ):
            from ..moe_offload_planner import MoEOffloadDecision

            return MoEOffloadDecision(
                False, 1.0, full_peak, "full model fits the safe memory budget"
            )
        try:
            configured_cache_gb = float(os.environ.get("MINIMLX_EXPERT_CACHE_GB", "2"))
        except ValueError as exc:
            raise ValueError("MINIMLX_EXPERT_CACHE_GB must be a positive number") from exc
        if not 0 < configured_cache_gb <= 1024:
            raise ValueError("MINIMLX_EXPERT_CACHE_GB must be greater than 0 and at most 1024 GB")

        from ..moe_offload_planner import estimate_offload_admission_bytes

        decision = choose_resident_fraction(
            full_weight_bytes=total_bytes,
            draft_weight_bytes=draft_bytes,
            safe_available_bytes=safe_available,
            expert_cache_bytes=int(configured_cache_gb * 1_000_000_000),
            estimate_model_bytes=lambda fraction: estimate_offload_admission_bytes(
                model_root,
                total_bytes,
                resident_fraction=fraction,
            ),
            force_offload=mode in {"1", "true"},
        )
        return decision

    @staticmethod
    def _apply_qwen35_paging(model, model_root: Path, offload_decision) -> int:
        from ..omlx_kernels.moe_expert_offload import (
            apply_moe_expert_offload,
            materialize_offload_state,
        )

        wrapped = apply_moe_expert_offload(
            model,
            model_root,
            resident_fraction=offload_decision.resident_fraction,
        )
        if wrapped > 0:
            materialize_offload_state(model)
        return wrapped

    @staticmethod
    def _require_qwen35_mtp_memory(model_root: Path, draft_path: str) -> None:
        """Do not start Qwen3.5 MTP unless target and draft fit safely in memory."""
        from ..api.memory import memory_reserve_bytes, read_system_memory

        snapshot = read_system_memory()
        if snapshot.total_bytes is None or snapshot.available_bytes is None:
            raise RuntimeError(
                "MiniMLX could not verify available memory before loading Qwen3.5/3.6 MTP."
            )
        target_bytes = sum(path.stat().st_size for path in model_root.glob("model*.safetensors"))
        draft_root = Path(draft_path).expanduser().resolve()
        draft_bytes = sum(path.stat().st_size for path in draft_root.glob("*.safetensors"))
        if target_bytes <= 0 or draft_bytes <= 0:
            raise RuntimeError("The Qwen3.5/3.6 MTP target or draft weights are incomplete")
        safe_available = max(
            0,
            snapshot.available_bytes - memory_reserve_bytes(snapshot.total_bytes),
        )
        estimated_peak = int((target_bytes + draft_bytes) * 1.25)
        if estimated_peak > safe_available:
            raise RuntimeError(
                "Qwen3.5/3.6 MTP currently requires the full target and draft in memory; "
                "the estimated load exceeds safe available memory. SSD-backed MTP is "
                "not migrated yet."
            )

    def unload(self) -> None:
        """Drop model/session references so the runtime can reclaim device memory."""
        overlay = self._optimization_overlay
        if overlay is not None:
            overlay.uninstall()
        if self.model is not None:
            import sys

            fusion = sys.modules.get("minimlx_runtime.kernels.gdn_conv_silu")
            if fusion is not None:
                fusion.restore_gdn_decode_conv_silu(self.model)
        if (
            self._qwen35_skip_logits_class is not None
            and self._qwen35_skip_logits_original is not None
        ):
            self._qwen35_skip_logits_class.__call__ = (
                self._qwen35_skip_logits_original
            )
            self._qwen35_skip_logits_class._minimlx_skip_logits_installed = False
            self._qwen35_skip_logits_class = None
            self._qwen35_skip_logits_original = None
        if self.model is not None:
            import sys

            offload_module = sys.modules.get(
                "minimlx_runtime.omlx_kernels.moe_expert_offload"
            )
            if offload_module is not None:
                offload_module.release_moe_offload_stores(self.model)
        self._session_prefix_caches.clear()
        self._prefix_cache = None
        if self._shared_prefix_cache is not None:
            self._shared_prefix_cache.clear()
        self._shared_prefix_cache = None
        self._mtp_last_round_trace.clear()
        self._mtp_draft_model = None
        self._dflash_draft_model = None
        self._dflash_enabled = False
        self._mtp_target_language_model = None
        self.tokenizer = None
        self.model = None
        self.processor = None
        self._vision_backend = None
        self._minimlx_vision_active = False
        self._vision_input_cache.clear()
        if self._vision_feature_cache is not None:
            self._vision_feature_cache.clear()
        self._vision_feature_cache = None
        self.descriptor = None
        self._ane_projection = None
        self._ane_gdn_stage = None
        self._mtp_enabled = False
        self._multimodal_enabled = False
        self._greedy_skip_logsumexp = False
        self._prefill_keep_allocator_cache = False
        baseline, self._baseline_adapter = self._baseline_adapter, None
        self._optimization_overlay = None
        self._optimization_active = False
        if baseline is not None:
            baseline.unload()
        # Avoid importing MLX in headless use. Clearing its allocator cache after
        # dropping this adapter's references lets Metal reclaim released buffers.
        import sys

        mx = sys.modules.get("mlx.core")
        if mx is not None:
            mx.clear_cache()

    def _load_mtp_backend(
        self, descriptor: ModelDescriptor, draft_path: str,
        plan: ExecutionPlan | None = None,
        *,
        offload_decision=None,
        offload_root: Path | None = None,
    ) -> "Qwen35Adapter":
        from .qwen35_mtp import Qwen35MTPBackend

        if self._mtp_backend is None:
            self._mtp_backend = Qwen35MTPBackend(self)
        self._mtp_backend.load(
            descriptor,
            draft_path,
            plan,
            offload_decision=offload_decision,
            offload_root=offload_root,
        )
        return self

    def _generate_mtp_greedy(
        self,
        prompt_tokens: list[int],
        max_tokens: int,
        prefill_step_size: int,
        on_token=None,
    ):
        if self._mtp_backend is None:
            raise RuntimeError("Qwen3.5 MTP backend is not loaded")
        return self._mtp_backend.generate_greedy(
            prompt_tokens, max_tokens, prefill_step_size, on_token=on_token
        )

    def generate_greedy(
        self,
        prompt_tokens: list[int],
        max_tokens: int,
        prefill_step_size: int,
        on_token=None,
        input_embeddings=None,
    ):
        """Expose the loaded Qwen3.5 MTP loop to multimodal input adapters."""
        if self._mtp_backend is None or not self._mtp_enabled:
            raise RuntimeError("Qwen3.5 MTP backend is not loaded")
        return self._mtp_backend.generate_greedy(
            prompt_tokens,
            max_tokens,
            prefill_step_size,
            on_token=on_token,
            input_embeddings=input_embeddings,
        )

    def create_plan(self, phase: str) -> ExecutionPlan:
        if phase not in {"prefill", "decode"}:
            raise ValueError(f"unsupported phase: {phase}")
        return ExecutionPlan(phase=phase, use_custom_kernels=True)

    def clear_session(self, session_id: str) -> None:
        self._session_prefix_caches.pop(session_id, None)

    def vision_cache_stats(self) -> tuple[int, int, int, int]:
        if self._vision_backend is None:
            return (0, 0, 0, 0)
        return self._vision_backend.vision_cache_stats()

    def vision_feature_cache_metrics(self) -> dict[str, int]:
        if self._vision_backend is None:
            return {"hits": 0, "misses": 0, "stores": 0, "entries": 0}
        return self._vision_backend.vision_feature_cache_metrics()

    def generate_multimodal(self, *args, **kwargs):
        if not self._multimodal_enabled or self._vision_backend is None:
            raise RuntimeError("Qwen3.5 MiniMLX multimodal backend is not loaded")
        return self._vision_backend.generate_mlx_image_request(*args, **kwargs)

    def stream_multimodal(self, *args, **kwargs):
        if not self._multimodal_enabled or self._vision_backend is None:
            raise RuntimeError("Qwen3.5 MiniMLX multimodal backend is not loaded")
        chunks = self._vision_backend.stream_mlx_image_request(*args, **kwargs)
        return (
            {"text": chunk["text"], "token_ids": chunk["token_ids"]}
            for chunk in chunks
            if chunk["event"] == "delta"
        )

    def generate(self, *args, **kwargs):
        if self._optimization_active and self._optimization_overlay is not None:
            return self._optimization_overlay.generate(*args, **kwargs)
        if (
            not self._mtp_enabled
            and not self._dflash_enabled
            and self._baseline_adapter is not None
        ):
            return self._baseline_adapter.generate(*args, **kwargs)
        if self._optimization_overlay is None:
            raise RuntimeError("Qwen3.5 generation overlay is unavailable")
        return self._optimization_overlay.generate(*args, **kwargs)

    def stream_generate(
        self,
        prompt: str,
        max_tokens: int = 16,
        context_tokens: int | None = None,
        prefill_step_size: int = 2048,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 0,
        min_p: float = 0.0,
        repetition_penalty: float = 1.0,
        presence_penalty: float = 0.0,
        frequency_penalty: float = 0.0,
        max_context_tokens: int | None = None,
        ignore_eos: bool = False,
    ):
        specialized_stream = (
            self._optimization_active or self._dflash_enabled or self._mtp_enabled
        )
        if self._baseline_adapter is None and not specialized_stream:
            raise RuntimeError("Qwen3.5 baseline adapter is unavailable")
        if not (
            self._optimization_overlay is not None
            and specialized_stream
        ):
            yield from self._baseline_adapter.stream_generate(
                prompt, max_tokens, context_tokens, prefill_step_size,
                temperature=temperature, top_p=top_p, top_k=top_k, min_p=min_p,
                repetition_penalty=repetition_penalty,
                presence_penalty=presence_penalty,
                frequency_penalty=frequency_penalty,
                max_context_tokens=max_context_tokens, ignore_eos=ignore_eos,
            )
            return

        events: Queue = Queue()
        emitted_text: list[str] = []

        def send_token(text, token_ids):
            events.put(("delta", text, token_ids))

        def run_generation():
            original_eos_ids = None
            if ignore_eos:
                original_eos_ids = getattr(self.tokenizer, "eos_token_ids", None)
                self.tokenizer.eos_token_ids = set()
            try:
                result = self._optimization_overlay.generate(
                    prompt, max_tokens, context_tokens, prefill_step_size,
                    temperature=temperature, top_p=top_p, top_k=top_k, min_p=min_p,
                    repetition_penalty=repetition_penalty,
                    presence_penalty=presence_penalty,
                    frequency_penalty=frequency_penalty,
                    max_context_tokens=max_context_tokens,
                    on_token=send_token,
                )
                events.put(("done", result))
            except BaseException as exc:
                events.put(("error", exc))
            finally:
                if original_eos_ids is not None:
                    self.tokenizer.eos_token_ids = original_eos_ids

        worker = Thread(target=run_generation, name="minimlx-qwen-stream", daemon=True)
        worker.start()
        while True:
            event = events.get()
            if event[0] == "delta":
                _, text, token_ids = event
                if text:
                    emitted_text.append(text)
                yield {"event": "delta", "delta": text, "token_ids": token_ids}
            elif event[0] == "error":
                raise event[1]
            else:
                _, result = event
                prompt_tokens, generated, text, prefill_ms, decode_ms = result
                already_emitted = "".join(emitted_text)
                if text.startswith(already_emitted) and len(text) > len(already_emitted):
                    yield {
                        "event": "delta",
                        "delta": text[len(already_emitted):],
                        "token_ids": [],
                    }
                yield {
                    "event": "done",
                    "text": text,
                    "usage": {
                        "prompt_tokens": len(prompt_tokens),
                        "completion_tokens": len(generated),
                    },
                    "metrics": {"prefill_ms": prefill_ms, "decode_ms": decode_ms},
                }
                break

    def profile_prefill(self, *args, **kwargs):
        if self._optimization_overlay is None:
            raise RuntimeError("Qwen3.5 optimization overlay is unavailable")
        return self._optimization_overlay.profile_prefill(*args, **kwargs)

    def profile_projection_fusion(self, *args, **kwargs):
        if self._optimization_overlay is None:
            raise RuntimeError("Qwen3.5 optimization overlay is unavailable")
        return self._optimization_overlay.profile_projection_fusion(*args, **kwargs)
