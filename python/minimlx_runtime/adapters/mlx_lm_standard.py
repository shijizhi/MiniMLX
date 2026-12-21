from __future__ import annotations

import json
import importlib.metadata
import os
import time
from pathlib import Path
from typing import Any

from ..api.memory import read_system_memory
from ..offload import (
    Qwen38OffloadSession,
    build_paged_expert_index,
    qwen38_should_use_ssd_offload,
)
from ..types import Acceleration, ExecutionPlan, ModelDescriptor


def load_dflash_draft_model(draft_path: str | Path, *, qwen4: bool = False) -> Any:
    """Load a locally selected DFlash draft without resolving it from HF."""
    if qwen4:
        from ..dflash2_model import load_draft
        return load_draft(draft_path)
    try:
        from dflash import model_mlx
    except (ImportError, ModuleNotFoundError) as exc:
        raise RuntimeError("DFlash acceleration requires the 'dflash' package") from exc
    from .qwen35 import _DFLASH_DRAFT_LOAD_LOCK

    with _DFLASH_DRAFT_LOAD_LOCK:
        original_snapshot_download = model_mlx.snapshot_download
        model_mlx.snapshot_download = lambda _repo, **_kwargs: str(
            Path(draft_path).expanduser().resolve()
        )
        try:
            return model_mlx.load_draft(draft_path)
        finally:
            model_mlx.snapshot_download = original_snapshot_download


def _visible_text(text: str, descriptor: ModelDescriptor | None) -> str:
    if descriptor is None or descriptor.model_type.lower() != "inkling2_loop":
        return text
    marker = "<|content_text|>"
    start = text.find(marker)
    if start < 0:
        return ""
    text = text[start + len(marker):]
    ends = [p for token in ("<|end_message|>", "<|content_model_end_sampling|>") if (p := text.find(token)) >= 0]
    return text[:min(ends)] if ends else text


def _expert_cache_bytes() -> int:
    """Resolve the user-facing expert-cache setting for every paged MoE path."""
    configured = os.environ.get("MINIMLX_EXPERT_CACHE_GB", "").strip()
    if configured:
        try:
            cache_gb = float(configured)
        except ValueError as exc:
            raise ValueError("MINIMLX_EXPERT_CACHE_GB must be a number") from exc
        if not 0 <= cache_gb <= 1024:
            raise ValueError("MINIMLX_EXPERT_CACHE_GB must be between 0 and 1024")
        return int(cache_gb * 1024**3)
    legacy_bytes = os.environ.get("MINIMLX_QWEN38_EXPERT_CACHE_BYTES")
    if legacy_bytes is not None:
        return max(0, int(legacy_bytes))
    return 12 * 1024**3


def _sampling_components(
    temperature, top_p, top_k, min_p,
    repetition_penalty, presence_penalty, frequency_penalty,
):
    from mlx_lm.sample_utils import make_logits_processors, make_sampler

    sampler = make_sampler(
        temp=temperature, top_p=top_p, top_k=top_k, min_p=min_p
    )
    processors = make_logits_processors(
        repetition_penalty=repetition_penalty if repetition_penalty != 1.0 else None,
        presence_penalty=presence_penalty if presence_penalty != 0.0 else None,
        frequency_penalty=frequency_penalty if frequency_penalty != 0.0 else None,
    )
    return sampler, processors


class StandardTextAdapter:
    """Shared baseline for text families implemented by upstream mlx-lm."""

    name = "mlx-lm-standard"

    def __init__(self) -> None:
        self.model: Any | None = None
        self.tokenizer: Any | None = None
        self.descriptor: ModelDescriptor | None = None
        self._dflash_draft_model: Any | None = None
        self._qwen4_mtp_draft_model: Any | None = None
        self.offload_session: Qwen38OffloadSession | None = None
        self._ple_store: Any | None = None
        self._deepseek41_offload_active = False

    @property
    def _dflash_enabled(self) -> bool:
        return self._dflash_draft_model is not None

    @staticmethod
    def can_load(descriptor: ModelDescriptor) -> bool:
        model_type = descriptor.model_type.lower()
        architecture = descriptor.architecture.lower()
        deepseek41_family = model_type in {"deepseek_v41", "deepseek_v41_text"}
        if deepseek41_family and not descriptor.metadata.get(
            "deepseek41_text_compatible"
        ):
            return False
        if deepseek41_family and any(
            descriptor.metadata.get(key)
            for key in (
                "has_vision",
                "has_video",
                "has_engram",
                "has_engram_config",
            )
        ):
            return False
        causal_lm = architecture.endswith("forcausallm")
        inkling_conditional = (
            model_type == "inkling2_loop"
            and architecture.endswith("inkling2loopforconditionalgeneration")
        )
        qwen35_text = (
            model_type in {"qwen3_5", "qwen3_5_moe"}
            and architecture.endswith("forconditionalgeneration")
        )
        qwen4_text = (
            model_type in {"qwen4_exp", "qwen4_moe"}
            and architecture.endswith("forconditionalgeneration")
        )
        muse_glimmer_text = (
            model_type == "muse_glimmer"
            and architecture == "museglimmerforconditionalgeneration"
        )
        if model_type == "qwen4_moe" and descriptor.metadata.get("has_vision"):
            # This initial route supports the official text-only conversion.
            # A multimodal checkpoint needs its own vision adapter.
            return False
        if model_type == "qwen4_moe" and qwen4_text:
            return True
        if not any((causal_lm, qwen35_text, inkling_conditional, qwen4_text, muse_glimmer_text)):
            return False

        # mlx-lm applies a small set of documented model_type aliases before
        # importing a model module. Mirror those aliases for family matching;
        # the actual loader remains the authority for checkpoint compatibility.
        aliases = {
            "mistral": "llama",
            "iquestcoder": "llama",
            "inkling2_loop": "inkling2",
            "deepseek_v41_text": "deepseek_v41",
        }
        module_name = aliases.get(model_type, model_type)
        try:
            distribution = importlib.metadata.distribution("mlx-lm")
            module_paths = {
                str(path).replace("\\", "/") for path in distribution.files or ()
            }
            return (
                f"mlx_lm/models/{module_name}.py" in module_paths
                or f"mlx_lm/models/{module_name}/__init__.py" in module_paths
            )
        except importlib.metadata.PackageNotFoundError:
            return False

    def load(
        self,
        descriptor: ModelDescriptor,
        plan: ExecutionPlan | None = None,
        *,
        lazy: bool = False,
        model_config: dict[str, Any] | None = None,
    ) -> "StandardTextAdapter":
        selected_accelerations = {
            value if isinstance(value, Acceleration) else Acceleration(value)
            for value in (getattr(plan, "accelerations", None) or ())
        }
        if {Acceleration.MTP, Acceleration.DFLASH}.issubset(selected_accelerations):
            raise ValueError("MTP and DFlash are separate modes; select one acceleration")
        try:
            from mlx_lm import load
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "mlx-lm is not installed in MiniMLX's .venv; "
                "run tools/bootstrap_venv.sh"
            ) from exc
        if descriptor.model_type.lower() == "inkling2_loop":
            # mlx-lm loads weights itself, but its HF tokenizer asks
            # AutoConfig to instantiate a generic config for this new type.
            # Register the real top-level type so HF does not fall back to a
            # blank PreTrainedConfig and emit a misleading mismatch warning.
            from transformers import AutoConfig, PreTrainedConfig

            class Inkling2LoopConfig(PreTrainedConfig):
                model_type = "inkling2_loop"

            try:
                AutoConfig.register("inkling2_loop", Inkling2LoopConfig)
            except ValueError:
                pass
        tokenizer_config = (
            {"fix_mistral_regex": True}
            if descriptor.model_type.lower() == "mistral"
            else None
        )
        is_qwen38 = bool(descriptor.metadata.get("is_qwen38_flash_next"))
        is_deepseek41_target = bool(
            (
                descriptor.metadata.get("deepseek41_text_compatible")
                or descriptor.metadata.get("deepseek41_vision_compatible")
            )
            and descriptor.model_type.lower() in {"deepseek_v41", "deepseek_v41_text"}
        )
        descriptor_root = Path(descriptor.model_dir).expanduser().resolve()
        is_qwen4_paged = (
            descriptor.model_type.lower() in {"qwen4_exp", "qwen4_moe"}
            and descriptor_root.name == ".minimlx-ssd"
        )
        source_model_root = (
            descriptor_root.parent
            if descriptor_root.name == ".minimlx-ssd"
            else descriptor_root
        )
        normal_model_dir = (
            str(source_model_root)
            if descriptor_root.name == ".minimlx-ssd" and is_qwen38
            else descriptor.model_dir
        )
        offload_mode = os.environ.get("MINIMLX_QWEN38_OFFLOAD", "auto").lower()
        if offload_mode not in {"auto", "0", "1", "true", "false"}:
            raise ValueError("MINIMLX_QWEN38_OFFLOAD must be auto, 0, or 1")
        snapshot = read_system_memory() if is_qwen38 else None
        model_weight_bytes = int(descriptor.metadata.get("total_weight_bytes") or 0)
        if is_qwen38 and descriptor_root.name == ".minimlx-ssd":
            # The managed pager contains only resident weights, so its visible
            # disk size understates the full checkpoint used for admission.
            model_weight_bytes = sum(
                path.stat().st_size for path in source_model_root.glob("*.safetensors")
            )
        auto_offload = is_qwen38 and qwen38_should_use_ssd_offload(
            model_weight_bytes,
            total_memory_bytes=snapshot.total_bytes if snapshot else None,
            available_memory_bytes=snapshot.available_bytes if snapshot else None,
        )
        offload_enabled = is_qwen4_paged or (
            is_qwen38
            and (
                offload_mode in {"1", "true"}
                or (offload_mode == "auto" and auto_offload)
            )
        )
        deepseek_offload_decision = (
            self._plan_deepseek41_offload(descriptor, plan, source_model_root)
            if is_deepseek41_target
            else None
        )
        deepseek_offload_enabled = bool(
            deepseek_offload_decision and deepseek_offload_decision.use_offload
        )
        load_options: dict[str, Any] = {"tokenizer_config": tokenizer_config}
        if model_config:
            # Keep checkpoint identity and registry routing intact while
            # allowing a MiniMLX adapter to map a documented HF architecture
            # alias onto an equivalent upstream MLX-LM implementation.
            load_options["model_config"] = dict(model_config)
        if lazy or deepseek_offload_enabled:
            load_options["lazy"] = True
        if offload_enabled:
            try:
                model_root = Path(descriptor.model_dir).expanduser().resolve()
                paged_root = (
                    model_root
                    if model_root.name == ".minimlx-ssd"
                    else model_root / ".minimlx-ssd"
                )
                if not (paged_root / "offload_index.json").is_file():
                    raise RuntimeError(
                        "This model needs its prepared .minimlx-ssd checkpoint "
                        "when available memory is insufficient."
                    )
                load_root = paged_root
                if (paged_root / "config.json").is_file():
                    from ..ple_offload import prepare_paged_ple_view, supports_paged_ple

                    if supports_paged_ple(paged_root):
                        load_root = prepare_paged_ple_view(paged_root)
                cache_bytes = _expert_cache_bytes()
                if descriptor.model_type.lower() == "qwen4_moe" and not os.environ.get("MINIMLX_EXPERT_CACHE_GB"):
                    cache_bytes = 2 * 1024**3

                self.offload_session = Qwen38OffloadSession.open(
                    paged_root,
                    index_path=build_paged_expert_index(paged_root),
                    cache_bytes=cache_bytes,
                    prefetch_batch_size=max(
                        1,
                        int(os.environ.get("MINIMLX_QWEN38_PREFETCH_BATCH", "4")),
                    ),
                    read_workers=max(
                        1,
                        min(16, int(os.environ.get("MINIMLX_QWEN38_READ_WORKERS", "4"))),
                    ),
                )
            except (OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
                raise RuntimeError(
                    "Paged MoE offload index could not be prepared: "
                    f"{exc}"
                ) from exc
            # mlx-lm's lazy loader keeps checkpoint arrays unevaluated until
            # execution. The custom loader removes routed expert tensors from
            # the initial weight set and replaces SwitchGLU with the lazy
            # expert implementation.
            try:
                if os.environ.get("MINIMLX_QWEN38_CUSTOM_EXECUTOR", "1") == "1":
                    from ..qwen38_executor import load_qwen38_offload_model

                    self.model, self.tokenizer = load_qwen38_offload_model(
                        str(load_root),
                        self.offload_session,
                        tokenizer_config=tokenizer_config,
                    )
                    self._ple_store = getattr(self.model, "_minimlx_ple_store", None)
                else:
                    load_options["lazy"] = True
                    self.model, self.tokenizer = load(
                        descriptor.model_dir, **load_options
                    )
            except BaseException:
                self.offload_session.close()
                self.offload_session = None
                raise
        else:
            if is_deepseek41_target:
                from ..deepseek41_mlx_lm import load_deepseek41_mlx_lm

                self.model, self.tokenizer = load_deepseek41_mlx_lm(
                    normal_model_dir,
                    lazy=lazy or deepseek_offload_enabled,
                )
            elif descriptor.model_type.lower() == "qwen4_moe":
                from mlx_lm.utils import load_model, load_tokenizer
                from ..qwen4_moe import Model, ModelArgs

                if descriptor_root.name == ".minimlx-ple":
                    from ..qwen38_executor import load_qwen38_offload_model
                    self.model, self.tokenizer = load_qwen38_offload_model(normal_model_dir, None, tokenizer_config=tokenizer_config)
                    self._ple_store = getattr(self.model, "_minimlx_ple_store", None)
                    import mlx.core as mx
                    mx.eval(self.model.parameters())
                    # Continue through common acceleration setup after PLE-only loading.

                else:
                    self.model, config = load_model(
                        Path(normal_model_dir), lazy=lazy, model_config=model_config,
                        get_model_classes=lambda config: (Model, ModelArgs),
                    )
                    self.tokenizer = load_tokenizer(
                        Path(normal_model_dir), tokenizer_config,
                        eos_token_ids=config.get("eos_token_id"),
                    )
            else:
                self.model, self.tokenizer = load(
                    normal_model_dir, **load_options
                )
        if deepseek_offload_enabled:
            try:
                from ..deepseek41_paging import build_deepseek_expert_store
                from ..omlx_kernels.moe_expert_offload import (
                    apply_moe_expert_offload,
                    materialize_offload_state,
                )

                # The source checkpoint stores one raw tensor per expert;
                # MLX-LM's target expects stacked, sanitized SwitchGLU keys.
                # Prepare the MiniMLX sidecar only on the low-memory path and
                # page from that exact MLX-LM layout.
                expert_store = build_deepseek_expert_store(source_model_root)
                wrapped = apply_moe_expert_offload(
                    self.model,
                    expert_store,
                    resident_fraction=deepseek_offload_decision.resident_fraction,
                )
                if wrapped <= 0:
                    raise RuntimeError(
                        "DeepSeek V4.1 is below the safe full-load memory budget, "
                        "but this checkpoint has no expert layout supported by "
                        "MiniMLX SSD paging."
                    )
                materialize_offload_state(self.model)
                self._deepseek41_offload_active = True
            except BaseException:
                self.unload()
                raise
        self.descriptor = descriptor
        draft_path = (
            plan.acceleration_components.get(Acceleration.DFLASH)
            if plan is not None and Acceleration.DFLASH in plan.accelerations
            else None
        )
        if draft_path:
            self._dflash_draft_model = load_dflash_draft_model(
                draft_path, qwen4=descriptor.model_type.lower() == "qwen4_moe"
            )
            if descriptor.model_type.lower() == "qwen4_moe":
                from ..qwen4_dflash import validate_draft
                validate_draft(self.model, self._dflash_draft_model)
        if descriptor.model_type.lower() == "qwen4_exp":
            from ..qwen4_mtp import (
                load_qwen4_mtp_drafter,
                prepare_embedded_mtp,
                resolve_qwen4_mtp_draft,
                install_exact_mtp_verifier,
            )

            mtp_selection = resolve_qwen4_mtp_draft(descriptor.model_dir, plan)
            if mtp_selection is not None:
                mtp_path, is_embedded = mtp_selection
                if is_embedded:
                    mtp_path = prepare_embedded_mtp(mtp_path)
                draft = load_qwen4_mtp_drafter(mtp_path)
                draft.validate_target_compatibility(self.model)
                install_exact_mtp_verifier(self.model)
                self._qwen4_mtp_draft_model = draft
            # Preserve the legacy Qwen4 verifier's affine projection route,
            # including MLX-LM's merged low-rank/injection hyper-connection
            # rows. The target model and checkpoint remain MLX-LM-owned.
            from ..qwen4_quantized_projection import (
                install_qwen4_batch_invariant_projections,
            )

            self._qwen4_projection_compat_count = (
                install_qwen4_batch_invariant_projections(self.model)
            )
        return self

    @staticmethod
    def _plan_deepseek41_offload(descriptor, plan, model_root: Path):
        """Choose ordinary loading or MiniMLX expert paging for DeepSeek text."""
        mode = os.environ.get("MINIMLX_DEEPSEEK41_OFFLOAD", "auto").lower()
        if mode not in {"auto", "0", "1", "true", "false"}:
            raise ValueError(
                "MINIMLX_DEEPSEEK41_OFFLOAD must be auto, 0, or 1"
            )
        if mode in {"0", "false"}:
            return None

        from ..api.memory import memory_reserve_bytes, read_system_memory
        from ..moe_offload_planner import choose_resident_fraction

        snapshot = read_system_memory()
        total_bytes = int(descriptor.metadata.get("total_weight_bytes") or 0)
        if total_bytes <= 0:
            total_bytes = sum(
                path.stat().st_size for path in model_root.glob("model*.safetensors")
            )
        if total_bytes <= 0:
            raise RuntimeError("DeepSeek V4.1 checkpoint weight size is unavailable")

        draft_bytes = 0
        draft_path = (
            plan.acceleration_components.get(Acceleration.DFLASH)
            if plan is not None and Acceleration.DFLASH in plan.accelerations
            else None
        )
        if draft_path:
            draft_root = Path(draft_path).expanduser().resolve()
            draft_bytes = sum(
                path.stat().st_size for path in draft_root.glob("*.safetensors")
            )
            if draft_bytes <= 0:
                raise RuntimeError("The selected DeepSeek DFlash checkpoint is incomplete")

        safe_available = None
        if snapshot.total_bytes is not None and snapshot.available_bytes is not None:
            safe_available = max(
                0,
                snapshot.available_bytes - memory_reserve_bytes(snapshot.total_bytes),
            )
        try:
            cache_gb = float(os.environ.get("MINIMLX_DEEPSEEK41_EXPERT_CACHE_GB", "8"))
        except ValueError as exc:
            raise ValueError(
                "MINIMLX_DEEPSEEK41_EXPERT_CACHE_GB must be a positive number"
            ) from exc
        if not 0 < cache_gb <= 1024:
            raise ValueError(
                "MINIMLX_DEEPSEEK41_EXPERT_CACHE_GB must be greater than 0 and at most 1024 GB"
            )

        from ..moe_offload_planner import estimate_offload_admission_bytes

        return choose_resident_fraction(
            full_weight_bytes=total_bytes,
            draft_weight_bytes=draft_bytes,
            safe_available_bytes=safe_available,
            expert_cache_bytes=int(cache_gb * 1_000_000_000),
            estimate_model_bytes=lambda fraction: estimate_offload_admission_bytes(
                model_root,
                total_bytes,
                resident_fraction=fraction,
            ),
            force_offload=mode in {"1", "true"},
        )

    def unload(self) -> None:
        model = self.model
        self.tokenizer = None
        self.model = None
        if model is not None and self._deepseek41_offload_active:
            try:
                from ..omlx_kernels.moe_expert_offload import release_moe_offload_stores

                release_moe_offload_stores(model)
            except Exception:
                pass
        self._deepseek41_offload_active = False
        if self.offload_session is not None:
            self.offload_session.close()
        if self._ple_store is not None:
            self._ple_store.close()
            self._ple_store = None
        self.descriptor = None
        self._dflash_draft_model = None
        self._qwen4_mtp_draft_model = None
        self.offload_session = None

    def clear_session(self, _session_id: str) -> None:
        # The baseline MLX-LM path does not retain per-session KV caches.
        return None

    def format_messages(self, messages, chat_template_kwargs: dict | None = None) -> str | None:
        apply_template = getattr(self.tokenizer, "apply_chat_template", None)
        if not callable(apply_template):
            return None
        formatted_messages = [
            {
                "role": message.role,
                "content": "\n".join(
                    part.text or ""
                    for part in message.content
                    if part.modality.value == "text"
                ),
            }
            for message in messages
        ]
        template_kwargs = {
            **(chat_template_kwargs or {}),
            "tokenize": False,
            "add_generation_prompt": True,
        }
        return apply_template(formatted_messages, **template_kwargs)

    def generate(
        self,
        prompt: str,
        max_tokens: int = 16,
        context_tokens: int | None = None,
        prefill_step_size: int = 2048,
        session_id: str | None = None,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 0,
        min_p: float = 0.0,
        repetition_penalty: float = 1.0,
        presence_penalty: float = 0.0,
        frequency_penalty: float = 0.0,
        max_context_tokens: int | None = None,
    ):
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("model is not loaded")
        from ..qwen4_mtp_runtime import validate_sampling_mode

        greedy_mtp = validate_sampling_mode(
            mtp_enabled=self._qwen4_mtp_draft_model is not None,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            min_p=min_p,
            repetition_penalty=repetition_penalty,
            presence_penalty=presence_penalty,
            frequency_penalty=frequency_penalty,
        )
        encode = getattr(self.tokenizer, "encode", None)
        prompt_tokens = list(encode(prompt, add_special_tokens=False)) if encode else []
        generation_prompt: str | list[int] = prompt
        if context_tokens is not None:
            if context_tokens <= 0:
                raise ValueError("context_tokens must be positive")
            prompt_tokens = prompt_tokens[-context_tokens:]
            generation_prompt = prompt_tokens
        if max_context_tokens is not None:
            if max_context_tokens <= 0:
                raise ValueError("max_context_tokens must be positive")
            prompt_tokens = prompt_tokens[-max_context_tokens:]
            generation_prompt = prompt_tokens

        if greedy_mtp and self._qwen4_mtp_draft_model is not None:
            from ..qwen4_mtp_runtime import generate_greedy

            original_eos_ids = None
            if os.environ.get("MINIMLX_IGNORE_EOS") == "1":
                original_eos_ids = getattr(self.tokenizer, "eos_token_ids", None)
                self.tokenizer.eos_token_ids = set()
            try:
                generated, prefill_ms, decode_ms = generate_greedy(
                    self.model,
                    self._qwen4_mtp_draft_model,
                    self.tokenizer,
                    prompt_tokens,
                    max_tokens,
                    prefill_step_size,
                )
            finally:
                if original_eos_ids is not None:
                    self.tokenizer.eos_token_ids = original_eos_ids
            return (
                prompt_tokens,
                generated,
                self.tokenizer.decode(generated),
                prefill_ms,
                decode_ms,
            )

        if self._qwen4_mtp_draft_model is not None:
            from ..qwen4_mtp_runtime import generate_sampled

            sampler, processors = _sampling_components(
                temperature, top_p, top_k, min_p,
                repetition_penalty, presence_penalty, frequency_penalty,
            )
            original_eos_ids = None
            if os.environ.get("MINIMLX_IGNORE_EOS") == "1":
                original_eos_ids = getattr(self.tokenizer, "eos_token_ids", None)
                self.tokenizer.eos_token_ids = set()
            try:
                generated, prefill_ms, decode_ms = generate_sampled(
                    self.model,
                    self._qwen4_mtp_draft_model,
                    self.tokenizer,
                    prompt_tokens,
                    max_tokens,
                    prefill_step_size,
                    sampler=sampler,
                    logits_processors=processors,
                )
            finally:
                if original_eos_ids is not None:
                    self.tokenizer.eos_token_ids = original_eos_ids
            return (
                prompt_tokens,
                generated,
                self.tokenizer.decode(generated),
                prefill_ms,
                decode_ms,
            )

        if self._dflash_draft_model is not None:
            if min_p != 0.0 or repetition_penalty != 1.0 or presence_penalty != 0.0 or frequency_penalty != 0.0:
                raise ValueError("DFlash supports temperature, top-p, and top-k sampling only")
            from ..qwen4_dflash import stream_generate as dflash_stream_generate

            block_size = min(
                int(getattr(getattr(self._dflash_draft_model, "config", None), "block_size", 5)),
                int(os.environ.get("MINIMLX_DFLASH_BLOCK_SIZE", "5")),
            )
            if block_size < 2:
                raise ValueError("MINIMLX_DFLASH_BLOCK_SIZE must be at least 2")
            original_eos_ids = None
            if os.environ.get("MINIMLX_IGNORE_EOS") == "1":
                original_eos_ids = getattr(self.tokenizer, "eos_token_ids", None)
                self.tokenizer.eos_token_ids = set()
            try:
                responses = dflash_stream_generate(
                    self.model, self._dflash_draft_model, self.tokenizer, generation_prompt,
                    block_size=block_size, max_tokens=max_tokens,
                    temperature=temperature, top_p=top_p, top_k=top_k,
                    prefill_step_size=prefill_step_size,
                )
                text_parts: list[str] = []
                output_tokens: list[int] = []
                prefill_ms = 0.0
                decode_tps = 0.0
                for response in responses:
                    text_parts.append(response.text)
                    output_tokens.extend(int(token) for token in response.tokens)
                    if response.prompt_tokens and response.prompt_tps > 0:
                        prefill_ms = response.prompt_tokens * 1000.0 / response.prompt_tps
                    decode_tps = response.generation_tps
            finally:
                if original_eos_ids is not None:
                    self.tokenizer.eos_token_ids = original_eos_ids
            decode_ms = len(output_tokens) * 1000.0 / decode_tps if decode_tps else 0.0
            return prompt_tokens, output_tokens, "".join(text_parts), prefill_ms, decode_ms

        kwargs: dict[str, Any] = {
            "max_tokens": max_tokens,
            "prefill_step_size": prefill_step_size,
        }
        if (
            temperature != 0.0
            or min_p != 0.0
            or repetition_penalty != 1.0
            or presence_penalty != 0.0
            or frequency_penalty != 0.0
        ):
            from mlx_lm.sample_utils import make_logits_processors, make_sampler

            kwargs["sampler"] = make_sampler(
                temp=temperature, top_p=top_p, top_k=top_k, min_p=min_p
            )
            processors = make_logits_processors(
                repetition_penalty=repetition_penalty if repetition_penalty != 1.0 else None,
                presence_penalty=presence_penalty if presence_penalty != 0.0 else None,
                frequency_penalty=frequency_penalty if frequency_penalty != 0.0 else None,
            )
            if processors:
                kwargs["logits_processors"] = processors

        text: list[str] = []
        generated_tokens: list[int] = []
        prefill_ms = 0.0
        decode_tps = 0.0
        started = time.perf_counter()
        from mlx_lm import stream_generate

        for response in stream_generate(
            self.model, self.tokenizer, generation_prompt, **kwargs
        ):
            text.append(response.text)
            generated_tokens.append(int(response.token))
            prompt_tps = float(response.prompt_tps or 0.0)
            if prompt_tps > 0:
                prefill_ms = int(response.prompt_tokens) * 1000.0 / prompt_tps
            decode_tps = float(response.generation_tps or 0.0)
        decode_ms = (
            len(generated_tokens) * 1000.0 / decode_tps
            if decode_tps > 0
            else max(0.0, (time.perf_counter() - started) * 1000.0 - prefill_ms)
        )
        return prompt_tokens, generated_tokens, _visible_text("".join(text), self.descriptor), prefill_ms, decode_ms

    def benchmark_generate_tokens(
        self, prompt_tokens: list[int], *, max_tokens: int, prefill_step_size: int
    ):
        """Benchmark exact token prompts, matching oMLX's direct-token path."""
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("model is not loaded")
        from ..types import GenerationResult
        if self._dflash_draft_model is not None:
            from ..qwen4_dflash import stream_generate

            block_size = min(
                int(getattr(getattr(self._dflash_draft_model, "config", None), "block_size", 5)),
                int(os.environ.get("MINIMLX_DFLASH_BLOCK_SIZE", "5")),
            )
            generation_kwargs: dict[str, Any] = {
                "block_size": block_size,
                "max_tokens": max_tokens,
                "temperature": 0.0,
                "top_p": 1.0,
                "prefill_step_size": prefill_step_size,
            }
            generation_args = (self.model, self._dflash_draft_model, self.tokenizer)
        else:
            from mlx_lm import stream_generate
            from mlx_lm.sample_utils import make_sampler

            generation_kwargs = {
                "max_tokens": max_tokens,
                "prefill_step_size": prefill_step_size,
                "sampler": make_sampler(temp=0.0, top_p=1.0),
            }
            generation_args = (self.model, self.tokenizer)
        # Match oMLX's single-request benchmark fallback metrics. In the
        # batched engine used by oMLX, prompt_tps/generation_tps are unset;
        # PP_TPS therefore uses prompt_tokens / TTFT, while decode throughput
        # uses the interval from the first generated token to the last one.
        started = time.perf_counter()
        first_token_ms: float | None = None
        first_generated_at: float | None = None
        last_generated_at: float | None = None
        generated: list[int] = []
        text: list[str] = []
        original_eos_ids = None
        if os.environ.get("MINIMLX_IGNORE_EOS") == "1":
            original_eos_ids = getattr(self.tokenizer, "eos_token_ids", None)
            self.tokenizer.eos_token_ids = set()
        try:
            for response in stream_generate(
                *generation_args, prompt_tokens, **generation_kwargs
            ):
                observed = time.perf_counter()
                response_tokens = (
                    response.tokens
                    if hasattr(response, "tokens")
                    else (response.token,)
                )
                response_tokens = [int(token) for token in response_tokens]
                if response_tokens:
                    if first_generated_at is None:
                        first_generated_at = observed
                        first_token_ms = (observed - started) * 1000.0
                    last_generated_at = observed
                generated.extend(response_tokens)
                text.append(response.text)
        finally:
            if original_eos_ids is not None:
                self.tokenizer.eos_token_ids = original_eos_ids
        # Match oMLX's batched-engine fallback metrics: its engine does not
        # provide prompt_tps/generation_tps for this path, so PP_TPS uses
        # TTFT and decode throughput uses first-to-last token timestamps.
        prefill_ms = first_token_ms or 0.0
        decode_ms = (
            max(0.0, last_generated_at - first_generated_at) * 1000.0
            if first_generated_at is not None and last_generated_at is not None
            else 0.0
        )
        return GenerationResult(
            prompt_tokens=list(prompt_tokens),
            generated_tokens=generated,
            text="".join(text),
            prefill_ms=prefill_ms,
            decode_ms=decode_ms,
            ttft_ms=first_token_ms,
        )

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
        """Yield decoded text as MLX generates tokens, followed by exact usage."""
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("model is not loaded")
        from ..qwen4_mtp_runtime import validate_sampling_mode

        greedy_mtp = validate_sampling_mode(
            mtp_enabled=self._qwen4_mtp_draft_model is not None,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            min_p=min_p,
            repetition_penalty=repetition_penalty,
            presence_penalty=presence_penalty,
            frequency_penalty=frequency_penalty,
        )
        if self._dflash_draft_model is not None:
            from ..qwen4_dflash import stream_generate as generate

            generation_kwargs: dict[str, Any] = {
                "block_size": min(
                    int(getattr(getattr(self._dflash_draft_model, "config", None), "block_size", 5)),
                    int(os.environ.get("MINIMLX_DFLASH_BLOCK_SIZE", "5")),
                ),
                "max_tokens": max_tokens,
                "temperature": temperature,
                "top_p": top_p,
                "top_k": top_k,
                "prefill_step_size": prefill_step_size,
            }
            target = self._dflash_draft_model
        else:
            generation_kwargs = {
                "max_tokens": max_tokens,
                "prefill_step_size": prefill_step_size,
            }
            target = None
        encode = getattr(self.tokenizer, "encode", None)
        prompt_tokens = list(encode(prompt, add_special_tokens=False)) if encode else []
        generation_prompt: str | list[int] = prompt
        for limit in (context_tokens, max_context_tokens):
            if limit is not None:
                if limit <= 0:
                    raise ValueError("context limits must be positive")
                prompt_tokens = prompt_tokens[-limit:]
                generation_prompt = prompt_tokens
        if self._qwen4_mtp_draft_model is not None and target is None:
            from ..qwen4_mtp_runtime import stream_greedy, stream_sampled

            if greedy_mtp:
                mtp_stream = stream_greedy(
                    self.model,
                    self._qwen4_mtp_draft_model,
                    self.tokenizer,
                    prompt_tokens,
                    max_tokens,
                    prefill_step_size,
                )
            else:
                sampler, processors = _sampling_components(
                    temperature, top_p, top_k, min_p,
                    repetition_penalty, presence_penalty, frequency_penalty,
                )
                mtp_stream = stream_sampled(
                    self.model,
                    self._qwen4_mtp_draft_model,
                    self.tokenizer,
                    prompt_tokens,
                    max_tokens,
                    prefill_step_size,
                    sampler=sampler,
                    logits_processors=processors,
                )

            original_eos_ids = None
            if ignore_eos or os.environ.get("MINIMLX_IGNORE_EOS") == "1":
                original_eos_ids = getattr(self.tokenizer, "eos_token_ids", None)
                self.tokenizer.eos_token_ids = set()
            generated_tokens: list[int] = []
            text_parts: list[str] = []
            prefill_ms = decode_ms = 0.0
            try:
                for event in mtp_stream:
                    if event["event"] == "delta":
                        ids = [int(token) for token in event["token_ids"]]
                        generated_tokens.extend(ids)
                        text_parts.append(event["delta"])
                        if event["delta"] or ids:
                            yield {
                                "event": "delta",
                                "delta": event["delta"],
                                "token_ids": ids,
                            }
                    else:
                        prefill_ms = float(event["prefill_ms"])
                        decode_ms = float(event["decode_ms"])
            finally:
                if original_eos_ids is not None:
                    self.tokenizer.eos_token_ids = original_eos_ids
            yield {
                "event": "done",
                "text": "".join(text_parts),
                "usage": {
                    "prompt_tokens": len(prompt_tokens),
                    "completion_tokens": len(generated_tokens),
                },
                "metrics": {"prefill_ms": prefill_ms, "decode_ms": decode_ms},
            }
            return
        if target is None:
            from mlx_lm import stream_generate as generate

        if target is not None:
            if min_p != 0.0 or repetition_penalty != 1.0 or presence_penalty != 0.0 or frequency_penalty != 0.0:
                raise ValueError("DFlash supports temperature, top-p, and top-k sampling only")
            if generation_kwargs["block_size"] < 2:
                raise ValueError("MINIMLX_DFLASH_BLOCK_SIZE must be at least 2")
            responses = generate(
                self.model, target, self.tokenizer, generation_prompt, **generation_kwargs
            )
        else:
            if (
                temperature != 0.0 or min_p != 0.0 or repetition_penalty != 1.0
                or presence_penalty != 0.0 or frequency_penalty != 0.0
            ):
                from mlx_lm.sample_utils import make_logits_processors, make_sampler

                generation_kwargs["sampler"] = make_sampler(
                    temp=temperature, top_p=top_p, top_k=top_k, min_p=min_p
                )
                processors = make_logits_processors(
                    repetition_penalty=repetition_penalty if repetition_penalty != 1.0 else None,
                    presence_penalty=presence_penalty if presence_penalty != 0.0 else None,
                    frequency_penalty=frequency_penalty if frequency_penalty != 0.0 else None,
                )
                if processors:
                    generation_kwargs["logits_processors"] = processors
            responses = generate(self.model, self.tokenizer, generation_prompt, **generation_kwargs)
        generated_tokens: list[int] = []
        text_parts: list[str] = []
        prefill_ms = decode_ms = 0.0
        ignore_eos = ignore_eos or os.environ.get("MINIMLX_IGNORE_EOS") == "1"
        original_eos_ids = None
        if ignore_eos:
            original_eos_ids = getattr(self.tokenizer, "eos_token_ids", None)
            self.tokenizer.eos_token_ids = set()
        try:
            for response in responses:
                ids = (
                    [int(token) for token in response.tokens]
                    if hasattr(response, "tokens")
                    else [int(response.token)]
                )
                generated_tokens.extend(ids)
                text_parts.append(response.text)
                prompt_tps = float(getattr(response, "prompt_tps", 0.0) or 0.0)
                prompt_count = int(getattr(response, "prompt_tokens", 0) or 0)
                if prompt_tps > 0:
                    prefill_ms = prompt_count * 1000.0 / prompt_tps
                decode_tps = float(getattr(response, "generation_tps", 0.0) or 0.0)
                if decode_tps > 0:
                    decode_ms = len(generated_tokens) * 1000.0 / decode_tps
                if response.text or ids:
                    yield {"event": "delta", "delta": response.text, "token_ids": ids}
        finally:
            if original_eos_ids is not None:
                self.tokenizer.eos_token_ids = original_eos_ids
        yield {
            "event": "done",
            "text": "".join(text_parts),
            "usage": {"prompt_tokens": len(prompt_tokens), "completion_tokens": len(generated_tokens)},
            "metrics": {"prefill_ms": prefill_ms, "decode_ms": decode_ms},
        }
