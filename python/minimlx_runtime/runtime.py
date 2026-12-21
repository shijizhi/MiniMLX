from __future__ import annotations

import importlib.metadata
import inspect
import os
from dataclasses import replace
from pathlib import Path

from .registry import (
    CapabilityResolver,
    ModelRegistry,
    builtin_provider_registry,
    describe_model,
)
from .model_instance import ModelInstance
from .errors import SupportResolutionError
from .types import (
    Acceleration,
    ComponentKind,
    ContentPart,
    GenerationPayload,
    GenerationResult,
    InferenceRequest,
    InferenceResult,
    InputMessage,
    ModelTask,
    Modality,
    RuntimeEnvironment,
    SupportStatus,
    SupportDecision,
)


def _call_with_optional_kwargs(method, *args, **kwargs):
    """Keep older third-party adapters callable while forwarding supported options."""
    try:
        parameters = inspect.signature(method).parameters.values()
        accepts_arbitrary = any(
            parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in parameters
        )
        accepted = {parameter.name for parameter in parameters}
    except (TypeError, ValueError):
        return method(*args, **kwargs)
    if not accepts_arbitrary:
        kwargs = {name: value for name, value in kwargs.items() if name in accepted}
    return method(*args, **kwargs)


class Runtime:
    """Long-lived model runtime used by the future Rust supervisor."""

    def __init__(self) -> None:
        from .adapters import (
            DeepSeek41MLXLmAdapter,
            Gemma4UnifiedAdapter,
            MiniCPMOCRAdapter,
            Qwen35Adapter,
            Qwen4VLAdapter,
        )
        from .adapters.mlx_lm_vision import MLXLMVisionAdapter
        from .adapters.muse_glimmer import MuseGlimmerAdapter
        from .adapters.qwen25_vl import Qwen25VLAdapter
        from .adapters.mlx_lm_standard import StandardTextAdapter

        qwen35 = Qwen35Adapter()
        gemma4_unified = Gemma4UnifiedAdapter()
        minicpm_ocr = MiniCPMOCRAdapter()
        mlx_lm_vision = MLXLMVisionAdapter()
        muse_glimmer = MuseGlimmerAdapter()
        qwen25_vl = Qwen25VLAdapter()
        qwen4_vision = Qwen4VLAdapter()
        standard_text = StandardTextAdapter()
        deepseek41_vision = DeepSeek41MLXLmAdapter()
        adapters = [
            qwen35,
            gemma4_unified,
            minicpm_ocr,
            deepseek41_vision,
            mlx_lm_vision,
            muse_glimmer,
            qwen25_vl,
            qwen4_vision,
            standard_text,
        ]
        self.registry = ModelRegistry(adapters)
        self.adapters = {qwen35.name: qwen35}
        self.backend_adapters = {
            "qwen35-runtime": qwen35,
            "mlx-lm-vision-runtime": mlx_lm_vision,
            "muse-glimmer-mlx-lm-runtime": muse_glimmer,
            "deepseek41-mlx-lm-runtime": deepseek41_vision,
            "gemma4-mlx-lm-vision-runtime": gemma4_unified,
            "minicpm-ocr-mlx-lm-runtime": minicpm_ocr,
            "qwen25-mlx-lm-runtime": qwen25_vl,
            "mlx-lm-standard-runtime": standard_text,
            "qwen4-mlx-lm-vision-runtime": qwen4_vision,
        }
        # The resolved plan selects the concrete loader. This lets the same
        # config architecture use a generic backend for one checkpoint identity
        # and a version-scoped specialization for another.
        self.provider_adapter_factories = {
            qwen35.name: qwen35.name,
            "qwen35-minimlx-vision": qwen35.name,
            mlx_lm_vision.name: mlx_lm_vision.name,
            muse_glimmer.name: muse_glimmer.name,
            deepseek41_vision.name: deepseek41_vision.name,
            gemma4_unified.name: gemma4_unified.name,
            minicpm_ocr.name: minicpm_ocr.name,
            "gemma4-mlx-lm-vision": gemma4_unified.name,
            qwen25_vl.name: qwen25_vl.name,
            standard_text.name: standard_text.name,
            "mlx-lm-generic-causal-text": standard_text.name,
            qwen4_vision.name: qwen4_vision.name,
        }
        self.component_loaders = {
            "qwen35-tokenizer-component": lambda adapter, _descriptor, _plan: adapter.tokenizer,
            "qwen35-text-weights-component": lambda adapter, _descriptor, _plan: adapter.model,
            "qwen35-processor-component": lambda adapter, _descriptor, _plan: (
                adapter.processor
                if adapter.processor is not None
                else adapter._vision_backend
            ),
            "qwen35-vision-encoder-component": lambda adapter, _descriptor, _plan: (
                adapter._vision_backend
                if adapter._minimlx_vision_active
                else adapter.model
            ),
            "qwen35-mtp-draft-component": lambda adapter, _descriptor, _plan: adapter._mtp_draft_model,
            "qwen4-mtp-draft-component": lambda adapter, _descriptor, _plan: adapter._qwen4_mtp_draft_model,
            "qwen35-dflash-draft-component": lambda adapter, _descriptor, _plan: adapter._dflash_draft_model,
            "qwen4-moe-dflash-draft-component": lambda adapter, _descriptor, _plan: adapter._dflash_draft_model,
            "muse-glimmer-dflash-draft-component": lambda adapter, _descriptor, _plan: adapter._dflash_draft_model,
            "dflash-draft-component": lambda adapter, _descriptor, _plan: adapter._dflash_draft_model,
            "mlx-lm-tokenizer-component": lambda adapter, _descriptor, _plan: adapter.tokenizer,
            "mlx-lm-text-weights-component": lambda adapter, _descriptor, _plan: adapter.model,
            "mlx-lm-vision-encoder-component": lambda adapter, _descriptor, _plan: adapter.model,
            "muse-glimmer-vision-encoder-component": lambda adapter, _descriptor, _plan: adapter.model,
            "deepseek41-mlx-lm-vision-encoder-component": lambda adapter, _descriptor, _plan: adapter.model,
            "gemma4-tokenizer-component": lambda adapter, _descriptor, _plan: adapter.tokenizer,
            "gemma4-text-weights-component": lambda adapter, _descriptor, _plan: adapter.model,
            "gemma4-processor-component": lambda adapter, _descriptor, _plan: adapter.processor,
            "gemma4-vision-encoder-component": lambda adapter, _descriptor, _plan: adapter.model,
            "minicpm-ocr-tokenizer-component": lambda adapter, _descriptor, _plan: adapter.tokenizer,
            "minicpm-ocr-text-weights-component": lambda adapter, _descriptor, _plan: adapter.model,
            "minicpm-ocr-processor-component": lambda adapter, _descriptor, _plan: adapter.processor,
            "minicpm-ocr-vision-encoder-component": lambda adapter, _descriptor, _plan: adapter.model,
            "qwen4-mlx-lm-processor-component": lambda adapter, _descriptor, _plan: adapter._vision_backend,
            "qwen4-mlx-lm-vision-encoder-component": lambda adapter, _descriptor, _plan: adapter._vision_backend,
        }
        self.task_executors = {
            "qwen35-mlx-lm": self._execute_generation,
            "qwen35-minimlx-vision": self._execute_generation,
            "mlx-lm-standard": self._execute_generation,
            "mlx-lm-generic-causal-text": self._execute_generation,
            "mlx-lm-vision": self._execute_generation,
            "muse-glimmer-mlx-lm": self._execute_generation,
            "deepseek41-mlx-lm-vision": self._execute_generation,
            "gemma4-mlx-lm-vision": self._execute_generation,
            "minicpm-ocr-mlx-lm": self._execute_generation,
            "qwen25-mlx-lm-vision": self._execute_generation,
            "qwen4-mlx-lm-vision": self._execute_generation,
        }
        # Installed optional packages must not silently change routing;
        # providers are registered explicitly by MiniMLX around MLX-LM.
        self.providers = builtin_provider_registry()
        self.resolver = CapabilityResolver(self.providers)
        self.adapter = None
        # Optional OCR layout stage. Kept separate from the vision-language
        # recognizer so document detection can be implemented in MiniMLX
        # without coupling OCR orchestration to one model family.
        self.document_layout_detector = None
        self._instance: ModelInstance | None = None
        self._runtime_environment: RuntimeEnvironment | None = None
        self.descriptor = None
        self.execution_plan = None

    @staticmethod
    def _release_adapter(adapter) -> None:
        """Release optional family-specific state without masking primary errors."""
        unload = getattr(adapter, "unload", None)
        if unload is not None:
            unload()

    @staticmethod
    def _environment() -> RuntimeEnvironment:
        backends = set()
        versions = {}
        for package in ("mlx-lm", "mlx-audio", "mlx-embeddings", "dflash"):
            try:
                versions[package] = importlib.metadata.version(package)
                backends.add(package)
            except importlib.metadata.PackageNotFoundError:
                pass

        mtp_draft_path = os.environ.get("MINIMLX_MTP_DRAFT_MODEL")
        dflash_draft_path = os.environ.get("MINIMLX_DFLASH_DRAFT_MODEL")
        if mtp_draft_path and dflash_draft_path:
            raise ValueError("configure either an MTP draft or a DFlash draft, not both")
        mtp_draft_dir = None
        mtp_draft_descriptor = None
        dflash_draft_dir = None
        dflash_draft_descriptor = None
        for draft_path, acceleration in (
            (mtp_draft_path, Acceleration.MTP),
            (dflash_draft_path, Acceleration.DFLASH),
        ):
            if not draft_path:
                continue
            candidate = Path(draft_path).expanduser()
            if candidate.is_dir():
                try:
                    draft_descriptor = describe_model(candidate)
                    weight_shards = [
                        component
                        for component in draft_descriptor.components
                        if component.kind is ComponentKind.WEIGHTS_SHARD
                    ]
                    has_draft_weights = any(
                        component.kind is ComponentKind.DRAFT_WEIGHTS
                        and component.present
                        for component in draft_descriptor.components
                    )
                    complete = (
                        weight_shards
                        and all(item.present for item in weight_shards)
                        and has_draft_weights
                    )
                    if complete and acceleration is Acceleration.MTP:
                        mtp_draft_dir, mtp_draft_descriptor = str(candidate.resolve()), draft_descriptor
                    elif complete and acceleration is Acceleration.DFLASH:
                        dflash_draft_dir, dflash_draft_descriptor = str(candidate.resolve()), draft_descriptor
                except (OSError, ValueError):
                    # A configured path is not an available acceleration unless
                    # its model descriptor and complete weight manifest parse.
                    pass
        qwen35_overlay_flags = (
            "MINIMLX_GDN_DECODE_FUSED_CONV_SILU",
            "MINIMLX_GDN_DECODE_CUSTOM_RECURRENCE",
            "MINIMLX_GDN_DECODE_FUSED_QK_NORM",
            "MINIMLX_ENABLE_Q4_NATIVE_PREFILL",
            "MINIMLX_FULL_ATTENTION_PREFILL_FORCE_FUSED",
            "MINIMLX_FULL_ATTENTION_DECODE_FORCE_FUSED",
            "MINIMLX_ENABLE_ANE",
            "MINIMLX_ENABLE_PREFIX_CACHE",
            "MINIMLX_GREEDY_SKIP_LOGSUMEXP",
        )
        explicit_qwen35_overlay = any(
            os.environ.get(name) == "1" for name in qwen35_overlay_flags
        )
        return RuntimeEnvironment(
            backends=frozenset(backends),
            backend_versions=versions,
            disabled_optimizations=(
                frozenset({"qwen35-performance-overlay"})
                if os.environ.get("MINIMLX_DISABLE_QWEN35_PERFORMANCE") == "1"
                else frozenset()
            ),
            explicit_optimizations=(
                frozenset({"qwen35-performance-overlay"})
                if explicit_qwen35_overlay
                else frozenset()
            ),
            accelerations=frozenset(
                acceleration
                for acceleration, path in (
                    (Acceleration.MTP, mtp_draft_dir),
                    (Acceleration.DFLASH, dflash_draft_dir),
                )
                if path
            ),
            acceleration_components={
                acceleration: path
                for acceleration, path in (
                    (Acceleration.MTP, mtp_draft_dir),
                    (Acceleration.DFLASH, dflash_draft_dir),
                )
                if path
            },
            acceleration_artifacts={
                acceleration: artifact
                for acceleration, artifact in (
                    (Acceleration.MTP, mtp_draft_descriptor),
                    (Acceleration.DFLASH, dflash_draft_descriptor),
                )
                if artifact is not None
            },
        )

    def _register_loaded_backend_aliases(self, loaded) -> None:
        if getattr(loaded, "_minimlx_vision_active", False):
            # Runtime.load() resolves a text request first. Make the same
            # Qwen3.5 owner visible to later MLX-LM image/video plans rather
            # than requiring a second model load or a separate vision backend.
            self.adapters["qwen35-minimlx-vision"] = loaded
            self.backend_adapters["qwen35-minimlx-vision-runtime"] = loaded

    def load(self, model_dir: str | Path) -> None:
        descriptor = describe_model(model_dir)
        request = InferenceRequest(
            task=ModelTask.GENERATION,
            messages=(
                InputMessage(
                    role="user", content=(ContentPart(Modality.TEXT, text=""),)
                ),
            ),
            # Supplying a draft checkpoint is an explicit request for MTP, not
            # an opportunistic acceleration. If initialization fails, surface
            # the actual MTP error instead of falling back after partial MTP
            # initialization and leaving two MLX binding states behind.
            accelerations=(
                frozenset(
                    {Acceleration.MTP}
                    if os.environ.get("MINIMLX_MTP_DRAFT_MODEL")
                    else {Acceleration.DFLASH}
                )
                if os.environ.get("MINIMLX_MTP_DRAFT_MODEL")
                or os.environ.get("MINIMLX_DFLASH_DRAFT_MODEL")
                else frozenset()
            ),
        )
        runtime_environment = self._environment()
        decision, plan = self.resolver.resolve(descriptor, request, runtime_environment)
        if decision.status is not SupportStatus.SUPPORTED or plan is None:
            raise SupportResolutionError(decision)
        def create_candidate(resolved_plan):
            provider_factories = getattr(self, "provider_adapter_factories", None)
            if provider_factories is None:
                # Keep lightweight embedders and older Runtime test doubles
                # compatible; the built-in Runtime always follows the plan.
                return self.registry.create(descriptor)
            adapter_factory_name = provider_factories.get(resolved_plan.family_adapter)
            if adapter_factory_name is None:
                raise RuntimeError(
                    "execution plan selected an unregistered family provider: "
                    f"{resolved_plan.family_adapter}"
                )
            return self.registry.create_named(adapter_factory_name, descriptor)

        candidate = create_candidate(plan)
        try:
            loaded = candidate.load(descriptor, plan)
            if loaded is None:
                raise RuntimeError(
                    f"family adapter {plan.family_adapter!r} returned no loaded instance"
                )
        except Exception as acceleration_error:
            try:
                self._release_adapter(candidate)
            except Exception:
                pass
            # Accelerations discovered from the environment are opportunistic
            # at load time. If one cannot initialize, resolve a fresh plan
            # with those optional components removed and retry the safe base
            # route. Explicitly requested accelerations are never downgraded.
            explicitly_requested_overlay = bool(
                set(plan.optimization_providers)
                & set(runtime_environment.explicit_optimizations)
            )
            if explicitly_requested_overlay or (
                not plan.accelerations and not plan.optimization_providers
            ):
                raise
            fallback_environment = replace(
                runtime_environment,
                accelerations=(
                    runtime_environment.accelerations
                    if request.accelerations
                    else runtime_environment.accelerations - plan.accelerations
                ),
                disabled_optimizations=(
                    runtime_environment.disabled_optimizations
                    | frozenset(plan.optimization_providers)
                ),
                acceleration_components={
                    key: value
                    for key, value in runtime_environment.acceleration_components.items()
                    if request.accelerations or key not in plan.accelerations
                },
                acceleration_artifacts={
                    key: value
                    for key, value in runtime_environment.acceleration_artifacts.items()
                    if request.accelerations or key not in plan.accelerations
                },
            )
            fallback_decision, fallback_plan = self.resolver.resolve(
                descriptor, request, fallback_environment
            )
            if (
                fallback_decision.status is not SupportStatus.SUPPORTED
                or fallback_plan is None
                or (fallback_plan.accelerations and not request.accelerations)
                or set(fallback_plan.optimization_providers)
                & set(plan.optimization_providers)
            ):
                raise RuntimeError(
                    "optional optimization/acceleration failed to load and no "
                    f"baseline fallback plan is available: {acceleration_error}; "
                    f"fallback resolution: {fallback_decision.reason}"
                ) from acceleration_error
            candidate = create_candidate(fallback_plan)
            plan = fallback_plan
            runtime_environment = fallback_environment
            try:
                loaded = candidate.load(descriptor, plan)
                if loaded is None:
                    raise RuntimeError(
                        f"family adapter {plan.family_adapter!r} returned no loaded instance"
                    )
            except Exception as fallback_error:
                try:
                    self._release_adapter(candidate)
                except Exception:
                    pass
                raise RuntimeError(
                    "optional optimization/acceleration failed and the baseline fallback "
                    f"also failed: acceleration={acceleration_error}; fallback={fallback_error}"
                ) from fallback_error
        instance = ModelInstance(descriptor=descriptor, plan=plan)
        try:
            instance.attach_primary(
                plan.family_adapter,
                loaded,
                release=lambda value: self._release_adapter(value),
            )
            for kind, provider_name in plan.component_adapters.items():
                component_loader = getattr(self, "component_loaders", {}).get(provider_name)
                if component_loader is None:
                    raise RuntimeError(
                        f"execution plan selected component provider without a loader: {provider_name}"
                    )
                component = component_loader(loaded, descriptor, plan)
                if component is None:
                    raise RuntimeError(
                        f"component provider {provider_name!r} did not load {kind.value}"
                    )
                # These Qwen components are views into the family-loaded model;
                # their shared owner is the primary adapter, released last.
                instance.attach_component(kind, provider_name, component)
            for acceleration, provider_name in plan.acceleration_adapters.items():
                component_loader = getattr(self, "component_loaders", {}).get(provider_name)
                if component_loader is None:
                    raise RuntimeError(
                        "execution plan selected acceleration component provider "
                        f"without a loader: {provider_name}"
                    )
                component = component_loader(loaded, descriptor, plan)
                if component is None:
                    raise RuntimeError(
                        f"acceleration provider {provider_name!r} did not load "
                        f"{acceleration.value} component"
                    )
                instance.attach_component(
                    plan.acceleration_component_kinds[acceleration],
                    provider_name,
                    component,
                )
            instance.mark_ready()
        except Exception:
            try:
                if instance.primary is not None:
                    instance.unload()
                else:
                    self._release_adapter(loaded)
            except Exception:
                pass
            raise
        old_adapter = self.adapter
        old_instance = getattr(self, "_instance", None)
        self._instance = instance
        self.adapter = loaded
        self._runtime_environment = runtime_environment
        self.descriptor = descriptor
        self.execution_plan = plan
        self.adapters[plan.family_adapter] = loaded
        self.backend_adapters[plan.backend_adapter] = loaded
        self._register_loaded_backend_aliases(loaded)
        if old_adapter is not None and old_adapter is not loaded:
            if old_instance is not None:
                old_instance.unload()
            else:
                self._release_adapter(old_adapter)

    def unload(self) -> None:
        """Unload the active model while keeping the runtime reusable."""
        self.unload_document_layout_model()
        old_adapter = self.adapter
        old_instance = getattr(self, "_instance", None)
        self._instance = None
        self.adapter = None
        self._runtime_environment = None
        self.descriptor = None
        self.execution_plan = None
        self.adapters.clear()
        self.backend_adapters.clear()
        if old_instance is not None:
            old_instance.unload()
        elif old_adapter is not None:
            self._release_adapter(old_adapter)

    def resolve_request(self, request: InferenceRequest) -> SupportDecision:
        if self.descriptor is None:
            raise RuntimeError("load() must be called before resolve_request()")
        decision, _ = self.resolver.resolve(
            self.descriptor, request, self._active_environment()
        )
        return decision

    def _active_environment(self) -> RuntimeEnvironment:
        """Keep route resolution tied to the environment used to load the model."""
        return getattr(self, "_runtime_environment", None) or self._environment()

    @staticmethod
    def inspect_model(
        model_dir: str | Path,
        request: InferenceRequest,
        environment: RuntimeEnvironment | None = None,
    ) -> dict:
        """Resolve declared support without loading weights or importing MLX."""
        descriptor = describe_model(model_dir)
        decision, plan = CapabilityResolver(builtin_provider_registry()).resolve(
            descriptor, request, environment or Runtime._environment()
        )
        return {
            "schema_version": 1,
            "descriptor": {
                "model_dir": descriptor.model_dir,
                "model_type": descriptor.model_type,
                "architecture": descriptor.architecture,
                "tokenizer_family": descriptor.tokenizer_family,
                "capabilities": sorted(descriptor.capabilities),
                "metadata": descriptor.metadata,
                "support": {
                    "tasks": sorted(task.value for task in descriptor.support.tasks),
                    "input_modalities": sorted(
                        modality.value for modality in descriptor.support.input_modalities
                    ),
                    "output_modalities": sorted(
                        modality.value for modality in descriptor.support.output_modalities
                    ),
                    "structures": sorted(
                        structure.value for structure in descriptor.support.structures
                    ),
                    "accelerations": sorted(
                        acceleration.value
                        for acceleration in descriptor.support.accelerations
                    ),
                },
                "components": [
                    {
                        "name": item.name,
                        "kind": item.kind.value,
                        "path": item.path,
                        "required": item.required,
                        "present": item.present,
                    }
                    for item in descriptor.components
                ],
                "evidence": [
                    {
                        "field": item.field,
                        "value": item.value,
                        "source": item.source,
                        "confidence": item.confidence,
                    }
                    for item in descriptor.evidence
                ],
            },
            "decision": {
                "status": decision.status.value,
                "reason": decision.reason,
                "provider": decision.provider,
                "missing_components": list(decision.missing_components),
                "missing_dependencies": list(decision.missing_dependencies),
                "missing_features": list(decision.missing_features),
                "required_memory_bytes": decision.required_memory_bytes,
                "available_memory_bytes": decision.available_memory_bytes,
            },
            "plan": (
                {
                    "phase": plan.phase,
                    "task": plan.task.value if plan.task else None,
                    "task_adapter": plan.task_adapter,
                    "family_adapter": plan.family_adapter,
                    "backend_adapter": plan.backend_adapter,
                    "component_adapters": {
                        kind.value: name
                        for kind, name in plan.component_adapters.items()
                    },
                    "fallback_backend": plan.fallback_backend,
                    "accelerations": sorted(
                        acceleration.value for acceleration in plan.accelerations
                    ),
                    "acceleration_components": {
                        acceleration.value: path
                        for acceleration, path in plan.acceleration_components.items()
                    },
                    "acceleration_adapters": {
                        acceleration.value: name
                        for acceleration, name in plan.acceleration_adapters.items()
                    },
                    "acceleration_component_kinds": {
                        acceleration.value: kind.value
                        for acceleration, kind in plan.acceleration_component_kinds.items()
                    },
                    "baseline_provider": plan.baseline_provider,
                    "optimization_providers": list(plan.optimization_providers),
                    "component_paths": {
                        kind.value: list(paths)
                        for kind, paths in plan.component_paths.items()
                    },
                }
                if plan
                else None
            ),
        }

    @staticmethod
    def _execute_generation(adapter, request: InferenceRequest) -> InferenceResult:
        if request.task is not ModelTask.GENERATION:
            raise NotImplementedError(
                f"task {request.task.value!r} has a contract but no execution provider yet"
            )
        parts = [
            part
            for message in request.messages
            for part in message.content
        ]
        image_parts = [part for part in parts if part.modality is Modality.IMAGE]
        video_parts = [part for part in parts if part.modality is Modality.VIDEO]
        if image_parts or video_parts:
            if any(part.modality not in (Modality.TEXT, Modality.IMAGE, Modality.VIDEO) for part in parts):
                raise NotImplementedError(
                    "Multimodal generation currently accepts text, image, and video parts only"
                )
            if image_parts and video_parts and getattr(
                getattr(getattr(adapter, "model", None), "config", None),
                "model_type",
                None,
            ) == "qwen3_5":
                raise NotImplementedError(
                    "Qwen3.5 image and video inputs cannot be mixed in one request yet"
                )
            images = image_parts
            max_images = max(1, int(os.environ.get("MINIMLX_MAX_IMAGE_COUNT", "16")))
            if len(images) > max_images:
                raise ValueError(f"request contains {len(images)} images; maximum is {max_images}")
            max_videos = max(1, int(os.environ.get("MINIMLX_MAX_VIDEO_COUNT", "4")))
            if len(video_parts) > max_videos:
                raise ValueError(f"request contains {len(video_parts)} videos; maximum is {max_videos}")
            max_frames = max(1, int(os.environ.get("MINIMLX_MAX_VIDEO_FRAMES", "64")))
            if any(part.frames is not None and len(part.frames) > max_frames for part in video_parts):
                raise ValueError(f"video exceeds MINIMLX_MAX_VIDEO_FRAMES ({max_frames})")
            template_kwargs = request.options.get("chat_template_kwargs", {})
            if not isinstance(template_kwargs, dict):
                raise ValueError("chat_template_kwargs must be an object")
            if request.stream:
                raise NotImplementedError("streaming image generation is not supported yet")
            prompt = Runtime._multimodal_messages(request)
            result = _call_with_optional_kwargs(adapter.generate_multimodal,
                prompt,
                images,
                int(request.options.get("max_tokens", 16)),
                request.options.get("prefill_step_size", 2048),
                request.session_id,
                context_tokens=request.options.get("context_tokens"),
                max_context_tokens=request.options.get("max_context_tokens"),
                temperature=float(request.options.get("temperature", 0.0)),
                top_p=float(request.options.get("top_p", 1.0)),
                top_k=int(request.options.get("top_k", 0)),
                min_p=float(request.options.get("min_p", 0.0)),
                repetition_penalty=float(request.options.get("repetition_penalty", 1.0)),
                presence_penalty=float(request.options.get("presence_penalty", 0.0)),
                frequency_penalty=float(request.options.get("frequency_penalty", 0.0)),
                video_parts=video_parts,
                chat_template_kwargs=template_kwargs,
            )
            prompt_tokens, generated, text, prefill_ms, decode_ms = result
        else:
            if any(part.modality is not Modality.TEXT for part in parts):
                raise NotImplementedError(
                    "generation provider currently accepts text or image parts only"
                )
            prompt = "\n".join(part.text or "" for part in parts)
            format_messages = getattr(adapter, "format_messages", None)
            if callable(format_messages):
                formatted_prompt = _call_with_optional_kwargs(
                    format_messages,
                    request.messages,
                    chat_template_kwargs=request.options.get("chat_template_kwargs", {}),
                )
                if formatted_prompt is not None:
                    prompt = formatted_prompt
            prompt_tokens, generated, text, prefill_ms, decode_ms = _call_with_optional_kwargs(adapter.generate,
                prompt,
                int(request.options.get("max_tokens", 16)),
                request.options.get("context_tokens"),
                int(request.options.get("prefill_step_size", 2048)),
                request.session_id,
                temperature=float(request.options.get("temperature", 0.0)),
                top_p=float(request.options.get("top_p", 1.0)),
                top_k=int(request.options.get("top_k", 0)),
                min_p=float(request.options.get("min_p", 0.0)),
                repetition_penalty=float(request.options.get("repetition_penalty", 1.0)),
                presence_penalty=float(request.options.get("presence_penalty", 0.0)),
                frequency_penalty=float(request.options.get("frequency_penalty", 0.0)),
                max_context_tokens=request.options.get("max_context_tokens"),
            )
        metrics = {
            "prefill_ms": prefill_ms,
            "decode_ms": decode_ms,
        }
        cache_metrics = getattr(adapter, "inference_cache_metrics", None)
        if callable(cache_metrics):
            metrics.update(cache_metrics())
        if any(part.modality is Modality.IMAGE for part in parts):
            vision_metrics = getattr(adapter, "vision_feature_cache_metrics", None)
            if callable(vision_metrics):
                metrics.update(vision_metrics())

        return InferenceResult(
            task=request.task,
            payload=GenerationPayload(
                text=text,
                prompt_tokens=prompt_tokens,
                generated_tokens=generated,
            ),
            usage={"prompt_tokens": len(prompt_tokens), "completion_tokens": len(generated)},
            metrics=metrics,
        )

    @staticmethod
    def _multimodal_messages(request: InferenceRequest) -> list[dict]:
        """Preserve OpenAI-style text/image/video ordering for model processors."""
        messages = []
        for message in request.messages:
            content = []
            for part in message.content:
                if part.modality is Modality.TEXT:
                    content.append({"type": "text", "text": part.text or ""})
                elif part.modality is Modality.IMAGE:
                    # The native checkpoint chat template owns the exact
                    # image-token expansion; do not synthesize <image> text.
                    content.append({"type": "image"})
                elif part.modality is Modality.VIDEO:
                    content.append({"type": "video"})
            if content:
                messages.append({"role": message.role, "content": content})
        return messages

    def infer(self, request: InferenceRequest) -> InferenceResult:
        if self.adapter is None:
            raise RuntimeError("load() must be called before infer()")
        decision, plan = self.resolver.resolve(
            self.descriptor, request, self._active_environment()
        )
        if decision.status is not SupportStatus.SUPPORTED or plan is None:
            raise SupportResolutionError(decision)
        if plan.family_adapter not in self.adapters:
            raise RuntimeError(f"execution plan selected unknown family adapter: {plan.family_adapter}")
        if plan.backend_adapter not in self.backend_adapters:
            raise RuntimeError(f"execution plan selected unknown backend adapter: {plan.backend_adapter}")
        executor = self.task_executors.get(plan.task_adapter)
        if executor is None:
            raise RuntimeError(f"execution plan selected unknown task adapter: {plan.task_adapter}")
        backend = self.backend_adapters[plan.backend_adapter]
        if backend is not self.adapter or backend is not self.adapters[plan.family_adapter]:
            raise RuntimeError("execution plan adapters do not refer to the loaded model instance")
        self.execution_plan = plan
        return executor(backend, request)

    def infer_stream(self, request: InferenceRequest):
        """Stream generated deltas through the Python API boundary."""
        if not request.stream:
            raise ValueError("infer_stream requires request.stream=true")
        if request.task is not ModelTask.GENERATION:
            raise NotImplementedError("streaming is only supported for generation")
        if self.adapter is None:
            raise RuntimeError("load() must be called before infer_stream")
        decision, plan = self.resolver.resolve(
            self.descriptor, request, self._active_environment()
        )
        if decision.status is not SupportStatus.SUPPORTED or plan is None:
            raise SupportResolutionError(decision)
        if plan.family_adapter not in self.adapters:
            raise RuntimeError(
                f"execution plan family adapter {plan.family_adapter!r} is not loaded"
            )
        has_multimodal = any(
            part.modality in (Modality.IMAGE, Modality.VIDEO)
            for message in request.messages
            for part in message.content
        )
        backend = self.backend_adapters.get(plan.backend_adapter)
        loaded_family = self.adapters[plan.family_adapter]
        if backend is None:
            raise RuntimeError(
                "streaming execution plan references an unregistered backend: "
                f"{plan.backend_adapter!r} (family={plan.family_adapter!r})"
            )
        if backend is not self.adapter or backend is not loaded_family:
            raise RuntimeError(
                "streaming execution plan does not match the loaded model instance: "
                f"backend={plan.backend_adapter!r}, family={plan.family_adapter!r}"
            )
        self.execution_plan = plan
        if not has_multimodal:
            parts = [
                part for message in request.messages for part in message.content
                if part.modality is Modality.TEXT
            ]
            prompt = "\n".join(part.text or "" for part in parts)
            format_messages = getattr(backend, "format_messages", None)
            if callable(format_messages):
                formatted = _call_with_optional_kwargs(
                    format_messages,
                    request.messages,
                    chat_template_kwargs=request.options.get("chat_template_kwargs", {}),
                )
                if formatted is not None:
                    prompt = formatted
            stream = getattr(backend, "stream_generate", None)
            if not callable(stream):
                raise NotImplementedError("the selected text adapter does not support streaming")
            yield from _call_with_optional_kwargs(
                stream,
                prompt,
                int(request.options.get("max_tokens", 16)),
                request.options.get("context_tokens"),
                int(request.options.get("prefill_step_size", 2048)),
                temperature=float(request.options.get("temperature", 0.0)),
                top_p=float(request.options.get("top_p", 1.0)),
                top_k=int(request.options.get("top_k", 0)),
                min_p=float(request.options.get("min_p", 0.0)),
                repetition_penalty=float(request.options.get("repetition_penalty", 1.0)),
                presence_penalty=float(request.options.get("presence_penalty", 0.0)),
                frequency_penalty=float(request.options.get("frequency_penalty", 0.0)),
                max_context_tokens=request.options.get("max_context_tokens"),
                ignore_eos=bool(request.options.get("ignore_eos", False)),
            )
            return
        images = [
            part
            for message in request.messages
            for part in message.content
            if part.modality is Modality.IMAGE
        ]
        videos = [
            part
            for message in request.messages
            for part in message.content
            if part.modality is Modality.VIDEO
        ]
        if len(images) > max(1, int(os.environ.get("MINIMLX_MAX_IMAGE_COUNT", "16"))):
            raise ValueError("image request exceeds MINIMLX_MAX_IMAGE_COUNT")
        text = []
        template_kwargs = request.options.get("chat_template_kwargs", {})
        if not isinstance(template_kwargs, dict):
            raise ValueError("chat_template_kwargs must be an object")
        max_videos = max(1, int(os.environ.get("MINIMLX_MAX_VIDEO_COUNT", "4")))
        if len(videos) > max_videos:
            raise ValueError(f"request contains {len(videos)} videos; maximum is {max_videos}")
        max_frames = max(1, int(os.environ.get("MINIMLX_MAX_VIDEO_FRAMES", "64")))
        if any(part.frames is not None and len(part.frames) > max_frames for part in videos):
            raise ValueError(f"video exceeds MINIMLX_MAX_VIDEO_FRAMES ({max_frames})")
        for chunk in _call_with_optional_kwargs(backend.stream_multimodal,
            Runtime._multimodal_messages(request),
            images,
            int(request.options.get("max_tokens", 16)),
            int(request.options.get("prefill_step_size", 2048)),
            request.session_id,
            context_tokens=request.options.get("context_tokens"),
            max_context_tokens=request.options.get("max_context_tokens"),
            temperature=float(request.options.get("temperature", 0.0)),
            top_p=float(request.options.get("top_p", 1.0)),
            top_k=int(request.options.get("top_k", 0)),
            min_p=float(request.options.get("min_p", 0.0)),
            repetition_penalty=float(request.options.get("repetition_penalty", 1.0)),
            presence_penalty=float(request.options.get("presence_penalty", 0.0)),
            frequency_penalty=float(request.options.get("frequency_penalty", 0.0)),
            video_parts=videos,
            chat_template_kwargs=template_kwargs,
        ):
            delta = chunk["text"]
            text.append(delta)
            yield {
                "event": "delta",
                "delta": delta,
                "token_ids": chunk["token_ids"],
            }
        vision_metrics = getattr(backend, "vision_feature_cache_metrics", None)
        yield {
            "event": "done",
            "text": "".join(text),
            "metrics": vision_metrics() if callable(vision_metrics) else {},
        }

    def generate(
        self,
        prompt: str,
        *,
        max_tokens: int = 16,
        context_tokens: int | None = None,
        prefill_step_size: int = 2048,
        session_id: str | None = None,
    ) -> GenerationResult:
        result = self.infer(
            InferenceRequest(
                task=ModelTask.GENERATION,
                messages=(
                    InputMessage(
                        role="user", content=(ContentPart(Modality.TEXT, text=prompt),)
                    ),
                ),
                options={
                    "max_tokens": max_tokens,
                    "context_tokens": context_tokens,
                    "prefill_step_size": prefill_step_size,
                },
                session_id=session_id,
            )
        )
        payload = result.payload
        assert isinstance(payload, GenerationPayload)
        return GenerationResult(
            prompt_tokens=payload.prompt_tokens,
            generated_tokens=payload.generated_tokens,
            text=payload.text,
            prefill_ms=result.metrics["prefill_ms"],
            decode_ms=result.metrics["decode_ms"],
        )

    def ocr_document(
        self,
        data: bytes,
        *,
        filename: str = "document",
        mime_type: str | None = None,
        mode: str = "document",
        instructions: str = "",
        max_tokens: int = 4096,
        max_pages: int = 100,
        render_dpi: int = 180,
        context_tokens: int | None = None,
        max_context_tokens: int | None = None,
    ) -> "OCRDocument":
        """Extract ordered Markdown from a PDF or image with a loaded vision model."""
        from .document_ocr import ocr_document

        return ocr_document(
            self,
            data,
            filename=filename,
            mime_type=mime_type,
            mode=mode,
            instructions=instructions,
            max_tokens=max_tokens,
            max_pages=max_pages,
            render_dpi=render_dpi,
            context_tokens=context_tokens,
            max_context_tokens=max_context_tokens,
        )

    def set_document_layout_detector(self, detector) -> None:
        """Attach a layout detector implementing ``detect(PIL.Image)``.

        Recognition continues to use the loaded MiniMLX vision model. The
        detector returns ``DocumentRegion`` objects in page pixel coordinates.
        """
        if detector is not None and not callable(getattr(detector, "detect", None)):
            raise TypeError("detector must provide detect(image)")
        previous = self.document_layout_detector
        self.document_layout_detector = detector
        if previous is not None and previous is not detector:
            release = getattr(previous, "unload", None)
            if callable(release):
                release()

    def load_document_layout_model(
        self,
        model_dir: str | Path,
        *,
        confidence: float = 0.35,
        image_size: int = 1024,
    ):
        """Load a local PP-DocLayoutV3 MLX checkpoint for document OCR."""
        from .pp_doclayout.loader import PPDocLayoutV3Detector, load_layout_model

        model = load_layout_model(model_dir)
        detector = PPDocLayoutV3Detector(
            model, confidence=confidence, image_size=image_size
        )
        self.set_document_layout_detector(detector)
        return detector

    @staticmethod
    def default_document_layout_model_dir(model_dir: str | Path) -> str | None:
        """Resolve layout defaults from the OCR model's own config metadata."""
        from .ocr_model_defaults import layout_model_for

        return layout_model_for(model_dir)

    def unload_document_layout_model(self) -> None:
        """Release the optional layout model independently of the OCR model."""
        detector = getattr(self, "document_layout_detector", None)
        self.document_layout_detector = None
        release = getattr(detector, "unload", None)
        if callable(release):
            release()

    def clear_session(self, session_id: str) -> None:
        if self.adapter is None:
            raise RuntimeError("load() must be called before clear_session")
        self.adapter.clear_session(session_id)
