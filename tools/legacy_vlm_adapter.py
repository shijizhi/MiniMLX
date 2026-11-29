"""Family-agnostic generation adapter for checkpoints supported by mlx-vlm."""

from __future__ import annotations

import hashlib
import os
import time
import uuid
from pathlib import Path
from typing import Any

from minimlx_runtime.multimodal_session_cache import SessionPromptCacheState
from minimlx_runtime.types import ComponentKind, ExecutionPlan, ModelDescriptor


from minimlx_runtime.media import image_input as _image_input, video_input as _video_input


def _apply_vlm_chat_template(processor, config, messages, num_images, video_parts, template_kwargs):
    """Keep native typed media in the processor template when video is present."""
    if video_parts and callable(getattr(processor, "apply_chat_template", None)):
        if str(getattr(config, "model_type", "")).lower() in {
            "gemma4", "gemma4_unified"
        }:
            tokenizer = getattr(processor, "tokenizer", None)
            apply_template = getattr(tokenizer, "apply_chat_template", None)
            if callable(apply_template):
                return apply_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    **(template_kwargs or {}),
                )
        return processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            **(template_kwargs or {}),
        )
    from mlx_vlm.prompt_utils import apply_chat_template

    return apply_chat_template(
        processor,
        config,
        messages,
        num_images=num_images,
        **(template_kwargs or {}),
    )


def _encode_raw_completion(tokenizer, messages: list[dict[str, Any]]) -> tuple[str, list[int]]:
    """Tokenize a raw text completion with MLX-LM's prompt convention."""
    text_parts = []
    for message in messages:
        for part in message.get("content", ()):
            if isinstance(part, dict) and part.get("type") == "text":
                text_parts.append(str(part.get("text", "")))
    prompt = "\n".join(text_parts)
    encode = getattr(tokenizer, "encode", None)
    if not callable(encode):
        raise RuntimeError("the loaded MLX-LM tokenizer does not provide encode()")
    bos_token = getattr(tokenizer, "bos_token", None)
    add_special_tokens = bos_token is None or not prompt.startswith(bos_token)
    return prompt, list(encode(prompt, add_special_tokens=add_special_tokens))


def _phase_timings(result: Any, prompt_tokens: int, elapsed_ms: float) -> tuple[float, float]:
    generated = int(getattr(result, "generation_tokens", 0) or 0)
    prompt_tps = float(getattr(result, "prompt_tps", 0.0) or 0.0)
    generation_tps = float(getattr(result, "generation_tps", 0.0) or 0.0)
    prefill_ms = prompt_tokens * 1000.0 / prompt_tps if prompt_tps > 0 else elapsed_ms
    decode_ms = (
        generated * 1000.0 / generation_tps
        if generation_tps > 0
        else max(0.0, elapsed_ms - prefill_ms)
    )
    return prefill_ms, decode_ms


class MLXVLMAdapter:
    """Use mlx-vlm's public loader/generator for any complete VLM checkpoint.

    The adapter does not classify model families itself. mlx-vlm owns the
    architecture registry, weight mapping, processor, and family-specific
    image embedding path; MiniMLX owns transport validation and lifecycle.
    """

    name = "mlx-vlm-model"
    required_components = frozenset(
        {
            ComponentKind.TOKENIZER,
            ComponentKind.TEXT_WEIGHTS,
            ComponentKind.PROCESSOR,
            ComponentKind.VISION_ENCODER,
        }
    )

    _image_input = staticmethod(_image_input)

    def __init__(self) -> None:
        self.model: Any | None = None
        self.processor: Any | None = None
        self.tokenizer: Any | None = None
        self.descriptor: ModelDescriptor | None = None
        self._prompt_cache_states: dict[str, SessionPromptCacheState] = {}
        self._shared_prefix_cache: Any | None = None
        self._vlm_enabled = False

    @classmethod
    def can_load(cls, descriptor: ModelDescriptor) -> bool:
        # Route by declared modality; the resolver separately explains missing
        # checkpoint components instead of hiding the model as an unknown family.
        return bool(descriptor.metadata.get("has_vision"))

    def load(
        self, descriptor: ModelDescriptor, plan: ExecutionPlan | None = None
    ) -> "MLXVLMAdapter":
        if plan is not None and plan.backend_adapter not in {
            "mlx-vlm-runtime",
            "deepseek41-mlx-vlm-runtime",
        }:
            raise ValueError(f"MLXVLMAdapter cannot load backend {plan.backend_adapter!r}")
        try:
            from mlx_vlm.utils import load
        except ModuleNotFoundError as exc:
            raise RuntimeError("VLM inference requires mlx-vlm in MiniMLX's Python environment") from exc
        except ImportError as exc:
            raise RuntimeError("mlx-vlm could not access the Apple Metal device") from exc

        load_options: dict[str, Any] = {}
        if plan is not None and plan.backend_adapter == "deepseek41-mlx-vlm-runtime":
            load_options = {"lazy": True}
            if not getattr(self, "_minimlx_expert_paging_requested", False):
                # Only the explicit rollback path supplies an mlx-vlm
                # offload_index. The default DeepSeek route attaches the
                # MiniMLX pager after loading the original checkpoint lazily.
                load_options["expert_cache_gb"] = max(
                    0.0,
                    float(os.environ.get("MINIMLX_DEEPSEEK41_EXPERT_CACHE_GB", "8")),
                )
        load_path = descriptor.model_dir
        if descriptor.model_type.lower() == "qwen4_exp":
            model_root = Path(load_path).expanduser().resolve()
            nested_paged_root = model_root / ".minimlx-ssd"
            if (nested_paged_root / "offload_index.json").is_file():
                load_path = str(nested_paged_root)
        if descriptor.model_type.lower() == "qwen4_exp" and (
            Path(load_path) / "offload_index.json"
        ).is_file():
            # The Qwen4 vision comparator must use the same managed SSD view
            # as MiniMLX; loading the original 100+ GB checkpoint eagerly
            # defeats the paging path and can be killed by macOS. Keep this
            # legacy-only baseline bounded while loading resident weights.
            load_options = {
                "lazy": True,
                "expert_cache_gb": max(
                    0.0,
                    float(os.environ.get("MINIMLX_LEGACY_EXPERT_CACHE_GB", "4")),
                ),
            }
        try:
            self.model, self.processor = load(load_path, **load_options)
        except (ImportError, ModuleNotFoundError):
            raise
        except Exception as exc:
            raise RuntimeError(
                f"mlx-vlm could not load this checkpoint ({descriptor.model_type}/"
                f"{descriptor.architecture}): {exc}"
            ) from exc
        self.tokenizer = getattr(self.processor, "tokenizer", self.processor)
        self.descriptor = descriptor
        self._shared_prefix_cache = self._create_shared_prefix_cache(descriptor)
        self._vlm_enabled = True
        if (
            os.environ.get("MINIMLX_GDN_DECODE_CUSTOM_RECURRENCE") == "1"
            or os.environ.get("MINIMLX_GDN_DECODE_FUSED_QK_NORM") == "1"
        ):
            from minimlx_runtime.kernels.gdn_decode import install_gdn_decode_custom_recurrence

            if not install_gdn_decode_custom_recurrence(self.model):
                raise RuntimeError("GDN recurrence experiment could not install its dispatch hooks")
        return self

    def _create_shared_prefix_cache(self, descriptor: ModelDescriptor) -> Any | None:
        """Create MiniMLX's bounded cross-session cache when explicitly enabled."""
        if os.environ.get(
            "MINIMLX_ENABLE_PREFIX_APC",
            os.environ.get("MINIMLX_ENABLE_VLM_APC", "0"),
        ) != "1":
            return None
        memory_gb = max(
            0.0,
            float(
                os.environ.get(
                    "MINIMLX_PREFIX_APC_MEMORY_GB",
                    os.environ.get("MINIMLX_VLM_APC_MEMORY_GB", "1.0"),
                )
            ),
        )
        if memory_gb == 0:
            return None
        from minimlx_runtime.prompt_cache import PrefixCache

        if self.model is None or getattr(self.model, "language_model", None) is None:
            raise RuntimeError("cannot initialize shared prefix cache before model load")
        return PrefixCache(self.model.language_model, int(memory_gb * 1_000_000_000))

    def unload(self) -> None:
        self._prompt_cache_states.clear()
        if self._shared_prefix_cache is not None:
            self._shared_prefix_cache.clear()
            self._shared_prefix_cache = None
        self.tokenizer = None
        self.processor = None
        self.model = None
        self.descriptor = None
        self._vlm_enabled = False
        import sys

        mx = sys.modules.get("mlx.core")
        if mx is not None:
            mx.clear_cache()

    def clear_session(self, session_id: str) -> None:
        self._prompt_cache_states.pop(session_id, None)

    def vision_feature_cache_metrics(self) -> dict[str, int]:
        # Generic feature injection is intentionally delegated to each
        # mlx-vlm model implementation; no cross-family cache is assumed.
        return {}

    def inference_cache_metrics(self) -> dict[str, int]:
        """Expose MiniMLX prefix-cache counters."""
        if self._shared_prefix_cache is None:
            return {}
        hits, misses, stores, resident_bytes = self._shared_prefix_cache.stats()
        return {
            "prefix_cache_hits": int(hits),
            "prefix_cache_misses": int(misses),
            "prefix_cache_stores": int(stores),
            "prefix_cache_resident_bytes": int(resident_bytes),
        }

    @staticmethod
    def _hash_cache_value(digest, value: Any) -> bool:
        """Hash media tensors and metadata; return false for unknown objects."""
        if value is None:
            digest.update(b"none")
            return True
        if isinstance(value, dict):
            digest.update(b"dict")
            for key in sorted(value, key=str):
                digest.update(str(key).encode("utf-8"))
                if not MLXVLMAdapter._hash_cache_value(digest, value[key]):
                    return False
            return True
        if isinstance(value, (tuple, list)):
            digest.update(b"sequence")
            for item in value:
                if not MLXVLMAdapter._hash_cache_value(digest, item):
                    return False
            return True
        if isinstance(value, (str, int, float, bool)):
            digest.update(type(value).__name__.encode("ascii"))
            digest.update(str(value).encode("utf-8"))
            return True
        if isinstance(value, bytes):
            digest.update(b"bytes")
            digest.update(value)
            return True
        if hasattr(value, "shape") and hasattr(value, "dtype"):
            try:
                import numpy as np

                array = np.ascontiguousarray(value)
            except Exception:
                return False
            digest.update(str(array.shape).encode("ascii"))
            digest.update(array.dtype.str.encode("ascii"))
            digest.update(array.tobytes())
            return True
        return False

    def _media_semantic_key(self, pixel_values, extra, *, has_media: bool) -> str:
        digest = hashlib.sha256()
        digest.update(os.path.realpath(self.descriptor.model_dir).encode("utf-8"))
        media_fields = {
            key: value
            for key, value in extra.items()
            if any(
                marker in str(key).lower()
                for marker in (
                    "pixel", "image", "video", "audio", "grid", "frame", "crop", "patch"
                )
            )
        }
        hashable = self._hash_cache_value(digest, pixel_values)
        hashable = self._hash_cache_value(digest, media_fields) and hashable
        # Fail closed for media providers that do not return a hashable tensor
        # payload: separate calls must never reuse their cache by token IDs alone.
        if has_media and ((pixel_values is None and not media_fields) or not hashable):
            digest.update(uuid.uuid4().bytes)
        return digest.hexdigest()

    def _prompt_cache_state(self, session_id, semantic_key):
        if session_id is None:
            state = SessionPromptCacheState(self._shared_prefix_cache)
        else:
            state = self._prompt_cache_states.setdefault(
                session_id, SessionPromptCacheState(self._shared_prefix_cache)
            )
            # The cache can be enabled after the adapter has already created
            # session states, so refresh its shared backing on every request.
            state._shared_cache = self._shared_prefix_cache
        state.set_semantic_key(semantic_key)
        return state

    def _prepare(
        self,
        messages: list[dict],
        image_parts: list[Any],
        video_parts: list[Any] | None = None,
        chat_template_kwargs: dict[str, Any] | None = None,
    ):
        if self.model is None or self.processor is None:
            raise RuntimeError("vision-language model is not loaded")
        import numpy as np
        from mlx_vlm.utils import prepare_inputs, should_add_special_tokens

        images = [_image_input(part) for part in image_parts]
        videos, video_metadata, cleanup_paths = [], [], []
        try:
            for part in video_parts or ():
                video, metadata, cleanup = _video_input(part)
                if (
                    isinstance(video, np.ndarray)
                    and video.ndim == 4
                    and str(getattr(self.model.config, "model_type", "")).lower()
                    in {"gemma4", "gemma4_unified"}
                    and video.shape[-1] == 3
                ):
                    # Gemma4's legacy processor accepts video as T,C,H,W;
                    # MiniMLX's normalized media contract is T,H,W,C.
                    video = np.transpose(video, (0, 3, 1, 2))
                videos.append(video)
                if metadata is not None:
                    video_metadata.append(metadata)
                if cleanup is not None:
                    cleanup_paths.append(cleanup)
        except Exception:
            for path in cleanup_paths:
                Path(path).unlink(missing_ok=True)
            raise
        if video_metadata and len(video_metadata) != len(videos):
            for path in cleanup_paths:
                Path(path).unlink(missing_ok=True)
            raise ValueError("timestamped frame videos cannot be mixed with video-file references in one request")
        try:
            prompt = _apply_vlm_chat_template(
                self.processor,
                self.model.config,
                messages,
                len(images),
                video_parts,
                chat_template_kwargs,
            )
            inputs = prepare_inputs(
                self.processor,
                images=images or None,
                videos=videos or None,
                video_metadata=video_metadata or None,
                prompts=prompt,
                image_token_index=getattr(self.model.config, "image_token_index", None),
                add_special_tokens=should_add_special_tokens(
                    self.model.config.model_type, self.processor
                ),
            )
        finally:
            for path in cleanup_paths:
                Path(path).unlink(missing_ok=True)
        input_ids = inputs.pop("input_ids")
        pixel_values = inputs.pop("pixel_values", None)
        attention_mask = inputs.pop("attention_mask", None)
        return prompt, images, input_ids, pixel_values, attention_mask, inputs

    def _prepare_request(self, messages, image_parts, video_parts, chat_template_kwargs):
        """Call overrides that predate optional VLM media/template arguments."""
        import inspect

        try:
            parameters = inspect.signature(self._prepare).parameters
            accepts_kwargs = any(
                parameter.kind is inspect.Parameter.VAR_KEYWORD
                for parameter in parameters.values()
            )
        except (TypeError, ValueError):
            parameters, accepts_kwargs = {}, True
        optional = {}
        if accepts_kwargs or "video_parts" in parameters:
            optional["video_parts"] = video_parts
        if accepts_kwargs or "chat_template_kwargs" in parameters:
            optional["chat_template_kwargs"] = chat_template_kwargs
        return self._prepare(messages, image_parts, **optional)

    def _prepare_raw_text_request(self, messages):
        """Prepare raw text with the same tokenizer convention as MLX-LM."""
        if self.model is None or self.processor is None:
            raise RuntimeError("VLM model is not loaded")
        import mlx.core as mx

        prompt, token_ids = _encode_raw_completion(self.tokenizer, messages)
        input_ids = mx.array([token_ids])
        attention_mask = mx.ones_like(input_ids)
        return prompt, [], input_ids, None, attention_mask, {}

    def _multimodal_generation_extras(
        self, images: list[Any], extra: dict[str, Any]
    ) -> dict[str, Any]:
        """Backend/family hook for optional optimized multimodal state."""
        return extra

    @staticmethod
    def _generation_options(
        max_tokens: int,
        prefill_step_size: int,
        temperature: float,
        top_p: float,
        top_k: int,
        min_p: float,
        repetition_penalty: float,
        presence_penalty: float,
        frequency_penalty: float,
    ) -> dict[str, Any]:
        return {
            "max_tokens": max_tokens,
            "prefill_step_size": prefill_step_size,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "min_p": min_p,
            "repetition_penalty": None if repetition_penalty == 1.0 else repetition_penalty,
            "presence_penalty": None if presence_penalty == 0.0 else presence_penalty,
            "frequency_penalty": None if frequency_penalty == 0.0 else frequency_penalty,
            "verbose": False,
        }

    def generate_multimodal(
        self,
        messages: list[dict],
        image_parts: list[Any],
        max_tokens: int = 16,
        prefill_step_size: int = 2048,
        session_id: str | None = None,
        context_tokens: int | None = None,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 0,
        min_p: float = 0.0,
        repetition_penalty: float = 1.0,
        presence_penalty: float = 0.0,
        frequency_penalty: float = 0.0,
        max_context_tokens: int | None = None,
        video_parts: list[Any] | None = None,
        chat_template_kwargs: dict[str, Any] | None = None,
    ):
        if self.model is None or self.processor is None or not self._vlm_enabled:
            raise RuntimeError("vision-language model is not loaded")
        from mlx_vlm.generate import generate

        if os.environ.get("MINIMLX_RAW_COMPLETION") == "1" and not image_parts and not video_parts:
            prompt, images, input_ids, pixel_values, attention_mask, extra = (
                self._prepare_raw_text_request(messages)
            )
        else:
            prompt, images, input_ids, pixel_values, attention_mask, extra = self._prepare_request(
                messages, image_parts, video_parts, chat_template_kwargs
            )
        if context_tokens is not None:
            if images or video_parts:
                raise ValueError("fixed context_tokens is only supported for text-only VLM requests")
            if context_tokens <= 0 or input_ids.shape[-1] < context_tokens:
                raise ValueError("text prompt is shorter than the requested fixed context")
            input_ids = input_ids[..., :context_tokens]
            if attention_mask is not None:
                attention_mask = attention_mask[..., :context_tokens]
        if max_context_tokens is not None and not images and not video_parts:
            if max_context_tokens <= 0:
                raise ValueError("max_context_tokens must be positive")
            input_ids = input_ids[..., -max_context_tokens:]
            if attention_mask is not None:
                attention_mask = attention_mask[..., -max_context_tokens:]

        kwargs = self._generation_options(
            max_tokens,
            prefill_step_size,
            temperature,
            top_p,
            top_k,
            min_p,
            repetition_penalty,
            presence_penalty,
            frequency_penalty,
        )
        if os.environ.get("MINIMLX_IGNORE_EOS") == "1":
            # mlx-vlm owns EOS handling through tokenizer.stopping_criteria;
            # changing mlx-lm's tokenizer.eos_token_ids is not sufficient for
            # multimodal generation through this backend.
            kwargs["stopping_criteria"] = lambda _token: False
        kwargs.update(
            input_ids=input_ids,
            pixel_values=pixel_values,
            mask=attention_mask,
            **self._multimodal_generation_extras(images, extra),
        )
        semantic_key = self._media_semantic_key(
            pixel_values, extra, has_media=bool(images or video_parts)
        )
        if session_id is not None or self._shared_prefix_cache is not None:
            kwargs["prompt_cache_state"] = self._prompt_cache_state(
                session_id, semantic_key
            )

        started = time.perf_counter()
        result = generate(self.model, self.processor, prompt, image=images or None, **kwargs)
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        prompt_ids = input_ids.reshape(-1).tolist()
        prefill_ms, decode_ms = _phase_timings(result, len(prompt_ids), elapsed_ms)
        return (
            prompt_ids,
            list(getattr(result, "token_ids", None) or []),
            str(getattr(result, "text", "")),
            prefill_ms,
            decode_ms,
        )

    def stream_multimodal(
        self,
        messages: list[dict],
        image_parts: list[Any],
        max_tokens: int = 16,
        prefill_step_size: int = 2048,
        session_id: str | None = None,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 0,
        min_p: float = 0.0,
        repetition_penalty: float = 1.0,
        presence_penalty: float = 0.0,
        frequency_penalty: float = 0.0,
        video_parts: list[Any] | None = None,
        chat_template_kwargs: dict[str, Any] | None = None,
    ):
        if self.model is None or self.processor is None or not self._vlm_enabled:
            raise RuntimeError("vision-language model is not loaded")
        from mlx_vlm.generate import stream_generate

        if os.environ.get("MINIMLX_RAW_COMPLETION") == "1" and not image_parts and not video_parts:
            prompt, images, input_ids, pixel_values, attention_mask, extra = (
                self._prepare_raw_text_request(messages)
            )
        else:
            prompt, images, input_ids, pixel_values, attention_mask, extra = self._prepare_request(
                messages, image_parts, video_parts, chat_template_kwargs
            )
        kwargs = self._generation_options(
            max_tokens,
            prefill_step_size,
            temperature,
            top_p,
            top_k,
            min_p,
            repetition_penalty,
            presence_penalty,
            frequency_penalty,
        )
        if os.environ.get("MINIMLX_IGNORE_EOS") == "1":
            # Keep text-only VLM-backend benchmarks on the same fixed-length
            # decode protocol as the mlx-lm path.
            kwargs["stopping_criteria"] = lambda _token: False
        kwargs.update(
            input_ids=input_ids,
            pixel_values=pixel_values,
            mask=attention_mask,
            **self._multimodal_generation_extras(images, extra),
        )
        semantic_key = self._media_semantic_key(
            pixel_values, extra, has_media=bool(images or video_parts)
        )
        if session_id is not None or self._shared_prefix_cache is not None:
            kwargs["prompt_cache_state"] = self._prompt_cache_state(
                session_id, semantic_key
            )
        for result in stream_generate(
            self.model, self.processor, prompt, image=images or None, **kwargs
        ):
            text = str(getattr(result, "text", "") or "")
            token_ids = list(getattr(result, "token_ids", None) or [])
            if text or token_ids:
                yield {
                    "text": text,
                    "token_ids": token_ids,
                    "prompt_tokens": int(getattr(result, "prompt_tokens", 0) or 0),
                    "is_draft": bool(getattr(result, "is_draft", False)),
                }
