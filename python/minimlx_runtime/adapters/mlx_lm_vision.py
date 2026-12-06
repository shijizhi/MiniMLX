from __future__ import annotations

import io
import json
import hashlib
import os
import threading
import time
import importlib.metadata
from functools import lru_cache
from pathlib import Path
from typing import Any
from urllib.request import urlopen

from ..media import image_input
from ..mlx_lm_processor_registry import read_mlx_lm_processor_registry
from ..types import ExecutionPlan, ModelDescriptor
from .mlx_lm_standard import StandardTextAdapter, _visible_text


class _VisibleTextStreamFilter:
    """Filter Inkling's framing markers without delaying normal text tokens."""

    _START = "<|content_text|>"
    _ENDS = ("<|end_message|>", "<|content_model_end_sampling|>")

    def __init__(self, enabled: bool) -> None:
        self.enabled = enabled
        self.started = not enabled
        self.stopped = False
        self.pending = ""

    def feed(self, text: str, *, final: bool = False) -> str:
        if not self.enabled:
            return text
        if self.stopped:
            return ""
        self.pending += text
        if not self.started:
            marker_at = self.pending.find(self._START)
            if marker_at < 0:
                keep = len(self._START) - 1
                if final:
                    self.pending = ""
                elif len(self.pending) > keep:
                    self.pending = self.pending[-keep:]
                return ""
            self.pending = self.pending[marker_at + len(self._START):]
            self.started = True

        stop_positions = [
            position
            for marker in self._ENDS
            if (position := self.pending.find(marker)) >= 0
        ]
        if stop_positions:
            visible = self.pending[: min(stop_positions)]
            self.pending = ""
            self.stopped = True
            return visible
        if final:
            visible, self.pending = self.pending, ""
            return visible
        keep = max(map(len, self._ENDS)) - 1
        if len(self.pending) <= keep:
            return ""
        visible, self.pending = self.pending[:-keep], self.pending[-keep:]
        return visible


class MLXLMVisionAdapter(StandardTextAdapter):
    """Use MLX-LM's registered processor and embedding generation contract."""

    name = "mlx-lm-vision"

    @staticmethod
    @lru_cache(maxsize=1)
    def _upstream_processor_registry():
        """Read MLX-LM's own processor/loader registries without importing MLX."""
        return read_mlx_lm_processor_registry()

    @classmethod
    def _processor_package(cls, config: dict[str, Any]) -> str | None:
        processor_names, model_remapping, architecture_remapping = (
            cls._upstream_processor_registry()
        )
        if "processor_type" in config:
            package = str(config["processor_type"])
        else:
            model_type = str(config.get("model_type", ""))
            architectures = config.get("architectures") or ()
            if isinstance(architectures, str):
                architectures = (architectures,)
            package = next(
                (
                    architecture_remapping[(model_type, architecture)]
                    for architecture in architectures
                    if (model_type, architecture) in architecture_remapping
                ),
                model_remapping.get(model_type, model_type),
            )
        return package if package in processor_names else None

    def __init__(self) -> None:
        super().__init__()
        self.processor: Any | None = None
        self._vision_session_prefix_caches: dict[str, Any] = {}
        self._shared_prefix_cache: Any | None = None
        self._prefix_cache_lock = threading.RLock()

    @staticmethod
    def can_load(descriptor: ModelDescriptor) -> bool:
        try:
            config = json.loads(
                (Path(descriptor.model_dir) / "config.json").read_text()
            )
            processor_name = MLXLMVisionAdapter._processor_package(config)
        except (OSError, ValueError, KeyError, RuntimeError, importlib.metadata.PackageNotFoundError):
            return False
        return bool(
            processor_name
            and descriptor.metadata.get("has_vision")
            and descriptor.architecture.lower().endswith("forconditionalgeneration")
        )

    def load(
        self, descriptor: ModelDescriptor, plan: ExecutionPlan | None = None
    ) -> "MLXLMVisionAdapter":
        super().load(descriptor, plan)
        try:
            from mlx_lm.processors import load_processor

            config = json.loads((Path(descriptor.model_dir) / "config.json").read_text())
            self.processor = load_processor(config)
            if self.processor is None:
                raise RuntimeError(
                    f"MLX-LM has no image processor registered for {descriptor.model_type!r}"
                )
        except Exception:
            super().unload()
            raise
        return self

    def unload(self) -> None:
        self.processor = None
        with self._prefix_cache_lock:
            for cache in self._vision_session_prefix_caches.values():
                cache.clear()
            self._vision_session_prefix_caches.clear()
            if self._shared_prefix_cache is not None:
                self._shared_prefix_cache.clear()
            self._shared_prefix_cache = None
        super().unload()

    def clear_session(self, session_id: str) -> None:
        with self._prefix_cache_lock:
            cache = self._vision_session_prefix_caches.pop(session_id, None)
        if cache is not None:
            cache.clear()

    @staticmethod
    def _read_remote_image(uri: str) -> io.BytesIO:
        limit = max(1, int(os.environ.get("MINIMLX_MAX_IMAGE_BYTES", str(16 * 1024 * 1024))))
        with urlopen(uri, timeout=30) as response:
            raw = response.read(limit + 1)
        if len(raw) > limit:
            raise ValueError(f"image exceeds MINIMLX_MAX_IMAGE_BYTES ({limit})")
        return io.BytesIO(raw)

    def _load_processor_image(self, source):
        # MLX-LM intentionally exposes image loading as a module helper because
        # its Processor protocol does not require each processor to implement
        # a load_image method (Muse Spark is one such processor).
        from mlx_lm.processors import load_image

        return load_image(self.processor, source)

    def _prepare_image_request(
        self,
        messages: list[dict[str, Any]],
        image_parts: list[Any],
        context_tokens: int | None,
        max_context_tokens: int | None,
        video_parts: list[Any] | None,
        chat_template_kwargs: dict[str, Any] | None,
    ):
        if self.model is None or self.tokenizer is None or self.processor is None:
            raise RuntimeError("MLX-LM vision model is not loaded")
        if video_parts:
            raise NotImplementedError(
                "the selected MLX-LM processor currently accepts images, not video"
            )
        if not image_parts:
            raise ValueError("image generation requires at least one image")

        template_options = dict(chat_template_kwargs or {})
        template_options.pop("tokenize", None)
        template_options.pop("add_generation_prompt", None)
        prompt = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            **template_options,
        )
        import numpy as np

        images = []
        semantic_digest = hashlib.sha256()
        try:
            for part in image_parts:
                value = image_input(part)
                if isinstance(value, str) and value.startswith(("http://", "https://")):
                    value = self._read_remote_image(value)
                if isinstance(value, str):
                    image = self._load_processor_image(value)
                elif isinstance(value, io.BytesIO):
                    try:
                        image = self._load_processor_image(value)
                    finally:
                        value.close()
                else:
                    try:
                        with value.convert("RGB") as rgb_image:
                            image = np.asarray(rgb_image).copy()
                    finally:
                        close = getattr(value, "close", None)
                        if callable(close):
                            close()
                images.append(image)

            semantic_digest.update(str(self.descriptor.model_dir).encode())
            for image in images:
                pixels = np.asarray(image)
                semantic_digest.update(str(pixels.shape).encode())
                semantic_digest.update(str(pixels.dtype).encode())
                semantic_digest.update(pixels.tobytes())
            prompt, media_inputs = self.processor(prompt, images=images)
        finally:
            # Some MLX-LM processors return arrays backed by eagerly decoded
            # pixels, so release the source PIL handles as soon as preprocessing
            # has completed. NumPy inputs have no close method.
            for image in images:
                close = getattr(image, "close", None)
                if callable(close):
                    close()
        prompt_tokens = list(self.tokenizer.encode(prompt, add_special_tokens=False))
        import mlx.core as mx

        input_embeddings = self.model.embed_inputs(mx.array(prompt_tokens), **media_inputs)
        mx.eval(input_embeddings)
        for limit in (context_tokens, max_context_tokens):
            if limit is not None:
                if limit <= 0:
                    raise ValueError("context limits must be positive")
                prompt_tokens = prompt_tokens[-limit:]
                input_embeddings = input_embeddings[-limit:]
        align_positions = getattr(self.model, "set_multimodal_prompt_tokens", None)
        if callable(align_positions):
            align_positions(prompt_tokens)
        return prompt_tokens, input_embeddings, semantic_digest.hexdigest()

    @staticmethod
    def _sampling_options(
        *, temperature, top_p, top_k, min_p,
        repetition_penalty, presence_penalty, frequency_penalty,
    ) -> dict[str, Any]:
        options: dict[str, Any] = {}
        if (
            temperature != 0.0
            or min_p != 0.0
            or repetition_penalty != 1.0
            or presence_penalty != 0.0
            or frequency_penalty != 0.0
        ):
            from mlx_lm.sample_utils import make_logits_processors, make_sampler

            options["sampler"] = make_sampler(
                temp=temperature, top_p=top_p, top_k=top_k, min_p=min_p
            )
            processors = make_logits_processors(
                repetition_penalty=(repetition_penalty if repetition_penalty != 1.0 else None),
                presence_penalty=(presence_penalty if presence_penalty != 0.0 else None),
                frequency_penalty=(frequency_penalty if frequency_penalty != 0.0 else None),
            )
            if processors:
                options["logits_processors"] = processors
        return options

    def _prefix_cache_for_request(self, session_id: str | None):
        from ..prompt_cache import PrefixCache

        apc_enabled = os.environ.get(
            "MINIMLX_ENABLE_PREFIX_APC",
            os.environ.get("MINIMLX_ENABLE_VLM_APC", "0"),
        ) == "1"
        if apc_enabled:
            memory_gb = max(
                0.0,
                float(
                    os.environ.get(
                        "MINIMLX_PREFIX_APC_MEMORY_GB",
                        os.environ.get("MINIMLX_VLM_APC_MEMORY_GB", "1.0"),
                    )
                ),
            )
            max_bytes = int(memory_gb * 1_000_000_000)
        else:
            if session_id is None:
                return None
            max_bytes = max(
                0,
                int(os.environ.get("MINIMLX_PREFIX_CACHE_MAX_BYTES", str(4 * 1024**3))),
            )
        if max_bytes == 0:
            return None
        with self._prefix_cache_lock:
            if apc_enabled:
                if self._shared_prefix_cache is None:
                    self._shared_prefix_cache = PrefixCache(self.model, max_bytes)
                return self._shared_prefix_cache
            cache = self._vision_session_prefix_caches.get(session_id)
            if cache is None:
                cache = PrefixCache(self.model, max_bytes)
                self._vision_session_prefix_caches[session_id] = cache
            return cache

    def _prefix_generation_state(
        self, session_id, prompt_tokens, input_embeddings, semantic_key
    ):
        """Return an isolated MLX-LM cache and the uncached prompt suffix."""
        prefix_cache = self._prefix_cache_for_request(session_id)
        prompt_cache = None
        generation_prompt = prompt_tokens
        generation_embeddings = input_embeddings
        if prefix_cache is not None:
            hit = prefix_cache.lookup(prompt_tokens, semantic_key=semantic_key)
            if hit is not None:
                cached_prefix_len, prompt_cache = hit
                generation_prompt = prompt_tokens[cached_prefix_len:]
                generation_embeddings = input_embeddings[cached_prefix_len:]
            if prompt_cache is None:
                from ..prompt_cache import make_model_cache

                prompt_cache = make_model_cache(self.model)

        cache_snapshot_taken = False

        def on_prompt_progress(processed: int, total: int) -> None:
            nonlocal cache_snapshot_taken
            if (
                prefix_cache is not None
                and prompt_cache is not None
                and not cache_snapshot_taken
                and processed == total
            ):
                prefix_cache.put(
                    prompt_tokens, prompt_cache, semantic_key=semantic_key
                )
                cache_snapshot_taken = True

        return (
            generation_prompt,
            generation_embeddings,
            prompt_cache,
            on_prompt_progress,
        )

    def generate_multimodal(
        self,
        messages: list[dict[str, Any]],
        image_parts: list[Any],
        max_tokens: int = 16,
        prefill_step_size: int = 2048,
        session_id: str | None = None,
        context_tokens: int | None = None,
        *,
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
        prompt_tokens, input_embeddings, semantic_key = self._prepare_image_request(
            messages,
            image_parts,
            context_tokens,
            max_context_tokens,
            video_parts,
            chat_template_kwargs,
        )
        (
            generation_prompt,
            generation_embeddings,
            prompt_cache,
            on_prompt_progress,
        ) = self._prefix_generation_state(
            session_id, prompt_tokens, input_embeddings, semantic_key
        )

        generation_kwargs: dict[str, Any] = {
            "max_tokens": max_tokens,
            "prefill_step_size": prefill_step_size,
            "input_embeddings": generation_embeddings,
        }
        if getattr(self, "requires_full_multimodal_prefill", False):
            generation_kwargs["prefill_step_size"] = max(
                prefill_step_size, len(generation_prompt)
            )
        if prompt_cache is not None:
            generation_kwargs["prompt_cache"] = prompt_cache
            generation_kwargs["prompt_progress_callback"] = on_prompt_progress
        if (
            temperature != 0.0
            or min_p != 0.0
            or repetition_penalty != 1.0
            or presence_penalty != 0.0
            or frequency_penalty != 0.0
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

        from mlx_lm import stream_generate

        started = time.perf_counter()
        text_parts: list[str] = []
        generated: list[int] = []
        prefill_ms = decode_ms = 0.0
        for response in stream_generate(
            self.model, self.tokenizer, generation_prompt, **generation_kwargs
        ):
            text_parts.append(response.text)
            generated.append(int(response.token))
            prompt_tps = float(response.prompt_tps or 0.0)
            if prompt_tps > 0:
                prefill_ms = float(response.prompt_tokens) * 1000.0 / prompt_tps
            generation_tps = float(response.generation_tps or 0.0)
            if generation_tps > 0:
                decode_ms = len(generated) * 1000.0 / generation_tps
        if not decode_ms:
            decode_ms = max(0.0, (time.perf_counter() - started) * 1000.0 - prefill_ms)
        return (
            prompt_tokens,
            generated,
            _visible_text("".join(text_parts), self.descriptor),
            prefill_ms,
            decode_ms,
        )

    def stream_multimodal(
        self,
        messages: list[dict[str, Any]],
        image_parts: list[Any],
        max_tokens: int = 16,
        prefill_step_size: int = 2048,
        session_id: str | None = None,
        *,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 0,
        min_p: float = 0.0,
        repetition_penalty: float = 1.0,
        presence_penalty: float = 0.0,
        frequency_penalty: float = 0.0,
        context_tokens: int | None = None,
        max_context_tokens: int | None = None,
        video_parts: list[Any] | None = None,
        chat_template_kwargs: dict[str, Any] | None = None,
    ):
        """Stream MLX-LM processor embeddings through the loaded text target."""
        prompt_tokens, input_embeddings, semantic_key = self._prepare_image_request(
            messages,
            image_parts,
            context_tokens,
            max_context_tokens,
            video_parts,
            chat_template_kwargs,
        )
        (
            generation_prompt,
            generation_embeddings,
            prompt_cache,
            on_prompt_progress,
        ) = self._prefix_generation_state(
            session_id, prompt_tokens, input_embeddings, semantic_key
        )

        generation_kwargs: dict[str, Any] = {
            "max_tokens": max_tokens,
            "prefill_step_size": prefill_step_size,
            "input_embeddings": generation_embeddings,
        }
        if getattr(self, "requires_full_multimodal_prefill", False):
            generation_kwargs["prefill_step_size"] = max(
                prefill_step_size, len(generation_prompt)
            )
        if prompt_cache is not None:
            generation_kwargs["prompt_cache"] = prompt_cache
            generation_kwargs["prompt_progress_callback"] = on_prompt_progress
        generation_kwargs.update(
            self._sampling_options(
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                min_p=min_p,
                repetition_penalty=repetition_penalty,
                presence_penalty=presence_penalty,
                frequency_penalty=frequency_penalty,
            )
        )
        from mlx_lm import stream_generate

        text_filter = _VisibleTextStreamFilter(
            self.descriptor is not None
            and self.descriptor.model_type.lower() == "inkling2_loop"
        )
        for response in stream_generate(
            self.model, self.tokenizer, generation_prompt, **generation_kwargs
        ):
            token_ids = (
                [int(token) for token in response.tokens]
                if hasattr(response, "tokens")
                else [int(response.token)]
            )
            text = text_filter.feed(str(response.text or ""))
            yield {"text": text, "token_ids": token_ids}
        trailing_text = text_filter.feed("", final=True)
        if trailing_text:
            yield {"text": trailing_text, "token_ids": []}
