from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from queue import Queue
from threading import Thread
from typing import Any

from ..media import (
    decode_video_frames as _decode_video_frames,
    image_input as _image_input,
    video_input as _video_input,
)


@dataclass(frozen=True)
class PreparedVisionInputs:
    """Backend-neutral boundary before multimodal prefill/feature injection."""

    prompt: str
    input_ids: Any
    pixel_values: Any | None
    attention_mask: Any | None
    extra: dict[str, Any]


class Qwen35VisionBackend:
    """Isolated Qwen3.5 media preparation layered over the active host adapter."""

    _image_input = staticmethod(_image_input)

    def __init__(self, host: Any) -> None:
        object.__setattr__(self, "host", host)
        object.__setattr__(self, "_minimlx_image_processor", None)
        object.__setattr__(self, "_minimlx_vision_tower", None)
        object.__setattr__(self, "_minimlx_position_target", None)

    def _load_image_processor(self):
        from .qwen35_processor import load_qwen35_image_processor

        return load_qwen35_image_processor(self.descriptor.model_dir, self.tokenizer)

    def _load_vision_tower(self, model_dir, vision_config):
        from ..qwen35_vision import load_qwen35_vision_tower

        return load_qwen35_vision_tower(model_dir, vision_config)

    def _image_position_helpers(self):
        from ..qwen35_mrope import qwen35_image_context_window, qwen35_mrope_positions

        return qwen35_image_context_window, qwen35_mrope_positions

    def _install_position_target(self):
        from ..qwen35_mrope_runtime import install_qwen35_position_aware_target

        return install_qwen35_position_aware_target(self.model)

    def _uninstall_position_target(self, target):
        from ..qwen35_mrope_runtime import uninstall_qwen35_position_aware_target

        uninstall_qwen35_position_aware_target(self.model, target)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.host, name)

    def _multimodal_context(
        self,
        prompt,
        image_parts,
        video_parts=None,
        chat_template_kwargs=None,
        *,
        cache_prefix=False,
    ):
        images = [self._image_input(part) for part in image_parts]
        videos, video_metadata, cleanup_paths = [], [], []
        try:
            for part in video_parts or ():
                video, metadata, cleanup = _video_input(part)
                videos.append(video)
                if getattr(self.host, "_minimlx_vision_active", False):
                    video_metadata.append(metadata)
                elif metadata is not None:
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
        if any(item is None for item in video_metadata) and any(
            item is not None for item in video_metadata
        ):
            for path in cleanup_paths:
                Path(path).unlink(missing_ok=True)
            raise ValueError("timestamped frame videos cannot be mixed with video-file references in one request")

        if images and not videos:
            try:
                image_processor = self._minimlx_image_processor
                if image_processor is None:
                    image_processor = self._load_image_processor()
                    object.__setattr__(self, "_minimlx_image_processor", image_processor)
                template_options = dict(chat_template_kwargs or {})
                template_options.pop("tokenize", None)
                template_options.pop("add_generation_prompt", None)
                # mlx-vlm's template helper defaults Qwen's optional thinking
                # mode off when the template supports it. Preserve that
                # behavior on the MLX-LM processor path while allowing an
                # explicit request override.
                template_options.setdefault("enable_thinking", False)
                # mlx-vlm's Qwen3-VL-family template places image markers
                # before the message text, regardless of where an image part
                # appeared in the incoming content list. Match that ordering
                # before handing the structured message to the HF processor;
                # otherwise prompt IDs, text embeddings, MRoPE positions and
                # target logits all diverge from the previous provider.
                template_messages = []
                for message in prompt:
                    content = message.get("content")
                    if isinstance(content, list):
                        image_items = [
                            item
                            for item in content
                            if isinstance(item, dict) and item.get("type") == "image"
                        ]
                        if image_items:
                            content = image_items + [
                                item
                                for item in content
                                if not (
                                    isinstance(item, dict)
                                    and item.get("type") == "image"
                                )
                            ]
                            message = {**message, "content": content}
                    template_messages.append(message)
                prompt = image_processor.apply_chat_template(
                    template_messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    **template_options,
                )
                cache_key = self._vision_input_cache_key(prompt, image_parts)
                prepared = self._vision_input_cache.get(cache_key)
                if prepared is None:
                    import mlx.core as mx

                    output = image_processor(
                        text=prompt, images=images, return_tensors="np"
                    )
                    extra = {"image_grid_thw": mx.array(output["image_grid_thw"])}
                    if cache_prefix:
                        extra["cacheable_prefix_len"] = self._image_cacheable_prefix_len(
                            image_processor,
                            template_messages,
                            images,
                            template_options,
                            output["input_ids"],
                        )
                    prepared = PreparedVisionInputs(
                        prompt=prompt,
                        input_ids=mx.array(output["input_ids"]),
                        pixel_values=mx.array(output["pixel_values"]),
                        attention_mask=mx.array(output["attention_mask"])
                        if "attention_mask" in output
                        else None,
                        extra=extra,
                    )
                    self._vision_input_cache.put(cache_key, prepared)
                elif cache_prefix and "cacheable_prefix_len" not in prepared.extra:
                    prepared.extra["cacheable_prefix_len"] = (
                        self._image_cacheable_prefix_len(
                            image_processor,
                            template_messages,
                            images,
                            template_options,
                            prepared.input_ids.tolist(),
                        )
                    )
            except (AttributeError, KeyError, TypeError, ValueError) as exc:
                raise RuntimeError(
                    "the Transformers Qwen3-VL image processor could not prepare this request"
                ) from exc
            except Exception:
                for path in cleanup_paths:
                    Path(path).unlink(missing_ok=True)
                raise
            finally:
                for path in cleanup_paths:
                    Path(path).unlink(missing_ok=True)

            cached_image_features = (
                self._optimization_overlay._qwen_cached_image_features(prepared, images)
                if self._optimization_overlay is not None
                else None
            )
            generation_extra = dict(prepared.extra)
            if cached_image_features is not None:
                generation_extra["cached_image_features"] = cached_image_features
            return prompt, images, prepared, generation_extra

        if videos and getattr(self.host, "_minimlx_vision_active", False):
            if images:
                for path in cleanup_paths:
                    Path(path).unlink(missing_ok=True)
                raise NotImplementedError(
                    "Qwen3.5 image and video inputs cannot be mixed in one request yet"
                )
            try:
                prepared = self._prepare_minimlx_video_inputs(
                    prompt,
                    videos,
                    video_metadata,
                    chat_template_kwargs,
                    cache_prefix=cache_prefix,
                )
                return prepared.prompt, images, prepared, dict(prepared.extra)
            finally:
                for path in cleanup_paths:
                    Path(path).unlink(missing_ok=True)

        for path in cleanup_paths:
            Path(path).unlink(missing_ok=True)
        raise RuntimeError(
            "Qwen3.5 media requests require the MiniMLX/MLX-LM vision backend"
        )

    @staticmethod
    def _image_cacheable_prefix_len(
        image_processor, template_messages, images, template_options, full_input_ids
    ) -> int:
        """Find the exact processor-token prefix before the generation header."""
        try:
            import numpy as np

            prefix_prompt = image_processor.apply_chat_template(
                template_messages,
                tokenize=False,
                add_generation_prompt=False,
                **template_options,
            )
            prefix_output = image_processor(
                text=prefix_prompt, images=images, return_tensors="np"
            )
            full_ids = np.asarray(full_input_ids).reshape(-1).tolist()
            prefix_ids = np.asarray(prefix_output["input_ids"]).reshape(-1).tolist()
            if len(prefix_ids) < len(full_ids) and full_ids[: len(prefix_ids)] == prefix_ids:
                return len(prefix_ids)
        except (AttributeError, KeyError, TypeError, ValueError):
            pass
        return 0

    def vision_cache_stats(self) -> tuple[int, int, int, int]:
        """Return (hits, misses, stores, bytes) for prepared vision inputs."""
        return self._vision_input_cache.stats()

    def vision_feature_cache_metrics(self) -> dict[str, int]:
        if self._optimization_overlay is None:
            return {"hits": 0, "misses": 0, "stores": 0, "entries": 0}
        return self._optimization_overlay.vision_feature_cache_metrics()

    def prepare_mlx_image_embeddings(
        self,
        prepared: PreparedVisionInputs,
        images: list[Any] | None = None,
        *,
        context_tokens: int | None = None,
        max_context_tokens: int | None = None,
    ):
        """Prepare image embeddings for MLX-LM without invoking mlx-vlm.

        This is the default Qwen3.5 media route. Headless contract tests do not
        establish Metal-level numerical equivalence with the former provider.
        """
        if prepared.pixel_values is None:
            raise ValueError("an image request must include pixel_values")
        model_dir = Path(self.descriptor.model_dir).expanduser().resolve()
        config = json.loads((model_dir / "config.json").read_text())
        vision_config = config["vision_config"]

        tower = self._minimlx_vision_tower
        if tower is None:
            tower = self._load_vision_tower(model_dir, vision_config)
            object.__setattr__(self, "_minimlx_vision_tower", tower)

        qwen35_image_context_window, qwen35_mrope_positions = (
            self._image_position_helpers()
        )

        target = self._minimlx_position_target
        if target is None:
            target = self._install_position_target()
            object.__setattr__(self, "_minimlx_position_target", target)

        input_ids = prepared.input_ids
        image_grid = prepared.extra.get("image_grid_thw")
        video_grid = prepared.extra.get("video_grid_thw")
        if image_grid is not None and video_grid is not None:
            raise NotImplementedError("mixed Qwen3.5 image/video embedding injection is not implemented")
        is_video = video_grid is not None
        grid = video_grid if is_video else image_grid
        if grid is None:
            raise ValueError("Qwen3.5 visual inputs are missing image_grid_thw/video_grid_thw")
        grid_rows = grid.tolist()
        grid_rows = [tuple(int(value) for value in row) for row in grid_rows]
        limits = [value for value in (context_tokens, max_context_tokens) if value is not None]
        for limit in limits:
            if int(limit) <= 0:
                raise ValueError("context limits must be positive")
        limit = min(map(int, limits)) if limits else None
        token_ids = [int(token) for token in input_ids.reshape(-1).tolist()]
        if is_video:
            if limit is not None and len(token_ids) > limit:
                raise ValueError(
                    "Qwen3.5 video prompts cannot be truncated safely yet; increase the context limit"
                )
            truncation_start, retained_grids = 0, []
            video_grids = grid_rows
        else:
            truncation_start, retained_grids = qwen35_image_context_window(
                token_ids,
                grid_rows,
                limit=limit,
                image_token_id=int(config["image_token_id"]),
                vision_start_token_id=int(config["vision_start_token_id"]),
                spatial_merge_size=int(vision_config["spatial_merge_size"]),
            )
            video_grids = []
        cached_features = None
        feature_cache = getattr(self.host, "_vision_feature_cache", None)
        if not is_video and feature_cache is not None and images:
            cached_features = feature_cache.get(images)
        if cached_features is None:
            import mlx.core as mx

            dtype = tower.patch_embed.proj.weight.dtype
            cached_features, _ = tower(prepared.pixel_values.astype(dtype), grid)
            mx.eval(cached_features)
            if not is_video and feature_cache is not None and images:
                feature_cache.put(images, cached_features)

        embeddings = target.embed_tokens(input_ids)
        visual_token_id = int(config["video_token_id"] if is_video else config["image_token_id"])
        image_mask = input_ids == visual_token_id
        token_count = int(image_mask.sum().item())
        if token_count != int(cached_features.shape[0]):
            raise ValueError(
                "Qwen3.5 visual patch count mismatch: "
                f"processor emitted {token_count} visual tokens, "
                f"vision tower produced {cached_features.shape[0]} features"
            )
        import numpy as np
        import mlx.core as mx

        expanded_mask = mx.broadcast_to(image_mask[..., None], embeddings.shape)
        flat_embeddings = mx.flatten(embeddings)
        flat_features = mx.flatten(cached_features)
        flat_positions = mx.array(
            np.where(expanded_mask.flatten())[0], dtype=mx.uint32
        )
        flat_embeddings[flat_positions] = flat_features
        embeddings = mx.reshape(flat_embeddings, embeddings.shape)
        input_ids = input_ids[:, truncation_start:]
        embeddings = embeddings[:, truncation_start:, :]
        position_ids, rope_deltas = qwen35_mrope_positions(
            [token_ids[truncation_start:]],
            image_grid_thw=retained_grids,
            video_grid_thw=video_grids,
            image_token_id=int(config["image_token_id"]),
            video_token_id=int(config["video_token_id"]),
            vision_start_token_id=int(config["vision_start_token_id"]),
            spatial_merge_size=int(vision_config["spatial_merge_size"]),
        )
        position_ids = mx.array(position_ids)
        rope_deltas = mx.array(rope_deltas)
        target.set_multimodal_positions(position_ids, rope_deltas)
        return input_ids, embeddings, position_ids, rope_deltas

    def stream_mlx_image_request(
        self,
        messages,
        image_parts,
        max_tokens: int,
        prefill_step_size: int,
        session_id: str | None = None,
        *,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 0,
        min_p: float = 0.0,
        repetition_penalty: float = 1.0,
        presence_penalty: float = 0.0,
        frequency_penalty: float = 0.0,
        chat_template_kwargs=None,
        video_parts=None,
        context_tokens: int | None = None,
        max_context_tokens: int | None = None,
    ):
        """Stream an image request through the MLX-LM text target."""
        if not image_parts and not video_parts:
            formatted = self.host.format_messages(
                messages, chat_template_kwargs=chat_template_kwargs
            )
            for chunk in self.host.stream_generate(
                formatted or "",
                max_tokens,
                context_tokens,
                prefill_step_size,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                min_p=min_p,
                repetition_penalty=repetition_penalty,
                presence_penalty=presence_penalty,
                frequency_penalty=frequency_penalty,
                max_context_tokens=max_context_tokens,
            ):
                if chunk.get("event") == "delta":
                    yield {
                        "event": "delta",
                        "text": chunk.get("delta", ""),
                        "token_ids": chunk.get("token_ids", []),
                    }
            return
        prompt, images, prepared, _ = self._multimodal_context(
            messages, image_parts, video_parts=video_parts,
            chat_template_kwargs=chat_template_kwargs,
            cache_prefix=self._prefix_cache_requested(session_id),
        )
        if not images and not video_parts:
            raise ValueError("the MLX-LM multimodal path requires an image or video")
        original_eos_ids = None
        eos_ids_overridden = False
        try:
            if self._dflash_enabled:
                raise NotImplementedError(
                    "streaming Qwen3.5 image requests with DFlash are not supported yet"
                )
            if self._mtp_enabled and (
                temperature != 0.0
                or top_p != 1.0
                or top_k != 0
                or min_p != 0.0
                or repetition_penalty != 1.0
                or presence_penalty != 0.0
                or frequency_penalty != 0.0
            ):
                raise NotImplementedError(
                    "Qwen3.5 image MTP currently supports greedy decoding only"
                )
            input_ids, input_embeddings, positions, rope_deltas = self.prepare_mlx_image_embeddings(
                prepared,
                images,
                context_tokens=context_tokens,
                max_context_tokens=max_context_tokens,
            )
            prompt_tokens = [int(token) for token in input_ids.reshape(-1).tolist()]
            prefix_cache = None
            prompt_cache = None
            generation_prompt = prompt_tokens
            semantic_key = None
            cached_prefix_len = 0
            cache_target_len = 0
            if not self._mtp_enabled:
                semantic_key = self._multimodal_prompt_cache_key(
                    image_parts, video_parts or ()
                )
                prefix_cache = self._session_prefix_cache(session_id, semantic_key)
                cache_target_len = min(
                    len(prompt_tokens),
                    int(prepared.extra.get("cacheable_prefix_len", 0)),
                )
                if int(prepared.input_ids.shape[1]) != len(prompt_tokens):
                    # Context truncation changes the position space. Until the
                    # truncated prefix boundary is computed explicitly, fail
                    # closed instead of storing a snapshot under the wrong IDs.
                    cache_target_len = 0
                if prefix_cache is not None:
                    hit = prefix_cache.lookup(prompt_tokens, semantic_key=semantic_key)
                    if hit is not None:
                        cached_prefix_len, prompt_cache = hit
                        generation_prompt = prompt_tokens[cached_prefix_len:]
                        input_embeddings = input_embeddings[:, cached_prefix_len:, :]
                        positions = positions[:, :, cached_prefix_len:]
                        self._minimlx_position_target.set_multimodal_positions(
                            positions, rope_deltas
                        )
                if prefix_cache is not None and prompt_cache is None:
                    prompt_cache = self.model.make_cache()

            generation_prefill_step_size = prefill_step_size
            cache_after_processed = 0
            if prefix_cache is not None and cache_target_len > cached_prefix_len:
                cache_tokens_needed = cache_target_len - cached_prefix_len
                requested_step = max(1, int(prefill_step_size))
                if cache_tokens_needed <= requested_step:
                    generation_prefill_step_size = cache_tokens_needed
                    cache_after_processed = cache_tokens_needed
                else:
                    generation_prefill_step_size = requested_step
                    cache_after_processed = (
                        cache_tokens_needed // requested_step
                    ) * requested_step

            cache_snapshot_taken = False

            def on_prompt_progress(processed: int, total: int) -> None:
                nonlocal cache_snapshot_taken
                if (
                    prefix_cache is not None
                    and prompt_cache is not None
                    and not cache_snapshot_taken
                    and cache_after_processed > 0
                    and processed == cache_after_processed
                ):
                    prefix_cache.put(
                        prompt_tokens[: cached_prefix_len + processed],
                        prompt_cache,
                        semantic_key=semantic_key,
                    )
                    cache_snapshot_taken = True

            yield {
                "event": "metadata",
                "prompt_token_ids": prompt_tokens,
            }
            if self._mtp_enabled:
                stream_mtp = getattr(self.host, "stream_greedy", None)
                if callable(stream_mtp):
                    # Qwen4 MTP owns a native event generator. Consume it on
                    # this request thread: its SSD expert pager materializes
                    # MLX router indices, and MLX arrays cannot be evaluated
                    # from a different thread than the stream that produced
                    # them. The generic callback-based MTP API below still
                    # needs its worker bridge.
                    original_eos = None
                    eos_was_overridden = False
                    if os.environ.get("MINIMLX_IGNORE_EOS") == "1":
                        original_eos = getattr(self.tokenizer, "eos_token_ids", None)
                        self.tokenizer.eos_token_ids = set()
                        eos_was_overridden = True
                    try:
                        for event in stream_mtp(
                            prompt_tokens,
                            max_tokens,
                            prefill_step_size,
                            input_embeddings=input_embeddings,
                        ):
                            if event["event"] == "delta":
                                yield {
                                    "event": "delta",
                                    "text": str(event.get("delta") or ""),
                                    "token_ids": list(event.get("token_ids") or []),
                                }
                            else:
                                yield {"event": "done", "result": event}
                        return
                    finally:
                        if eos_was_overridden:
                            self.tokenizer.eos_token_ids = original_eos

                events: Queue = Queue()

                def on_token(text, token_ids):
                    events.put(("delta", str(text or ""), list(token_ids or [])))

                def run_mtp():
                    original_eos = None
                    eos_was_overridden = False
                    if os.environ.get("MINIMLX_IGNORE_EOS") == "1":
                        original_eos = getattr(self.tokenizer, "eos_token_ids", None)
                        self.tokenizer.eos_token_ids = set()
                        eos_was_overridden = True
                    try:
                        result = self.host.generate_greedy(
                            prompt_tokens,
                            max_tokens,
                            prefill_step_size,
                            on_token=on_token,
                            input_embeddings=input_embeddings,
                        )
                        events.put(("done", result))
                    except BaseException as exc:
                        events.put(("error", exc))
                    finally:
                        if eos_was_overridden:
                            self.tokenizer.eos_token_ids = original_eos

                worker = Thread(
                    target=run_mtp,
                    name="minimlx-qwen35-image-mtp",
                    daemon=True,
                )
                worker.start()
                terminal_seen = False
                try:
                    while True:
                        event = events.get()
                        if event[0] == "delta":
                            yield {
                                "event": "delta",
                                "text": event[1],
                                "token_ids": event[2],
                            }
                        elif event[0] == "done":
                            terminal_seen = True
                            yield {"event": "done", "result": event[1]}
                            break
                        else:
                            terminal_seen = True
                            raise event[1]
                finally:
                    if not terminal_seen:
                        while True:
                            event = events.get()
                            if event[0] in {"done", "error"}:
                                break
                    worker.join()
                return
            from mlx_lm import stream_generate
            from mlx_lm.sample_utils import make_logits_processors, make_sampler

            generation_kwargs: dict[str, Any] = {
                "max_tokens": max_tokens,
                "prefill_step_size": generation_prefill_step_size,
                "input_embeddings": input_embeddings[0],
                "sampler": make_sampler(
                    temp=temperature, top_p=top_p, top_k=top_k, min_p=min_p
                ),
            }
            processors = make_logits_processors(
                repetition_penalty=(repetition_penalty if repetition_penalty != 1.0 else None),
                presence_penalty=(presence_penalty if presence_penalty != 0.0 else None),
                frequency_penalty=(frequency_penalty if frequency_penalty != 0.0 else None),
            )
            if processors:
                generation_kwargs["logits_processors"] = processors
            if prompt_cache is not None:
                generation_kwargs["prompt_cache"] = prompt_cache
                generation_kwargs["prompt_progress_callback"] = on_prompt_progress
            if os.environ.get("MINIMLX_IGNORE_EOS") == "1":
                original_eos_ids = getattr(self.tokenizer, "eos_token_ids", None)
                self.tokenizer.eos_token_ids = set()
                eos_ids_overridden = True
            for response in stream_generate(
                self.model, self.tokenizer, generation_prompt, **generation_kwargs
            ):
                tokens = (
                    [int(token) for token in response.tokens]
                    if hasattr(response, "tokens")
                    else [int(response.token)]
                )
                yield {
                    "event": "delta",
                    "text": str(response.text or ""),
                    "token_ids": tokens,
                    "prompt_tokens": int(response.prompt_tokens or 0),
                    "prompt_tps": float(response.prompt_tps or 0.0),
                    "generation_tps": float(response.generation_tps or 0.0),
                }
        finally:
            if eos_ids_overridden:
                self.tokenizer.eos_token_ids = original_eos_ids
            target = self._minimlx_position_target
            if target is not None:
                self._uninstall_position_target(target)
                object.__setattr__(self, "_minimlx_position_target", None)

    def _session_prefix_cache(self, session_id, semantic_key):
        if semantic_key is None:
            return None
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
            if max_bytes == 0:
                return None
            cache = getattr(self.host, "_shared_prefix_cache", None)
            if cache is None or cache.max_bytes != max_bytes:
                if cache is not None:
                    cache.clear()
                cache = PrefixCache(self.model, max_bytes)
                setattr(self.host, "_shared_prefix_cache", cache)
            return cache

        if session_id is None:
            return None
        configured = getattr(self.host, "_prefix_cache", None)
        max_bytes = (
            configured.max_bytes
            if configured is not None
            else int(os.environ.get("MINIMLX_PREFIX_CACHE_MAX_BYTES", str(4 * 1024**3)))
        )
        session_caches = getattr(self.host, "_session_prefix_caches", None)
        if session_caches is None:
            session_caches = {}
            setattr(self.host, "_session_prefix_caches", session_caches)
        cache = session_caches.get(session_id)
        if cache is None:
            cache = PrefixCache(self.model, max_bytes)
            session_caches[session_id] = cache
        return cache

    def _prefix_cache_requested(self, session_id):
        if getattr(self.host, "_mtp_enabled", False) or getattr(
            self.host, "_dflash_enabled", False
        ):
            return False
        apc_enabled = os.environ.get(
            "MINIMLX_ENABLE_PREFIX_APC",
            os.environ.get("MINIMLX_ENABLE_VLM_APC", "0"),
        ) == "1"
        return session_id is not None or apc_enabled

    def _multimodal_prompt_cache_key(self, image_parts, video_parts):
        """Bind reusable KV state to stable media identities as well as text."""
        digest = hashlib.sha256()
        digest.update(str(self.descriptor.model_dir if self.descriptor else "").encode())
        for part in (*image_parts, *video_parts):
            frames = getattr(part, "frames", None)
            for source in frames or (part,):
                data = getattr(source, "data_base64", None)
                uri = getattr(source, "uri", None)
                if data:
                    identity = "base64:" + hashlib.sha256(data.encode()).hexdigest()
                elif uri and uri.startswith("file://"):
                    from urllib.parse import unquote, urlparse

                    path = Path(unquote(urlparse(uri).path))
                    try:
                        media_digest = hashlib.sha256()
                        with path.open("rb") as media_file:
                            for chunk in iter(lambda: media_file.read(1024 * 1024), b""):
                                media_digest.update(chunk)
                    except OSError:
                        return None
                    identity = f"file:{path}:{media_digest.hexdigest()}"
                else:
                    # A remote URL can return different content across turns.
                    return None
                digest.update(identity.encode())
                timestamp = getattr(source, "timestamp_seconds", None)
                if timestamp is not None:
                    digest.update(str(timestamp).encode())
                digest.update(str(getattr(source, "mime_type", "") or "").encode())
        return digest.hexdigest()

    def generate_mlx_image_request(
        self,
        messages,
        image_parts,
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
        video_parts=None,
        chat_template_kwargs=None,
    ):
        """Run Qwen3.5 image requests through MLX-LM and MiniMLX."""
        if not image_parts and not video_parts:
            formatted = self.host.format_messages(
                messages, chat_template_kwargs=chat_template_kwargs
            )
            return self.host.generate(
                formatted or "",
                max_tokens,
                context_tokens,
                prefill_step_size,
                session_id,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                min_p=min_p,
                repetition_penalty=repetition_penalty,
                presence_penalty=presence_penalty,
                frequency_penalty=frequency_penalty,
                max_context_tokens=max_context_tokens,
            )
        if getattr(self.host, "_mtp_enabled", False):
            if (
                temperature != 0.0
                or top_p != 1.0
                or top_k != 0
                or min_p != 0.0
                or repetition_penalty != 1.0
                or presence_penalty != 0.0
                or frequency_penalty != 0.0
            ):
                raise NotImplementedError(
                    "Qwen3.5 image MTP currently supports greedy decoding only"
                )
            _prompt, images, prepared, _extra = self._multimodal_context(
                messages, image_parts, video_parts=video_parts,
                chat_template_kwargs=chat_template_kwargs
            )
            if not images and not video_parts:
                raise ValueError("the MLX-LM multimodal path requires an image or video")
            input_ids, input_embeddings, positions, rope_deltas = self.prepare_mlx_image_embeddings(
                prepared,
                images,
                context_tokens=context_tokens,
                max_context_tokens=max_context_tokens,
            )
            prompt_tokens = [
                int(token) for token in input_ids.reshape(-1).tolist()
            ]
            try:
                return self.host.generate_greedy(
                    prompt_tokens,
                    max_tokens,
                    prefill_step_size,
                    input_embeddings=input_embeddings,
                )
            finally:
                target = self._minimlx_position_target
                if target is not None:
                    self._uninstall_position_target(target)
                    object.__setattr__(self, "_minimlx_position_target", None)
        if getattr(self.host, "_dflash_enabled", False):
            raise NotImplementedError(
                "Qwen3.5 multimodal DFlash requires input_embeddings support in the DFlash target"
            )

        generated: list[int] = []
        prompt_tokens: list[int] = []
        text: list[str] = []
        prefill_ms = 0.0
        decode_tps = 0.0
        for chunk in self.stream_mlx_image_request(
            messages,
            image_parts,
            max_tokens,
            prefill_step_size,
            session_id,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            min_p=min_p,
            repetition_penalty=repetition_penalty,
            presence_penalty=presence_penalty,
            frequency_penalty=frequency_penalty,
            chat_template_kwargs=chat_template_kwargs,
            context_tokens=context_tokens,
            max_context_tokens=max_context_tokens,
            video_parts=video_parts,
        ):
            if chunk["event"] == "metadata":
                prompt_tokens = chunk["prompt_token_ids"]
                continue
            if chunk["event"] == "done":
                return chunk["result"]
            generated.extend(chunk["token_ids"])
            text.append(chunk["text"])
            if chunk["prompt_tps"] > 0 and chunk["prompt_tokens"] > 0:
                prefill_ms = chunk["prompt_tokens"] * 1000.0 / chunk["prompt_tps"]
            decode_tps = chunk["generation_tps"]
        decode_ms = len(generated) * 1000.0 / decode_tps if decode_tps > 0 else 0.0
        return prompt_tokens, generated, "".join(text), prefill_ms, decode_ms

    def _prepare_minimlx_video_inputs(
        self,
        messages,
        videos,
        video_metadata,
        chat_template_kwargs=None,
        *,
        cache_prefix=False,
    ) -> PreparedVisionInputs:
        """Prepare video frames, timestamp placeholders and grids without mlx-vlm."""
        if not videos or len(videos) != len(video_metadata):
            raise ValueError("each Qwen3.5 video must have a source entry")

        model_dir = Path(self.descriptor.model_dir).expanduser().resolve()
        config = json.loads((model_dir / "config.json").read_text())
        vision_config = config["vision_config"]
        processor_path = model_dir / "processor_config.json"
        video_preprocessor_path = model_dir / "video_preprocessor_config.json"
        preprocessor_path = model_dir / "preprocessor_config.json"
        processor_config = json.loads(processor_path.read_text()) if processor_path.is_file() else {}
        video_preprocessor_config = (
            json.loads(video_preprocessor_path.read_text())
            if video_preprocessor_path.is_file()
            else {}
        )
        preprocessor_config = json.loads(preprocessor_path.read_text()) if preprocessor_path.is_file() else {}
        from .qwen35_video_processor import (
            patchify_video_frames,
            select_video_processor_config,
            video_frame_timestamps,
            video_placeholder,
        )
        import numpy as np

        video_config = select_video_processor_config(
            processor_config, video_preprocessor_config, preprocessor_config
        )

        patches, grid_rows, replacements = [], [], []
        temporal_size = int(vision_config.get("temporal_patch_size", video_config.get("temporal_patch_size", 2)))
        merge_size = int(vision_config["spatial_merge_size"])
        for video, metadata in zip(videos, video_metadata, strict=True):
            decoded, metadata = _decode_video_frames(
                video,
                metadata,
                target_fps=float(video_config.get("fps", 2.0)),
                min_frames=int(video_config.get("min_frames", 4)),
                max_frames=min(
                    int(video_config.get("max_frames", 768)),
                    int(os.environ.get("MINIMLX_MAX_VIDEO_FRAMES", "64")),
                ),
            )
            if getattr(decoded, "ndim", 0) != 4:
                raise ValueError("Qwen3.5 video decoder must return RGB frames with shape [T,H,W,C]")
            values, grid = patchify_video_frames(decoded, vision_config, video_config)
            times = video_frame_timestamps(
                metadata["frames_indices"], metadata["fps"], temporal_size
            )
            patches.append(values)
            grid_rows.extend(tuple(int(value) for value in row) for row in grid.tolist())
            replacements.append(
                video_placeholder(
                    grid_thw=grid[0],
                    timestamps=times,
                    video_token=getattr(self.tokenizer, "video_token", "<|video_pad|>"),
                    vision_start_token=getattr(self.tokenizer, "vision_start_token", "<|vision_start|>"),
                    vision_end_token=getattr(self.tokenizer, "vision_end_token", "<|vision_end|>"),
                    spatial_merge_size=merge_size,
                )
            )

        rendered = []
        replacement_index = 0
        for message in messages:
            content = []
            for item in message.get("content", ()):
                if item.get("type") == "video":
                    if replacement_index >= len(replacements):
                        raise ValueError("video markers do not match request video inputs")
                    content.append({"type": "text", "text": replacements[replacement_index]})
                    replacement_index += 1
                else:
                    content.append(item)
            rendered.append({"role": message["role"], "content": content})
        if replacement_index != len(replacements):
            raise ValueError("request video inputs do not match video markers")
        template_options = dict(chat_template_kwargs or {})
        template_options.pop("tokenize", None)
        template_options.pop("add_generation_prompt", None)
        template_options.setdefault("enable_thinking", False)
        prompt = self.tokenizer.apply_chat_template(
            rendered, tokenize=False, add_generation_prompt=True, **template_options
        )
        import mlx.core as mx

        input_ids = mx.array([self.tokenizer.encode(prompt, add_special_tokens=False)])
        extra = {"video_grid_thw": mx.array(grid_rows)}
        if cache_prefix:
            prefix_prompt = self.tokenizer.apply_chat_template(
                rendered,
                tokenize=False,
                add_generation_prompt=False,
                **template_options,
            )
            prefix_ids = self.tokenizer.encode(
                prefix_prompt, add_special_tokens=False
            )
            all_ids = input_ids.reshape(-1).tolist()
            if len(prefix_ids) < len(all_ids) and all_ids[: len(prefix_ids)] == prefix_ids:
                extra["cacheable_prefix_len"] = len(prefix_ids)
            else:
                extra["cacheable_prefix_len"] = 0
        return PreparedVisionInputs(
            prompt=prompt,
            input_ids=input_ids,
            pixel_values=mx.array(np.concatenate(patches, axis=0)),
            attention_mask=None,
            extra=extra,
        )

    def _vision_input_cache_key(self, prompt: str, image_parts: list[Any]) -> str:
        digest = hashlib.sha256()
        digest.update(str(self.descriptor.model_dir if self.descriptor else "").encode())
        digest.update(prompt.encode())
        for part in image_parts:
            identity = part.data_base64 or part.uri or ""
            if part.uri and part.uri.startswith("file://"):
                from urllib.parse import unquote, urlparse

                path = Path(unquote(urlparse(part.uri).path))
                try:
                    stat = path.stat()
                    identity = f"{identity}:{stat.st_size}:{stat.st_mtime_ns}"
                except OSError:
                    pass
            digest.update(identity.encode())
            digest.update((part.mime_type or "").encode())
        return digest.hexdigest()
