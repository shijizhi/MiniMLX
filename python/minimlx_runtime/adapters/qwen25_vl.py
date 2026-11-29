"""Experimental Qwen2.5-VL adapter: MLX-LM text target + MiniMLX vision."""

from __future__ import annotations

import io
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

from ..api.memory import read_system_memory
from ..media import decode_video_frames, image_input, video_input
from ..offload import checkpoint_should_use_ssd_offload
from ..types import ExecutionPlan, ModelDescriptor
from .mlx_lm_standard import StandardTextAdapter, _visible_text
from .mlx_lm_vision import MLXLMVisionAdapter


class Qwen25VLAdapter(MLXLMVisionAdapter):
    """Qwen2.5-VL glue over MLX-LM Qwen2 target/cache and MiniMLX vision."""

    name = "qwen25-mlx-lm-vision"

    def __init__(self) -> None:
        super().__init__()
        self.vision_tower: Any | None = None
        self._position_target: Any | None = None

    @staticmethod
    def can_load(descriptor: ModelDescriptor) -> bool:
        return bool(
            descriptor.model_type.lower() == "qwen2_5_vl"
            and descriptor.metadata.get("has_vision")
            and descriptor.architecture.lower().endswith("forconditionalgeneration")
        )

    @staticmethod
    def _semantic_key(kind: str, media_arrays, grids) -> str:
        """Bind cached KV state to the exact processed media and grid layout."""
        digest = hashlib.sha256(kind.encode("utf-8"))
        for value in (*media_arrays, grids):
            array = np.ascontiguousarray(value)
            digest.update(str(array.shape).encode("ascii"))
            digest.update(array.dtype.str.encode("ascii"))
            digest.update(array.tobytes())
        return digest.hexdigest()

    def load(
        self, descriptor: ModelDescriptor, plan: ExecutionPlan | None = None
    ) -> "Qwen25VLAdapter":
        if not self.can_load(descriptor):
            raise ValueError("Qwen25VLAdapter received an incompatible model descriptor")

        # Qwen2.5-VL has no MiniMLX SSD pager yet. Fail before allocation when
        # the complete target + vision checkpoint cannot safely be resident.
        # The adapter remains opt-in until its low-memory placement is ported.
        memory = read_system_memory()
        full_checkpoint_bytes = int(descriptor.metadata.get("total_weight_bytes") or 0)
        if full_checkpoint_bytes <= 0:
            raise RuntimeError(
                "Qwen2.5-VL checkpoint size is unavailable; refusing an unplanned model load."
            )
        if checkpoint_should_use_ssd_offload(
            full_checkpoint_bytes,
            total_memory_bytes=memory.total_bytes,
            available_memory_bytes=memory.available_bytes,
        ):
            raise RuntimeError(
                "The experimental Qwen2.5-VL MLX-LM path currently requires the full "
                "checkpoint to fit in memory; SSD paging is not implemented for this family."
            )

        root = Path(descriptor.model_dir).expanduser().resolve()
        config = json.loads((root / "config.json").read_text())
        try:
            StandardTextAdapter.load(
                self,
                descriptor,
                plan,
                model_config={"model_type": "qwen2_vl"},
            )
            from ..qwen25_vision import load_qwen25_vision_tower
            from ..qwen25_mrope_runtime import install_qwen25_position_aware_target
            from .qwen25_processor import load_qwen25_image_processor

            vision_config = config.get("vision_config")
            if not isinstance(vision_config, dict):
                raise ValueError("Qwen2.5-VL config is missing vision_config")
            self.vision_tower = load_qwen25_vision_tower(root, vision_config)
            self.processor = load_qwen25_image_processor(root, self.tokenizer)
            self._position_target = install_qwen25_position_aware_target(self.model)
            return self
        except BaseException:
            self.unload()
            raise

    def unload(self) -> None:
        if self.model is not None and self._position_target is not None:
            from ..qwen25_mrope_runtime import uninstall_qwen25_position_aware_target

            uninstall_qwen25_position_aware_target(self.model, self._position_target)
        self._position_target = None
        self.vision_tower = None
        super().unload()

    @staticmethod
    def _image_value(part):
        value = image_input(part)
        if isinstance(value, str) and value.startswith(("http://", "https://")):
            value = MLXLMVisionAdapter._read_remote_image(value)
        if isinstance(value, str):
            from PIL import Image

            with Image.open(value) as image:
                return image.convert("RGB")
        if isinstance(value, io.BytesIO):
            from PIL import Image

            with Image.open(value) as image:
                return image.convert("RGB")
        return value.convert("RGB")

    @staticmethod
    def _template_messages(messages, image_count: int):
        """Match mlx-vlm's Qwen2.5-VL image-first message formatting."""
        normalized = [dict(message) for message in messages]
        explicit_counts = []
        last_user = -1
        for index, message in enumerate(normalized):
            role = message.get("role", "user")
            content = message.get("content", "")
            count = 0
            if role == "user":
                last_user = index
                if isinstance(content, list):
                    count = sum(
                        1
                        for item in content
                        if isinstance(item, dict)
                        and item.get("type") in {"image", "image_url", "input_image"}
                    )
            explicit_counts.append(count)

        remaining = max(0, image_count)
        image_counts = []
        for count in explicit_counts:
            allocated = min(count, remaining)
            image_counts.append(allocated)
            remaining -= allocated
        if remaining and last_user >= 0:
            image_counts[last_user] += remaining

        for index, message in enumerate(normalized):
            content = message.get("content", "")
            if isinstance(content, list):
                text = " ".join(
                    str(item.get("text") or item.get("content") or "")
                    for item in content
                    if isinstance(item, dict)
                    and item.get("type") in {"text", "input_text", "output_text"}
                ).strip()
            else:
                text = str(content or "")
            if message.get("role", "user") == "user":
                parts = [{"type": "image"}] * image_counts[index]
                if text:
                    parts.append({"type": "text", "text": text})
                message["content"] = parts
            else:
                message["content"] = text
        return normalized

    def _prepare_multimodal(self, messages, image_parts, chat_template_kwargs):
        if self.model is None or self.tokenizer is None or self.processor is None:
            raise RuntimeError("Qwen2.5-VL model is not loaded")
        template_kwargs = dict(chat_template_kwargs or {})
        template_kwargs.pop("tokenize", None)
        template_kwargs.pop("add_generation_prompt", None)
        template_messages = self._template_messages(messages, len(image_parts))
        prompt = self.processor.apply_chat_template(
            template_messages,
            tokenize=False,
            add_generation_prompt=True,
            **template_kwargs,
        )
        images = [self._image_value(part) for part in image_parts]
        encoded = self.processor(
            text=[prompt], images=images, return_tensors="np"
        )
        token_rows = np.asarray(encoded["input_ids"])
        if token_rows.ndim != 2 or token_rows.shape[0] != 1:
            raise ValueError("Qwen2.5-VL currently requires a single prompt row")
        prompt_tokens = token_rows[0].astype(np.int64).tolist()
        grid = np.asarray(encoded["image_grid_thw"], dtype=np.int32).reshape(-1, 3)
        if len(grid) != len(images):
            raise ValueError("Qwen2.5-VL processor image/grid counts do not match")
        semantic_key = self._semantic_key(
            "image", (encoded["pixel_values"],), grid
        )

        import mlx.core as mx

        pixel_values = mx.array(encoded["pixel_values"])
        image_grid = mx.array(grid)
        features = self.vision_tower(pixel_values, image_grid)
        image_token_id = int(self.processor.image_token_id)
        merge_size = int(self.processor.image_processor.merge_size)
        expected_per_image = [
            int(np.prod(row)) // (merge_size**2) for row in grid.tolist()
        ]
        token_array = np.asarray(prompt_tokens, dtype=np.int64)
        image_positions = np.flatnonzero(token_array == image_token_id)
        runs = np.split(
            image_positions,
            np.flatnonzero(np.diff(image_positions) != 1) + 1,
        ) if len(image_positions) else []
        if len(runs) != len(expected_per_image):
            raise ValueError(
                "Qwen2.5-VL image placeholders do not match the number of image grids"
            )
        if sum(expected_per_image) != features.shape[0]:
            raise ValueError("Qwen2.5-VL vision feature count does not match image grids")

        language_model = self.model.model.language_model
        token_ids = mx.array(prompt_tokens, dtype=mx.int32)
        embeddings = language_model.embed_tokens(token_ids)
        features = features.astype(embeddings.dtype)
        pieces = []
        token_cursor = 0
        feature_cursor = 0
        for run, feature_count in zip(runs, expected_per_image, strict=True):
            if len(run) != feature_count:
                raise ValueError(
                    "Qwen2.5-VL image placeholder span does not match its grid size"
                )
            start, stop = int(run[0]), int(run[-1]) + 1
            if start < token_cursor:
                raise ValueError("Qwen2.5-VL image placeholders are out of order")
            if start > token_cursor:
                pieces.append(embeddings[token_cursor:start, :])
            feature_stop = feature_cursor + feature_count
            pieces.append(features[feature_cursor:feature_stop])
            token_cursor = stop
            feature_cursor = feature_stop
        if token_cursor < len(prompt_tokens):
            pieces.append(embeddings[token_cursor:, :])
        input_embeddings = mx.concatenate(pieces, axis=0)
        if input_embeddings.shape[0] != len(prompt_tokens):
            raise ValueError("Qwen2.5-VL embedding replacement changed prompt length")

        config = json.loads((Path(self.descriptor.model_dir) / "config.json").read_text())
        from ..qwen25_mrope import qwen25_mrope_positions

        position_ids, rope_deltas = qwen25_mrope_positions(
            [prompt_tokens],
            image_grid_thw=grid.tolist(),
            image_token_id=image_token_id,
            video_token_id=int(config["video_token_id"]),
            vision_start_token_id=int(config["vision_start_token_id"]),
            spatial_merge_size=merge_size,
        )
        return (
            prompt_tokens,
            input_embeddings,
            mx.array(position_ids),
            mx.array(rope_deltas),
            semantic_key,
        )

    @staticmethod
    def _video_template_messages(messages, video_count: int):
        """Keep video markers in message order for the Qwen2.5 chat template."""
        normalized = []
        count = 0
        for source in messages:
            message = dict(source)
            content = message.get("content", "")
            if isinstance(content, list):
                parts = []
                for item in content:
                    if not isinstance(item, dict):
                        continue
                    kind = item.get("type")
                    if kind in {"image", "image_url", "input_image"}:
                        raise NotImplementedError(
                            "Qwen2.5-VL MLX-LM migration currently supports image and video "
                            "requests separately; mixed image/video requests are not supported."
                        )
                    if kind == "video":
                        parts.append({"type": "video"})
                        count += 1
                    elif kind in {"text", "input_text", "output_text"}:
                        parts.append({"type": "text", "text": str(item.get("text") or "")})
                message["content"] = parts
            else:
                message["content"] = str(content or "")
            normalized.append(message)
        if count != video_count:
            raise ValueError(
                f"Qwen2.5-VL request contains {count} video markers for {video_count} videos"
            )
        return normalized

    @staticmethod
    def _mixed_template_messages(messages, image_count: int, video_count: int):
        """Keep image/video markers in message order for a joint Qwen2.5 prompt."""
        normalized = []
        images = videos = 0
        for source in messages:
            message = dict(source)
            content = message.get("content", "")
            if isinstance(content, list):
                parts = []
                for item in content:
                    if not isinstance(item, dict):
                        continue
                    kind = item.get("type")
                    if kind in {"image", "image_url", "input_image"}:
                        parts.append({"type": "image"})
                        images += 1
                    elif kind == "video":
                        parts.append({"type": "video"})
                        videos += 1
                    elif kind in {"text", "input_text", "output_text"}:
                        parts.append({"type": "text", "text": str(item.get("text") or "")})
                message["content"] = parts
            else:
                message["content"] = str(content or "")
            normalized.append(message)
        if images != image_count or videos != video_count:
            raise ValueError(
                "Qwen2.5-VL mixed media markers do not match supplied images/videos "
                f"(markers={images} images/{videos} videos, "
                f"inputs={image_count} images/{video_count} videos)"
            )
        return normalized

    @staticmethod
    def _expand_mixed_placeholders(
        prompt: str,
        image_token: str,
        video_token: str,
        image_grids,
        video_grids,
        merge_size: int,
    ) -> str:
        """Expand visual markers in occurrence order, using each media grid."""
        import re

        if merge_size <= 0:
            raise ValueError("Qwen2.5-VL merge_size must be positive")
        if image_token == video_token:
            raise ValueError("Qwen2.5-VL image and video tokens must differ")
        image_index = video_index = 0
        pattern = re.compile(f"{re.escape(image_token)}|{re.escape(video_token)}")

        def replace(match):
            nonlocal image_index, video_index
            token = match.group(0)
            grids, index = (
                (image_grids, image_index)
                if token == image_token
                else (video_grids, video_index)
            )
            if index >= len(grids):
                raise ValueError("Qwen2.5-VL media markers do not match media grids")
            temporal, height, width = (int(value) for value in grids[index])
            if (
                min(temporal, height, width) <= 0
                or height % merge_size
                or width % merge_size
            ):
                raise ValueError("Qwen2.5-VL media grid is invalid for its merge size")
            if token == image_token:
                image_index += 1
            else:
                video_index += 1
            count = temporal * height * width // (merge_size**2)
            return token * count

        expanded = pattern.sub(replace, prompt)
        if image_index != len(image_grids) or video_index != len(video_grids):
            raise ValueError("Qwen2.5-VL media grids do not match prompt markers")
        return expanded

    @staticmethod
    def _expand_video_placeholders(prompt: str, video_token: str, grids, merge_size: int) -> str:
        if merge_size <= 0:
            raise ValueError("video merge_size must be positive")
        chunks = prompt.split(video_token)
        if len(chunks) != len(grids) + 1:
            raise ValueError("Qwen2.5-VL video markers do not match video grids")
        counts = []
        for row in grids:
            temporal, height, width = (int(value) for value in row)
            if min(temporal, height, width) <= 0 or height % merge_size or width % merge_size:
                raise ValueError("Qwen2.5-VL video grid is invalid for its merge size")
            counts.append(temporal * height * width // (merge_size**2))
        return "".join(
            chunk + video_token * count
            for chunk, count in zip(chunks[:-1], counts, strict=True)
        ) + chunks[-1]

    def _prepare_video_multimodal(self, messages, video_parts, chat_template_kwargs):
        """Prepare Qwen2.5-VL video inputs without mlx-vlm's processor."""
        if self.model is None or self.tokenizer is None or self.processor is None:
            raise RuntimeError("Qwen2.5-VL model is not loaded")
        if not video_parts:
            raise ValueError("Qwen2.5-VL video generation requires a video")

        root = Path(self.descriptor.model_dir).expanduser().resolve()
        config = json.loads((root / "config.json").read_text())
        vision_config = config.get("vision_config")
        if not isinstance(vision_config, dict):
            raise ValueError("Qwen2.5-VL config is missing vision_config")
        preprocessor_path = root / "preprocessor_config.json"
        video_config = (
            json.loads(preprocessor_path.read_text()) if preprocessor_path.is_file() else {}
        )
        video_config.update(
            json.loads((root / "video_preprocessor_config.json").read_text())
            if (root / "video_preprocessor_config.json").is_file()
            else {}
        )
        size = video_config.get("size") or {}
        video_config["size"] = {
            "shortest_edge": int(video_config.get("min_pixels", size.get("shortest_edge", 3136))),
            "longest_edge": int(video_config.get("max_pixels", size.get("longest_edge", 12845056))),
        }
        video_config.setdefault("patch_size", int(vision_config.get("patch_size", 14)))
        video_config.setdefault("temporal_patch_size", int(vision_config.get("temporal_patch_size", 2)))
        video_config.setdefault("merge_size", int(vision_config.get("spatial_merge_size", 2)))
        video_config.setdefault("fps", 2.0)
        video_config.setdefault("min_frames", 4)
        video_config.setdefault("max_frames", 768)

        from .qwen35_video_processor import patchify_video_frames
        import numpy as np
        import mlx.core as mx

        decoded_videos, grids = [], []
        cleanup_paths = []
        try:
            for part in video_parts:
                source, metadata, cleanup = video_input(part)
                if cleanup:
                    cleanup_paths.append(cleanup)
                frames, metadata = decode_video_frames(
                    source,
                    metadata,
                    target_fps=float(video_config["fps"]),
                    min_frames=int(video_config["min_frames"]),
                    max_frames=min(
                        int(video_config["max_frames"]),
                        max(1, int(os.environ.get("MINIMLX_MAX_VIDEO_FRAMES", "64"))),
                    ),
                    frame_factor=int(video_config["temporal_patch_size"]),
                )
                processor_config = dict(video_config)
                processor_config.setdefault(
                    "image_mean", video_config.get("image_mean", (0.5, 0.5, 0.5))
                )
                processor_config.setdefault(
                    "image_std", video_config.get("image_std", (0.5, 0.5, 0.5))
                )
                patches, grid = patchify_video_frames(
                    frames, vision_config, processor_config, round_frames_up=True
                )
                decoded_videos.append(patches)
                grids.extend(tuple(int(value) for value in row) for row in grid.tolist())

            template_kwargs = dict(chat_template_kwargs or {})
            template_kwargs.pop("tokenize", None)
            template_kwargs.pop("add_generation_prompt", None)
            template_messages = self._video_template_messages(messages, len(video_parts))
            prompt = self.processor.apply_chat_template(
                template_messages,
                tokenize=False,
                add_generation_prompt=True,
                **template_kwargs,
            )
            video_token = getattr(self.processor, "video_token", "<|video_pad|>")
            merge_size = int(video_config["merge_size"])
            prompt = self._expand_video_placeholders(prompt, video_token, grids, merge_size)
            prompt_tokens = self.tokenizer.encode(prompt, add_special_tokens=False)
            video_grid = mx.array(grids, dtype=mx.int32)
            pixel_values_np = np.concatenate(decoded_videos, axis=0)
            pixel_values = mx.array(pixel_values_np)
            semantic_key = self._semantic_key(
                "video", (pixel_values_np,), np.asarray(grids, dtype=np.int32)
            )
            features = self.vision_tower(pixel_values, video_grid)
            expected_per_video = [t * h * w // (merge_size**2) for t, h, w in grids]
            if sum(expected_per_video) != int(features.shape[0]):
                raise ValueError("Qwen2.5-VL video features do not match video grids")

            video_token_id = int(self.processor.video_token_id)
            token_array = np.asarray(prompt_tokens, dtype=np.int64)
            positions = np.flatnonzero(token_array == video_token_id)
            runs = np.split(positions, np.flatnonzero(np.diff(positions) != 1) + 1) if len(positions) else []
            if len(runs) != len(expected_per_video):
                raise ValueError("Qwen2.5-VL video placeholders do not match video grids")

            language_model = self.model.model.language_model
            embeddings = language_model.embed_tokens(mx.array(prompt_tokens, dtype=mx.int32))
            features = features.astype(embeddings.dtype)
            pieces, token_cursor, feature_cursor = [], 0, 0
            for run, feature_count in zip(runs, expected_per_video, strict=True):
                if len(run) != feature_count:
                    raise ValueError("Qwen2.5-VL video placeholder span does not match its grid")
                start, stop = int(run[0]), int(run[-1]) + 1
                if start < token_cursor:
                    raise ValueError("Qwen2.5-VL video placeholders are out of order")
                if start > token_cursor:
                    pieces.append(embeddings[token_cursor:start, :])
                feature_stop = feature_cursor + feature_count
                pieces.append(features[feature_cursor:feature_stop])
                token_cursor, feature_cursor = stop, feature_stop
            if token_cursor < len(prompt_tokens):
                pieces.append(embeddings[token_cursor:, :])
            input_embeddings = mx.concatenate(pieces, axis=0)
            from ..qwen25_mrope import qwen25_mrope_positions

            position_ids, rope_deltas = qwen25_mrope_positions(
                [prompt_tokens],
                video_grid_thw=grids,
                image_token_id=int(self.processor.image_token_id),
                video_token_id=video_token_id,
                vision_start_token_id=int(config["vision_start_token_id"]),
                spatial_merge_size=merge_size,
            )
            return (
                prompt_tokens,
                input_embeddings,
                mx.array(position_ids),
                mx.array(rope_deltas),
                semantic_key,
            )
        finally:
            for path in cleanup_paths:
                Path(path).unlink(missing_ok=True)

    def _prepare_mixed_multimodal(
        self, messages, image_parts, video_parts, chat_template_kwargs
    ):
        """Prepare mixed media with MiniMLX preprocessing and the MLX-LM target."""
        if self.model is None or self.tokenizer is None or self.processor is None:
            raise RuntimeError("Qwen2.5-VL model is not loaded")
        root = Path(self.descriptor.model_dir).expanduser().resolve()
        config = json.loads((root / "config.json").read_text())
        vision_config = config.get("vision_config")
        if not isinstance(vision_config, dict):
            raise ValueError("Qwen2.5-VL config is missing vision_config")
        preprocessor_path = root / "preprocessor_config.json"
        video_config = (
            json.loads(preprocessor_path.read_text()) if preprocessor_path.is_file() else {}
        )
        video_config.update(
            json.loads((root / "video_preprocessor_config.json").read_text())
            if (root / "video_preprocessor_config.json").is_file()
            else {}
        )
        size = video_config.get("size") or {}
        video_config["size"] = {
            "shortest_edge": int(video_config.get("min_pixels", size.get("shortest_edge", 3136))),
            "longest_edge": int(video_config.get("max_pixels", size.get("longest_edge", 12845056))),
        }
        video_config.setdefault("patch_size", int(vision_config.get("patch_size", 14)))
        video_config.setdefault("temporal_patch_size", int(vision_config.get("temporal_patch_size", 2)))
        video_config.setdefault("merge_size", int(vision_config.get("spatial_merge_size", 2)))
        video_config.setdefault("fps", 2.0)
        video_config.setdefault("min_frames", 4)
        video_config.setdefault("max_frames", 768)

        from .qwen35_video_processor import patchify_video_frames
        import mlx.core as mx

        cleanup_paths = []
        try:
            images = [self._image_value(part) for part in image_parts]
            image_inputs = self.processor.image_processor(
                images=images, return_tensors="np"
            )
            image_pixels = np.asarray(image_inputs["pixel_values"])
            image_grids = np.asarray(image_inputs["image_grid_thw"], dtype=np.int32).reshape(-1, 3)
            if len(image_grids) != len(images):
                raise ValueError("Qwen2.5-VL image/grid counts do not match")

            video_pixels, video_grids = [], []
            for part in video_parts:
                source, metadata, cleanup = video_input(part)
                if cleanup:
                    cleanup_paths.append(cleanup)
                frames, metadata = decode_video_frames(
                    source,
                    metadata,
                    target_fps=float(video_config["fps"]),
                    min_frames=int(video_config["min_frames"]),
                    max_frames=min(
                        int(video_config["max_frames"]),
                        max(1, int(os.environ.get("MINIMLX_MAX_VIDEO_FRAMES", "64"))),
                    ),
                    frame_factor=int(video_config["temporal_patch_size"]),
                )
                processor_config = dict(video_config)
                processor_config.setdefault("image_mean", video_config.get("image_mean", (0.5, 0.5, 0.5)))
                processor_config.setdefault("image_std", video_config.get("image_std", (0.5, 0.5, 0.5)))
                patches, grid = patchify_video_frames(
                    frames, vision_config, processor_config, round_frames_up=True
                )
                video_pixels.append(patches)
                video_grids.extend(tuple(int(value) for value in row) for row in grid.tolist())

            template_kwargs = dict(chat_template_kwargs or {})
            template_kwargs.pop("tokenize", None)
            template_kwargs.pop("add_generation_prompt", None)
            template_messages = self._mixed_template_messages(
                messages, len(images), len(video_parts)
            )
            prompt = self.processor.apply_chat_template(
                template_messages,
                tokenize=False,
                add_generation_prompt=True,
                **template_kwargs,
            )
            image_token = getattr(self.processor, "image_token", "<|image_pad|>")
            video_token = getattr(self.processor, "video_token", "<|video_pad|>")
            merge_size = int(video_config["merge_size"])
            prompt = self._expand_mixed_placeholders(
                prompt,
                image_token,
                video_token,
                image_grids.tolist(),
                video_grids,
                merge_size,
            )
            prompt_tokens = self.tokenizer.encode(prompt, add_special_tokens=False)

            image_features = self.vision_tower(
                mx.array(image_pixels), mx.array(image_grids)
            )
            video_pixels_np = np.concatenate(video_pixels, axis=0)
            video_features = self.vision_tower(
                mx.array(video_pixels_np), mx.array(video_grids, dtype=mx.int32)
            )
            language_model = self.model.model.language_model
            token_ids = mx.array(prompt_tokens, dtype=mx.int32)
            embeddings = language_model.embed_tokens(token_ids)
            image_features = image_features.astype(embeddings.dtype)
            video_features = video_features.astype(embeddings.dtype)

            token_array = np.asarray(prompt_tokens, dtype=np.int64)
            image_id = int(self.processor.image_token_id)
            video_id = int(self.processor.video_token_id)

            def spans(token_id):
                positions = np.flatnonzero(token_array == token_id)
                return np.split(positions, np.flatnonzero(np.diff(positions) != 1) + 1) if len(positions) else []

            image_spans, video_spans = spans(image_id), spans(video_id)
            image_counts = [int(np.prod(row)) // (merge_size**2) for row in image_grids.tolist()]
            video_counts = [int(t) * int(h) * int(w) // (merge_size**2) for t, h, w in video_grids]
            if len(image_spans) != len(image_counts) or len(video_spans) != len(video_counts):
                raise ValueError("Qwen2.5-VL visual placeholders do not match media grids")
            if sum(image_counts) != int(image_features.shape[0]) or sum(video_counts) != int(video_features.shape[0]):
                raise ValueError("Qwen2.5-VL visual features do not match media grids")

            events = []
            offset = 0
            for span, count in zip(image_spans, image_counts, strict=True):
                if len(span) != count:
                    raise ValueError("Qwen2.5-VL image placeholder span does not match its grid")
                events.append((int(span[0]), int(span[-1]) + 1, image_features[offset : offset + count]))
                offset += count
            offset = 0
            for span, count in zip(video_spans, video_counts, strict=True):
                if len(span) != count:
                    raise ValueError("Qwen2.5-VL video placeholder span does not match its grid")
                events.append((int(span[0]), int(span[-1]) + 1, video_features[offset : offset + count]))
                offset += count
            events.sort(key=lambda event: event[0])
            pieces, cursor = [], 0
            for start, stop, features in events:
                if start < cursor:
                    raise ValueError("Qwen2.5-VL visual placeholder spans overlap")
                if start > cursor:
                    pieces.append(embeddings[cursor:start, :])
                pieces.append(features)
                cursor = stop
            if cursor < len(prompt_tokens):
                pieces.append(embeddings[cursor:, :])
            input_embeddings = mx.concatenate(pieces, axis=0)
            if input_embeddings.shape[0] != len(prompt_tokens):
                raise ValueError("Qwen2.5-VL embedding replacement changed prompt length")

            from ..qwen25_mrope import qwen25_mrope_positions

            position_ids, rope_deltas = qwen25_mrope_positions(
                [prompt_tokens],
                image_grid_thw=image_grids.tolist(),
                video_grid_thw=video_grids,
                image_token_id=image_id,
                video_token_id=video_id,
                vision_start_token_id=int(config["vision_start_token_id"]),
                spatial_merge_size=merge_size,
            )
            semantic_key = self._semantic_key(
                "mixed",
                (image_pixels, video_pixels_np),
                np.concatenate((image_grids, np.asarray(video_grids, dtype=np.int32)), axis=0),
            )
            return (
                prompt_tokens,
                input_embeddings,
                mx.array(position_ids),
                mx.array(rope_deltas),
                semantic_key,
            )
        finally:
            for path in cleanup_paths:
                Path(path).unlink(missing_ok=True)

    def _prepare_generation_inputs(
        self,
        messages,
        image_parts,
        video_parts,
        context_tokens,
        max_context_tokens,
        chat_template_kwargs,
    ):
        if not image_parts and not video_parts:
            raise ValueError("Qwen2.5-VL multimodal generation requires an image or video")
        if self._dflash_draft_model is not None or self._qwen4_mtp_draft_model is not None:
            raise NotImplementedError(
                "speculative decoding for Qwen2.5-VL multimodal requests is not implemented"
            )

        if video_parts and image_parts:
            prompt_tokens, embeddings, positions, deltas, semantic_key = (
                self._prepare_mixed_multimodal(
                    messages, image_parts, video_parts, chat_template_kwargs
                )
            )
        elif video_parts:
            prompt_tokens, embeddings, positions, deltas, semantic_key = (
                self._prepare_video_multimodal(
                    messages, video_parts, chat_template_kwargs
                )
            )
        else:
            prompt_tokens, embeddings, positions, deltas, semantic_key = (
                self._prepare_multimodal(
                    messages, image_parts, chat_template_kwargs
                )
            )
        limits = [value for value in (context_tokens, max_context_tokens) if value is not None]
        if any(value <= 0 for value in limits):
            raise ValueError("context limits must be positive")
        if limits and len(prompt_tokens) > min(limits):
            raise ValueError(
                "Qwen2.5-VL multimodal prompts cannot yet be truncated without invalidating "
                "their media/grid alignment"
            )
        return prompt_tokens, embeddings, positions, deltas, semantic_key

    @staticmethod
    def _generation_options(
        *,
        max_tokens,
        prefill_step_size,
        temperature,
        top_p,
        top_k,
        min_p,
        repetition_penalty,
        presence_penalty,
        frequency_penalty,
    ):
        options: dict[str, Any] = {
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

            options["sampler"] = make_sampler(
                temp=temperature, top_p=top_p, top_k=top_k, min_p=min_p
            )
            processors = make_logits_processors(
                repetition_penalty=repetition_penalty if repetition_penalty != 1.0 else None,
                presence_penalty=presence_penalty if presence_penalty != 0.0 else None,
                frequency_penalty=frequency_penalty if frequency_penalty != 0.0 else None,
            )
            if processors:
                options["logits_processors"] = processors
        return options

    def generate_multimodal(
        self,
        messages,
        image_parts,
        max_tokens=16,
        prefill_step_size=2048,
        session_id=None,
        context_tokens=None,
        *,
        temperature=0.0,
        top_p=1.0,
        top_k=0,
        min_p=0.0,
        repetition_penalty=1.0,
        presence_penalty=0.0,
        frequency_penalty=0.0,
        max_context_tokens=None,
        video_parts=None,
        chat_template_kwargs=None,
    ):
        prompt_tokens, embeddings, positions, deltas, semantic_key = self._prepare_generation_inputs(
            messages,
            image_parts,
            video_parts,
            context_tokens,
            max_context_tokens,
            chat_template_kwargs,
        )

        from mlx_lm import stream_generate

        (
            generation_prompt,
            generation_embeddings,
            prompt_cache,
            on_prompt_progress,
        ) = self._prefix_generation_state(
            session_id, prompt_tokens, embeddings, semantic_key
        )
        cached_prefix_tokens = len(prompt_tokens) - len(generation_prompt)
        generation_positions = positions[..., cached_prefix_tokens:]
        self._position_target.set_multimodal_positions(generation_positions, deltas)
        generation_kwargs = self._generation_options(
            max_tokens=max_tokens,
            prefill_step_size=prefill_step_size,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            min_p=min_p,
            repetition_penalty=repetition_penalty,
            presence_penalty=presence_penalty,
            frequency_penalty=frequency_penalty,
        )
        generation_kwargs["input_embeddings"] = generation_embeddings
        if prompt_cache is not None:
            generation_kwargs["prompt_cache"] = prompt_cache
            generation_kwargs["prompt_progress_callback"] = on_prompt_progress

        started = time.perf_counter()
        output_tokens = []
        output_text = []
        prefill_ms = decode_ms = 0.0
        try:
            for response in stream_generate(
                self.model, self.tokenizer, generation_prompt, **generation_kwargs
            ):
                output_tokens.append(int(response.token))
                output_text.append(response.text)
                if response.prompt_tps:
                    prefill_ms = response.prompt_tokens * 1000.0 / response.prompt_tps
                if response.generation_tps:
                    decode_ms = len(output_tokens) * 1000.0 / response.generation_tps
            if not decode_ms:
                decode_ms = max(
                    0.0,
                    (time.perf_counter() - started) * 1000.0 - prefill_ms,
                )
            return (
                prompt_tokens,
                output_tokens,
                _visible_text("".join(output_text), self.descriptor),
                prefill_ms,
                decode_ms,
            )
        finally:
            self._position_target.clear_multimodal_positions()

    def stream_multimodal(
        self,
        messages,
        image_parts,
        max_tokens=16,
        prefill_step_size=2048,
        session_id=None,
        *,
        temperature=0.0,
        top_p=1.0,
        top_k=0,
        min_p=0.0,
        repetition_penalty=1.0,
        presence_penalty=0.0,
        frequency_penalty=0.0,
        context_tokens=None,
        max_context_tokens=None,
        video_parts=None,
        chat_template_kwargs=None,
    ):
        prompt_tokens, embeddings, positions, deltas, semantic_key = self._prepare_generation_inputs(
            messages,
            image_parts,
            video_parts,
            context_tokens,
            max_context_tokens,
            chat_template_kwargs,
        )
        from mlx_lm import stream_generate

        generation_kwargs = self._generation_options(
            max_tokens=max_tokens,
            prefill_step_size=prefill_step_size,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            min_p=min_p,
            repetition_penalty=repetition_penalty,
            presence_penalty=presence_penalty,
            frequency_penalty=frequency_penalty,
        )
        (
            generation_prompt,
            generation_embeddings,
            prompt_cache,
            on_prompt_progress,
        ) = self._prefix_generation_state(
            session_id, prompt_tokens, embeddings, semantic_key
        )
        cached_prefix_tokens = len(prompt_tokens) - len(generation_prompt)
        generation_positions = positions[..., cached_prefix_tokens:]
        generation_kwargs["input_embeddings"] = generation_embeddings
        if prompt_cache is not None:
            generation_kwargs["prompt_cache"] = prompt_cache
            generation_kwargs["prompt_progress_callback"] = on_prompt_progress
        self._position_target.set_multimodal_positions(generation_positions, deltas)
        try:
            for response in stream_generate(
                self.model, self.tokenizer, generation_prompt, **generation_kwargs
            ):
                yield {
                    "text": _visible_text(str(response.text or ""), self.descriptor),
                    "token_ids": [int(response.token)],
                }
        finally:
            self._position_target.clear_multimodal_positions()


__all__ = ["Qwen25VLAdapter"]
