"""MiniMLX vision glue for MLX-LM's encoder-free Gemma 4 target.

The upstream MLX-LM Gemma 4 loader intentionally filters unified vision/audio
weights. This adapter restores only the image patch embedder used by the local
Gemma4 unified checkpoint while keeping text forward and generation in MLX-LM.
"""

from __future__ import annotations

import json
import hashlib
import math
import re
from pathlib import Path
from typing import Any

import numpy as np

from ..types import ExecutionPlan, ModelDescriptor
from ..media import decode_video_frames, image_input, video_input
from .mlx_lm_vision import MLXLMVisionAdapter


class Gemma4UnifiedImageProcessor:
    """Torch-free Gemma4 unified image patch processor."""

    def __init__(self, config: dict[str, Any], processor_config: dict[str, Any]):
        self.config = config
        image_config = processor_config.get("image_processor", processor_config)
        vision_config = config.get("vision_config", {})
        self.patch_size = int(image_config.get("patch_size", vision_config.get("patch_size", 16)))
        self.pooling_kernel_size = int(
            image_config.get("pooling_kernel_size", vision_config.get("pooling_kernel_size", 3))
        )
        self.model_patch_size = int(
            image_config.get(
                "model_patch_size",
                vision_config.get("model_patch_size", self.patch_size * self.pooling_kernel_size),
            )
        )
        self.max_soft_tokens = int(
            image_config.get("max_soft_tokens", vision_config.get("num_soft_tokens", 280))
        )
        video_config = processor_config.get("video_processor", {})
        self.video_soft_tokens = int(
            video_config.get(
                "max_soft_tokens",
                video_config.get(
                    "num_soft_tokens",
                    config.get("vision_soft_tokens_per_video_frame", 70),
                ),
            )
        )
        self.video_num_frames = int(video_config.get("num_frames", 32))
        self.video_fps = float(video_config.get("default_fps", 2.0))
        self.rescale_factor = float(image_config.get("rescale_factor", 1.0 / 255.0))
        self.do_rescale = bool(image_config.get("do_rescale", True))
        self.do_resize = bool(image_config.get("do_resize", True))
        tokenizer_config = processor_config.get("tokenizer_config", {})
        self.image_token = str(
            config.get("image_token") or tokenizer_config.get("image_token") or "<|image|>"
        )
        self.boi_token = str(
            config.get("boi_token") or tokenizer_config.get("boi_token") or "<|image>"
        )
        self.eoi_token = str(
            config.get("eoi_token") or tokenizer_config.get("eoi_token") or "<image|>"
        )

    def _resize(
        self, image: np.ndarray, *, max_soft_tokens: int | None = None
    ) -> np.ndarray:
        height, width = image.shape[:2]
        patch = self.patch_size
        pool = self.pooling_kernel_size
        soft_tokens = max_soft_tokens or self.max_soft_tokens
        max_pixels = soft_tokens * pool**2 * patch**2
        factor = math.sqrt(max_pixels / (height * width))
        side_multiple = pool * patch
        out_h = int(math.floor(factor * height / side_multiple)) * side_multiple
        out_w = int(math.floor(factor * width / side_multiple)) * side_multiple
        max_side = (soft_tokens // pool**2) * side_multiple
        if out_h == 0 and out_w == 0:
            raise ValueError("Gemma4 image resize produced a zero-sized image")
        if out_h == 0:
            out_h = side_multiple
            out_w = min(int(math.floor(width / height)) * side_multiple, max_side)
        elif out_w == 0:
            out_w = side_multiple
            out_h = min(int(math.floor(height / width)) * side_multiple, max_side)
        if (out_h, out_w) == (height, width):
            return image
        from PIL import Image

        return np.asarray(
            Image.fromarray(image.astype(np.uint8)).resize(
                (out_w, out_h), resample=Image.Resampling.BICUBIC
            )
        )

    def _patchify(self, image: np.ndarray, max_soft_tokens: int):
        pixels = np.asarray(image)
        if pixels.ndim != 3 or pixels.shape[-1] != 3:
            raise ValueError("Gemma4 media frames must be RGB HWC arrays")
        if self.do_resize:
            pixels = self._resize(pixels, max_soft_tokens=max_soft_tokens)
        pixels = pixels.astype(np.float32)
        if self.do_rescale:
            pixels *= self.rescale_factor
        chw = pixels.transpose(2, 0, 1)
        height, width = chw.shape[1:]
        patch = self.model_patch_size
        patch_h, patch_w = height // patch, width // patch
        if patch_h * patch_w > max_soft_tokens:
            raise ValueError("Gemma4 media exceeds the configured soft-token budget")
        patches = chw.reshape(3, patch_h, patch, patch_w, patch)
        patches = patches.transpose(1, 3, 2, 4, 0).reshape(
            patch_h * patch_w, patch * patch * 3
        )
        y, x = np.meshgrid(
            np.arange(patch_h, dtype=np.int64),
            np.arange(patch_w, dtype=np.int64),
            indexing="ij",
        )
        positions = np.stack((x.reshape(-1), y.reshape(-1)), axis=-1)
        count = len(patches)
        pad = max_soft_tokens - count
        if pad:
            patches = np.pad(patches, ((0, pad), (0, 0)))
            positions = np.pad(positions, ((0, pad), (0, 0)), constant_values=-1)
        return patches, positions, count

    def __call__(
        self,
        prompt: str,
        *,
        images: list[np.ndarray],
        videos: list[tuple[np.ndarray, float]] | None = None,
    ):
        patches_per_image = []
        positions_per_image = []
        token_counts = []
        for image in images:
            patches, positions, count = self._patchify(image, self.max_soft_tokens)
            patches_per_image.append(patches)
            positions_per_image.append(positions)
            token_counts.append(count)

        placeholder_count = prompt.count(self.image_token)
        if placeholder_count != len(images):
            raise ValueError(
                f"Gemma4 image placeholders ({placeholder_count}) do not match images ({len(images)})"
            )
        video_placeholder_count = prompt.count("<|video|>")
        if video_placeholder_count != len(videos or ()):
            raise ValueError(
                f"Gemma4 video placeholders ({video_placeholder_count}) do not match videos ({len(videos or ())})"
            )
        replacements = iter(
            f"{self.boi_token}{self.image_token * count}{self.eoi_token}"
            for count in token_counts
        )
        prompt = re.sub(re.escape(self.image_token), lambda _match: next(replacements), prompt)
        media = {
            "pixel_values": np.stack(patches_per_image) if patches_per_image else None,
            "image_position_ids": np.stack(positions_per_image) if positions_per_image else None,
            "num_soft_tokens_per_image": token_counts,
        }
        if videos:
            video_patches = []
            video_positions = []
            video_counts = []
            video_timestamps = []
            for frames, fps in videos:
                frames = np.asarray(frames)
                if frames.ndim != 4:
                    raise ValueError("Gemma4 videos must be T,H,W,C RGB arrays")
                if len(frames) == 0:
                    raise ValueError("Gemma4 videos must contain at least one frame")
                if len(frames) > self.video_num_frames:
                    indices = np.linspace(
                        0, len(frames) - 1, self.video_num_frames
                    ).round().astype(np.int64)
                    frames = frames[indices]
                frame_patches, frame_positions, count = [], [], 0
                for frame in frames:
                    patches, positions, count = self._patchify(
                        frame, self.video_soft_tokens
                    )
                    frame_patches.append(patches)
                    frame_positions.append(positions)
                video_patches.extend(frame_patches)
                video_positions.extend(frame_positions)
                video_counts.append(count)
                rate = fps if fps > 0 else self.video_fps
                video_timestamps.append([i / rate for i in range(len(frames))])
            replacements = []
            for count, timestamps in zip(video_counts, video_timestamps):
                frame_markers = []
                for seconds in timestamps:
                    stamp = f"{int(seconds // 60):02d}:{int(seconds % 60):02d}"
                    frame_markers.append(
                        f"{stamp} {self.boi_token}"
                        + "<|video|>" * count
                        + self.eoi_token
                    )
                replacements.append(" ".join(frame_markers))
            replacements_iter = iter(replacements)
            prompt = re.sub(
                re.escape("<|video|>"), lambda _match: next(replacements_iter), prompt
            )
            media.update(
                pixel_values_videos=np.stack(video_patches),
                video_position_ids=np.stack(video_positions),
                num_soft_tokens_per_frame=video_counts,
                num_frames_per_video=[len(timestamps) for timestamps in video_timestamps],
            )
        return prompt, media


def _gemma4_model_classes(config: dict[str, Any]):
    """Build MLX-LM Gemma4 classes that retain the unified vision weights."""
    from mlx import nn
    import mlx.core as mx
    from mlx_lm.models.gemma4.config import ModelArgs as UpstreamModelArgs
    from mlx_lm.models.gemma4.model import Model as UpstreamModel
    from mlx_lm.models.gemma4_text.model import Gemma4TextModel as UpstreamTextModel
    from mlx_lm.layers.attention import create_attention_mask, create_causal_mask

    vision_config = config.get("vision_config")
    if not isinstance(vision_config, dict):
        raise ValueError("Gemma4 unified config is missing vision_config")

    class VisionAwareTextModel(UpstreamTextModel):
        """MLX-LM Gemma4 text layers with Gemma4's visual-block mask contract."""

        def __init__(self, text_config):
            super().__init__(text_config)
            self._minimlx_image_token_id = int(config["image_token_id"])
            self._minimlx_video_token_id = int(config["video_token_id"])
            self._minimlx_visual_tokens = None
            if getattr(text_config, "use_bidirectional_attention", None) == "vision":
                self.no_chunked_prefill = True

        def _make_masks(self, h, cache):
            masks = super()._make_masks(h, cache)
            visual = self._minimlx_visual_tokens
            if visual is None or h.shape[1] <= 1 or visual.shape[1] != h.shape[1]:
                return masks

            previous = mx.concatenate(
                [mx.zeros_like(visual[:, :1]), visual[:, :-1]], axis=1
            )
            starts = visual & ~previous
            block_ids = mx.cumsum(starts.astype(mx.int32), axis=1) - 1
            q_blocks = mx.expand_dims(block_ids, -1)
            k_blocks = mx.expand_dims(block_ids, -2)
            same_block = visual[..., :, None] & visual[..., None, :]
            same_block = same_block & (q_blocks == k_blocks)

            result = []
            for layer, layer_cache, mask in zip(self.layers, cache, masks):
                if mask is None:
                    result.append(mask)
                    continue
                if isinstance(mask, str) and mask == "causal":
                    window = (
                        self.window_size
                        if layer.layer_type == "sliding_attention"
                        else None
                    )
                    mask = create_attention_mask(
                        h, layer_cache, window_size=window, return_array=True
                    )
                    if isinstance(mask, str) and mask == "causal":
                        mask = create_causal_mask(h.shape[1], window_size=window)
                result.append(mask | mx.expand_dims(same_block, 1))
            return result

        def __call__(self, inputs=None, cache=None, input_embeddings=None,
                     per_layer_inputs=None):
            if inputs is not None and inputs.shape[-1] > 1:
                token_ids = inputs.reshape(-1)
                visual = (token_ids == self._minimlx_image_token_id) | (
                    token_ids == self._minimlx_video_token_id
                )
                self._minimlx_visual_tokens = mx.expand_dims(visual, 0)
            else:
                self._minimlx_visual_tokens = None
            return super().__call__(
                inputs,
                cache=cache,
                input_embeddings=input_embeddings,
                per_layer_inputs=per_layer_inputs,
            )

    class ModelArgs(UpstreamModelArgs):
        @classmethod
        def from_dict(cls, params):
            args = UpstreamModelArgs.from_dict(params)
            args.vision_config = dict(params["vision_config"])
            args.image_token_id = int(params["image_token_id"])
            args.video_token_id = int(params["video_token_id"])
            return args

    class VisionEmbedder(nn.Module):
        def __init__(self):
            super().__init__()
            cfg = vision_config
            patch_dim = int(cfg["model_patch_size"]) ** 2 * 3
            dim = int(cfg["mm_embed_dim"])
            self.patch_ln1 = nn.LayerNorm(patch_dim)
            self.patch_dense = nn.Linear(patch_dim, dim)
            self.patch_ln2 = nn.LayerNorm(dim)
            self.pos_embedding = mx.zeros((int(cfg["mm_posemb_size"]), 2, dim))
            self.pos_norm = nn.LayerNorm(dim)

        def __call__(self, pixels, positions):
            hidden = self.patch_ln1(pixels)
            hidden = self.patch_dense(hidden)
            hidden = self.patch_ln2(hidden)
            ids = mx.maximum(positions, 0).astype(mx.int32)
            valid = (positions != -1).astype(hidden.dtype)
            hidden = hidden + (
                self.pos_embedding[ids[..., 0], 0] * valid[..., 0, None]
                + self.pos_embedding[ids[..., 1], 1] * valid[..., 1, None]
            )
            return self.pos_norm(hidden)

    class Projection(nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding_projection = nn.Linear(
                int(vision_config["output_proj_dims"]),
                int(config["text_config"]["hidden_size"]),
                bias=False,
            )
            self.embedding_pre_projection_norm = None
            self.eps = float(vision_config.get("rms_norm_eps", 1e-6))

        def __call__(self, values):
            values = values.astype(mx.float32)
            values = mx.fast.rms_norm(values, None, self.eps)
            return self.embedding_projection(values)

    class Model(UpstreamModel):
        def __init__(self, args):
            super().__init__(args)
            self.model.language_model = VisionAwareTextModel(args.text)
            self.vision_embedder = VisionEmbedder()
            self.embed_vision = Projection()

        def sanitize(self, weights):
            language = super().sanitize(weights)
            vision = {
                key: value
                for key, value in weights.items()
                if key.startswith(("vision_embedder.", "embed_vision."))
            }
            return {**language, **vision}

        def embed_inputs(
            self,
            inputs,
            *,
            pixel_values=None,
            image_position_ids=None,
            num_soft_tokens_per_image=None,
            pixel_values_videos=None,
            video_position_ids=None,
            num_soft_tokens_per_frame=None,
            num_frames_per_video=None,
        ):
            language = self.model.language_model
            # MLX-LM's Gemma4TextModel applies embed_scale to input_embeddings
            # inside forward. Return pre-scaled embeddings here, matching the
            # legacy VLM path where projected vision features are not scaled.
            embedded = language.embed_tokens(inputs)
            if pixel_values is None and pixel_values_videos is None:
                return embedded

            def scatter(source, positions, counts, frames_per_video, token_id, label):
                nonlocal embedded
                if source is None:
                    return
                if positions is None or counts is None:
                    raise ValueError(f"Gemma4 {label} inputs require positions and patch counts")
                source = mx.array(source)
                positions = mx.array(positions)
                features = self.embed_vision(self.vision_embedder(source, positions))
                features = features / language.embed_scale
                if frames_per_video is None:
                    compact = [features[i, :count] for i, count in enumerate(counts)]
                else:
                    compact = []
                    frame_offset = 0
                    for count, frame_count in zip(counts, frames_per_video):
                        compact.extend(
                            features[frame_offset + i, :count]
                            for i in range(frame_count)
                        )
                        frame_offset += frame_count
                features = mx.concatenate(compact, axis=0).astype(embedded.dtype)
                mask = inputs == int(token_id)
                marker_count = int(mx.sum(mask).item())
                if marker_count != features.shape[0]:
                    raise ValueError(
                        f"Gemma4 {label} markers ({marker_count}) do not match visual features ({features.shape[0]})"
                    )
                feature_index = mx.maximum(mx.cumsum(mask.astype(mx.int32)) - 1, 0)
                embedded = mx.where(mask[..., None], features[feature_index], embedded)

            scatter(
                pixel_values,
                image_position_ids,
                num_soft_tokens_per_image,
                None,
                self.args.image_token_id,
                "image",
            )
            scatter(
                pixel_values_videos,
                video_position_ids,
                num_soft_tokens_per_frame,
                num_frames_per_video,
                self.args.video_token_id,
                "video",
            )
            return embedded

    return Model, ModelArgs

def _prepare_gemma4_request(
    self,
    messages,
    image_parts,
    context_tokens,
    max_context_tokens,
    video_parts,
    chat_template_kwargs,
):
    if self.model is None or self.tokenizer is None or self.processor is None:
        raise RuntimeError("Gemma4 MLX-LM model is not loaded")
    template_options = dict(chat_template_kwargs or {})
    template_options.pop("tokenize", None)
    template_options.pop("add_generation_prompt", None)
    prompt = self.tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        **template_options,
    )
    images = []
    for part in image_parts:
        value = image_input(part)
        if isinstance(value, str) and value.startswith(("http://", "https://")):
            value = self._read_remote_image(value)
        if isinstance(value, str) or hasattr(value, "read"):
            image = self._load_processor_image(value)
        else:
            image = np.asarray(value.convert("RGB"))
        images.append(image)

    videos = []
    temporary_paths = []
    try:
        for part in video_parts or ():
            source, metadata, temporary_path = video_input(part)
            if temporary_path:
                temporary_paths.append(temporary_path)
            if isinstance(source, str):
                frames, decoded_metadata = decode_video_frames(
                    source,
                    metadata,
                    target_fps=self.processor.video_fps,
                    min_frames=1,
                    max_frames=self.processor.video_num_frames,
                )
                fps = float(decoded_metadata.get("fps") or self.processor.video_fps)
            else:
                frames = np.asarray(source)
                fps = float((metadata or {}).get("fps") or self.processor.video_fps)
            videos.append((frames, fps))
        prompt, media_inputs = self.processor(prompt, images=images, videos=videos)
    finally:
        for path in temporary_paths:
            Path(path).unlink(missing_ok=True)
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
    semantic_digest = hashlib.sha256()
    semantic_digest.update(str(self.descriptor.model_dir).encode())
    for image in images:
        pixels = np.asarray(image)
        semantic_digest.update(str(pixels.shape).encode())
        semantic_digest.update(pixels.tobytes())
    for frames, fps in videos:
        semantic_digest.update(str((frames.shape, fps)).encode())
        semantic_digest.update(np.asarray(frames).tobytes())
    return prompt_tokens, input_embeddings, semantic_digest.hexdigest()


class Gemma4UnifiedAdapter(MLXLMVisionAdapter):
    """MLX-LM Gemma4 text target with MiniMLX image embedding glue."""

    name = "gemma4-minimlx-vision"
    # Gemma4 vision patches use bidirectional attention within each visual
    # block, so the prompt portion must not be split across prefill chunks.
    requires_full_multimodal_prefill = True
    _prepare_image_request = _prepare_gemma4_request

    @staticmethod
    def can_load(descriptor: ModelDescriptor) -> bool:
        if not (
            descriptor.model_type.lower() == "gemma4_unified"
            and descriptor.metadata.get("has_vision")
            and descriptor.architecture.lower().endswith("forconditionalgeneration")
        ):
            return False
        try:
            config = json.loads((Path(descriptor.model_dir) / "config.json").read_text())
        except (OSError, ValueError):
            return False
        return isinstance(config.get("vision_config"), dict)

    def load(
        self, descriptor: ModelDescriptor, plan: ExecutionPlan | None = None
    ) -> "Gemma4UnifiedAdapter":
        root = Path(descriptor.model_dir).expanduser().resolve()
        config = json.loads((root / "config.json").read_text())
        processor_config = json.loads((root / "processor_config.json").read_text())
        tokenizer_config = json.loads((root / "tokenizer_config.json").read_text())
        from ..api.memory import memory_reserve_bytes, read_system_memory

        memory = read_system_memory()
        weight_bytes = int(descriptor.metadata.get("total_weight_bytes") or 0)
        if weight_bytes <= 0:
            weight_bytes = sum(path.stat().st_size for path in root.glob("model*.safetensors"))
        if weight_bytes <= 0:
            raise RuntimeError("Gemma4 checkpoint weight size is unavailable")
        if memory.total_bytes is None or memory.available_bytes is None:
            raise RuntimeError("MiniMLX could not verify available memory before loading Gemma4")
        safe_available = max(
            0,
            memory.available_bytes - memory_reserve_bytes(memory.total_bytes),
        )
        estimated_peak = int(weight_bytes * 1.25)
        if estimated_peak > safe_available:
            raise RuntimeError(
                "Gemma4 unified does not fit the safe available memory budget, and this "
                "family has no MiniMLX SSD paging path yet. Close other apps or use a "
                "smaller checkpoint."
            )
        try:
            from mlx_lm.utils import load_model, load_tokenizer
        except ImportError as exc:
            raise RuntimeError("Gemma4 MLX-LM route requires the mlx-lm package") from exc

        def resolve_model_classes(config):
            if config.get("model_type") != "gemma4_unified":
                raise ValueError("Gemma4 adapter received another model family")
            return _gemma4_model_classes(config)

        self.model, model_config = load_model(
            root,
            lazy=False,
            strict=True,
            get_model_classes=resolve_model_classes,
        )
        self.tokenizer = load_tokenizer(
            root, eos_token_ids=model_config.get("eos_token_id")
        )
        self.descriptor = descriptor
        self.processor = Gemma4UnifiedImageProcessor(
            config, {**processor_config, "tokenizer_config": tokenizer_config}
        )
        return self


__all__ = ["Gemma4UnifiedAdapter", "Gemma4UnifiedImageProcessor"]
