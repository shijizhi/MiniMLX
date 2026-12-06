"""MiniCPM-OCR model glue using MLX-LM for text generation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .minicpm_ocr_config import MiniCPMOCRVisionConfig
from .minicpm_ocr_rope import MRoPERotary, build_position_ids
from .minicpm_ocr_vision import VisionModel, check_array_shape


@dataclass
class MiniCPMOCRArgs:
    """MLX-LM text args plus MiniCPM-OCR's vision and merge configuration."""

    text: Any
    qwen_args: Any
    vision: MiniCPMOCRVisionConfig
    model_type: str
    image_token_id: int
    unk_token_id: int
    insert_layer_id: int
    downsample_mode: str
    merge_kernel_size: tuple[int, int]
    merger_times: int

    @classmethod
    def from_dict(cls, config: dict[str, Any]):
        from mlx_lm.models.qwen3_5.config import ModelArgs as Qwen35Args

        text_config = config.get("text_config")
        vision_config = config.get("vision_config")
        if not isinstance(text_config, dict) or not isinstance(vision_config, dict):
            raise ValueError("MiniCPM-OCR config requires text_config and vision_config")
        qwen_config = dict(config)
        qwen_config["model_type"] = "qwen3_5"
        qwen_args = Qwen35Args.from_dict(qwen_config)
        return cls(
            text=qwen_args.text,
            qwen_args=qwen_args,
            vision=MiniCPMOCRVisionConfig.from_dict(vision_config),
            model_type=str(config.get("model_type", "minicpm_ocr")),
            image_token_id=int(config["image_token_id"]),
            unk_token_id=int(config.get("unk_token_id", config["image_token_id"])),
            insert_layer_id=int(config.get("insert_layer_id", 6)),
            downsample_mode=str(config.get("downsample_mode", "4x")),
            merge_kernel_size=tuple(config.get("merge_kernel_size", (2, 2))),
            merger_times=int(config.get("merger_times", 1)),
        )


class CrossAttention(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.scale = self.head_dim**-0.5
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)

    def __call__(self, x):
        batch, length, dim = x.shape
        q = self.q_proj(x).reshape(batch, length, self.heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.k_proj(x).reshape(batch, length, self.heads, self.head_dim).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(batch, length, self.heads, self.head_dim).transpose(0, 2, 1, 3)
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale)
        return self.out_proj(out.transpose(0, 2, 1, 3).reshape(batch, length, dim))


class VisionMerger(nn.Module):
    def __init__(self, args: MiniCPMOCRArgs):
        super().__init__()
        cfg = args.vision
        dim = cfg.hidden_size
        group = cfg.window_kernel_size
        packed = dim * group[0] * group[1]
        self.group = group
        self.pre_norm = nn.LayerNorm(packed, eps=1e-6)
        self.self_attn = CrossAttention(dim, cfg.num_attention_heads)
        self.layer_norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.linear_1 = nn.Linear(packed, cfg.window_intermediate_size)
        self.linear_2 = nn.Linear(cfg.window_intermediate_size, dim)
        # MiniCPM-OCR's ViT merger explicitly uses tanh-approximate GELU.
        self.act = nn.GELU(approx="tanh")

    def __call__(self, x, height: int, width: int):
        gh, gw = self.group
        if height % gh or width % gw:
            raise ValueError(f"MiniCPM vision grid {(height, width)} is not divisible by {(gh, gw)}")
        oh, ow, dim = height // gh, width // gw, x.shape[-1]
        windows = x.reshape(height, width, dim).reshape(oh, gh, ow, gw, dim)
        windows = windows.transpose(0, 2, 1, 3, 4).reshape(oh * ow, gh * gw, dim)
        normalized = self.layer_norm1(windows)
        windows = windows + self.self_attn(normalized)
        residual = mx.mean(windows, axis=1)
        merged = windows.reshape(oh * ow, gh * gw * dim)
        merged = self.linear_2(self.act(self.linear_1(self.pre_norm(merged))))
        return merged + residual, oh, ow


class MergerBlock(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.pre_norm = nn.LayerNorm(in_dim, eps=1e-6)
        self.linear_1 = nn.Linear(in_dim, in_dim)
        self.act = nn.GELU(approx="precise")
        self.linear_2 = nn.Linear(in_dim, out_dim)

    def __call__(self, x):
        return self.linear_2(self.act(self.linear_1(self.pre_norm(x))))


class FeatureMerger(nn.Module):
    def __init__(self, args: MiniCPMOCRArgs):
        super().__init__()
        self.kernel = args.merge_kernel_size
        in_dim = args.vision.hidden_size * self.kernel[0] * self.kernel[1]
        self.mlp = [
            MergerBlock(
                in_dim,
                args.text.hidden_size if index == args.merger_times - 1 else args.vision.hidden_size,
            )
            for index in range(args.merger_times)
        ]

    def __call__(self, x, height: int, width: int):
        for layer in self.mlp:
            kh, kw = self.kernel
            if height % kh or width % kw:
                raise ValueError(f"MiniCPM merge grid {(height, width)} is not divisible by {(kh, kw)}")
            oh, ow, dim = height // kh, width // kw, x.shape[-1]
            x = x.reshape(height, width, dim).reshape(oh, kh, ow, kw, dim)
            x = x.transpose(0, 2, 1, 3, 4).reshape(oh * ow, kh * kw * dim)
            x = layer(x)
            height, width = oh, ow
        return x


class MiniCPMOCRModel(nn.Module):
    """MiniCPM-OCR vision stack paired with MLX-LM's Qwen3.5 text model."""

    def __init__(self, args: MiniCPMOCRArgs):
        super().__init__()
        from mlx_lm.models.qwen3_5.model import Model as Qwen35Model

        self.args = args
        self.config = args
        self.language_model = Qwen35Model(args.qwen_args)
        rope_config = args.qwen_args.text.rope_parameters or {}
        sections = rope_config.get("mrope_section", [11, 11, 10])
        self._mrope_layers = []
        self._mrope_layer_indices = []
        for layer_index, layer in enumerate(self.layers):
            if not layer.is_linear:
                rotary = MRoPERotary(
                    layer.self_attn.rope,
                    sections,
                    rope_theta=args.qwen_args.text.rope_theta,
                )
                layer.self_attn.rope = rotary
                self._mrope_layers.append(rotary)
                self._mrope_layer_indices.append(layer_index)
        self._ocr_position_ids = None
        self._ocr_rope_delta = 0
        self._ocr_prompt_ids = None
        self._ocr_visual_spans: tuple[tuple[int, int], ...] = ()
        self.vision_tower = VisionModel(args.vision)
        self.vit_merger = VisionMerger(args)
        self.merger = FeatureMerger(args)

    @property
    def layers(self):
        return self.language_model.model.language_model.layers

    @property
    def quant_predicate(self):
        language_predicate = getattr(self.language_model, "quant_predicate", None)

        def predicate(path, module):
            if path.startswith(("vision_tower", "vit_merger", "merger")):
                return False
            return language_predicate(path, module) if language_predicate else True

        return predicate

    @property
    def cast_predicate(self):
        language_predicate = getattr(self.language_model, "cast_predicate", None)
        norm_suffixes = (
            ".input_layernorm.weight",
            ".post_attention_layernorm.weight",
            "language_model.norm.weight",
            ".q_norm.weight",
            ".k_norm.weight",
        )

        def predicate(path):
            if path.startswith(("vision_tower", "vit_merger", "merger")):
                return False
            if path.endswith(norm_suffixes):
                return False
            return language_predicate(path) if language_predicate else True

        return predicate

    def get_vision_embedding(self, pixel_values, tgt_sizes, downsample_mode=None):
        downsample_mode = downsample_mode or self.args.downsample_mode
        if downsample_mode not in ("4x", "16x"):
            raise ValueError("MiniCPM-OCR downsample_mode must be '4x' or '16x'")
        dtype = self.language_model.model.language_model.embed_tokens.weight.dtype
        result = []
        for batch_index, batch_pixels in enumerate(pixel_values or []):
            batch_targets = np.asarray(tgt_sizes[batch_index], dtype=np.int32)
            embeddings = []
            for image_index, pixels in enumerate(batch_pixels):
                pixels = mx.array(pixels, dtype=dtype)
                if pixels.ndim != 3:
                    raise ValueError("MiniCPM OCR pixel_values must be CHW tensors")
                # The processor packs patches as C x patch x (grid_w * patch).
                if pixels.shape[0] == 3:
                    pixels = pixels.transpose(1, 2, 0)
                target = batch_targets[image_index]
                grid_h, grid_w = int(target[0]), int(target[1])
                hidden = self.vision_tower.embeddings(
                    pixels[None, ...], tgt_sizes=mx.array([[grid_h, grid_w]], dtype=mx.int32)
                )
                use_vit_merger = downsample_mode == "16x"
                for layer_index, layer in enumerate(self.vision_tower.encoder.layers):
                    hidden = layer(hidden)
                    if use_vit_merger and layer_index == self.args.insert_layer_id:
                        merged, grid_h, grid_w = self.vit_merger(hidden[0], grid_h, grid_w)
                        hidden = merged[None, ...]
                hidden = self.vision_tower.post_layernorm(hidden)[0]
                embeddings.append(self.merger(hidden, grid_h, grid_w).astype(dtype))
            result.append(mx.concatenate(embeddings, axis=0) if embeddings else mx.zeros((0, self.args.text.hidden_size), dtype=dtype))
        return result

    def embed_inputs(self, input_ids, pixel_values=None, tgt_sizes=None, image_bound=None, **kwargs):
        input_ids = mx.array(input_ids, dtype=mx.int32)
        if input_ids.ndim == 1:
            input_ids = input_ids[None, :]
        embed_tokens = self.language_model.model.language_model.embed_tokens
        embeds = embed_tokens(input_ids)
        if pixel_values is None:
            self.clear_multimodal_positions()
            return embeds[0] if embeds.shape[0] == 1 else embeds
        downsample_mode = kwargs.get("downsample_mode", self.args.downsample_mode)
        self._ocr_position_ids, self._ocr_rope_delta = build_position_ids(
            input_ids,
            image_bound,
            tgt_sizes,
            downsample_mode=downsample_mode,
            patch_size=self.args.vision.patch_size,
        )
        self._ocr_prompt_ids = input_ids[0].tolist()
        self._ocr_visual_spans = tuple(
            (int(start), int(end))
            for start, end in np.asarray(image_bound[0], dtype=np.int32).reshape(-1, 2)
        )
        for rotary in self._mrope_layers:
            rotary.set_positions(self._ocr_position_ids, self._ocr_rope_delta)
        downsample_mode = kwargs.pop("downsample_mode", None)
        features = self.get_vision_embedding(pixel_values, tgt_sizes, downsample_mode)
        if image_bound is None:
            raise ValueError("MiniCPM OCR image preprocessing must provide image_bound")
        updated = []
        for batch_index in range(embeds.shape[0]):
            current = embeds[batch_index]
            bounds = np.asarray(image_bound[batch_index], dtype=np.int32).reshape(-1, 2)
            feature_array = features[batch_index]
            indices = np.concatenate([np.arange(start, end) for start, end in bounds if end > start]) if len(bounds) else np.zeros((0,), dtype=np.int32)
            if len(indices) != feature_array.shape[0]:
                raise ValueError(
                    "MiniCPM OCR visual feature/token mismatch: "
                    f"features={feature_array.shape[0]}, placeholders={len(indices)}"
                )
            if len(indices):
                ids = mx.array(indices, dtype=mx.uint32)
                current = current.at[ids].add(feature_array.astype(current.dtype) - current[ids])
            updated.append(current)
        stacked = mx.stack(updated)
        return stacked[0] if stacked.shape[0] == 1 else stacked

    def clear_multimodal_positions(self):
        self._ocr_position_ids = None
        self._ocr_rope_delta = 0
        self._ocr_prompt_ids = None
        self._ocr_visual_spans = ()
        for rotary in self._mrope_layers:
            rotary.set_positions(None, 0)

    def set_multimodal_prompt_tokens(self, prompt_tokens):
        """Align visual positions after MLX-LM adapter context-window trimming."""
        if self._ocr_position_ids is None or self._ocr_prompt_ids is None:
            return
        prompt_tokens = [int(token) for token in prompt_tokens]
        original = self._ocr_prompt_ids
        if not prompt_tokens:
            raise ValueError("MiniCPM-OCR prompt cannot be empty after context trimming")
        if len(prompt_tokens) > len(original) or original[-len(prompt_tokens):] != prompt_tokens:
            raise ValueError("trimmed MiniCPM-OCR prompt is not a suffix of its processed prompt")
        removed = len(original) - len(prompt_tokens)
        for start, end in self._ocr_visual_spans:
            if start < removed < end:
                raise ValueError(
                    "context limit would truncate a MiniCPM-OCR visual token span; "
                    "increase the context limit or reduce image slice resolution"
                )
        if removed:
            self._ocr_position_ids = self._ocr_position_ids[..., removed:]
            self._ocr_rope_delta += removed
            self._ocr_prompt_ids = original[removed:]
            for rotary in self._mrope_layers:
                rotary.set_positions(self._ocr_position_ids, self._ocr_rope_delta)

    def __call__(self, inputs, cache=None, input_embeddings=None, **kwargs):
        if input_embeddings is None:
            input_embeddings = self.embed_inputs(inputs, **kwargs)
        if input_embeddings.ndim == 2:
            input_embeddings = input_embeddings[None, ...]
        return self.language_model(inputs, cache=cache, input_embeddings=input_embeddings)

    def make_cache(self):
        """Use Qwen3.5's hybrid recurrent/KV cache layout for generation."""
        return self.language_model.make_cache()

    def sanitize(self, weights):
        language_weights = {}
        for original, value in weights.items():
            key = original
            if key.startswith("model.language_model.model."):
                key = "language_model.model." + key.removeprefix(
                    "model.language_model.model."
                )
            elif key.startswith("model.language_model.lm_head."):
                key = "language_model.lm_head." + key.removeprefix(
                    "model.language_model.lm_head."
                )
            elif key.startswith("model.lm_head."):
                key = "lm_head." + key.removeprefix("model.lm_head.")
            if key.startswith(("language_model.", "lm_head.")):
                if key.endswith((
                    ".input_layernorm.weight",
                    ".post_attention_layernorm.weight",
                    "language_model.norm.weight",
                    ".q_norm.weight",
                    ".k_norm.weight",
                )):
                    value = value.astype(mx.float32)
                language_weights[key] = value
        vision_weights = {}
        for key, value in weights.items():
            normalized = key.removeprefix("model.")
            if normalized.startswith("vision_tower.vit_merger."):
                vision_weights[normalized.removeprefix("vision_tower.")] = value
            elif normalized.startswith("vision_tower."):
                vision_weights[normalized] = value
            elif normalized.startswith("vpm."):
                vision_weights[normalized.replace("vpm.", "vision_tower.", 1)] = value
            elif normalized.startswith(("vit_merger.", "merger.")):
                vision_weights[normalized] = value
        sanitized = {
            f"language_model.{key}": value
            for key, value in self.language_model.sanitize(language_weights).items()
        }
        for key, value in vision_weights.items():
            if key.endswith("embeddings.patch_embedding.weight") and not check_array_shape(value):
                value = value.transpose(0, 2, 3, 1)
            vision_weights[key] = value
        sanitized.update(vision_weights)
        return sanitized


def model_classes(config: dict[str, Any]):
    model_type = str(config.get("model_type", "")).lower()
    if model_type != "minicpm_ocr":
        raise ValueError(f"expected model_type=minicpm_ocr, got {model_type!r}")
    return MiniCPMOCRModel, MiniCPMOCRArgs

