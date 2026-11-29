"""MiniMLX-owned DeepSeek V4 vision tower and aligner."""

from __future__ import annotations

import math
from types import MethodType, SimpleNamespace
from typing import Any

import mlx.core as mx
import mlx.nn as nn


VISION_NORM_EPS = 1e-6


def _cos_sin(height: int, width: int, dim: int, theta: float):
    inv_freq = 1.0 / (
        theta ** (mx.arange(0, dim, 2, dtype=mx.float32) / dim)
    )
    hpos = mx.broadcast_to(mx.arange(height)[:, None], (height, width))
    wpos = mx.broadcast_to(mx.arange(width)[None, :], (height, width))
    positions = mx.stack([hpos, wpos], axis=-1).reshape(-1, 2, 1)
    freqs = (positions.astype(mx.float32) * inv_freq).reshape(height * width, -1)
    return mx.cos(freqs)[:, None, :], mx.sin(freqs)[:, None, :]


def _apply_rotary(x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
    dtype = x.dtype
    x1, x2 = mx.split(x.astype(mx.float32), 2, axis=-1)
    return mx.concatenate(
        [x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1
    ).astype(dtype)


class _PatchEmbed(nn.Module):
    def __init__(self, config: Any, source: Any | None = None):
        super().__init__()
        patch_dim = 3 * config.vision_patch_size**2
        self.proj = source.proj if source is not None else nn.Linear(patch_dim, config.vision_dim)

    def __call__(self, patches: mx.array) -> mx.array:
        return self.proj(patches.reshape(patches.shape[0], -1))


class _VisionAttention(nn.Module):
    def __init__(self, config: Any, source: Any | None = None):
        super().__init__()
        self.n_heads = config.vision_n_heads
        self.head_dim = config.vision_dim // config.vision_n_heads
        self.scale = self.head_dim**-0.5
        self.wqkv = (
            source.wqkv
            if source is not None
            else nn.Linear(config.vision_dim, 3 * config.vision_dim)
        )
        self.wo = (
            source.wo
            if source is not None
            else nn.Linear(config.vision_dim, config.vision_dim)
        )

    def __call__(self, x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
        n = x.shape[0]
        q, k, v = (
            value.reshape(n, self.n_heads, self.head_dim)
            for value in mx.split(self.wqkv(x), 3, axis=-1)
        )
        q = _apply_rotary(q, cos, sin).transpose(1, 0, 2)
        k = _apply_rotary(k, cos, sin).transpose(1, 0, 2)
        v = v.transpose(1, 0, 2)
        output = mx.fast.scaled_dot_product_attention(
            q[None], k[None], v[None], scale=self.scale
        )[0]
        return self.wo(output.transpose(1, 0, 2).reshape(n, -1))


class _VisionMLP(nn.Module):
    def __init__(self, config: Any, source: Any | None = None):
        super().__init__()
        self.w1 = (
            source.w1
            if source is not None
            else nn.Linear(config.vision_dim, 2 * config.vision_inter_dim, bias=False)
        )
        self.w2 = (
            source.w2
            if source is not None
            else nn.Linear(config.vision_inter_dim, config.vision_dim, bias=False)
        )

    def __call__(self, x: mx.array) -> mx.array:
        gate, up = mx.split(self.w1(x), 2, axis=-1)
        return self.w2(nn.silu(gate) * up)


class _VisionBlock(nn.Module):
    def __init__(self, config: Any, source: Any | None = None):
        super().__init__()
        self.norm1 = (
            source.norm1
            if source is not None
            else nn.RMSNorm(config.vision_dim, eps=VISION_NORM_EPS)
        )
        self.attn = _VisionAttention(config, source.attn if source is not None else None)
        self.norm2 = (
            source.norm2
            if source is not None
            else nn.RMSNorm(config.vision_dim, eps=VISION_NORM_EPS)
        )
        self.ffn = _VisionMLP(config, source.ffn if source is not None else None)

    def __call__(self, x: mx.array, cos: mx.array, sin: mx.array) -> mx.array:
        x = x + self.attn(self.norm1(x), cos, sin)
        return x + self.ffn(self.norm2(x))


class DeepSeekV4VisionTower(nn.Module):
    """The checkpoint's ViT, with parameter names matching its source schema."""

    def __init__(self, config: Any, source: Any | None = None):
        super().__init__()
        head_dim = config.vision_dim // config.vision_n_heads
        if head_dim % 4:
            raise ValueError("DeepSeek V4 vision head dimension must divide by 4")
        self.rope_dim = head_dim // 2
        self.rope_theta = config.vision_rope_theta
        self.patch_embed = _PatchEmbed(
            config, source.patch_embed if source is not None else None
        )
        self.blocks = [
            _VisionBlock(config, source.blocks[index] if source is not None else None)
            for index in range(config.vision_n_layers)
        ]
        self.norm = (
            source.norm
            if source is not None
            else nn.RMSNorm(config.vision_dim, eps=VISION_NORM_EPS)
        )

    def __call__(self, patches: mx.array, height: int, width: int) -> mx.array:
        if patches.shape[0] != height * width:
            raise ValueError(
                f"Expected {height * width} vision patches, got {patches.shape[0]}"
            )
        x = self.patch_embed(patches)
        cos, sin = _cos_sin(height, width, self.rope_dim, self.rope_theta)
        for block in self.blocks:
            x = block(x, cos, sin)
        return self.norm(x)


class DeepSeekV4Aligner(nn.Module):
    """Pack spatial feature blocks and project them into the text hidden space."""

    def __init__(self, config: Any, source: Any | None = None):
        super().__init__()
        self.downsample_ratio = config.vision_downsample_ratio
        in_dim = config.vision_dim * self.downsample_ratio**2
        self.w1 = source.w1 if source is not None else nn.Linear(in_dim, config.hidden_size)
        self.w2 = (
            source.w2
            if source is not None
            else nn.Linear(config.hidden_size, config.hidden_size)
        )
        self.gelu = nn.GELU()

    def __call__(self, x: mx.array, height: int, width: int) -> mx.array:
        ratio = self.downsample_ratio
        dim = x.shape[-1]
        pad_h, pad_w = -height % ratio, -width % ratio
        x = x.reshape(height, width, dim)
        if pad_h or pad_w:
            x = mx.pad(x, ((0, pad_h), (0, pad_w), (0, 0)))
        out_h, out_w = math.ceil(height / ratio), math.ceil(width / ratio)
        x = x.reshape(out_h, ratio, out_w, ratio, dim)
        x = x.transpose(0, 2, 4, 1, 3).reshape(out_h * out_w, dim * ratio**2)
        return self.w2(self.gelu(self.w1(x)))


def _encode_image(self, patches: mx.array, height: int, width: int) -> mx.array:
    if self.config.vision_n_layers == 0:
        raise ValueError("This DeepSeek V4 checkpoint has no vision tower")
    dtype = self.vision.patch_embed.proj.weight.dtype
    features = self.vision(patches.astype(dtype), height, width)
    return self.aligner(features, height, width)


def _encode_images(
    self,
    pixel_values: mx.array,
    image_grid_hw: mx.array,
    image_permutations: mx.array,
) -> list[mx.array]:
    patch_offset = 0
    permutation_offset = 0
    image_features = []
    ratio = self.config.vision_downsample_ratio
    for height, width in image_grid_hw.tolist():
        n_patches = int(height * width)
        n_features = math.ceil(height / ratio) * math.ceil(width / ratio)
        patches = pixel_values[patch_offset : patch_offset + n_patches]
        permutation = image_permutations[
            permutation_offset : permutation_offset + n_features
        ]
        encoded = self.encode_image(patches, height, width)
        image_features.append(encoded[permutation])
        patch_offset += n_patches
        permutation_offset += n_features

    if patch_offset != pixel_values.shape[0]:
        raise ValueError("DeepSeek V4 image grids do not account for all patches")
    if permutation_offset != image_permutations.shape[0]:
        raise ValueError("DeepSeek V4 image grids do not account for all permutations")
    return image_features


def _merge_image_embeddings(
    self,
    input_ids: mx.array,
    inputs_embeds: mx.array,
    image_features: list[mx.array],
    image_sample_indices: mx.array,
    image_offsets: mx.array,
    image_types: mx.array,
    image_type_offsets: mx.array,
) -> mx.array:
    params = mx.stack(
        [self.image_start, self.image_pad, self.image_pad, self.image_newline, self.image_end]
    ).astype(inputs_embeds.dtype)
    vocab_size = self.config.vocab_size
    for image_idx, features in enumerate(image_features):
        type_start = int(image_type_offsets[image_idx].item())
        type_end = int(image_type_offsets[image_idx + 1].item())
        types = image_types[type_start:type_end]
        block = params[types]
        image_mask = types == 2
        if int(image_mask.sum().item()) != features.shape[0]:
            raise ValueError("DeepSeek V4 image layout does not match aligned features")
        block[image_mask] = features.astype(inputs_embeds.dtype)

        sample_idx = int(image_sample_indices[image_idx].item())
        prompt_offset = int(image_offsets[image_idx].item())
        prompt_end = prompt_offset + block.shape[0]
        expected_ids = vocab_size + types
        if not mx.array_equal(
            input_ids[sample_idx, prompt_offset:prompt_end], expected_ids
        ).item():
            raise ValueError("DeepSeek V4 image metadata does not match prompt sentinels")
        inputs_embeds[sample_idx, prompt_offset:prompt_end] = block
    return inputs_embeds


def _get_input_embeddings(
    self,
    input_ids: mx.array | None = None,
    pixel_values: mx.array | None = None,
    **kwargs,
):
    squeeze_batch = input_ids.ndim == 1
    if squeeze_batch:
        input_ids = input_ids[None, :]
    if input_ids.ndim != 2:
        raise ValueError("DeepSeek input_ids must have shape [sequence] or [batch, sequence]")
    safe_ids = mx.where(
        (input_ids >= 0) & (input_ids < self.config.vocab_size), input_ids, 0
    )
    language_model = getattr(self, "language_model", None)
    if language_model is not None:
        embedding = language_model.model.embed_tokens
    else:
        # MLX-LM DeepSeek target: Model -> MiniMLX EmbeddingTextModel -> token embedding.
        embedding = self.model.model.embed_tokens
    inputs_embeds = embedding(safe_ids)
    if pixel_values is None:
        if squeeze_batch:
            inputs_embeds = inputs_embeds[0]
        return SimpleNamespace(inputs_embeds=inputs_embeds)
    if self.config.vision_n_layers == 0:
        raise ValueError("Pixel values require a DeepSeek V4 vision checkpoint")

    required = (
        "image_grid_hw",
        "image_sample_indices",
        "image_offsets",
        "image_types",
        "image_type_offsets",
        "image_permutations",
    )
    missing = [name for name in required if kwargs.get(name) is None]
    if missing:
        raise ValueError("Missing DeepSeek V4 image metadata: " + ", ".join(missing))

    image_features = kwargs.get("cached_image_features")
    vision_cache = kwargs.get("vision_cache")
    image_key = kwargs.get("_image_key")
    if image_features is None and vision_cache is not None and image_key is not None:
        image_features = vision_cache.get(image_key)
    if image_features is None:
        image_features = self._encode_images(
            pixel_values,
            kwargs["image_grid_hw"],
            kwargs["image_permutations"],
        )
        if vision_cache is not None and image_key is not None:
            mx.eval(*image_features)
            vision_cache.put(image_key, image_features)

    inputs_embeds = self._merge_image_embeddings(
        input_ids,
        inputs_embeds,
        image_features,
        kwargs["image_sample_indices"],
        kwargs["image_offsets"],
        kwargs["image_types"],
        kwargs["image_type_offsets"],
    )
    if squeeze_batch:
        inputs_embeds = inputs_embeds[0]
    return SimpleNamespace(inputs_embeds=inputs_embeds)


def install_deepseek41_vision(model: Any, vision: Any, aligner: Any) -> None:
    """Attach MiniMLX vision components to an MLX-LM-compatible target.

    The caller owns checkpoint loading and supplies the components explicitly.
    This keeps the runtime adapter independent of any particular upstream
    model wrapper or its attribute layout.
    """
    if getattr(model, "config", None) is None:
        raise TypeError("DeepSeek V4.1 target must expose its model config")
    model.vision = vision
    model.aligner = aligner
    model.encode_image = MethodType(_encode_image, model)
    model._encode_images = MethodType(_encode_images, model)
    model._merge_image_embeddings = MethodType(_merge_image_embeddings, model)
    model.get_input_embeddings = MethodType(_get_input_embeddings, model)


__all__ = [
    "DeepSeekV4Aligner",
    "DeepSeekV4VisionTower",
    "install_deepseek41_vision",
]
