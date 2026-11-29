"""MiniMLX-owned DeepSeek V4.1 image preprocessing and prompt expansion.

This module keeps the processor contract local to MiniMLX. The language model
and image tower are still being migrated separately.
"""

from __future__ import annotations

import base64
import io
import math
from typing import Any
from urllib.request import urlopen

import numpy as np
from PIL import Image, ImageOps

from .media import image_input

IMAGE_PLACEHOLDER = "<｜deepseek_image｜>"
IMAGE_START, IMAGE_PAD, IMAGE, IMAGE_NEW_LINE, IMAGE_END = range(5)
COMPRESS_PAD_TO = 4


def grid_tokens(height: int, width: int, patch_size: int, ratio: int) -> tuple[int, int, int]:
    rows = math.ceil((height // patch_size) / ratio)
    cols = math.ceil((width // patch_size) / ratio)
    count = rows * (cols + 1) + 2
    if rows % 2:
        count += cols + 1
    count += (rows + 1) // 2 * (cols + 1) % 2 * 2
    return rows, cols, count


def _resize_grid(height: int, width: int, patch: int, ratio: int, budget: int):
    aspect = height / width
    max_w_float = math.sqrt((budget - 2) / aspect + 0.25) - 0.5
    max_h_float = max_w_float * aspect
    if max_w_float < 1:
        max_w = 1
        max_h = (budget - 2) // 2
        max_h -= max_h % 2
        best_w, best_h = max_w * patch * ratio, max_h * patch * ratio
    elif max_h_float < 2:
        max_h = 2
        max_w = (budget - 2) // 2 - 1
        if max_w <= 1:
            raise ValueError("DeepSeek V4.1 image token budget is too small")
        best_w, best_h = max_w * patch * ratio, max_h * patch * ratio
    else:
        max_w = math.floor(max_w_float)
        max_h = math.floor(max_h_float)
        max_h -= max_h % 2
        factor = min(max_w * patch * ratio / width, max_h * patch * ratio / height)
        best_w = math.floor(width * factor / patch) * patch
        best_h = math.floor(height * factor / patch) * patch
    rows, cols, count = grid_tokens(best_h, best_w, patch, ratio)
    return rows, cols, best_h, best_w, count


def _safe_resize(height: int, width: int, patch: int, ratio: int, budget: int):
    budget -= COMPRESS_PAD_TO - 1
    rows, cols, count = grid_tokens(height, width, patch, ratio)
    while count > budget:
        rows, cols, height, width, count = _resize_grid(
            height, width, patch, ratio, budget
        )
        budget -= 1
    return rows, cols, height, width


def _image(value: Any) -> Image.Image:
    if hasattr(value, "uri") or hasattr(value, "data_base64"):
        value = image_input(value)
    if isinstance(value, Image.Image):
        return value.convert("RGB")
    if hasattr(value, "read"):
        try:
            value.seek(0)
        except (AttributeError, OSError):
            pass
        return Image.open(value).convert("RGB")
    if isinstance(value, np.ndarray):
        return Image.fromarray(value).convert("RGB")
    if isinstance(value, bytes):
        return Image.open(io.BytesIO(value)).convert("RGB")
    if isinstance(value, str) and value.startswith("data:"):
        header, _, payload = value.partition(",")
        if ";base64" not in header:
            raise ValueError(f"Unsupported data URL encoding: {header}")
        return Image.open(io.BytesIO(base64.b64decode(payload))).convert("RGB")
    if isinstance(value, str) and value.startswith(("http://", "https://")):
        from os import environ

        limit = max(1, int(environ.get("MINIMLX_MAX_IMAGE_BYTES", str(16 * 1024 * 1024))))
        with urlopen(value, timeout=30) as response:
            raw = response.read(limit + 1)
        if len(raw) > limit:
            raise ValueError(f"image exceeds MINIMLX_MAX_IMAGE_BYTES ({limit})")
        return Image.open(io.BytesIO(raw)).convert("RGB")
    if isinstance(value, str):
        return Image.open(value).convert("RGB")
    raise ValueError(f"Unsupported DeepSeek V4.1 image input: {type(value).__name__}")


def _patches(image: Any, patch: int, ratio: int, budget: int, min_pixels: int, max_ratio: int | None):
    image = _image(image)
    width, height = image.size
    if max_ratio and width > height * max_ratio:
        width = height * max_ratio
    if 0 < width * height < min_pixels:
        scale = math.sqrt(min_pixels / (width * height))
        width, height = int(width * scale), int(height * scale)
    best_w = math.ceil(width / patch) * patch
    best_h = math.ceil(height / patch) * patch
    rows, cols, best_h, best_w = _safe_resize(
        height, width, patch, ratio, budget
    )
    vit_h, vit_w = best_h // patch, best_w // patch
    if max_ratio and image.width >= max_ratio * image.height:
        image = image.resize((best_w, best_h))
    else:
        image = ImageOps.pad(image, (best_w, best_h), color=(127, 127, 127))
    pixels = np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / 255.0
    pixels = (pixels - 0.5) / 0.5
    patches = (
        pixels.reshape(3, vit_h, patch, vit_w, patch)
        .transpose(1, 3, 0, 2, 4)
        .reshape(vit_h * vit_w, 3, patch, patch)
    )
    return patches, rows, cols, vit_h, vit_w


def _image_block(rows: int, cols: int, start: int):
    compression_pad = COMPRESS_PAD_TO - 1 - start % COMPRESS_PAD_TO
    pad_h = rows % 2
    padded_rows = rows + pad_h
    row_len = cols + 1
    pad_last = padded_rows // 2 * row_len % 2 * 2
    types = np.array(([IMAGE] * cols + [IMAGE_NEW_LINE]) * rows + [IMAGE_PAD] * (row_len * pad_h), dtype=np.int32)
    order = np.arange(padded_rows * row_len).reshape(padded_rows // 2, 2, row_len).transpose(0, 2, 1).reshape(-1)
    image_idx = np.full((padded_rows * row_len,), -1, dtype=np.int32)
    image_idx.reshape(padded_rows, row_len)[:rows, :cols] = np.arange(rows * cols, dtype=np.int32).reshape(rows, cols)
    permutation = image_idx[order]
    permutation = permutation[permutation >= 0]
    types = np.concatenate((
        np.full((compression_pad,), IMAGE_PAD, dtype=np.int32),
        np.array([IMAGE_START], dtype=np.int32),
        types[order],
        np.full((pad_last,), IMAGE_PAD, dtype=np.int32),
        np.array([IMAGE_END], dtype=np.int32),
    ))
    return types, permutation


class DeepSeek41Processor:
    """Small processor facade consumed by MiniMLX and the transitional target."""

    def __init__(self, tokenizer, config: dict[str, Any]):
        self.tokenizer = tokenizer
        text = config.get("text_config") if isinstance(config.get("text_config"), dict) else {}
        def setting(name, default):
            return config.get(name, text.get(name, default))

        self.vocab_size = int(setting("vocab_size", 129280))
        self.patch_size = int(setting("vision_patch_size", 14))
        self.downsample_ratio = int(setting("vision_downsample_ratio", 3))
        self.max_tokens = int(setting("vision_max_n_token", 384))
        self.min_pixels = int(setting("vision_min_pixels", 147456))
        max_ratio = setting("vision_max_wh_ratio", 8)
        self.max_wh_ratio = None if max_ratio is None else int(max_ratio)

    def __getattr__(self, name):
        return getattr(self.tokenizer, name)

    @staticmethod
    def _content(content):
        if not isinstance(content, list):
            return content
        parts = []
        for item in content:
            if not isinstance(item, dict):
                parts.append(str(item))
            elif item.get("type") in {"text", "input_text"}:
                parts.append(str(item.get("text", item.get("content", ""))))
            elif item.get("type") in {"image", "image_url", "input_image"}:
                parts.append(IMAGE_PLACEHOLDER)
        return "".join(parts)

    def apply_chat_template(self, conversation, *args, **kwargs):
        conversation = [conversation] if isinstance(conversation, dict) else conversation
        normalized = []
        for message in conversation:
            if isinstance(message, dict):
                message = {**message, "content": self._content(message.get("content", ""))}
            normalized.append(message)
        return self.tokenizer.apply_chat_template(normalized, *args, **kwargs)

    def __call__(self, text: str, *, images=None, return_tensors="mlx", **kwargs):
        prompt_tokens = list(self.tokenizer.encode(text, add_special_tokens=False))
        if not images:
            result = {"input_ids": np.asarray([prompt_tokens], dtype=np.int32),
                      "attention_mask": np.ones((1, len(prompt_tokens)), dtype=np.int32)}
        else:
            images = list(images) if isinstance(images, (list, tuple)) else [images]
            marker_id = self.tokenizer.convert_tokens_to_ids(IMAGE_PLACEHOLDER)
            if marker_id is None or marker_id == getattr(self.tokenizer, "unk_token_id", None):
                raise ValueError(f"Token not found in tokenizer: {IMAGE_PLACEHOLDER}")
            if prompt_tokens.count(marker_id) != len(images):
                raise ValueError(f"Found {prompt_tokens.count(marker_id)} image placeholders but got {len(images)} images")
            tokens, patches_all, grids, offsets, types_all, permutations = [], [], [], [], [], []
            for token in prompt_tokens:
                if token != marker_id:
                    tokens.append(token)
                    continue
                patch_values, rows, cols, vit_h, vit_w = _patches(
                    images[len(grids)], self.patch_size, self.downsample_ratio,
                    self.max_tokens, self.min_pixels, self.max_wh_ratio,
                )
                types, permutation = _image_block(rows, cols, len(tokens))
                offsets.append(len(tokens))
                tokens.extend((self.vocab_size + types).tolist())
                patches_all.append(patch_values)
                grids.append((vit_h, vit_w))
                types_all.append(types)
                permutations.append(permutation)
            result = {
                "input_ids": np.asarray([tokens], dtype=np.int32),
                "attention_mask": np.ones((1, len(tokens)), dtype=np.int32),
                "pixel_values": np.concatenate(patches_all, axis=0),
                "image_grid_hw": np.asarray(grids, dtype=np.int32),
                "image_sample_indices": np.zeros((len(grids),), dtype=np.int32),
                "image_offsets": np.asarray(offsets, dtype=np.int32),
                "image_types": np.concatenate(types_all),
                "image_type_offsets": np.cumsum([0] + [len(x) for x in types_all], dtype=np.int32),
                "image_permutations": np.concatenate(permutations),
            }
        if return_tensors == "mlx":
            import mlx.core as mx

            return {key: mx.array(value) for key, value in result.items()}
        return result


__all__ = ["DeepSeek41Processor", "IMAGE_PLACEHOLDER"]
