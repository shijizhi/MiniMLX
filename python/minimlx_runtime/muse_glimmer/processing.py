# Resize and patch layout adapted from MLX-VLM (MIT).
import itertools
import math

import numpy as np
from PIL import Image

from .config import video_pool_factor


def smart_resize(height: int, width: int, patch_size: int, max_tokens: int):
    ideal_h = height / patch_size
    ideal_w = width / patch_size
    ratio = ideal_w / ideal_h if ideal_h > 0 else 1.0
    if ideal_h * ideal_w > max_tokens:
        ideal_h = math.sqrt(max_tokens / ratio)
        ideal_w = ideal_h * ratio
    candidates = set(
        itertools.product(
            (math.floor(ideal_h), math.ceil(ideal_h)),
            (math.floor(ideal_w), math.ceil(ideal_w)),
        )
    )
    candidates = [
        (h, w) for h, w in candidates if h >= 1 and w >= 1 and h * w <= max_tokens
    ]
    if not candidates:
        candidates = [(max(1, round(ideal_h)), max(1, round(ideal_w)))]
    patch_h, patch_w = min(
        candidates, key=lambda grid: abs(grid[0] / grid[1] - height / width)
    )
    return patch_h * patch_size, patch_w * patch_size


def expand_media(prompt, marker, replacements):
    parts = prompt.split(marker)
    if len(parts) - 1 != len(replacements):
        raise ValueError(f"Muse Glimmer media placeholders do not match the provided inputs: {marker}")
    return parts[0] + "".join(replacement + tail for replacement, tail in zip(replacements, parts[1:]))


def patchify(frames, vision, settings, kind):
    temporal = vision.patch_temporal
    patch = vision.patch_size
    video = kind == "video"
    pool = video_pool_factor(vision.video_compression_ratio) if video else 1
    side = patch * vision.merge_size * pool
    max_tokens = int(settings.get("max_video_frame_tokens" if video else "max_image_tokens", 256 if video else 4096))
    first = np.asarray(frames[0])
    height, width = smart_resize(*first.shape[:2], side, max_tokens)
    pixels = []
    for frame in frames:
        image = frame if isinstance(frame, Image.Image) else Image.fromarray(frame)
        with image.resize((width, height), Image.Resampling.LANCZOS) as resized:
            pixels.append(np.asarray(resized, dtype=np.float32))
        if image is not frame:
            image.close()
    pixels.extend([pixels[-1]] * (-len(pixels) % temporal))
    pixels = np.stack(pixels)
    pixels *= float(settings.get("rescale_factor", 1 / 255))
    pixels -= np.asarray(settings.get("image_mean", (0.5,) * 3), dtype=np.float32)
    pixels /= np.asarray(settings.get("image_std", (0.5,) * 3), dtype=np.float32)
    grid = (len(pixels) // temporal, height // patch, width // patch)
    t, h, w = grid
    pixels = pixels.reshape(t, temporal, h, patch, w, patch, 3).transpose(0, 2, 4, 1, 6, 3, 5)
    return pixels.reshape(t * h * w, temporal * 3 * patch**2), grid
