"""Torch-free Qwen2.5-VL image processor construction."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_qwen25_image_processor(model_dir: str | Path, tokenizer: Any):
    """Load Qwen2.5-VL's configured PIL image path without its video stack."""
    root = Path(model_dir)
    preprocessor_path = root / "preprocessor_config.json"
    processor_path = root / "processor_config.json"
    preprocessor = (
        json.loads(preprocessor_path.read_text()) if preprocessor_path.is_file() else {}
    )
    processor_config = (
        json.loads(processor_path.read_text()) if processor_path.is_file() else {}
    )
    chat_template_path = root / "chat_template.json"
    chat_template_config = (
        json.loads(chat_template_path.read_text())
        if chat_template_path.is_file()
        else {}
    )
    image_config = dict(preprocessor)
    image_config.update(processor_config.get("image_processor") or {})
    image_config.pop("image_processor_type", None)
    image_config.pop("processor_class", None)
    allowed = {
        "patch_size",
        "temporal_patch_size",
        "merge_size",
        "image_mean",
        "image_std",
        "resample",
        "rescale_factor",
        "do_resize",
        "do_rescale",
        "do_normalize",
        "do_convert_rgb",
        "min_pixels",
        "max_pixels",
    }
    image_kwargs = {key: value for key, value in image_config.items() if key in allowed}

    from transformers.models.qwen2_vl.image_processing_pil_qwen2_vl import (
        Qwen2VLImageProcessorPil,
    )
    from transformers.models.qwen2_vl.processing_qwen2_vl import Qwen2VLProcessor

    class ImageOnlyQwen2VLProcessor(Qwen2VLProcessor):
        def __init__(self, image_processor, tokenizer, chat_template=None):
            super().__init__(
                image_processor=image_processor,
                tokenizer=tokenizer,
                video_processor=None,
                chat_template=chat_template,
            )

    wrapped_tokenizer = getattr(tokenizer, "_tokenizer", None)
    raw_tokenizer = (
        wrapped_tokenizer
        if callable(getattr(wrapped_tokenizer, "apply_chat_template", None))
        else tokenizer
    )
    image_processor = Qwen2VLImageProcessorPil(**image_kwargs)
    return ImageOnlyQwen2VLProcessor(
        image_processor=image_processor,
        tokenizer=raw_tokenizer,
        chat_template=(
            processor_config.get("chat_template")
            or chat_template_config.get("chat_template")
            or getattr(raw_tokenizer, "chat_template", None)
        ),
    )


__all__ = ["load_qwen25_image_processor"]
