"""Torch-free Qwen3.5 image preprocessing using Transformers' PIL processor."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class ImageOnlyQwen3VLProcessor:
    """Qwen3-VL prompt/image processor without constructing its video backend.

    Transformers' AutoProcessor eagerly instantiates Qwen3VLVideoProcessor,
    which currently requires Torch and Torchvision. MiniMLX only needs the
    processor's image path here and supplies the PIL image processor directly.
    """

    def __init__(self, processor: Any) -> None:
        self._processor = processor

    def apply_chat_template(self, *args: Any, **kwargs: Any) -> Any:
        return self._processor.apply_chat_template(*args, **kwargs)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self._processor(*args, **kwargs)


def load_qwen35_image_processor(model_dir: str | Path, tokenizer: Any) -> ImageOnlyQwen3VLProcessor:
    """Build the registered Qwen3-VL text/image processor without AutoProcessor."""
    root = Path(model_dir)
    preprocessor_path = root / "preprocessor_config.json"
    processor_path = root / "processor_config.json"
    preprocessor_config = (
        json.loads(preprocessor_path.read_text()) if preprocessor_path.is_file() else {}
    )
    processor_config = (
        json.loads(processor_path.read_text()) if processor_path.is_file() else {}
    )
    image_config = dict(preprocessor_config)
    image_config.update(processor_config.get("image_processor") or {})

    # The Qwen2-VL PIL implementation is the no-Torch counterpart to the
    # checkpoint's Qwen2VLImageProcessorFast. Convert the checkpoint's
    # longest/shortest edge fields to its documented pixel-budget arguments.
    image_config.pop("image_processor_type", None)
    image_config.pop("processor_class", None)
    size = image_config.pop("size", {}) or {}
    if "shortest_edge" in size:
        image_config["min_pixels"] = size["shortest_edge"]
    if "longest_edge" in size:
        image_config["max_pixels"] = size["longest_edge"]

    allowed = {
        "patch_size",
        "temporal_patch_size",
        "merge_size",
        "image_mean",
        "image_std",
        "rescale_factor",
        "do_rescale",
        "do_normalize",
        "do_convert_rgb",
        "min_pixels",
        "max_pixels",
    }
    image_kwargs = {key: value for key, value in image_config.items() if key in allowed}
    image_kwargs.setdefault("patch_size", 16)

    from transformers import Qwen3VLProcessor
    from transformers.models.qwen2_vl.image_processing_pil_qwen2_vl import (
        Qwen2VLImageProcessorPil,
    )

    class ImageOnlyProcessor(Qwen3VLProcessor):
        def check_argument_for_proper_class(self, argument_name: str, argument: Any) -> None:
            # This API object is used only for image requests. Avoid loading the
            # upstream video processor, which would require Torch/Torchvision.
            if argument_name == "video_processor" and argument is None:
                return
            super().check_argument_for_proper_class(argument_name, argument)

    wrapped_tokenizer = getattr(tokenizer, "_tokenizer", None)
    raw_tokenizer = (
        wrapped_tokenizer
        if callable(getattr(wrapped_tokenizer, "apply_chat_template", None))
        else tokenizer
    )
    image_processor = Qwen2VLImageProcessorPil(**image_kwargs)
    processor = ImageOnlyProcessor(
        image_processor=image_processor,
        tokenizer=raw_tokenizer,
        video_processor=None,
        chat_template=(
            processor_config.get("chat_template")
            or getattr(raw_tokenizer, "chat_template", None)
        ),
    )
    return ImageOnlyQwen3VLProcessor(processor)
