from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from ..deepseek41_processor import DeepSeek41Processor
from ..media import image_input
from ..types import ExecutionPlan, ModelDescriptor
from .mlx_lm_vision import MLXLMVisionAdapter
from .mlx_lm_standard import StandardTextAdapter


class DeepSeek41MLXLmAdapter(MLXLMVisionAdapter):
    """DeepSeek image generation on the MLX-LM target with MiniMLX vision glue."""

    name = "deepseek41-mlx-lm-vision"

    @staticmethod
    def can_load(descriptor: ModelDescriptor) -> bool:
        return bool(
            descriptor.metadata.get("deepseek41_vision_compatible")
            and descriptor.metadata.get("has_vision")
            and not descriptor.metadata.get("has_video")
            and not descriptor.metadata.get("has_engram")
            and not descriptor.metadata.get("has_engram_config")
            and descriptor.model_type.lower() in {"deepseek_v41", "deepseek_v41_text"}
        )

    def load(
        self,
        descriptor: ModelDescriptor,
        plan: ExecutionPlan | None = None,
    ) -> "DeepSeek41MLXLmAdapter":
        StandardTextAdapter.load(self, descriptor, plan)
        try:
            config = json.loads((Path(descriptor.model_dir) / "config.json").read_text())
            self.processor = DeepSeek41Processor(self.tokenizer, config)
        except Exception:
            self.unload()
            raise
        return self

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
            raise RuntimeError("DeepSeek MLX-LM vision model is not loaded")
        if video_parts:
            raise NotImplementedError("DeepSeek V4.1 image route does not support video")
        if not image_parts:
            raise ValueError("image generation requires at least one image")

        template_options = dict(chat_template_kwargs or {})
        template_options.pop("tokenize", None)
        template_options.pop("add_generation_prompt", None)
        # DeepSeek's processor replaces OpenAI-style image parts with its
        # checkpoint-specific image placeholder before tokenization.
        prompt = self.processor.apply_chat_template(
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
            images.append(value)

        digest = hashlib.sha256()
        digest.update(str(self.descriptor.model_dir).encode())
        for value in images:
            if hasattr(value, "getvalue"):
                pixels = value.getvalue()
            elif isinstance(value, bytes):
                pixels = value
            elif isinstance(value, str):
                pixels = Path(value).read_bytes()
            else:
                pixels = np.asarray(value.convert("RGB") if hasattr(value, "convert") else value).tobytes()
            digest.update(pixels)

        processed = self.processor(prompt, images=images, return_tensors="np")
        prompt_tokens = [int(token) for token in processed.pop("input_ids")[0].tolist()]
        processed.pop("attention_mask", None)
        limit_values = [value for value in (context_tokens, max_context_tokens) if value is not None]
        for limit in limit_values:
            if limit <= 0:
                raise ValueError("context limits must be positive")
        if limit_values:
            keep = min(limit_values)
            if len(prompt_tokens) > keep:
                removed = prompt_tokens[:-keep]
                if any(token >= self.processor.vocab_size for token in removed):
                    raise ValueError(
                        "context truncation would split a DeepSeek image span"
                    )
                prompt_tokens = prompt_tokens[-keep:]

        import mlx.core as mx

        media_inputs = {key: mx.array(value) for key, value in processed.items()}
        input_embeddings = self.model.embed_inputs(
            mx.array(prompt_tokens), **media_inputs
        )
        mx.eval(input_embeddings)
        if limit_values:
            keep = min(limit_values)
            input_embeddings = input_embeddings[-keep:]
        return prompt_tokens, input_embeddings, digest.hexdigest()
