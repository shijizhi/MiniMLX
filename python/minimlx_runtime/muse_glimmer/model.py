"""Muse Glimmer vision on the MLX-LM text backbone."""

import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.checkpoint import from_llava_layout, from_text_layout
from mlx_lm.models.muse_glimmer.config import ModelArgs
from mlx_lm.models.muse_glimmer.model import Model as TextModel

from .config import VisionConfig
from .vision import VisionModel

_VISION_NAMES = ("vision_tower.", "vision_adapter.", "vision_projection.", "perception_emb_norm.")


class Model(TextModel):
    def __init__(self, config):
        super().__init__(ModelArgs.from_dict(config))
        self.model_type = "muse_glimmer"
        vision_config = config["vision_config"]
        self.vision = VisionConfig(**{
            name: value for name, value in vision_config.items()
            if name in VisionConfig.__dataclass_fields__
        })
        self.vision_tower = VisionModel(self.vision)
        self.vision_adapter = nn.Module()
        width = config.get("out_hidden_size", self.vision.hidden_size * self.vision.merge_size**2)
        projector_width = config["projector_hidden_size"]
        self.vision_adapter.fc1 = nn.Linear(width, projector_width, bias=False)
        self.vision_adapter.fc2 = nn.Linear(projector_width, projector_width, bias=False)
        self.vision_projection = nn.Linear(projector_width, self.args.hidden_size, bias=False)
        self.media_token_ids = {
            "image": config["image_token_id"],
            "video": config.get("video_token_id"),
        }

    @staticmethod
    def sanitize_key(key):
        key = from_llava_layout(key)
        if key.removeprefix("model.").startswith(_VISION_NAMES):
            return key.removeprefix("model.")
        if key.startswith("language_model."):
            key = key.removeprefix("language_model.")
        return from_text_layout(key)

    def sanitize(self, weights):
        return {
            self.sanitize_key(key): value for key, value in weights.items()
            if not key.endswith("rotary_emb.inv_freq")
        }

    def embed_media(self, tokens, media):
        text = self.model.language_model
        embeddings = mx.fast.rms_norm(text.embed_tokens(mx.array(tokens)), None, text.embed_eps)
        for kind, (pixels, grids) in media.items():
            features = self.vision_tower(
                mx.array(pixels, dtype=text.norm.weight.dtype),
                mx.array(grids),
                is_video=kind == "video",
            )
            features = nn.gelu(self.vision_adapter.fc1(features))
            features = self.vision_projection(nn.gelu(self.vision_adapter.fc2(features)))
            features = mx.fast.rms_norm(features, None, text.embed_eps)
            positions = [index for index, token in enumerate(tokens) if token == self.media_token_ids[kind]]
            if len(positions) != features.shape[0]:
                raise ValueError(f"Muse Glimmer {kind} feature count does not match prompt tokens")
            embeddings[mx.array(positions)] = features.astype(embeddings.dtype)
        return embeddings

    def __call__(self, inputs, cache=None, input_embeddings=None):
        if input_embeddings is None:
            return super().__call__(inputs, cache=cache)
        logits, _ = self._forward_embeddings(input_embeddings, cache)
        return logits

    def dflash_forward(self, inputs, cache, layer_ids, *, last_logits_only=False):
        text = self.model.language_model
        embeddings = mx.fast.rms_norm(text.embed_tokens(inputs), None, text.embed_eps)
        return self._forward_embeddings(embeddings, cache, layer_ids, last_logits_only)

    def _forward_embeddings(self, embeddings, cache, layer_ids=(), last_logits_only=False):
        text = self.model.language_model
        if cache is None:
            cache = [None] * len(text.layers)
        hidden = embeddings
        captured = {}
        for index, (layer, layer_cache, mask) in enumerate(zip(text.layers, cache, text._masks(hidden, cache))):
            hidden = layer(hidden, mask, layer_cache)
            if index in layer_ids:
                captured[index] = hidden
        if last_logits_only:
            hidden = hidden[:, -1:]
        hidden = text.norm(hidden)
        logits = text.embed_tokens.as_linear(hidden) if self.tie_word_embeddings else self.lm_head(hidden)
        cap = self.args.final_logit_softcapping
        return (
            mx.tanh(logits * self.args.output_multiplier / cap) * cap,
            mx.concatenate([captured[index] for index in layer_ids], axis=-1) if layer_ids else None,
        )


class ModelConfig:
    @staticmethod
    def from_dict(config):
        return config


def model_classes(config):
    quantization = config.get("quantization")
    if isinstance(quantization, dict):
        config["quantization"] = {
            Model.sanitize_key(key): value for key, value in quantization.items()
        }
    return Model, ModelConfig
