"""MiniMLX adapters around MLX-LM's DeepSeek V4.1 target.

The MLX-LM model, attention, cache, hyper-connections and expert kernels remain
the implementation. MiniMLX extends only the embedding input contract and the
image-aware attention/router inputs that the text-only upstream target omits.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any


def deepseek41_model_args_config(params: dict[str, Any]) -> dict[str, Any]:
    """Flatten MLX-LM text config while retaining top-level vision settings."""
    values = dict(params)
    text_config = values.pop("text_config", None)
    if isinstance(text_config, dict):
        model_type = values.get("model_type", "deepseek_v41")
        values.update(text_config)
        values["model_type"] = model_type
    if "num_hash_layers" not in values:
        values["num_hash_layers"] = 3 if int(values.get("vision_n_layers", 0) or 0) else 0
    return values


@lru_cache(maxsize=1)
def _model_types():
    import mlx.core as mx
    import mlx.nn as nn
    from mlx_lm.models.deepseek_v41.model import Model as UpstreamModel
    from mlx_lm.models.deepseek_v41.model import TextModel as UpstreamTextModel
    from mlx_lm.models.deepseek_v41.layers import (
        DecoderLayer as UpstreamDecoderLayer,
        MoE as UpstreamMoE,
        Router as UpstreamRouter,
    )
    from mlx_lm.models.deepseek_v41.config import ModelArgs as UpstreamModelArgs
    from minimlx_runtime.deepseek41_attention import deepseek41_image_window_indices_mx

    @dataclass
    class MiniMLXModelArgs(UpstreamModelArgs):
        num_hash_layers: int = 0
        vision_n_layers: int = 0
        vision_dim: int = 1024
        vision_n_heads: int = 16
        vision_inter_dim: int = 2816
        vision_patch_size: int = 14
        vision_rope_theta: float = 10000.0
        vision_downsample_ratio: int = 3
        vision_max_n_token: int = 384
        vision_min_pixels: int = 147456
        vision_max_wh_ratio: int = 8

        @classmethod
        def from_dict(cls, params):
            values = deepseek41_model_args_config(params)
            return super().from_dict(values)

    class ImageAwareRouter(UpstreamRouter):
        def __init__(self, args, layer_id):
            super().__init__(args)
            self.hash = layer_id < int(args.num_hash_layers)
            self.vision = int(args.vision_n_layers) > 0
            self.vocab_size = int(args.vocab_size)
            if self.hash:
                self.tid2eid = mx.zeros(
                    (self.vocab_size, self.top_k), dtype=mx.int32
                )
            if self.vision:
                self.bias_vl = mx.zeros((args.n_routed_experts,), dtype=mx.float32)

        def __call__(self, x, input_ids=None):
            if not self.hash and not self.vision:
                return super().__call__(x)
            if input_ids is None:
                raise ValueError("DeepSeek hash/vision routing requires input_ids")

            logits = (x.astype(mx.float32) @ self.weight.astype(mx.float32).T)
            logits = logits / self.gate_temp
            if self.score_func == "sigmoid":
                scores = mx.sigmoid(logits)
            elif self.score_func == "softmax":
                scores = mx.softmax(logits, axis=-1, precise=True)
            elif self.score_func == "sqrtsoftplus":
                scores = mx.sqrt(nn.softplus(logits))
            else:
                raise ValueError(
                    f"Unsupported DeepSeek-V4 score function: {self.score_func}"
                )

            image_mask = input_ids >= self.vocab_size
            if self.hash:
                safe_ids = mx.where(image_mask, 0, input_ids)
                indices = self.tid2eid[safe_ids].astype(mx.int32)
                if self.vision:
                    vision_indices = mx.argpartition(
                        -(scores + self.bias_vl), kth=self.top_k - 1, axis=-1
                    )[..., : self.top_k].astype(mx.int32)
                    indices = mx.where(image_mask[..., None], vision_indices, indices)
            else:
                correction = (
                    mx.where(
                        image_mask[..., None],
                        self.bias_vl,
                        self.e_score_correction_bias,
                    )
                    if self.vision
                    else self.e_score_correction_bias
                )
                indices = mx.argpartition(
                    -(scores + correction), kth=self.top_k - 1, axis=-1
                )[..., : self.top_k].astype(mx.int32)

            weights = mx.take_along_axis(scores, indices, axis=-1)
            # Match the prior DeepSeek VLM gate: softmax scores are not
            # renormalized after top-k selection; sigmoid/sqrt-softplus are.
            if self.score_func != "softmax" and self.norm_topk_prob:
                weights = weights / (mx.sum(weights, axis=-1, keepdims=True) + 1e-20)
            return indices, weights * self.route_scale

    class ImageAwareMoE(UpstreamMoE):
        def __init__(self, args, layer_id):
            super().__init__(args)
            self.gate = ImageAwareRouter(args, layer_id)

        def __call__(self, x, input_ids=None):
            if self.sharding_group is not None:
                from mlx.nn.layers.distributed import sum_gradients

                x = sum_gradients(self.sharding_group)(x)
            shape = x.shape
            flat = x.reshape(-1, self.dim)
            flat_ids = None if input_ids is None else input_ids.reshape(-1)
            indices, weights = self.gate(flat, flat_ids)
            routed = self.experts(flat, indices, weights)
            out = routed + self.shared_experts(flat).astype(mx.float32)
            if self.sharding_group is not None:
                out = mx.distributed.all_sum(out, group=self.sharding_group)
            return out.reshape(shape).astype(x.dtype)

    class ImageAwareDecoderLayer(UpstreamDecoderLayer):
        def __init__(self, args, layer_id):
            super().__init__(args, layer_id)
            self.mlp = ImageAwareMoE(args, layer_id)

        def __call__(
            self,
            streams,
            pre_mix,
            *,
            start_pos,
            window_idx,
            cache,
            shared,
            input_ids=None,
        ):
            attn_pre, attn_post, attn_comb = self.attn_hc(streams)
            h = self.input_layernorm(_collapse(streams, pre_mix))
            h = self.self_attn(
                h,
                start_pos=start_pos,
                window_idx=window_idx,
                cache=cache,
                shared=shared,
            )
            streams = _expand(h, streams, attn_post, attn_comb)
            ffn_pre, ffn_post, ffn_comb = self.ffn_hc(streams)
            h = self.mlp(
                self.post_attention_layernorm(_collapse(streams, attn_pre)),
                input_ids=input_ids,
            )
            streams = _expand(h, streams, ffn_post, ffn_comb)
            return streams, ffn_pre

    class EmbeddingTextModel(UpstreamTextModel):
        def __init__(self, args):
            super().__init__(args)
            self.layers = [
                ImageAwareDecoderLayer(args, index)
                for index in range(args.num_hidden_layers)
            ]

        def __call__(self, inputs, cache=None, input_embeddings=None):
            if input_embeddings is not None and input_embeddings.ndim != 3:
                raise ValueError("DeepSeek input_embeddings must have shape [B, L, D]")
            if input_embeddings is not None and input_embeddings.shape[:2] != inputs.shape:
                raise ValueError(
                    "DeepSeek input_embeddings batch/sequence dimensions must match input_ids"
                )
            if input_embeddings is not None and input_embeddings.shape[-1] != self.args.hidden_size:
                raise ValueError(
                    "DeepSeek input_embeddings hidden size does not match the target model"
                )

            if input_embeddings is None:
                safe_ids = mx.where(
                    (inputs >= 0) & (inputs < self.args.vocab_size), inputs, 0
                )
                h = self.embed_tokens(safe_ids)
            else:
                h = input_embeddings
            batch, length, _ = h.shape
            layers = self.pipeline_layers
            cache = cache or self.make_cache()
            start_pos = cache[0].offset
            previous = 0 if cache[0].window is None else cache[0].window.shape[1]
            has_image_tokens = False
            if self.args.vision_n_layers or input_embeddings is not None:
                has_image_tokens = bool(
                    mx.any(inputs >= self.args.vocab_size).item()
                )
            if has_image_tokens:
                if not self.args.vision_n_layers:
                    raise ValueError(
                        "DeepSeek image tokens require a checkpoint with vision modules"
                    )
                if input_embeddings is None:
                    raise ValueError(
                        "DeepSeek image tokens require merged vision input embeddings"
                    )
                if start_pos:
                    raise ValueError(
                        "DeepSeek image sentinels must be supplied in one cold prefill"
                    )
                window_idx = deepseek41_image_window_indices_mx(
                    inputs,
                    vocab_size=self.args.vocab_size,
                    window_size=self.args.sliding_window,
                    max_image_tokens=self.args.vision_max_n_token,
                )
            else:
                window_idx = mx.broadcast_to(
                    _window_indices(
                    previous=previous,
                    length=length,
                    window=self.args.sliding_window,
                    ),
                    (batch, length, min(self.args.sliding_window, previous + length)),
                )
            streams = mx.broadcast_to(
                h[:, :, None, :],
                (batch, length, self.args.hc_mult, self.args.hidden_size),
            )
            pre_mix = mx.zeros((batch, length, self.args.hc_mult), dtype=mx.float32)
            pre_mix[..., 0] = 1.0
            rank, size = self.pipeline_rank, self.pipeline_size
            shared = {}
            if rank < size - 1:
                streams, pre_mix = self._receive(streams, start_pos, cache[0], shared)

            for layer, layer_cache in zip(layers, cache, strict=True):
                streams, pre_mix = layer(
                    streams,
                    pre_mix,
                    start_pos=start_pos,
                    window_idx=window_idx,
                    cache=layer_cache,
                    shared=shared,
                    input_ids=inputs,
                )

            if rank > 0:
                sent = self._send(streams, pre_mix, start_pos, shared)
                streams, pre_mix = mx.depends([streams, pre_mix], sent)
                cache[-1].window = mx.depends(cache[-1].window, sent)
            out = collapse(streams, pre_mix)
            if size > 1:
                out = mx.distributed.all_gather(out)[:batch]
            return self.norm(out)

    class EmbeddingModel(UpstreamModel):
        def __init__(self, config):
            super().__init__(config)
            self.model = EmbeddingTextModel(config)
            self.config = config
            if config.vision_n_layers:
                from minimlx_runtime.deepseek41_vision import (
                    DeepSeekV4Aligner,
                    DeepSeekV4VisionTower,
                    install_deepseek41_vision,
                )

                install_deepseek41_vision(
                    self,
                    DeepSeekV4VisionTower(config),
                    DeepSeekV4Aligner(config),
                )

        def __call__(self, inputs, cache=None, input_embeddings=None):
            hidden = self.model(
                inputs, cache=cache, input_embeddings=input_embeddings
            )
            return self.lm_head(hidden)

        def embed_inputs(self, input_ids, **_kwargs):
            if self.args.vision_n_layers:
                return self.get_input_embeddings(input_ids=input_ids, **_kwargs).inputs_embeds
            safe_ids = mx.where(
                (input_ids >= 0) & (input_ids < self.args.vocab_size), input_ids, 0
            )
            return self.model.embed_tokens(safe_ids)

        def sanitize(self, weights):
            from mlx_lm.models.deepseek_v41 import checkpoint

            image_biases = {}
            vision_weights = {}
            if self.args.vision_n_layers:
                for key, value in weights.items():
                    if key.endswith(".gate.bias_vl"):
                        normalized = (
                            key
                            if key.startswith("model.")
                            else checkpoint._rename(key)
                        )
                        normalized = normalized.replace(
                            ".e_score_correction_bias_vl", ".bias_vl"
                        )
                        image_biases[normalized] = value.astype(mx.float32)
                    elif key.startswith(("vision.", "aligner.")):
                        vision_weights[key] = value
            sanitized = checkpoint.sanitize(self, weights)
            sanitized.update(image_biases)
            sanitized.update(vision_weights)
            return sanitized

    from mlx_lm.models.deepseek_v41 import model as upstream_model_module

    _window_indices = upstream_model_module._window_indices
    collapse = upstream_model_module.collapse
    from mlx_lm.models.deepseek_v41.layers import collapse as _collapse
    from mlx_lm.models.deepseek_v41.layers import _expand

    return EmbeddingModel, EmbeddingTextModel, MiniMLXModelArgs


def deepseek41_model_classes(config: dict[str, Any]):
    """Return MLX-LM's DeepSeek args with MiniMLX's embedding-aware Model."""
    model_type = str(config.get("model_type", "")).lower()
    if model_type not in {"deepseek_v41", "deepseek_v41_text"}:
        raise ValueError(f"Expected a DeepSeek V4.1 config, got {model_type!r}")
    text_config = config.get("text_config", config)
    if not isinstance(text_config, dict):
        raise ValueError("DeepSeek text_config must be an object")
    if text_config.get("engram_layer_ids"):
        raise ValueError(
            "DeepSeek V4.1 Engram is not yet implemented in MiniMLX's MLX-LM target"
        )
    model_type_cls, _, model_args_cls = _model_types()
    return model_type_cls, model_args_cls


def load_deepseek41_mlx_lm(
    model_dir: str | Path, *, lazy: bool = False
):
    """Load a compatible DeepSeek text target through MLX-LM's loader APIs."""
    from mlx_lm.utils import load_model, load_tokenizer

    model_path = Path(model_dir).expanduser().resolve()
    model, config = load_model(
        model_path,
        lazy=lazy,
        get_model_classes=deepseek41_model_classes,
    )
    tokenizer = load_tokenizer(
        model_path, eos_token_ids=config.get("eos_token_id")
    )
    return model, tokenizer


__all__ = [
    "deepseek41_model_args_config",
    "deepseek41_model_classes",
    "load_deepseek41_mlx_lm",
]
