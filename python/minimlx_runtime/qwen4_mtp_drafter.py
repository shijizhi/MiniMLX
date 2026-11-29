"""Qwen4-Exp MTP drafter built from MLX-LM's official Qwen4 layers."""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import mlx.core as mx
import mlx.nn as nn

from mlx_lm.layers.attention import create_attention_mask
from mlx_lm.models.cache import CacheList, KVCache
from mlx_lm.models.qwen4_exp.config import TextArgs
from mlx_lm.models.qwen4_exp.layers import DecoderLayer, GatedResidual, RMSNorm

from .mtp_draft_base import AutoregressiveMTPDraftModel


@dataclass
class Qwen4ExpMTPConfig:
    model_type: str
    text_config: dict[str, Any] | TextArgs
    block_size: int = 2
    tie_word_embeddings: bool = False

    def __post_init__(self):
        if isinstance(self.text_config, dict):
            self.text_config = TextArgs.from_dict(self.text_config)

    @classmethod
    def from_dict(cls, params):
        config = dict(params)
        text_config = config.get("text_config") or {}
        depth = int(text_config.get("mtp_num_hidden_layers", 1) or 1)
        config.setdefault("block_size", depth + 1)
        allowed = {"model_type", "text_config", "block_size", "tie_word_embeddings"}
        return cls(**{key: value for key, value in config.items() if key in allowed})


class Qwen4ExpMTPDraftModel(AutoregressiveMTPDraftModel):
    """Autoregressive draft head using the checkpoint's Qwen4-Exp block."""

    default_runtime_block_size = 4
    prefer_requested_block_size = False

    def __init__(self, config: Qwen4ExpMTPConfig):
        super().__init__(config)
        args = config.text_config
        if not isinstance(args, TextArgs):
            raise TypeError("Qwen4ExpMTPConfig.text_config must be a Qwen4 TextArgs")
        self.args = args
        hidden_size = args.hidden_size
        hc_hidden_size = args.hc_count * hidden_size
        self.pre_fc_norm_embedding = RMSNorm(hidden_size, eps=args.rms_norm_eps)
        self.pre_fc_norm_hidden = RMSNorm(hc_hidden_size, eps=args.rms_norm_eps)
        self.fc_embedding = nn.Linear(hidden_size, hidden_size, bias=False)
        self.fc_hidden = nn.Linear(hidden_size, hidden_size, bias=False)

        layer_args = replace(
            args,
            num_hidden_layers=1,
            layer_types=["full_attention"],
            full_attention_interval=1,
            ple_layer_ids=[],
        )
        self.layers = [DecoderLayer(layer_args, layer_idx=0)]
        self.hyper_connection_mixer = GatedResidual(layer_args, use_combine=False)

    @property
    def quant_predicate(self):
        return lambda path, _module: not path.endswith("mlp.gate")

    def validate_target_compatibility(self, target_model):
        target = getattr(target_model, "language_model", target_model)
        target_args = getattr(target, "args", None)
        if target_args is None:
            target_args = getattr(getattr(target, "model", None), "args", None)
        target_text = getattr(target_args, "text", target_args)
        if not str(getattr(target_args, "model_type", "")).startswith("qwen4_exp"):
            raise ValueError("Qwen4-Exp MTP requires a Qwen4-Exp target model")
        if getattr(target_text, "hc_count", None) != self.args.hc_count:
            raise ValueError("Qwen4-Exp target and MTP hc_count do not match")
        for field in ("hidden_size", "vocab_size"):
            if getattr(target_text, field, None) != getattr(self.args, field, None):
                raise ValueError(f"Qwen4-Exp target and MTP {field} do not match")

    def make_cache(self):
        # MLX-LM's official Qwen4 attention uses one KV cache for causal
        # attention and one for the QSA indexer's raw keys.
        return [CacheList(KVCache(), KVCache()) for _ in self.layers]

    def set_shared_kv(
        self, shared_kv_states, kv_offset, position=None, kv_valid_len=None,
        left_padding=None,
    ):
        del shared_kv_states, position, left_padding
        if kv_valid_len is None:
            kv_valid_len = kv_offset
        if not self._cache or self._cache[0][0].offset == 0:
            self._next_position = kv_valid_len

    def filter_batch(self, keep):
        if not isinstance(keep, mx.array):
            keep = mx.array(keep, dtype=mx.int32)
        for entry in self._cache:
            for cache in entry.caches:
                if cache.keys is not None:
                    cache.keys = cache.keys[keep]
                    cache.values = cache.values[keep]
        if self._seed_token is not None:
            self._seed_token = self._seed_token[keep]
        if self._seed_hidden is not None:
            self._seed_hidden = self._seed_hidden[keep]
        position = self._next_position
        if isinstance(position, mx.array) and position.ndim > 0 and position.size > 1:
            self._next_position = position[keep]

    def _target_hidden(self, hidden):
        expected = self.args.hc_count * self.args.hidden_size
        if hidden.ndim == 4:
            hidden = hidden.reshape(*hidden.shape[:-2], expected)
        if hidden.ndim != 3 or hidden.shape[-1] != expected:
            raise ValueError(
                "Qwen4-Exp MTP expects hidden shape "
                "[batch, tokens, hc_count * hidden_size]"
            )
        return hidden

    def fuse_inputs(self, token_embed, hidden):
        hidden = self._target_hidden(hidden)
        embedded = self.fc_embedding(self.pre_fc_norm_embedding(token_embed))
        streams = self.pre_fc_norm_hidden(hidden).reshape(
            *hidden.shape[:-1], self.args.hc_count, self.args.hidden_size
        )
        projected = self.fc_hidden(streams)
        return (embedded[..., None, :] + projected).reshape(hidden.shape)

    def _forward_hidden(self, token_embed, hidden, tokens, cache):
        hidden = self.fuse_inputs(token_embed, hidden)
        if cache is None:
            cache = [None] * len(self.layers)
        mask = create_attention_mask(hidden, cache=cache[0][0] if cache[0] else None)
        for layer, layer_cache in zip(self.layers, cache, strict=True):
            hidden = layer(
                hidden,
                mask=mask,
                conv_mask=None,
                cache=layer_cache,
                ids=tokens,
            )
        return self.hyper_connection_mixer(hidden), hidden

    def sanitize(self, weights):
        stripped = {}
        for key, value in weights.items():
            for prefix in ("language_model.mtp.", "model.mtp.", "mtp."):
                if key.startswith(prefix):
                    key = key[len(prefix) :]
                    break
            stripped[key] = value
        # Qwen4 MTP stores RMSNorm parameters as centered ``w`` values; the
        # official MLX-LM layers store the equivalent multiplicative scale.
        folded_suffixes = (
            "q_norm.weight", "k_norm.weight", "hc_norm.weight",
            "pre_fc_norm_embedding.weight", "pre_fc_norm_hidden.weight",
            "norm_key.weight", "norm_query.weight", "norm_conv.weight",
        )
        for key, value in tuple(stripped.items()):
            if key.endswith(folded_suffixes):
                stripped[key] = value + 1.0
        for parameter in ("weight", "scales", "biases"):
            gate_up_key = f"layers.0.mlp.experts.gate_up_proj.{parameter}"
            if gate_up_key not in stripped:
                continue
            gate, up = mx.split(stripped.pop(gate_up_key), 2, axis=-2)
            stripped[f"layers.0.mlp.switch_mlp.gate_proj.{parameter}"] = gate
            stripped[f"layers.0.mlp.switch_mlp.up_proj.{parameter}"] = up
            down_key = f"layers.0.mlp.experts.down_proj.{parameter}"
            if down_key not in stripped:
                raise ValueError(f"Qwen4-Exp MTP checkpoint is missing {down_key}")
            stripped[f"layers.0.mlp.switch_mlp.down_proj.{parameter}"] = stripped.pop(
                down_key
            )

        # Match MLX-LM's Qwen4-Exp checkpoint.sanitize() before strict loading.
        from .qwen4_mtp import merge_qwen4_mtp_block_inject_weights

        merge_qwen4_mtp_block_inject_weights(stripped, mx.concatenate)
        return stripped
