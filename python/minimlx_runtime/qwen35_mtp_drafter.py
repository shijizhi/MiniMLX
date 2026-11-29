"""Qwen3.5 MTP drafter built on MLX-LM layers and cache primitives.

The checkpoint loader and autoregressive session are MiniMLX-owned; decoder
layers, quantized module loading, and attention caches come from MLX-LM.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
import re
from typing import Any

import mlx.core as mx
import mlx.nn as nn

from mlx_lm.layers.attention import create_attention_mask
from mlx_lm.models.cache import KVCache
from mlx_lm.models.qwen3_5.config import TextModelArgs
from mlx_lm.models.qwen3_5.layers import DecoderLayer

from .mtp_draft_base import AutoregressiveMTPDraftModel


@dataclass
class Qwen35MTPConfig:
    model_type: str
    text_config: dict[str, Any] | TextModelArgs
    block_size: int = 3
    tie_word_embeddings: bool = True

    def __post_init__(self):
        if isinstance(self.text_config, dict):
            raw = dict(self.text_config)
            self.text_config = TextModelArgs.from_dict(raw)
            for key in ("mtp_num_hidden_layers", "mtp_use_dedicated_embeddings"):
                if key in raw:
                    setattr(self.text_config, key, raw[key])
        self.tie_word_embeddings = bool(self.text_config.tie_word_embeddings)

    @classmethod
    def from_dict(cls, values: dict[str, Any]):
        raw = dict(values)
        text = raw.get("text_config") or {}
        raw.setdefault("block_size", int(text.get("mtp_num_hidden_layers", 1)) + 2)
        return cls(**{
            key: value for key, value in raw.items()
            if key in {"model_type", "text_config", "block_size", "tie_word_embeddings"}
        })


class Qwen35MTPDraftModel(AutoregressiveMTPDraftModel):
    """Qwen3.5 MTP head using official MLX-LM Qwen3.5 decoder layers."""

    supports_greedy_draft_argmax = True
    prefer_requested_block_size = True
    requires_uniform_batch_acceptance = True

    def __init__(self, config: Qwen35MTPConfig):
        super().__init__(config)
        args = config.text_config
        depth = int(getattr(args, "mtp_num_hidden_layers", 1) or 1)
        if depth < 1:
            raise ValueError("Qwen3.5 MTP must contain at least one draft layer")
        layer_args = replace(args, num_hidden_layers=depth, full_attention_interval=1)
        self.args = args
        self.fc = nn.Linear(2 * args.hidden_size, args.hidden_size, bias=False)
        self.pre_fc_norm_embedding = nn.RMSNorm(
            args.hidden_size, eps=args.rms_norm_eps
        )
        self.pre_fc_norm_hidden = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.layers = [
            DecoderLayer(args=layer_args, layer_idx=index) for index in range(depth)
        ]
        self.norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)

    @property
    def quant_predicate(self):
        return lambda path, _module: not path.endswith("mlp.gate")

    def make_cache(self):
        return [KVCache() for _ in self.layers]

    def validate_target_compatibility(self, target_model):
        target = getattr(target_model, "language_model", target_model)
        target_model_body = getattr(target, "model", None)
        target_args = getattr(target_model_body, "args", None)
        if target_args is None:
            target_args = getattr(target, "args", None)
        target_text = getattr(target_args, "text", target_args)
        for field in (
            "hidden_size", "vocab_size", "tie_word_embeddings", "head_dim",
            "num_attention_heads", "num_key_value_heads",
        ):
            if getattr(target_text, field, None) != getattr(self.args, field, None):
                raise ValueError(f"Qwen3.5 target and MTP {field} do not match")
        if int(getattr(target_text, "num_experts", 0) or 0) != int(
            getattr(self.args, "num_experts", 0) or 0
        ):
            raise ValueError("Qwen3.5 target and MTP expert layouts do not match")

    def _forward_hidden(self, token_embed, hidden, tokens, cache, **kwargs):
        del tokens, kwargs
        fused = self.fc(
            mx.concatenate(
                [
                    self.pre_fc_norm_embedding(token_embed),
                    self.pre_fc_norm_hidden(hidden),
                ],
                axis=-1,
            )
        )
        mask = create_attention_mask(fused, cache[0] if cache else None)
        for layer, layer_cache in zip(self.layers, cache, strict=True):
            fused = layer(fused, mask=mask, cache=layer_cache)
        output = self.norm(fused)
        return output, output

    def sanitize(self, weights: dict[str, mx.array]) -> dict[str, mx.array]:
        """Map the standalone MTP shard to MLX-LM decoder parameter names."""
        out = {}
        norm_suffixes = (
            ".input_layernorm.weight", ".post_attention_layernorm.weight",
            ".q_norm.weight", ".k_norm.weight", "norm.weight",
            "pre_fc_norm_embedding.weight", "pre_fc_norm_hidden.weight",
        )
        for key, value in weights.items():
            hf_layout = key.startswith("mtp.")
            if hf_layout:
                key = key.removeprefix("mtp.")
                if any(key.endswith(suffix) for suffix in norm_suffixes):
                    value = value + 1.0
            out[key] = value

        # Transformers checkpoints may store expert projections separately or
        # concatenate gate/up. MLX-LM's SwitchGLU consumes stacked projections.
        for key in tuple(out):
            if key.endswith(".experts.gate_up_proj"):
                packed = out.pop(key)
                gate, up = mx.split(packed, 2, axis=-2)
                prefix = key.removesuffix(".experts.gate_up_proj")
                out[f"{prefix}.switch_mlp.gate_proj.weight"] = gate
                out[f"{prefix}.switch_mlp.up_proj.weight"] = up
                down_key = f"{prefix}.experts.down_proj"
                if down_key in out:
                    out[f"{prefix}.switch_mlp.down_proj.weight"] = out.pop(down_key)
                for suffix in ("scales", "biases"):
                    packed_key = f"{key}_{suffix}"
                    if packed_key in out:
                        gate_scale, up_scale = mx.split(out.pop(packed_key), 2, axis=-2)
                        out[f"{prefix}.switch_mlp.gate_proj.{suffix}"] = gate_scale
                        out[f"{prefix}.switch_mlp.up_proj.{suffix}"] = up_scale
                    down_scale = f"{down_key}_{suffix}"
                    if down_scale in out:
                        out[f"{prefix}.switch_mlp.down_proj.{suffix}"] = out.pop(down_scale)

        expert_pattern = re.compile(
            r"(.*\.experts)\.(\d+)\.(gate_proj|up_proj|down_proj)\.(weight|scales|biases)$"
        )
        groups: dict[tuple[str, str, str], dict[int, str]] = {}
        for key in out:
            match = expert_pattern.fullmatch(key)
            if match:
                expert_prefix, expert_index, projection, parameter = match.groups()
                groups.setdefault((expert_prefix, projection, parameter), {})[
                    int(expert_index)
                ] = key
        for (expert_prefix, projection, parameter), expert_keys in groups.items():
            indexes = sorted(expert_keys)
            if indexes != list(range(len(indexes))):
                raise ValueError(
                    f"Qwen3.5 MTP expert indexes are not contiguous for {expert_prefix}: {indexes}"
                )
            layer_prefix = expert_prefix.removesuffix(".experts")
            out[f"{layer_prefix}.switch_mlp.{projection}.{parameter}"] = mx.stack(
                [out.pop(expert_keys[index]) for index in indexes]
            )
        return out


def load_qwen35_mtp_drafter(model_path: str | Path):
    """Load a standalone MTP checkpoint through MLX-LM's official loader."""
    from mlx_lm.utils import load_model

    def model_classes(config):
        if config.get("model_type") not in {"qwen3_5_mtp", "qwen3_5_moe_mtp"}:
            raise ValueError(
                f"expected a Qwen3.5 MTP draft checkpoint, got {config.get('model_type')!r}"
            )
        return Qwen35MTPDraftModel, Qwen35MTPConfig

    return load_model(
        Path(model_path), lazy=False, strict=True, get_model_classes=model_classes
    )[0]


__all__ = ["Qwen35MTPConfig", "Qwen35MTPDraftModel", "load_qwen35_mtp_drafter"]
