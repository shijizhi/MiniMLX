"""Detect and prepare the embedded Qwen4-Exp next-token head."""
from __future__ import annotations

import glob
import json
import os
import shutil
import tempfile
from pathlib import Path

from .types import Acceleration


def embedded_mtp_source(model_dir: str | Path) -> Path | None:
    path = Path(model_dir)
    source = path.parent if path.name == ".minimlx-ssd" else path
    try:
        config = json.loads((source / "config.json").read_text())
        text = config.get("text_config") or {}
        if config.get("model_type") != "qwen4_exp" or not text.get("mtp_num_hidden_layers"):
            return None
        index = json.loads((source / "model.safetensors.index.json").read_text())
        weights = index.get("weight_map", {})
        if not any(key.startswith(("mtp.", "language_model.mtp.", "model.mtp.")) for key in weights):
            return None
    except (OSError, ValueError, TypeError, AttributeError):
        return None
    return source


def resolve_qwen4_mtp_draft(model_dir: str | Path, plan=None) -> tuple[Path, bool] | None:
    """Resolve the selected Qwen4 MTP draft without relying on model identity.

    Returns ``(draft_path, is_embedded)``. A configured MTP artifact wins over
    the optional embedded head; DFlash remains a separate selected mode.
    """
    selected = {
        value if isinstance(value, Acceleration) else Acceleration(value)
        for value in (getattr(plan, "accelerations", None) or ())
    }
    if Acceleration.MTP in selected and Acceleration.DFLASH in selected:
        raise ValueError("MTP and DFlash are separate modes; select one acceleration")
    if Acceleration.DFLASH in selected:
        return None

    components = getattr(plan, "acceleration_components", None) or {}
    configured = components.get(Acceleration.MTP)
    if configured:
        return Path(configured).expanduser().resolve(), False

    configured = os.environ.get("MINIMLX_MTP_DRAFT_MODEL")
    if configured:
        return Path(configured).expanduser().resolve(), False

    if os.environ.get("MINIMLX_DISABLE_EMBEDDED_MTP") == "1":
        return None

    source = embedded_mtp_source(model_dir)
    if source is None:
        if Acceleration.MTP in selected:
            raise RuntimeError("MTP was selected, but no compatible Qwen4 MTP draft was found")
        return None
    return source, True


def prepare_embedded_mtp(source: Path) -> Path:
    """Extract only the draft head; keep its lifecycle with its source model."""
    destination = source / ".minimlx-mtp"
    if destination.is_symlink():
        raise RuntimeError("MTP cache must not be a symbolic link")
    if (destination / ".minimlx-mtp-ready").is_file():
        return destination
    if destination.exists():
        raise RuntimeError(f"Incomplete MTP cache: {destination}")
    staging = Path(tempfile.mkdtemp(prefix=".minimlx-mtp-preparing-", dir=source))
    try:
        _split_embedded_mtp(source, staging)
        (staging / ".minimlx-mtp-ready").write_text("1\n")
        try:
            os.rename(staging, destination)
        except OSError:
            if not (destination / ".minimlx-mtp-ready").is_file() or destination.is_symlink():
                raise
        return destination
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def merge_qwen4_mtp_block_inject_weights(weights, concatenate):
    """Apply MLX-LM's Qwen4 hyper-connection weight merge to draft weights."""
    for key in tuple(weights):
        if not key.endswith("block_inject_weight.weight"):
            continue
        prefix = key[: -len("block_inject_weight.weight")]
        target = prefix + "input_mix_weight_down"
        for parameter in ("weight", "scales", "biases"):
            down_key = f"{target}.{parameter}"
            inject_key = f"{prefix}block_inject_weight.{parameter}"
            if down_key in weights and inject_key in weights:
                weights[down_key] = concatenate(
                    [weights[down_key], weights.pop(inject_key)], axis=-2
                )
    return weights


def _split_embedded_mtp(source: Path, output: Path) -> None:
    """Write the standalone Qwen4-Exp drafter checkpoint from target shards.

    Use MLX's safetensors reader to load only MTP tensors; the remaining target
    weights can share the same source shard without being materialized.
    """
    import mlx.core as mx
    from safetensors import safe_open

    source = source.resolve(strict=True)
    config = json.loads((source / "config.json").read_text())
    text_config = dict(config.get("text_config") or {})
    if config.get("model_type") != "qwen4_exp" or not text_config:
        raise ValueError("embedded MTP splitting requires a Qwen4-Exp checkpoint")

    index_path = source / "model.safetensors.index.json"
    weight_map = {}
    if index_path.is_file():
        index = json.loads(index_path.read_text())
        weight_map = index.get("weight_map") or {}
    selected_by_file: dict[str, list[str]] = {}
    if weight_map:
        for name, filename in weight_map.items():
            if name.startswith(("mtp.", "language_model.mtp.", "model.mtp.")):
                selected_by_file.setdefault(str(filename), []).append(str(name))
    else:
        for filename in sorted(glob.glob(str(source / "*.safetensors"))):
            with safe_open(filename, framework="mlx") as shard:
                names = [
                    name for name in shard.keys()
                    if name.startswith(("mtp.", "language_model.mtp.", "model.mtp."))
                ]
            if names:
                selected_by_file[Path(filename).name] = names
    if not selected_by_file:
        raise ValueError("checkpoint index contains no embedded Qwen4-Exp MTP tensors")

    weights = {}
    for filename, names in selected_by_file.items():
        shard_path = (source / filename).resolve(strict=True)
        if not shard_path.is_relative_to(source):
            raise ValueError(f"MTP shard escapes the checkpoint directory: {filename!r}")
        with safe_open(str(shard_path), framework="mlx") as shard:
            for name in names:
                value = mx.array(shard.get_tensor(name))
                for prefix in ("language_model.mtp.", "model.mtp.", "mtp."):
                    if name.startswith(prefix):
                        name = name[len(prefix):]
                        break
                weights[name] = value

    # The published MTP checkpoint stores the expert gate and up projections
    # concatenated. MLX-LM's Qwen4-Exp SwitchGLU expects separate projections.
    for parameter in ("weight", "scales", "biases"):
        source_key = f"layers.0.mlp.experts.gate_up_proj.{parameter}"
        if source_key not in weights:
            continue
        gate_up = weights.pop(source_key)
        gate, up = mx.split(gate_up, 2, axis=-2)
        weights[f"layers.0.mlp.switch_mlp.gate_proj.{parameter}"] = gate
        weights[f"layers.0.mlp.switch_mlp.up_proj.{parameter}"] = up
        down_key = f"layers.0.mlp.experts.down_proj.{parameter}"
        if down_key not in weights:
            raise ValueError(f"Qwen4-Exp MTP checkpoint is missing {down_key}")
        weights[f"layers.0.mlp.switch_mlp.down_proj.{parameter}"] = weights.pop(down_key)

    mx.eval(list(weights.values()))
    mx.save_safetensors(
        str(output / "model.safetensors"), weights, metadata={"format": "mlx"}
    )
    depth = int(text_config.get("mtp_num_hidden_layers", 1) or 1)
    draft_config = {
        "model_type": "qwen4_exp_mtp",
        "text_config": text_config,
        "block_size": depth + 1,
        "tie_word_embeddings": bool(text_config.get("tie_word_embeddings", False)),
    }
    quantization = config.get("quantization") or config.get("quantization_config")
    if quantization is None:
        quantization = text_config.get("quantization") or text_config.get("quantization_config")
    if quantization is not None:
        draft_config["quantization"] = quantization
        draft_config["quantization_config"] = quantization
    (output / "config.json").write_text(json.dumps(draft_config, indent=2) + "\n")
    for name in ("tokenizer.json", "tokenizer_config.json", "vocab.json"):
        path = source / name
        if path.is_file():
            shutil.copy2(path, output / name)


def load_qwen4_mtp_drafter(model_dir: str | Path):
    """Load the extracted head with MLX-LM's weight/quantization loader."""
    from mlx_lm.utils import load_model

    from .qwen4_mtp_drafter import Qwen4ExpMTPConfig, Qwen4ExpMTPDraftModel

    path = Path(model_dir).expanduser().resolve(strict=True)

    def model_classes(*, config):
        if config.get("model_type") != "qwen4_exp_mtp":
            raise ValueError(
                f"expected qwen4_exp_mtp drafter config, got {config.get('model_type')!r}"
            )
        return Qwen4ExpMTPDraftModel, Qwen4ExpMTPConfig

    model, _ = load_model(path, get_model_classes=model_classes)
    model.eval()
    return model


def install_exact_mtp_verifier(model) -> None:
    """Verify each token with the ordinary target forward and cache transaction.

    The upstream batched verifier has produced different greedy output for
    this quantized, expert-paged checkpoint. Keep the serial reference path
    until a batched verifier passes the same-device equivalence tests.
    """
    import mlx.core as mx
    from .speculative_cache import start_speculative_cache

    is_mlx_lm = not hasattr(model, "language_model")
    lm = model if is_mlx_lm else model.language_model

    if is_mlx_lm:
        from mlx_lm.layers.attention import create_attention_mask
        from mlx_lm.layers.recurrent import create_ssm_mask

        qwen4 = model.model

        def target_hidden_before_mixer(tokens, cache, input_embeddings=None):
            # Vision providers install their position-aware wrapper after the
            # MTP hooks. Resolve the target at call time so speculative prefill
            # uses that wrapper and can consume the prepared image embeddings.
            active_target = model.model
            position_aware_forward = getattr(
                active_target, "forward_before_mixer", None
            )
            if callable(position_aware_forward):
                return position_aware_forward(
                    tokens, cache, input_embeddings=input_embeddings
                )
            if input_embeddings is not None:
                raise RuntimeError(
                    "Qwen4 target does not expose an input-embedding forward hook"
                )
            hidden = qwen4.embed_tokens(tokens)
            if cache is None:
                cache = [None] * len(qwen4.layers)
            attention_cache = cache[qwen4.first_attention]
            mask = create_attention_mask(
                hidden,
                cache=attention_cache[0] if attention_cache is not None else None,
            )
            conv_mask = create_ssm_mask(hidden, cache=cache[qwen4.first_linear])
            hidden = mx.tile(hidden, (1, 1, qwen4.hc))
            for layer, layer_cache in zip(qwen4.layers, cache, strict=True):
                hidden = layer(
                    hidden,
                    mask=mask,
                    conv_mask=conv_mask,
                    cache=layer_cache,
                    ids=tokens,
                )
            return hidden

        def target_logits_from_hidden(hidden):
            mixed = qwen4.hyper_connection_mixer(hidden)
            if model.args.text.tie_word_embeddings:
                return qwen4.embed_tokens.as_linear(mixed)
            return model.lm_head(mixed)

        lm.speculative_target_hidden = target_hidden_before_mixer
        lm.speculative_logits_from_hidden = target_logits_from_hidden
    else:
        target_hidden_before_mixer = None

    def verify(inputs, cache):
        transaction = start_speculative_cache(cache, inputs.shape[1])
        try:
            states = []
            for index in range(inputs.shape[1]):
                token = inputs[:, index:index + 1]
                if is_mlx_lm:
                    hidden = target_hidden_before_mixer(token, cache)
                else:
                    output = lm(
                        token,
                        cache=cache,
                        return_hidden=True,
                        skip_logits=True,
                    )
                    hidden = output.hidden_states[-1]
                states.append(hidden)
                transaction.record_position()
            return mx.concatenate(states, axis=1), {}, transaction
        except BaseException:
            transaction.abort()
            raise

    def argmax(hidden):
        if is_mlx_lm:
            return mx.concatenate([
                mx.argmax(target_logits_from_hidden(hidden[:, index:index + 1, :]), axis=-1)
                for index in range(hidden.shape[1])
            ], axis=1)
        return mx.concatenate([
            mx.argmax(lm.speculative_logits_from_hidden(hidden[:, index:index + 1, :]), axis=-1)
            for index in range(hidden.shape[1])
        ], axis=1)

    lm.speculative_verify_hidden = verify
    lm.speculative_argmax_from_hidden = argmax
    # The native drafter accepts accumulated hidden states from chunked
    # prefill. This is essential for paged weights on long prompts.
    model.chunked_prefill_policy = lambda **kwargs: True
