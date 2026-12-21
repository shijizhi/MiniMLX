"""Glimmer target binding and rollback for DFlash-2."""

import mlx.core as mx
from mlx_lm.models.cache import RotatingKVCache

from ..dflash2_model import DFlash2DraftModel


def bind_draft(model, draft):
    config = draft.config
    args = model.args
    if not isinstance(draft, DFlash2DraftModel):
        raise ValueError("Muse Glimmer requires a DFlash-2 draft")
    if (config.hidden_size, config.vocab_size, config.num_target_layers) != (
        args.hidden_size, args.vocab_size, args.num_hidden_layers,
    ):
        raise ValueError("Muse Glimmer draft dimensions do not match the target")
    indices = config.target_layer_ids
    if not indices or len(set(indices)) != len(indices) or not all(
        type(index) is int and 0 <= index < args.num_hidden_layers for index in indices
    ):
        raise ValueError("Invalid Muse Glimmer draft target layer IDs")
    if not 0 <= config.mask_token_id < args.vocab_size:
        raise ValueError("Muse Glimmer draft mask token is outside the target vocabulary")

    text = model.model.language_model
    # These references are not draft parameters and should not be saved or
    # quantized as children of the drafter.
    object.__setattr__(draft, "embed_tokens", text.embed_tokens)
    object.__setattr__(
        draft, "lm_head", text.embed_tokens.as_linear if args.tie_word_embeddings else model.lm_head
    )
    draft.embed_scale = config.input_embedding_scale


def verify_block(model, block, cache, layer_ids):
    # Full attention can trim by offset. Sliding layers may evict live keys
    # during verification and need a snapshot before the tentative update.
    rotating_states = [
        tuple(mx.array(value) if isinstance(value, mx.array) else value for value in entry.state)
        if isinstance(entry, RotatingKVCache) else None
        for entry in cache
    ]
    logits, hidden = model.dflash_forward(block, cache, layer_ids)

    def commit(count):
        if count == block.shape[1]:
            return
        for entry, state in zip(cache, rotating_states, strict=True):
            if state is None:
                entry.trim(block.shape[1])
            else:
                entry.state = state
        # Replay only the committed prefix, including the anchor.
        model.dflash_forward(block[:, :count], cache, ())

    return logits, hidden, commit
