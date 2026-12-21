"""Qwen4 DFlash2 generation with attention-input taps and hybrid-cache commit.

Draft math, selection and rejection sampling reuse the upstream DFlash2 network.
Rejected blocks trim KV/QSA caches and restore GDN/PLE state from recorded
verification inputs without replaying the target network.
"""
from __future__ import annotations

import time
import json
import os
from pathlib import Path
from threading import RLock

_LOCK = RLock()


def stream_generate(model, draft, tokenizer, prompt, **options):
    if getattr(model, 'model_type', None) == 'muse_glimmer':
        with _LOCK:
            yield from _generate(model, draft, tokenizer, prompt, muse_glimmer=True, **options)
        return
    if getattr(model, 'model_type', None) != 'qwen4_moe':
        from dflash import model_mlx as backend
        yield from backend.stream_generate(model, draft, tokenizer, prompt, **options)
        return
    with _LOCK:
        yield from _generate(model, draft, tokenizer, prompt, **options)


def validate_draft(model, draft):
    from . import dflash2_model as backend

    if not isinstance(draft, backend.DFlash2DraftModel):
        raise ValueError('Qwen4 requires a DFlash2 draft')
    layer_ids = draft.config.target_layer_ids
    args = model.args.text
    if (draft.config.hidden_size != args.hidden_size
            or draft.config.vocab_size != args.vocab_size):
        raise ValueError('Qwen4 DFlash hidden size or vocabulary mismatch')
    if (not layer_ids or len(set(layer_ids)) != len(layer_ids) or any(
        not isinstance(i, int) or i < 0 or i + 1 >= args.num_hidden_layers for i in layer_ids
    )):
        raise ValueError("DFlash target_layer_ids are outside the Qwen4 target")
    if not 0 <= draft.config.mask_token_id < args.vocab_size:
        raise ValueError("DFlash mask token is outside the target vocabulary")


def _generate(model, draft, tokenizer, prompt, block_size=None, max_tokens=256,
              temperature=0.0, top_p=1.0, top_k=0, prefill_step_size=2048,
              muse_glimmer=False):
    import mlx.core as mx
    from . import dflash2_model as backend
    from mlx_lm.tokenizer_utils import TokenizerWrapper
    from mlx_lm.generate import generation_stream, wired_limit
    from .qwen4_dflash_cache import VerificationState

    if max_tokens <= 0:
        return
    if prefill_step_size <= 0:
        raise ValueError('prefill_step_size must be positive')
    if muse_glimmer:
        from .muse_glimmer.dflash import bind_draft, verify_block

        bind_draft(model, draft)
        layer_ids = draft.config.target_layer_ids
    else:
        validate_draft(model, draft)
        # Qwen4 consumes the next layer's post-HC attention input.
        layer_ids = tuple(i + 1 for i in draft.config.target_layer_ids)
        draft.bind(model)
    if not isinstance(tokenizer, TokenizerWrapper):
        tokenizer = TokenizerWrapper(tokenizer)
    if isinstance(prompt, str):
        prompt = tokenizer.encode(prompt, add_special_tokens=tokenizer.bos_token is None or not prompt.startswith(tokenizer.bos_token))
    prompt = mx.array(prompt).reshape(-1)
    if prompt.size == 0:
        raise ValueError('DFlash requires a nonempty prompt')
    width = int(block_size or draft.config.block_size)
    if not 2 <= width <= draft.config.block_size:
        raise ValueError('DFlash block size must be within the checkpoint width')
    trace_path = None if muse_glimmer else os.environ.get('MINIMLX_QWEN4_DFLASH_TRACE')
    synchronous = os.environ.get('MINIMLX_QWEN4_DFLASH_SYNCHRONOUS', '0') == '1'
    sampler = backend.make_sampler(temperature, top_p, top_k)
    target_cache, draft_cache = model.make_cache(), draft.make_cache()
    detok = tokenizer.detokenizer
    detok.reset()
    hidden = None
    started = time.perf_counter()
    with wired_limit(model, [generation_stream]), mx.stream(generation_stream):
        # Match MLX-LM/DFlash: prefill all but the final token in chunks, then
        # run the final token as a decode step. This also avoids a prompt-wide
        # vocabulary projection just to obtain the first generated token.
        start = 0
        while start < prompt.size:
            remaining = prompt.size - start
            end = start + (1 if remaining == 1 else min(prefill_step_size, remaining - 1))
            logits, part = model.dflash_forward(
                prompt[None, start:end], target_cache, layer_ids, last_logits_only=True)
            start = end
            hidden = part if hidden is None else mx.concatenate([hidden, part], axis=1)
            if draft.config.sliding_window:
                hidden = hidden[:, -(draft.config.sliding_window - 1):]
            mx.eval(logits, hidden, [c.state for c in target_cache])
        for cache in draft_cache:
            cache.offset = prompt.size - hidden.shape[1]
        prompt_tps = prompt.size / max(time.perf_counter() - started, 1e-9)
        token = int(sampler(logits[:, -1:]).item())
        tokens = [token]
        decode_started = time.perf_counter()
        detok.add_token(token)
        if token in tokenizer.eos_token_ids:
            detok.finalize()
        yield backend._make_response(detok.last_segment, [token], None, prompt.size, prompt_tps, 1, decode_started,
                                     'stop' if token in tokenizer.eos_token_ids else None)
        if token in tokenizer.eos_token_ids:
            return
        while len(tokens) < max_tokens:
            round_started = time.perf_counter()
            bs = min(width, max_tokens - len(tokens) + 1)
            block = mx.array([[tokens[-1]] + [draft.config.mask_token_id] * (bs - 1)])
            proposed = draft.propose(block, hidden, draft_cache, temperature, logits_start=1,
                                     return_confidence=bool(trace_path))
            proposals, indices, probabilities = proposed[:3]
            confidence = proposed[3] if trace_path else None
            # Keep Python target-graph construction off the draft GPU critical
            # path. The verification tensor consumes proposals on the same
            # generation stream, so MLX retains the data dependency.
            submit = mx.eval if synchronous else mx.async_eval
            submit(proposals, confidence)
            draft_done = time.perf_counter()
            trim = draft_cache[0].offset - (prompt.size + len(tokens) - 1)
            if trim > 0:
                backend._trim_recent_cache(draft_cache, trim)
            verify = mx.concatenate([block[:, :1], proposals], axis=1)
            if muse_glimmer:

                logits, next_hidden, commit = verify_block(model, verify, target_cache, layer_ids)
            else:
                verification = VerificationState(target_cache, bs)
                logits, next_hidden = model.dflash_forward(verify, target_cache, layer_ids, verification=verification)
                commit = verification.commit
            if temperature > 0:
                target_probs = backend._sampling_probs(logits, temperature, top_p, top_k)
                accepted, bonus = backend._rejection_sample(proposals, target_probs, probabilities, indices)
            else:
                target_tokens = mx.argmax(logits, axis=-1)[0].tolist()
                drafts = proposals[0].tolist()
                accepted = next((i for i, t in enumerate(drafts) if t != target_tokens[i]), len(drafts))
                bonus = target_tokens[accepted]
            verify_done = time.perf_counter()
            commit(accepted + 1)
            hidden = next_hidden[:, :accepted + 1]
            submit(hidden, [c.state for c in target_cache])
            if trace_path:
                with Path(trace_path).open('a') as trace:
                    trace.write(json.dumps({
                        'prompt_tokens': int(prompt.size), 'block_size': bs,
                        'accepted': int(accepted), 'emitted': int(accepted + 1),
                        'confidence': confidence[0].tolist(),
                        'synchronous': synchronous,
                        'draft_ms': (draft_done - round_started) * 1000 if synchronous else None,
                        'verify_ms': (verify_done - draft_done) * 1000 if synchronous else None,
                        'draft_submit_ms': (draft_done - round_started) * 1000,
                        'draft_verify_ms': (verify_done - round_started) * 1000,
                        'commit_ms': (time.perf_counter() - verify_done) * 1000 if synchronous else None,
                        'round_ms': (time.perf_counter() - round_started) * 1000,
                    }) + '\n')
            emitted = proposals[0].tolist()[:accepted] + [int(bonus)]
            emitted = emitted[:max_tokens - len(tokens)]
            eos = next((i for i,t in enumerate(emitted) if t in tokenizer.eos_token_ids), None)
            if eos is not None:
                emitted = emitted[:eos + 1]
            for token_id in emitted:
                detok.add_token(token_id)
            tokens.extend(emitted)
            if eos is not None:
                detok.finalize()
            yield backend._make_response(detok.last_segment, emitted, min(accepted, len(emitted)), prompt.size, prompt_tps,
                                         len(tokens), decode_started, 'stop' if eos is not None else None)
            if eos is not None:
                return
        detok.finalize()
        yield backend._make_response(detok.last_segment, [], None, prompt.size, prompt_tps, len(tokens), decode_started, 'length')
