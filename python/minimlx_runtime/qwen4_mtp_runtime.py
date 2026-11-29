"""MiniMLX-owned single-request Qwen4-Exp MTP generation loop."""
from __future__ import annotations

import time
from typing import Any, Callable, Iterator


def validate_sampling_mode(
    *,
    mtp_enabled: bool,
    temperature: float,
    top_p: float,
    top_k: int,
    min_p: float,
    repetition_penalty: float,
    presence_penalty: float,
    frequency_penalty: float,
) -> bool:
    """Return whether this request can use the exact-greedy MTP fast path."""
    greedy = (
        temperature == 0.0
        and top_p == 1.0
        and top_k == 0
        and min_p == 0.0
        and repetition_penalty == 1.0
        and presence_penalty == 0.0
        and frequency_penalty == 0.0
    )
    return greedy


def _flatten_tokens(tokens) -> list[int]:
    if callable(getattr(tokens, "reshape", None)):
        tokens = tokens.reshape(-1).tolist()
    while tokens and isinstance(tokens[0], (list, tuple)):
        tokens = [token for row in tokens for token in row]
    return [int(token) for token in tokens]


def _copy_rng_state(mx):
    return [mx.array(state) for state in mx.random.state]


def _restore_rng_state(mx, state):
    for index, value in enumerate(state):
        mx.random.state[index][:] = value


def _collect_mx_arrays(value, mx, output):
    if isinstance(value, mx.array):
        output.append(value)
    elif isinstance(value, dict):
        for item in value.values():
            _collect_mx_arrays(item, mx, output)
    elif isinstance(value, (tuple, list)):
        for item in value:
            _collect_mx_arrays(item, mx, output)


class _IndependentSamplerRNG:
    """Keep draft sampling from advancing the target sampler's random stream."""

    def __init__(self, mx):
        self.mx = mx
        self.target_state = _copy_rng_state(mx)
        self.draft_state = _copy_rng_state(mx)

    def _materialize(self, result, draft_model=None):
        arrays = []
        _collect_mx_arrays(result, self.mx, arrays)
        if draft_model is not None:
            state_fn = getattr(draft_model, "draft_eval_state", None)
            if callable(state_fn):
                _collect_mx_arrays(state_fn(), self.mx, arrays)
        arrays.extend(self.mx.random.state)
        if arrays:
            self.mx.async_eval(*arrays)

    def draft_call(self, fn, *args, draft_model=None, **kwargs):
        _restore_rng_state(self.mx, self.draft_state)
        try:
            result = fn(*args, **kwargs)
            self._materialize(result, draft_model)
            self.draft_state = _copy_rng_state(self.mx)
            return result
        finally:
            _restore_rng_state(self.mx, self.target_state)

    def target_call(self, fn, *args, **kwargs):
        _restore_rng_state(self.mx, self.target_state)
        try:
            result = fn(*args, **kwargs)
            self._materialize(result)
            self.target_state = _copy_rng_state(self.mx)
            return result
        finally:
            _restore_rng_state(self.mx, self.draft_state)


def _sample_logits(mx, logits, sampler, logits_processors, token_history):
    original_shape = tuple(logits.shape[:-1])
    logits = logits.reshape(-1, logits.shape[-1])
    if logits_processors:
        tokens = mx.array(token_history, dtype=mx.uint32)
        for processor in logits_processors:
            logits = processor(tokens, logits)
    logprobs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    sampled = sampler(logprobs)
    return sampled.reshape(original_shape)


def _contextual_sampler(mx, sampler, logits_processors, token_history):
    def sample(logits):
        sampled = _sample_logits(
            mx, logits, sampler, logits_processors, token_history
        )
        if logits_processors:
            mx.eval(sampled)
            token_history.extend(_flatten_tokens(sampled))
        return sampled

    return sample


def _sampled_acceptance(
    mx,
    model,
    verified_hidden,
    draft_tokens,
    sampler,
    logits_processors,
    token_history,
    budget,
    eos_ids=(),
):
    """Sample from target logits in order; accept the matching draft prefix.

    The emitted sequence consists exclusively of target samples. Draft tokens
    only determine whether the target forward can be reused for later tokens.
    """
    target_logits = getattr(model, "speculative_logits_from_hidden", None)
    if not callable(target_logits):
        raise RuntimeError("Qwen4 target is missing hidden-to-logits projection")
    drafts = _flatten_tokens(draft_tokens)
    accepted = 0
    emitted = []
    for position in range(min(len(drafts) + 1, max(0, int(budget)))):
        logits = target_logits(verified_hidden[:, position : position + 1, :])
        sampled = _sample_logits(
            mx, logits, sampler, logits_processors, token_history
        )
        mx.eval(sampled)
        token = _flatten_tokens(sampled)[0]
        token_history.append(token)
        emitted.append(token)
        if position == len(drafts) or token != drafts[position]:
            break
        accepted += 1
        if token in eos_ids:
            break
    return accepted, emitted


def _greedy_acceptance(draft_tokens, target_tokens, budget: int) -> tuple[int, list[int]]:
    """Accept the matching draft prefix and its target bonus, clipped to budget."""
    def flatten(value):
        if callable(getattr(value, "reshape", None)):
            value = value.reshape(-1).tolist()
        while value and isinstance(value[0], (list, tuple)):
            value = [token for row in value for token in row]
        return [int(token) for token in value]

    draft = flatten(draft_tokens)
    target = flatten(target_tokens)
    accepted = 0
    while accepted < len(draft) and accepted < len(target):
        if draft[accepted] != target[accepted]:
            break
        accepted += 1
    tokens = draft[:accepted]
    if accepted < len(target):
        tokens.append(target[accepted])
    return accepted, tokens[: max(0, int(budget))]


def stream_greedy(
    model: Any,
    draft_model: Any,
    tokenizer: Any,
    prompt_tokens: list[int],
    max_tokens: int,
    prefill_step_size: int,
    *,
    input_embeddings: Any | None = None,
 ) -> Iterator[dict[str, Any]]:
    """Stream serial exact greedy MTP against an MLX-LM Qwen4-Exp target.

    The implementation uses MLX-LM's target model/cache and MiniMLX's
    checkpoint-specific drafter and cache transaction. It intentionally does
    not import mlx-vlm speculative helpers.
    """
    import mlx.core as mx

    if max_tokens <= 0:
        yield {"event": "done", "generated_tokens": [], "prefill_ms": 0.0, "decode_ms": 0.0}
        return
    if not prompt_tokens:
        raise ValueError("Qwen4 MTP requires at least one prompt token")
    if input_embeddings is not None and (
        getattr(input_embeddings, "ndim", None) != 3
        or input_embeddings.shape[0] != 1
        or input_embeddings.shape[1] != len(prompt_tokens)
    ):
        raise ValueError(
            "Qwen4 MTP input_embeddings must have shape [1, prompt_tokens, hidden_size]"
        )
    target_hidden = getattr(model, "speculative_target_hidden", None)
    verify_hidden = getattr(model, "speculative_verify_hidden", None)
    argmax_hidden = getattr(model, "speculative_argmax_from_hidden", None)
    if not all(callable(fn) for fn in (target_hidden, verify_hidden, argmax_hidden)):
        raise RuntimeError("Qwen4 target is missing MiniMLX MTP forward hooks")

    stream = mx.new_thread_local_stream(mx.default_device())
    cache = model.make_cache()
    prompt = mx.array(prompt_tokens, dtype=mx.uint32)
    draft_model.reset(model)
    from .kernels.mtp_prompt_prefill import MTPPromptPrimer

    primer = MTPPromptPrimer(draft_model, mx.uint32)
    detokenizer = tokenizer.detokenizer
    detokenizer.reset()

    generated: list[int] = []
    prefill_started = time.perf_counter()
    try:
        with mx.stream(stream):
            hidden = None
            processed = 0
            step = max(1, int(prefill_step_size))
            while processed < len(prompt_tokens):
                end = min(processed + step, len(prompt_tokens))
                chunk = prompt[processed:end][None]
                embedding_chunk = (
                    input_embeddings[:, processed:end, :]
                    if input_embeddings is not None
                    else None
                )
                hidden = target_hidden(chunk, cache, embedding_chunk)
                primer.add_chunk(chunk, hidden, input_embeddings=embedding_chunk)
                mx.eval([entry.state for entry in cache if entry is not None])
                processed = end

            if hidden is None:
                raise RuntimeError("Qwen4 target prefill returned no hidden states")
            first = argmax_hidden(hidden[:, -1:, :])
            mx.eval(first)
            first_token = int(first.reshape(-1)[0].item())
            primer.finish(first_token, lambda logits: mx.argmax(logits, axis=-1), True)
        prefill_ms = (time.perf_counter() - prefill_started) * 1000.0

        generated.append(first_token)
        detokenizer.add_token(first_token)
        yield {"event": "delta", "delta": detokenizer.last_segment, "token_ids": [first_token]}

        eos_ids = getattr(tokenizer, "eos_token_ids", ()) or ()
        if isinstance(eos_ids, int):
            eos_ids = {eos_ids}
        else:
            eos_ids = {int(token) for token in eos_ids}
        if first_token in eos_ids or max_tokens == 1:
            decode_ms = 0.0
        else:
            decode_started = time.perf_counter()
            hidden = hidden[:, -1:, :]
            draft_model.set_shared_kv(
                {}, len(prompt_tokens), kv_valid_len=len(prompt_tokens)
            )
            emitted = 1
            while emitted < max_tokens:
                block_total = max(2, int(draft_model.config.block_size))
                block_size = min(block_total, max_tokens - emitted + 1)
                if block_size <= 1:
                    break

                with mx.stream(stream):
                    draft_tokens = draft_model.draft_block(
                        generated[-1], hidden, None, block_size,
                        lambda logits: mx.argmax(logits, axis=-1), mx.uint32,
                        greedy=True,
                    )
                    mx.eval(draft_tokens)
                    verify_input = mx.concatenate(
                        [mx.array([[generated[-1]]], dtype=mx.uint32), draft_tokens],
                        axis=1,
                    )
                    verified_hidden, _shared_kv, transaction = verify_hidden(
                        verify_input, cache
                    )
                    target_tokens = argmax_hidden(verified_hidden)
                    mx.eval(verified_hidden, target_tokens)
                    accepted, new_tokens = _greedy_acceptance(
                        draft_tokens, target_tokens, max_tokens - emitted
                    )
                    if not new_tokens:
                        transaction.abort()
                        break

                    draft_model.accept_verified_tokens(
                        verified_hidden,
                        draft_tokens,
                        accepted,
                        new_tokens,
                        lambda logits: mx.argmax(logits, axis=-1),
                        mx.uint32,
                        greedy=True,
                    )
                    transaction.commit(accepted + 1)
                draft_model.accept_lens.append(accepted)
                draft_model.draft_lens.append(int(draft_tokens.shape[1]))

                for token in new_tokens:
                    token = int(token)
                    generated.append(token)
                    emitted += 1
                    detokenizer.add_token(token)
                    yield {"event": "delta", "delta": detokenizer.last_segment, "token_ids": [token]}
                    if token in eos_ids or emitted >= max_tokens:
                        break

                hidden = verified_hidden[:, accepted : accepted + 1, :]
                draft_model.set_shared_kv(
                    {}, len(prompt_tokens) + len(generated) - 1,
                    kv_valid_len=len(prompt_tokens) + len(generated) - 1,
                )
                if generated[-1] in eos_ids:
                    break
                mx.clear_cache()
            decode_ms = (time.perf_counter() - decode_started) * 1000.0

        detokenizer.finalize()
        if detokenizer.last_segment:
            yield {"event": "delta", "delta": detokenizer.last_segment, "token_ids": []}
        yield {
            "event": "done",
            "generated_tokens": generated,
            "prefill_ms": prefill_ms,
            "decode_ms": decode_ms,
        }
    except BaseException:
        try:
            mx.synchronize(stream)
        except Exception:
            pass
        try:
            draft_model.reset(model)
        except Exception:
            pass
        cache.clear()
        try:
            mx.clear_cache()
        except Exception:
            pass
        raise


def stream_sampled(
    model: Any,
    draft_model: Any,
    tokenizer: Any,
    prompt_tokens: list[int],
    max_tokens: int,
    prefill_step_size: int,
    *,
    sampler,
    logits_processors=(),
) -> Iterator[dict[str, Any]]:
    """Run exact target-sampled Qwen4 MTP with MLX-LM target logits.

    This follows the MLX-LM sampler contract while keeping the Qwen4-specific
    target-hidden handoff and cache transaction in MiniMLX. Draft draws use a
    separate RNG snapshot; only target-sampled tokens are ever emitted.
    """
    import mlx.core as mx

    if max_tokens <= 0:
        yield {"event": "done", "generated_tokens": [], "prefill_ms": 0.0, "decode_ms": 0.0}
        return
    if not prompt_tokens:
        raise ValueError("Qwen4 MTP requires at least one prompt token")
    target_hidden = getattr(model, "speculative_target_hidden", None)
    verify_hidden = getattr(model, "speculative_verify_hidden", None)
    logits_from_hidden = getattr(model, "speculative_logits_from_hidden", None)
    if not all(callable(fn) for fn in (target_hidden, verify_hidden, logits_from_hidden)):
        raise RuntimeError("Qwen4 target is missing MiniMLX MTP forward hooks")

    stream = mx.new_thread_local_stream(mx.default_device())
    cache = model.make_cache()
    prompt = mx.array(prompt_tokens, dtype=mx.uint32)
    draft_model.reset(model)
    from .kernels.mtp_prompt_prefill import MTPPromptPrimer

    primer = MTPPromptPrimer(draft_model, mx.uint32)
    rng = _IndependentSamplerRNG(mx)
    target_history = list(prompt_tokens)
    draft_history = list(prompt_tokens)
    draft_sampler = _contextual_sampler(
        mx, sampler, logits_processors, draft_history
    )
    detokenizer = tokenizer.detokenizer
    detokenizer.reset()
    generated: list[int] = []
    eos_ids = getattr(tokenizer, "eos_token_ids", ()) or ()
    eos_ids = {int(eos_ids)} if isinstance(eos_ids, int) else {int(x) for x in eos_ids}
    prefill_started = time.perf_counter()
    try:
        with mx.stream(stream):
            hidden = None
            processed = 0
            step = max(1, int(prefill_step_size))
            while processed < len(prompt_tokens):
                end = min(processed + step, len(prompt_tokens))
                chunk = prompt[processed:end][None]
                hidden = target_hidden(chunk, cache)
                primer.add_chunk(chunk, hidden)
                mx.eval([entry.state for entry in cache if entry is not None])
                processed = end
            if hidden is None:
                raise RuntimeError("Qwen4 target prefill returned no hidden states")

            first = rng.target_call(
                lambda: _sample_logits(
                    mx,
                    logits_from_hidden(hidden[:, -1:, :]),
                    sampler,
                    logits_processors,
                    target_history,
                )
            )
            mx.eval(first)
            first_token = _flatten_tokens(first)[0]
            target_history.append(first_token)
            draft_history.append(first_token)
            rng.draft_call(
                primer.finish, first_token, draft_sampler, False,
                draft_model=draft_model,
            )
        prefill_ms = (time.perf_counter() - prefill_started) * 1000.0

        generated.append(first_token)
        detokenizer.add_token(first_token)
        yield {"event": "delta", "delta": detokenizer.last_segment, "token_ids": [first_token]}
        if first_token in eos_ids or max_tokens == 1:
            decode_ms = 0.0
        else:
            decode_started = time.perf_counter()
            hidden = hidden[:, -1:, :]
            draft_model.set_shared_kv({}, len(prompt_tokens), kv_valid_len=len(prompt_tokens))
            emitted = 1
            while emitted < max_tokens:
                block_total = max(2, int(draft_model.config.block_size))
                block_size = min(block_total, max_tokens - emitted + 1)
                if block_size <= 1:
                    break
                transaction = None
                with mx.stream(stream):
                    try:
                        draft_tokens = rng.draft_call(
                            draft_model.draft_block,
                            generated[-1], hidden, None, block_size,
                            draft_sampler, mx.uint32, greedy=False,
                            draft_model=draft_model,
                        )
                        mx.eval(draft_tokens)
                        verify_input = mx.concatenate(
                            [mx.array([[generated[-1]]], dtype=mx.uint32), draft_tokens],
                            axis=1,
                        )
                        verified_hidden, _shared_kv, transaction = verify_hidden(
                            verify_input, cache
                        )
                        accepted, new_tokens = rng.target_call(
                            _sampled_acceptance,
                            mx, model, verified_hidden, draft_tokens, sampler,
                            logits_processors, target_history, max_tokens - emitted,
                            eos_ids,
                        )
                        mx.eval(verified_hidden)
                        if not new_tokens:
                            transaction.abort()
                            break

                        draft_history[:] = target_history
                        rng.draft_call(
                            draft_model.accept_verified_tokens,
                            verified_hidden, draft_tokens, accepted, new_tokens,
                            draft_sampler, mx.uint32, greedy=False,
                            draft_model=draft_model,
                        )
                        transaction.commit(accepted + 1)
                    except BaseException:
                        if transaction is not None:
                            transaction.abort()
                        abort_round = getattr(draft_model, "abort_draft_round", None)
                        if callable(abort_round):
                            abort_round()
                        raise

                draft_model.accept_lens.append(accepted)
                draft_model.draft_lens.append(int(draft_tokens.shape[1]))
                for token in new_tokens:
                    generated.append(token)
                    emitted += 1
                    detokenizer.add_token(token)
                    yield {"event": "delta", "delta": detokenizer.last_segment, "token_ids": [token]}
                    if token in eos_ids or emitted >= max_tokens:
                        break
                hidden = verified_hidden[:, accepted : accepted + 1, :]
                draft_model.set_shared_kv(
                    {}, len(prompt_tokens) + len(generated) - 1,
                    kv_valid_len=len(prompt_tokens) + len(generated) - 1,
                )
                if generated[-1] in eos_ids:
                    break
                mx.clear_cache()
            decode_ms = (time.perf_counter() - decode_started) * 1000.0

        detokenizer.finalize()
        if detokenizer.last_segment:
            yield {"event": "delta", "delta": detokenizer.last_segment, "token_ids": []}
        yield {
            "event": "done", "generated_tokens": generated,
            "prefill_ms": prefill_ms, "decode_ms": decode_ms,
        }
    except BaseException:
        try:
            mx.synchronize(stream)
        except Exception:
            pass
        try:
            draft_model.reset(model)
        except Exception:
            pass
        cache.clear()
        try:
            mx.clear_cache()
        except Exception:
            pass
        raise


def generate_greedy(
    model: Any,
    draft_model: Any,
    tokenizer: Any,
    prompt_tokens: list[int],
    max_tokens: int,
    prefill_step_size: int,
    *,
    on_token: Callable[[str, list[int]], None] | None = None,
    input_embeddings: Any | None = None,
) -> tuple[list[int], float, float]:
    generated: list[int] = []
    prefill_ms = decode_ms = 0.0
    for event in stream_greedy(
        model,
        draft_model,
        tokenizer,
        prompt_tokens,
        max_tokens,
        prefill_step_size,
        input_embeddings=input_embeddings,
    ):
        if event["event"] == "delta":
            generated.extend(event["token_ids"])
            if on_token is not None:
                on_token(event["delta"], event["token_ids"])
        else:
            prefill_ms = float(event["prefill_ms"])
            decode_ms = float(event["decode_ms"])
    return generated, prefill_ms, decode_ms


def generate_sampled(
    model: Any,
    draft_model: Any,
    tokenizer: Any,
    prompt_tokens: list[int],
    max_tokens: int,
    prefill_step_size: int,
    *,
    sampler,
    logits_processors=(),
) -> tuple[list[int], float, float]:
    generated: list[int] = []
    prefill_ms = decode_ms = 0.0
    for event in stream_sampled(
        model,
        draft_model,
        tokenizer,
        prompt_tokens,
        max_tokens,
        prefill_step_size,
        sampler=sampler,
        logits_processors=logits_processors,
    ):
        if event["event"] == "delta":
            generated.extend(event["token_ids"])
        else:
            prefill_ms = float(event["prefill_ms"])
            decode_ms = float(event["decode_ms"])
    return generated, prefill_ms, decode_ms


__all__ = [
    "generate_greedy", "generate_sampled", "stream_greedy", "stream_sampled",
    "validate_sampling_mode",
]
