from __future__ import annotations

import os
import time
from typing import Any

from ..types import ModelDescriptor


def _token_ids_as_set(value: Any) -> set[int]:
    """Normalize tokenizer EOS metadata, which varies between backends."""
    if value is None:
        return set()
    if isinstance(value, int):
        return {int(value)}
    return {int(token) for token in value}

def _cleanup_failed_mtp_request(mx: Any, stream: Any, reset_drafter: Any, target: Any,
                                target_cache: list[Any], shared_kv: dict) -> None:
    """Retire request-local MTP state after a failed speculative decode.

    Synchronize before dropping cache arrays so lazy Metal work cannot outlive
    the request. Resetting the drafter also detaches its request-local cache;
    cleanup failures must not replace the original inference exception.
    """
    try:
        mx.synchronize(stream)
    except Exception:
        pass
    try:
        reset_drafter(target)
    except Exception:
        pass
    target_cache.clear()
    shared_kv.clear()
    try:
        mx.clear_cache()
    except Exception:
        pass

class Qwen35MTPBackend:
    """Qwen3.5 MTP implementation isolated behind an optional backend boundary."""

    def __init__(self, host: Any) -> None:
        object.__setattr__(self, "host", host)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.host, name)

    def __setattr__(self, name: str, value: Any) -> None:
        if name == "host":
            object.__setattr__(self, name, value)
        else:
            setattr(self.host, name, value)

    def load(
        self,
        descriptor: ModelDescriptor,
        draft_path: str,
        plan=None,
        *,
        offload_decision=None,
        offload_root=None,
    ) -> "Qwen35Adapter":
        """Load MLX-LM target + MiniMLX/MLX-LM MTP drafter."""
        from ..qwen35_mtp_drafter import load_qwen35_mtp_drafter
        from ..qwen35_mtp_target import Qwen35MLXMTPTarget
        from .mlx_lm_standard import StandardTextAdapter

        drafter = load_qwen35_mtp_drafter(draft_path)
        baseline = None
        try:
            paging = bool(offload_decision and offload_decision.use_offload)
            if paging and offload_root is None:
                raise ValueError("Qwen3.5 MTP paging requires the target checkpoint path")
            baseline = StandardTextAdapter().load(descriptor, lazy=paging)
            if paging:
                wrapped = self.host._apply_qwen35_paging(
                    baseline.model, offload_root, offload_decision
                )
                if wrapped <= 0:
                    raise RuntimeError(
                        "Qwen3.5/3.6 MTP was selected with SSD paging, but the target "
                        "checkpoint has no supported paged expert layers."
                    )
            drafter.validate_target_compatibility(baseline.model)
            target_lm = Qwen35MLXMTPTarget(baseline.model)
        except BaseException:
            if baseline is not None:
                import sys

                offload_module = sys.modules.get(
                    "minimlx_runtime.omlx_kernels.moe_expert_offload"
                )
                if offload_module is not None:
                    try:
                        offload_module.release_moe_offload_stores(baseline.model)
                    except Exception:
                        pass
                try:
                    baseline.unload()
                except Exception:
                    pass
            unload_drafter = getattr(drafter, "unload", None)
            if callable(unload_drafter):
                try:
                    unload_drafter()
                except Exception:
                    pass
            raise

        self._baseline_adapter = baseline
        self.model = baseline.model
        self.tokenizer = baseline.tokenizer
        self.descriptor = descriptor
        self._mtp_draft_model = drafter
        self._mtp_enabled = True
        self._mtp_target_language_model = target_lm
        self._optimization_active = bool(
            plan and "qwen35-performance-overlay" in plan.optimization_providers
        )
        from .qwen35_overlay import Qwen35PerformanceOverlay

        self._optimization_overlay = Qwen35PerformanceOverlay(self)
        if self._optimization_active:
            self._optimization_overlay.install_text()
        return self

    def generate_greedy(
        self,
        prompt_tokens: list[int],
        max_tokens: int,
        prefill_step_size: int,
        on_token=None,
        input_embeddings=None,
    ):
        """Greedy MTP using the MLX-LM target and MiniMLX cache transactions."""
        import mlx.core as mx
        generation_stream = mx.new_thread_local_stream(mx.default_device())

        if max_tokens <= 0:
            return prompt_tokens, [], "", 0.0, 0.0
        if not prompt_tokens:
            raise ValueError("MTP greedy path requires a non-empty prompt")

        lm = self._mtp_target_language_model
        if self._baseline_adapter is None or self._baseline_adapter.model is not lm.base_model:
            raise RuntimeError(
                "Loaded Qwen3.5 MLX-LM target instance changed after installing "
                "the MTP target adapter"
            )
        cache = lm.make_cache()
        prompt = mx.array(prompt_tokens, dtype=mx.uint32)
        from ..kernels.mtp_prompt_prefill import MTPPromptPrimer

        drafter = self._mtp_draft_model
        drafter.reset(lm)
        primer = MTPPromptPrimer(drafter, mx.uint32)
        hidden = None
        processed = 0
        prefill_start = time.perf_counter()
        with mx.stream(generation_stream):
            while processed < len(prompt_tokens):
                count = min(prefill_step_size, len(prompt_tokens) - processed)
                prompt_chunk = prompt[processed : processed + count][None]
                embedding_chunk = (
                    input_embeddings[:, processed : processed + count, :]
                    if input_embeddings is not None
                    else None
                )
                output = lm(
                    prompt_chunk,
                    cache=cache,
                    return_hidden=True,
                    skip_logits=True,
                    input_embeddings=embedding_chunk,
                )
                hidden = output.hidden_states[-1]
                primer.add_chunk(
                    prompt_chunk,
                    hidden,
                    input_embeddings=embedding_chunk,
                )
                mx.eval([entry.state for entry in cache if entry is not None])
                processed += count

            if hidden is None:
                raise ValueError("MTP prefill produced no target hidden states")
            first = lm.speculative_argmax_from_hidden(hidden[:, -1:, :])
            if first is None:
                first = mx.argmax(
                    lm.speculative_logits_from_hidden(hidden[:, -1:, :]), axis=-1
                )
            mx.eval(first)
            first_token = int(first.reshape(-1).item())
            primer.finish(first_token, lambda logits: mx.argmax(logits, axis=-1), True)
        prefill_ms = (time.perf_counter() - prefill_start) * 1000.0

        # Qwen3.5 MTP's drafter currently does not share target K/V tensors;
        # it only uses the target cache length to align its own RoPE positions.
        shared_kv: dict = {}
        generated = [first_token]
        stream_detokenizer = None
        if on_token is not None:
            stream_detokenizer = self.tokenizer.detokenizer
            stream_detokenizer.reset()
            stream_detokenizer.add_token(first_token)
            on_token(stream_detokenizer.last_segment, [first_token])
        round_trace = []
        diagnostic_round = int(os.environ.get("MINIMLX_MTP_DIAG_ROUND", "-1"))
        diagnostic_token = int(os.environ.get("MINIMLX_MTP_DIAG_TOKEN", "-1"))
        original_verify_hidden = getattr(lm, "speculative_verify_hidden", None)
        if (
            diagnostic_round >= 0 or diagnostic_token >= 0
        ) and callable(original_verify_hidden):
            def verify_hidden_with_diagnostic(verify_input, verify_cache):
                result = original_verify_hidden(verify_input, verify_cache)
                accept_lens = getattr(self._mtp_draft_model, "accept_lens", ())
                round_matches = (
                    diagnostic_round >= 0
                    and len(accept_lens) == diagnostic_round
                )
                verify_hidden = result.hidden
                token_relative = diagnostic_token - len(generated)
                token_matches = (
                    diagnostic_token >= 0
                    and 0 <= token_relative < verify_hidden.shape[1]
                )
                if round_matches or token_matches:
                    relative = token_relative if token_matches else 0
                    verify_slice = verify_hidden[:, relative : relative + 1, :]
                    verifier_all_tokens = lm.speculative_argmax_from_hidden(verify_hidden)
                    verifier_token = verifier_all_tokens.reshape(-1)[relative]
                    # Preserve the same verifier hidden row and compare its
                    # ordinary LM-head projection with the specialized
                    # speculative projection. This distinguishes a forward/
                    # cache discrepancy from a quantized readout discrepancy.
                    speculative_logits = lm.speculative_logits_from_hidden(verify_slice)
                    speculative_logits_token = mx.argmax(
                        speculative_logits, axis=-1
                    )
                    ordinary_head = (
                        lm.model.embed_tokens.as_linear
                        if lm.args.tie_word_embeddings
                        else lm.lm_head
                    )
                    ordinary_logits = ordinary_head(verify_slice)
                    ordinary_logits_token = mx.argmax(ordinary_logits, axis=-1)

                    saved_position_ids = getattr(lm, "_position_ids", None)
                    saved_rope_deltas = getattr(lm, "_rope_deltas", None)
                    lm._position_ids = None
                    lm._rope_deltas = None
                    replay_cache = lm.make_cache()
                    same_round_prefix = [
                        int(token)
                        for token in verify_input[0, 1 : relative + 1].tolist()
                    ]
                    replay_prompt = mx.array(prompt_tokens, dtype=mx.uint32)
                    for offset in range(0, len(prompt_tokens), prefill_step_size):
                        replay_output = lm(
                            replay_prompt[offset : offset + prefill_step_size][None],
                            cache=replay_cache,
                            return_hidden=True,
                            skip_logits=True,
                        )
                        mx.eval(
                            [entry.state for entry in replay_cache if entry is not None]
                        )
                    replay_output = None
                    for token in generated + same_round_prefix:
                        replay_output = lm(
                            mx.array([[token]], dtype=mx.uint32),
                            cache=replay_cache,
                            return_hidden=True,
                        )
                    if replay_output is None:
                        raise RuntimeError("MTP diagnostic replay prefix is empty")
                    replay_hidden = replay_output.hidden_states[-1][:, -1:, :]
                    replay_logits = replay_output.logits[:, -1:, :]
                    replay_token = mx.argmax(replay_logits, axis=-1)
                    mx.eval(
                        verifier_token,
                        speculative_logits_token,
                        ordinary_logits_token,
                        replay_token,
                        verify_slice,
                        replay_hidden,
                        speculative_logits,
                        ordinary_logits,
                        replay_logits,
                    )
                    hidden_max_abs = mx.max(mx.abs(verify_slice - replay_hidden))
                    speculative_vs_ordinary_max_abs = mx.max(
                        mx.abs(speculative_logits - ordinary_logits)
                    )
                    ordinary_vs_replay_max_abs = mx.max(
                        mx.abs(ordinary_logits - replay_logits)
                    )
                    mx.eval(
                        hidden_max_abs,
                        speculative_vs_ordinary_max_abs,
                        ordinary_vs_replay_max_abs,
                    )
                    print(
                        "[mtp-diagnostic] "
                        f"round={len(accept_lens)} "
                        f"generated_prefix_tokens={len(generated)} "
                        f"target_output_index={diagnostic_token if token_matches else len(generated)} "
                        f"verify_relative={relative} "
                        f"verify_input={verify_input[0].tolist()} "
                        f"verifier_next={int(verifier_token.reshape(-1).item())} "
                        f"speculative_logits_next={int(speculative_logits_token.reshape(-1).item())} "
                        f"ordinary_head_next={int(ordinary_logits_token.reshape(-1).item())} "
                        f"replay_next={int(replay_token.reshape(-1).item())} "
                        f"hidden_max_abs={float(hidden_max_abs.item()):.8g} "
                        f"speculative_vs_ordinary_logits_max_abs={float(speculative_vs_ordinary_max_abs.item()):.8g} "
                        f"ordinary_vs_replay_logits_max_abs={float(ordinary_vs_replay_max_abs.item()):.8g} "
                        f"replay_prefix_extra={same_round_prefix}"
                    )
                    lm._position_ids = saved_position_ids
                    lm._rope_deltas = saved_rope_deltas
                return result

            lm.speculative_verify_hidden = verify_hidden_with_diagnostic
        eos_ids = _token_ids_as_set(getattr(self.tokenizer, "eos_token_ids", ()))
        decode_start = time.perf_counter()
        if first_token not in eos_ids and max_tokens > 1:
            sampler = lambda logits: mx.argmax(logits, axis=-1)
            original_reset = drafter.reset
            profile_rounds = os.environ.get("MINIMLX_MTP_PROFILE_ROUNDS") == "1"
            round_timings: list[tuple[float, float, float]] = []
            try:
                with mx.stream(generation_stream):
                    emitted = 1
                    kv_offset = len(prompt_tokens)
                    block_total = max(2, int(drafter.config.block_size))
                    while emitted < max_tokens:
                        block_size = min(block_total, max_tokens - emitted + 1)
                        if block_size <= 1:
                            break
                        round_start = time.perf_counter()
                        draft_start = round_start
                        draft_tokens = drafter.draft_block(
                            generated[-1], hidden, None, block_size, sampler,
                            mx.uint32, greedy=True,
                        )
                        mx.eval(draft_tokens)
                        draft_ms = (time.perf_counter() - draft_start) * 1000.0
                        verify_start = time.perf_counter()
                        verify_input = mx.concatenate(
                            [mx.array([[generated[-1]]], dtype=mx.uint32), draft_tokens],
                            axis=1,
                        )
                        verify = lm.speculative_verify_hidden(verify_input, cache)
                        mx.eval(verify.hidden, verify.target_tokens)
                        target_tokens = [int(value) for value in verify.target_tokens.reshape(-1).tolist()]
                        drafted_tokens = [int(value) for value in draft_tokens.reshape(-1).tolist()]
                        accepted = 0
                        new_tokens: list[int] = []
                        budget = max_tokens - emitted
                        for position, target_token in enumerate(target_tokens):
                            if position < len(drafted_tokens) and target_token == drafted_tokens[position]:
                                accepted += 1
                                if len(new_tokens) < budget:
                                    new_tokens.append(target_token)
                                continue
                            if len(new_tokens) < budget:
                                new_tokens.append(target_token)
                            break
                        if not new_tokens:
                            verify.abort()
                            break
                        drafter.accept_verified_tokens(
                            verify.hidden, draft_tokens, accepted, new_tokens,
                            sampler, mx.uint32, greedy=True,
                        )
                        verify.commit(lm, cache, accepted, block_size)
                        verify_ms = (time.perf_counter() - verify_start) * 1000.0
                        round_timings.append((draft_ms, verify_ms, (time.perf_counter() - round_start) * 1000.0))
                        drafter.accept_lens.append(accepted)
                        drafter.draft_lens.append(len(drafted_tokens))
                        round_trace.append({
                            "accepted": accepted,
                            "drafted": len(drafted_tokens),
                            "tokens": list(new_tokens),
                        })
                        for token in new_tokens:
                            generated.append(token)
                            emitted += 1
                            if on_token is not None:
                                stream_detokenizer.add_token(token)
                                on_token(stream_detokenizer.last_segment, [token])
                            if token in eos_ids or emitted >= max_tokens:
                                break
                        hidden = verify.hidden[:, accepted : accepted + 1, :]
                        kv_offset += accepted + 1
                        drafter.set_shared_kv({}, kv_offset, kv_valid_len=kv_offset)
                        if generated[-1] in eos_ids:
                            break
                    if profile_rounds:
                        for index, (draft_ms, verify_ms, round_ms) in enumerate(round_timings):
                            print(
                                f"[mtp-profile] round={index} draft_ms={draft_ms:.2f} "
                                f"verify_ms={verify_ms:.2f} total_ms={round_ms:.2f}",
                                flush=True,
                            )
            except BaseException:
                _cleanup_failed_mtp_request(
                    mx,
                    generation_stream,
                    original_reset,
                    lm,
                    cache,
                    shared_kv,
                )
                # A propagated traceback retains this frame. Drop its large
                # lazy-graph roots explicitly rather than pinning failed KV
                # state until the caller releases the exception.
                hidden = None
                output = None
                primer = None
                self._mtp_last_round_trace.clear()
                raise
            finally:
                if (
                    diagnostic_round >= 0 or diagnostic_token >= 0
                ) and callable(original_verify_hidden):
                    lm.speculative_verify_hidden = original_verify_hidden
        decode_ms = (time.perf_counter() - decode_start) * 1000.0
        self._mtp_last_round_trace = round_trace
        if stream_detokenizer is not None:
            stream_detokenizer.finalize()
            final_delta = stream_detokenizer.last_segment
            if final_delta:
                on_token(final_delta, [])
        return (
            prompt_tokens,
            generated,
            self.tokenizer.decode(generated),
            prefill_ms,
            decode_ms,
        )
