import unittest
import sys
import types
from types import SimpleNamespace
from unittest.mock import Mock, patch

from minimlx_runtime.qwen4_mtp_runtime import (
    _greedy_acceptance,
    _sampled_acceptance,
    validate_sampling_mode,
)
from minimlx_runtime.adapters.mlx_lm_standard import StandardTextAdapter
from minimlx_runtime.types import Acceleration


class Qwen4MTPRuntimeTests(unittest.TestCase):
    def test_mtp_and_dflash_conflict_fails_before_loading_target(self):
        mlx_lm = types.ModuleType("mlx_lm")
        mlx_lm.load = Mock()
        adapter = StandardTextAdapter()
        plan = SimpleNamespace(
            accelerations=frozenset({Acceleration.MTP, Acceleration.DFLASH}),
        )

        with patch.dict(sys.modules, {"mlx_lm": mlx_lm}):
            with self.assertRaisesRegex(ValueError, "select one acceleration"):
                adapter.load(object(), plan)

        mlx_lm.load.assert_not_called()

    def test_sampled_acceptance_emits_target_samples_and_stops_at_mismatch(self):
        mx = _FakeMX()
        model = _FakeSampledTarget([[0.1, 0.8, 0.1], [0.7, 0.2, 0.1]])
        accepted, emitted = _sampled_acceptance(
            mx,
            model,
            mx.array([[[0], [1], [2]]]),
            mx.array([[1, 2]]),
            _argmax_sampler,
            (),
            [],
            8,
        )
        self.assertEqual(accepted, 1)
        self.assertEqual(emitted, [1, 0])

    def test_sampled_acceptance_caps_target_samples_to_remaining_budget(self):
        mx = _FakeMX()
        model = _FakeSampledTarget([[0.1, 0.8, 0.1], [0.1, 0.1, 0.8]])
        accepted, emitted = _sampled_acceptance(
            mx,
            model,
            mx.array([[[0], [1], [2]]]),
            mx.array([[1, 2]]),
            _argmax_sampler,
            (),
            [],
            1,
        )
        self.assertEqual(accepted, 1)
        self.assertEqual(emitted, [1])

    def test_sampled_acceptance_stops_after_target_eos(self):
        mx = _FakeMX()
        model = _FakeSampledTarget([[0.1, 0.8, 0.1], [0.1, 0.1, 0.8]])
        accepted, emitted = _sampled_acceptance(
            mx,
            model,
            mx.array([[[0], [1], [2]]]),
            mx.array([[1, 2]]),
            _argmax_sampler,
            (),
            [],
            8,
            eos_ids={1},
        )
        self.assertEqual(accepted, 1)
        self.assertEqual(emitted, [1])

    def test_accepts_matching_prefix_then_target_bonus(self):
        accepted, tokens = _greedy_acceptance(
            [[11, 12, 13]],
            [[11, 12, 19, 20]],
            8,
        )
        self.assertEqual(accepted, 2)
        self.assertEqual(tokens, [11, 12, 19])

    def test_acceptance_respects_output_budget(self):
        accepted, tokens = _greedy_acceptance(
            [[11, 12]],
            [[11, 12, 19]],
            2,
        )
        self.assertEqual(accepted, 2)
        self.assertEqual(tokens, [11, 12])

    def test_rejection_at_first_draft_emits_target_token(self):
        accepted, tokens = _greedy_acceptance(
            [[11, 12]],
            [[19, 20, 21]],
            8,
        )
        self.assertEqual(accepted, 0)
        self.assertEqual(tokens, [19])

    def test_mtp_accepts_only_the_exact_greedy_parameter_set(self):
        self.assertTrue(
            validate_sampling_mode(
                mtp_enabled=True,
                temperature=0.0,
                top_p=1.0,
                top_k=0,
                min_p=0.0,
                repetition_penalty=1.0,
                presence_penalty=0.0,
                frequency_penalty=0.0,
            )
        )
        for options in (
            {"temperature": 0.7},
            {"top_p": 0.9},
            {"top_k": 10},
            {"min_p": 0.1},
            {"repetition_penalty": 1.1},
            {"presence_penalty": 0.1},
            {"frequency_penalty": 0.1},
        ):
            parameters = {
                "temperature": 0.0,
                "top_p": 1.0,
                "top_k": 0,
                "min_p": 0.0,
                "repetition_penalty": 1.0,
                "presence_penalty": 0.0,
                "frequency_penalty": 0.0,
                **options,
            }
            with self.subTest(options=options):
                self.assertFalse(validate_sampling_mode(mtp_enabled=True, **parameters))

    def test_sampling_without_mtp_remains_supported(self):
        self.assertFalse(
            validate_sampling_mode(
                mtp_enabled=False,
                temperature=0.7,
                top_p=0.9,
                top_k=20,
                min_p=0.1,
                repetition_penalty=1.2,
                presence_penalty=0.1,
                frequency_penalty=0.2,
            )
        )

    def test_generate_dispatches_sampling_to_mtp_loop(self):
        adapter = StandardTextAdapter()
        adapter.model = object()
        adapter.tokenizer = _FakeTokenizer()
        adapter._qwen4_mtp_draft_model = object()
        with (
            patch(
                "minimlx_runtime.adapters.mlx_lm_standard._sampling_components",
                return_value=(lambda logits: logits, []),
            ),
            patch(
                "minimlx_runtime.qwen4_mtp_runtime.generate_sampled",
                return_value=([5, 6], 10.0, 20.0),
            ) as generate,
        ):
            result = adapter.generate("prompt", temperature=0.7)
        self.assertEqual(result[:3], ([1, 2], [5, 6], "5 6"))
        generate.assert_called_once()

    def test_stream_generate_dispatches_sampling_to_mtp_loop(self):
        adapter = StandardTextAdapter()
        adapter.model = object()
        adapter.tokenizer = _FakeTokenizer()
        adapter._qwen4_mtp_draft_model = object()
        events = iter((
            {"event": "delta", "delta": "ok", "token_ids": [5]},
            {"event": "done", "prefill_ms": 1.0, "decode_ms": 2.0},
        ))
        with (
            patch(
                "minimlx_runtime.adapters.mlx_lm_standard._sampling_components",
                return_value=(lambda logits: logits, []),
            ),
            patch(
                "minimlx_runtime.qwen4_mtp_runtime.stream_sampled",
                return_value=events,
            ) as generate,
        ):
            result = list(adapter.stream_generate("prompt", temperature=0.7))
        self.assertEqual(result[-1]["text"], "ok")
        self.assertEqual(result[-1]["usage"]["completion_tokens"], 1)
        generate.assert_called_once()


class _FakeTokenizer:
    eos_token_ids = {0}

    @staticmethod
    def encode(prompt, add_special_tokens=False):
        del prompt, add_special_tokens
        return [1, 2]

    @staticmethod
    def decode(tokens):
        return " ".join(str(token) for token in tokens)


class _FakeMX:
    uint32 = "uint32"

    @staticmethod
    def array(value, dtype=None):
        del dtype
        import numpy as np
        return np.asarray(value)

    @staticmethod
    def logsumexp(value, axis=-1, keepdims=False):
        import numpy as np
        maximum = np.max(value, axis=axis, keepdims=True)
        result = maximum + np.log(np.sum(np.exp(value - maximum), axis=axis, keepdims=True))
        return result if keepdims else np.squeeze(result, axis=axis)

    @staticmethod
    def eval(value):
        del value


class _FakeSampledTarget:
    def __init__(self, logits_by_position):
        self.logits_by_position = logits_by_position

    def speculative_logits_from_hidden(self, hidden):
        position = int(hidden.reshape(-1)[0])
        return _FakeMX.array([[self.logits_by_position[position]]])


def _argmax_sampler(logprobs):
    import numpy as np
    return np.argmax(logprobs, axis=-1, keepdims=True)


if __name__ == "__main__":
    unittest.main()
