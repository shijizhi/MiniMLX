import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np


class _Array:
    def __init__(self, value, dtype=None):
        if isinstance(value, _Array):
            value = value.value
        self.value = np.asarray(value, dtype=dtype)

    @property
    def shape(self):
        return self.value.shape

    def astype(self, dtype):
        return _Array(self.value.astype(dtype))

    def reshape(self, *shape):
        return _Array(self.value.reshape(*shape))

    def __getitem__(self, key):
        return _Array(self.value[key])

    def __array__(self, dtype=None, copy=None):
        value = self.value.astype(dtype) if dtype is not None else self.value
        return value.copy() if copy else value


def _fake_mlx_core():
    core = types.ModuleType("mlx.core")
    core.array = _Array
    core.Dtype = object
    core.uint32 = np.uint32
    core.float32 = np.float32
    core.ones = lambda shape: _Array(np.ones(shape))
    core.full = lambda shape, value: _Array(np.full(shape, value))
    core.arange = lambda size, dtype=None: _Array(np.arange(size, dtype=dtype))
    core.concatenate = lambda arrays, axis=0: _Array(
        np.concatenate([np.asarray(value) for value in arrays], axis=axis)
    )
    core.async_eval = lambda _arrays: None
    mlx = types.ModuleType("mlx")
    mlx.core = core
    return mlx, core


_mlx, _mlx_core = _fake_mlx_core()
_module_path = (
    Path(__file__).parents[1]
    / "python/minimlx_runtime/kernels/mtp_prompt_prefill.py"
)
_spec = importlib.util.spec_from_file_location(
    "minimlx_mtp_prompt_prefill_under_test", _module_path
)
_module = importlib.util.module_from_spec(_spec)
with patch.dict(
    sys.modules,
    {
        "mlx": _mlx,
        "mlx.core": _mlx_core,
        _spec.name: _module,
    },
):
    _spec.loader.exec_module(_module)

MTPPromptPrimer = _module.MTPPromptPrimer


class _TupleReturningDrafter:
    def __init__(self):
        self._cache = []
        self._next_position = 0
        self._seed_hidden = None
        self.seed_logits_hidden = None

    def _forward_tokens(self, tokens, hidden, token_dtype, input_embeddings=None):
        del hidden, token_dtype, input_embeddings
        shape = (tokens.shape[0], tokens.shape[1], 3)
        return _mlx_core.ones(shape), _mlx_core.full(shape, 2.0)

    def _set_seed_from_hidden(self, hidden, sampler, greedy):
        del sampler, greedy
        self.seed_logits_hidden = hidden


class MTPPromptPrefillTests(unittest.TestCase):
    def test_primer_unpacks_mtp_hidden_pair_and_seeds_with_each_correct_state(self):
        drafter = _TupleReturningDrafter()
        primer = MTPPromptPrimer(drafter, _mlx_core.uint32)
        primer.add_chunk(
            _mlx_core.array([[4, 5]], dtype=_mlx_core.uint32),
            _mlx_core.arange(6, dtype=_mlx_core.float32).reshape(1, 2, 3),
        )
        primer.finish(6, sampler=None, greedy=True)

        np.testing.assert_array_equal(
            np.asarray(drafter.seed_logits_hidden), np.ones((1, 1, 3))
        )
        np.testing.assert_array_equal(
            np.asarray(drafter._seed_hidden), np.full((1, 1, 3), 2.0)
        )


if __name__ == "__main__":
    unittest.main()
