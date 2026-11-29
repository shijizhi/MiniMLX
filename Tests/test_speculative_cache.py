import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch


class _Array:
    def __init__(self, value):
        self.value = value


_mlx_core = types.ModuleType("mlx.core")
_mlx_core.array = _Array
_mlx = types.ModuleType("mlx")
_mlx.core = _mlx_core
_module_spec = importlib.util.spec_from_file_location(
    "minimlx_speculative_cache_under_test",
    Path(__file__).parents[1] / "python/minimlx_runtime/speculative_cache.py",
)
_speculative_cache = importlib.util.module_from_spec(_module_spec)
with patch.dict(
    sys.modules,
    {
        "mlx": _mlx,
        "mlx.core": _mlx_core,
        "minimlx_speculative_cache_under_test": _speculative_cache,
    },
):
    _module_spec.loader.exec_module(_speculative_cache)


class _StateCache:
    def __init__(self, state=None):
        self.state = state


class _CacheList:
    def __init__(self, *caches):
        self.caches = caches


def _qwen4_cache_tree():
    return _CacheList(
        _StateCache((_Array("target-k"), _Array("target-v"), 0)),
        _CacheList(
            _StateCache((_Array("index-k"), _Array("index-v"), 0)),
            _StateCache(([_Array("positions")], None, None)),
            _StateCache(([_Array("pooled-blocks")], None, None)),
        ),
    )


def _value(cache):
    return cache.state[0].value


class SpeculativeCacheTransactionTests(unittest.TestCase):
    def test_commit_restores_position_and_pooled_block_sidecars(self):
        cache = _qwen4_cache_tree()
        transaction = _speculative_cache.start_speculative_cache([cache], 2)

        index, positions, blocks = cache.caches[1].caches
        index.state = (_Array("index-k-after-1"), _Array("index-v"), 1)
        positions.state = ([_Array("positions-after-1")], None, None)
        blocks.state = ([_Array("blocks-after-1")], None, None)
        transaction.record_position()

        index.state = (_Array("index-k-after-2"), _Array("index-v"), 2)
        positions.state = ([_Array("positions-after-2")], None, None)
        blocks.state = ([_Array("blocks-after-2")], None, None)
        transaction.record_position()
        transaction.commit(1)

        self.assertEqual(_value(index), "index-k-after-1")
        self.assertEqual(positions.state[0][0].value, "positions-after-1")
        self.assertEqual(blocks.state[0][0].value, "blocks-after-1")

    def test_abort_restores_all_nested_states(self):
        cache = _qwen4_cache_tree()
        transaction = _speculative_cache.start_speculative_cache([cache], 1)
        index, positions, blocks = cache.caches[1].caches
        index.state = (_Array("changed-index"), _Array("changed-value"), 1)
        positions.state = ([_Array("changed-position")], None, None)
        blocks.state = ([_Array("changed-blocks")], None, None)
        transaction.abort()

        self.assertEqual(_value(index), "index-k")
        self.assertEqual(positions.state[0][0].value, "positions")
        self.assertEqual(blocks.state[0][0].value, "pooled-blocks")


if __name__ == "__main__":
    unittest.main()
