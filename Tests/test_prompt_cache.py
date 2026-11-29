import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch


class _Array:
    def __init__(self, value):
        self.value = value.value if isinstance(value, _Array) else value

    def tolist(self):
        return self.value


_mlx_core = types.ModuleType("mlx.core")
_mlx_core.array = _Array
_mlx = types.ModuleType("mlx")
_mlx.core = _mlx_core
_module_spec = importlib.util.spec_from_file_location(
    "minimlx_prompt_cache_under_test",
    Path(__file__).parents[1] / "python/minimlx_runtime/prompt_cache.py",
)
_prompt_cache = importlib.util.module_from_spec(_module_spec)
with patch.dict(
    sys.modules,
    {
        "mlx": _mlx,
        "mlx.core": _mlx_core,
        "minimlx_prompt_cache_under_test": _prompt_cache,
    },
):
    _module_spec.loader.exec_module(_prompt_cache)


class _Cache:
    def __init__(self, state=None):
        self.state = state


class _KVCache(_Cache):
    @classmethod
    def from_state(cls, state):
        return cls(state)


class _ArraysCache(_Cache):
    @classmethod
    def from_state(cls, state):
        return cls(state)


class _CacheList:
    def __init__(self, *caches):
        self.caches = caches

    @property
    def state(self):
        return [(cache.state, type(cache).__name__) for cache in self.caches]

    @state.setter
    def state(self, entries):
        self.caches = tuple(
            _CACHE_TYPES[cache_type].from_state(state)
            for state, cache_type in entries
        )

    @classmethod
    def from_state(cls, state):
        cache = cls.__new__(cls)
        cache.state = state
        return cache


_CACHE_TYPES = {
    "_KVCache": _KVCache,
    "_ArraysCache": _ArraysCache,
    "_CacheList": _CacheList,
}


class _CacheModel:
    def make_cache(self):
        return [_CacheList(_KVCache(), _ArraysCache())]


class PromptCacheCloneTests(unittest.TestCase):
    def test_prefix_lookup_requires_matching_multimodal_semantics(self):
        class SizedCache(_Cache):
            nbytes = 1

        class SizedModel:
            def make_cache(self):
                return [SizedCache()]

        cache = _prompt_cache.PrefixCache(SizedModel(), max_bytes=8)
        cache.put([10, 20, 30], [SizedCache("cached")], semantic_key="image-a")

        self.assertIsNone(
            cache.lookup([10, 20, 30, 40], semantic_key="image-b")
        )
        hit = cache.lookup([10, 20, 30, 40], semantic_key="image-a")
        self.assertIsNotNone(hit)
        self.assertEqual(hit[0], 3)

    def test_prefix_cache_evicts_least_recently_used_snapshot(self):
        class SizedCache(_Cache):
            nbytes = 1

        class SizedModel:
            def make_cache(self):
                return [SizedCache()]

        cache = _prompt_cache.PrefixCache(SizedModel(), max_bytes=2)
        cache.put([1], [SizedCache("a")], semantic_key="a")
        cache.put([2], [SizedCache("b")], semantic_key="b")
        self.assertIsNotNone(cache.lookup([1, 3], semantic_key="a"))
        cache.put([4], [SizedCache("c")], semantic_key="c")

        self.assertIsNotNone(cache.lookup([1, 3], semantic_key="a"))
        self.assertIsNone(cache.lookup([2, 3], semantic_key="b"))
        self.assertIsNotNone(cache.lookup([4, 5], semantic_key="c"))
        self.assertEqual(cache.bytes, 2)

    def test_clone_preserves_composite_cache_state_and_metadata(self):
        state = (
            ((_Array([[1.0, 2.0]]), _Array([[3.0, 4.0]]), 1), "KVCache"),
            (([_Array([[5.0]]), None], _Array([1]), _Array([3])), "ArraysCache"),
        )
        source = [_CacheList(_KVCache(state[0][0]), _ArraysCache(state[1][0]))]

        (clone,) = _prompt_cache.clone_cache(_CacheModel(), source)

        cloned_kv, cloned_arrays = clone.caches
        source_kv, _source_arrays = source[0].caches
        self.assertEqual(cloned_kv.state[0].tolist(), [[1.0, 2.0]])
        self.assertEqual(cloned_kv.state[2], 1)
        self.assertEqual(cloned_arrays.state[0][0].tolist(), [[5.0]])
        self.assertIsNone(cloned_arrays.state[0][1])
        self.assertEqual(cloned_arrays.state[1].tolist(), [1])
        self.assertEqual(cloned_arrays.state[2].tolist(), [3])
        self.assertIsNot(cloned_kv.state[0], source_kv.state[0])

    def test_clone_preserves_nested_position_and_block_sidecars(self):
        source = [
            _CacheList(
                _KVCache((_Array("target-k"), _Array("target-v"), 1)),
                _CacheList(
                    _KVCache((_Array("index-k"), _Array("index-v"), 1)),
                    _ArraysCache(([_Array("three-axis-positions")], None, None)),
                    _ArraysCache(([_Array("pooled-block-keys")], None, None)),
                ),
            )
        ]

        (clone,) = _prompt_cache.clone_cache(_CacheModel(), source)
        index_cache, position_cache, block_cache = clone.caches[1].caches
        self.assertEqual(index_cache.state[0].value, "index-k")
        self.assertEqual(position_cache.state[0][0].value, "three-axis-positions")
        self.assertEqual(block_cache.state[0][0].value, "pooled-block-keys")
        self.assertIsNot(
            position_cache.state[0][0],
            source[0].caches[1].caches[1].state[0][0],
        )

    def test_clone_rejects_cache_layout_mismatch(self):
        class MismatchedModel:
            def make_cache(self):
                return []

        with self.assertRaises(ValueError):
            _prompt_cache.clone_cache(MismatchedModel(), [_Cache()])

    def test_model_without_cache_factory_uses_official_mlx_lm_factory(self):
        mlx_lm = types.ModuleType("mlx_lm")
        mlx_lm.__path__ = []
        models = types.ModuleType("mlx_lm.models")
        models.__path__ = []
        cache_module = types.ModuleType("mlx_lm.models.cache")
        calls = []

        def make_prompt_cache(model):
            calls.append(model)
            return [_KVCache()]

        cache_module.make_prompt_cache = make_prompt_cache
        model = types.SimpleNamespace(layers=[object()])
        with patch.dict(
            sys.modules,
            {
                "mlx_lm": mlx_lm,
                "mlx_lm.models": models,
                "mlx_lm.models.cache": cache_module,
            },
        ):
            result = _prompt_cache.make_model_cache(model)

        self.assertEqual(len(result), 1)
        self.assertIs(calls[0], model)


if __name__ == "__main__":
    unittest.main()
