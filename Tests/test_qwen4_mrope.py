import importlib.util
import sys
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from minimlx_runtime.qwen4_mrope import validate_qwen4_mrope_shape


def _load_runtime_module():
    mlx = types.ModuleType("mlx")
    mlx.__path__ = []
    core = types.ModuleType("mlx.core")
    nn = types.ModuleType("mlx.nn")

    class Module:
        def __init__(self):
            pass

    nn.Module = Module
    mlx.core = core
    mlx.nn = nn

    mlx_lm = types.ModuleType("mlx_lm")
    mlx_lm.__path__ = []
    layers = types.ModuleType("mlx_lm.layers")
    layers.__path__ = []
    attention = types.ModuleType("mlx_lm.layers.attention")
    attention.create_attention_mask = lambda *_args, **_kwargs: None
    attention.scaled_dot_product_attention = lambda *_args, **_kwargs: None
    recurrent = types.ModuleType("mlx_lm.layers.recurrent")
    recurrent.create_ssm_mask = lambda *_args, **_kwargs: None

    models = types.ModuleType("mlx_lm.models")
    models.__path__ = []
    cache = types.ModuleType("mlx_lm.models.cache")

    class CacheList:
        def __init__(self, *caches):
            self.caches = caches

    class ArraysCache:
        def __init__(self, size=None):
            self.size = size

    cache.CacheList = CacheList
    cache.ArraysCache = ArraysCache

    module_name = "minimlx_runtime._test_qwen4_mrope_runtime"
    module_path = (
        Path(__file__).parents[1]
        / "python/minimlx_runtime/qwen4_mrope_runtime.py"
    )
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(
        sys.modules,
        {
            "mlx": mlx,
            "mlx.core": core,
            "mlx.nn": nn,
            "mlx_lm": mlx_lm,
            "mlx_lm.layers": layers,
            "mlx_lm.layers.attention": attention,
            "mlx_lm.layers.recurrent": recurrent,
            "mlx_lm.models": models,
            "mlx_lm.models.cache": cache,
            module_name: module,
        },
    ):
        spec.loader.exec_module(module)
    return module


class Qwen4MRoPEPositionTests(unittest.TestCase):
    def test_qsa_rotary_width_uses_model_head_dim_not_indexer_head_dim(self):
        module = _load_runtime_module()
        attention = SimpleNamespace(
            head_dim=256,
            indexer=SimpleNamespace(head_dim=128),
        )
        text_args = SimpleNamespace(
            head_dim=256,
            partial_rotary_factor=0.25,
            rope_theta=10_000_000,
            rope_parameters={"mrope_section": [11, 11, 10]},
        )

        wrapped = module.Qwen4MRoPEAttention(attention, text_args)

        self.assertEqual(wrapped.rotary_dim, 64)
        self.assertEqual(wrapped.index_rotary_dim, 64)

    def test_accepts_three_axis_position_shape(self):
        self.assertEqual(
            validate_qwen4_mrope_shape((3, 2, 128), 2, 128),
            (3, 2, 128),
        )

    def test_rejects_missing_or_mismatched_position_axes(self):
        for shape in ((2, 2, 128), (3, 1, 128), (3, 2, 127), (2, 128)):
            with self.subTest(shape=shape), self.assertRaisesRegex(
                ValueError, "position_ids"
            ):
                validate_qwen4_mrope_shape(shape, 2, 128)


if __name__ == "__main__":
    unittest.main()
