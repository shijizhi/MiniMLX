import sys
import types
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from minimlx_runtime.adapters.qwen35_overlay import Qwen35PerformanceOverlay


class _Array:
    def __init__(self, shape, dtype="float32"):
        self.shape = shape
        self.ndim = len(shape)
        self.dtype = dtype


class Qwen35GDNPrefillOverlayTests(unittest.TestCase):
    def _modules(self):
        layer_module_name = "test_minimlx_mlx_lm_qwen35_layers"
        layer_module = types.ModuleType(layer_module_name)
        stock_update = Mock(return_value="stock-update")
        layer_module.gated_delta_update = stock_update

        recurrent = types.ModuleType("mlx_lm.layers.recurrent")
        recurrent.compute_g = Mock(return_value="decay")

        mlx = types.ModuleType("mlx")
        mlx.__path__ = []
        core = types.ModuleType("mlx.core")
        core.float32 = "float32"
        core.gpu = "gpu"
        core.default_device = Mock(return_value="gpu")
        core.metal = SimpleNamespace(is_available=Mock(return_value=True))
        core.zeros = Mock(return_value=_Array((1, 1, 64, 128)))
        core.sigmoid = Mock(return_value="beta")
        mlx.core = core

        mlx_lm = types.ModuleType("mlx_lm")
        mlx_lm.__path__ = []
        mlx_lm_layers = types.ModuleType("mlx_lm.layers")
        mlx_lm_layers.__path__ = []
        mlx_lm_layers.recurrent = recurrent
        modules = {
            layer_module_name: layer_module,
            "mlx": mlx,
            "mlx.core": core,
            "mlx_lm": mlx_lm,
            "mlx_lm.layers": mlx_lm_layers,
            "mlx_lm.layers.recurrent": recurrent,
        }
        return layer_module_name, layer_module, stock_update, recurrent, core, modules

    def _overlay(self, layer_module_name):
        layer_type = type("GatedDeltaNet", (), {})
        layer_type.__module__ = layer_module_name
        model = SimpleNamespace(
            language_model=SimpleNamespace(
                model=SimpleNamespace(
                    layers=[SimpleNamespace(linear_attn=layer_type())]
                )
            )
        )
        return Qwen35PerformanceOverlay(SimpleNamespace(model=model))

    def test_installs_on_loaded_mlx_lm_qwen_layer_and_uses_prefill_kernel(self):
        (
            module_name,
            layer_module,
            stock_update,
            recurrent,
            core,
            modules,
        ) = self._modules()
        prefill = Mock(return_value="minimlx-prefill")
        gdn_module = types.ModuleType("minimlx_runtime.kernels.gdn")
        gdn_module.gated_delta_prefill = prefill
        modules["minimlx_runtime.kernels.gdn"] = gdn_module

        with patch.dict(sys.modules, modules):
            self._overlay(module_name)._install_gdn_prefill_kernel()
            q = _Array((1, 16, 1, 128))
            k = _Array((1, 16, 1, 128))
            v = _Array((1, 16, 1, 64))
            state = _Array((1, 1, 64, 128))
            result = layer_module.gated_delta_update(
                q, k, v, "a", "b", "A_log", "dt_bias", state
            )

        self.assertEqual(result, "minimlx-prefill")
        recurrent.compute_g.assert_called_once_with("A_log", "a", "dt_bias")
        core.sigmoid.assert_called_once_with("b")
        prefill.assert_called_once_with(q, k, v, "decay", "beta", state, None)
        stock_update.assert_not_called()

    def test_finds_native_mlx_lm_model_model_language_model_layers_layout(self):
        (
            module_name,
            layer_module,
            _,
            _,
            _,
            modules,
        ) = self._modules()
        gdn_module = types.ModuleType("minimlx_runtime.kernels.gdn")
        gdn_module.gated_delta_prefill = Mock()
        modules["minimlx_runtime.kernels.gdn"] = gdn_module

        layer_type = type("GatedDeltaNet", (), {})
        layer_type.__module__ = module_name
        model = SimpleNamespace(
            model=SimpleNamespace(
                language_model=SimpleNamespace(
                    layers=[SimpleNamespace(linear_attn=layer_type())]
                )
            )
        )
        overlay = Qwen35PerformanceOverlay(SimpleNamespace(model=model))

        with patch.dict(sys.modules, modules):
            overlay._install_gdn_prefill_kernel()

        self.assertTrue(callable(layer_module.gated_delta_update))
        self.assertNotEqual(layer_module.gated_delta_update.__name__, "Mock")

    def test_unsupported_mode_falls_back_to_mlx_lm(self):
        module_name, layer_module, stock_update, _, _, modules = self._modules()
        prefill = Mock()
        gdn_module = types.ModuleType("minimlx_runtime.kernels.gdn")
        gdn_module.gated_delta_prefill = prefill
        modules["minimlx_runtime.kernels.gdn"] = gdn_module

        with patch.dict(sys.modules, modules):
            self._overlay(module_name)._install_gdn_prefill_kernel()
            result = layer_module.gated_delta_update(
                "q", "k", "v", "a", "b", "A_log", "dt_bias",
                use_kernel=False,
            )

        self.assertEqual(result, "stock-update")
        stock_update.assert_called_once_with(
            "q", "k", "v", "a", "b", "A_log", "dt_bias", None, None,
            use_kernel=False,
            lower_bound=None,
            allow_neg_eigval=False,
        )
        prefill.assert_not_called()


if __name__ == "__main__":
    unittest.main()
