from __future__ import annotations

import importlib
import sys
import types
import unittest
from contextlib import contextmanager
from unittest.mock import patch


class _MLXLMGDN:
    conv1d = object()
    conv_kernel_size = 4
    conv_dim = key_dim = value_dim = 32
    head_k_dim = head_v_dim = 32
    num_k_heads = num_v_heads = 1
    in_proj_qkv = in_proj_z = norm = out_proj = object()

    def __call__(self, inputs, mask=None, cache=None):
        conv_input = mx.concatenate([conv_state, qkv], axis=1)
        nn.silu(self.conv1d(conv_input))
        out, state = gated_delta_update(q, k, v, a, b, A_log, dt_bias)
        cache[1] = state
        cache.advance(S)
        return out


class _MixedCacheGDN:
    conv1d = object()
    conv_kernel_size = 4
    conv_dim = key_dim = value_dim = 32
    head_k_dim = head_v_dim = 32
    num_k_heads = num_v_heads = 1
    in_proj_qkv = in_proj_z = norm = out_proj = object()

    def __call__(self, inputs, mask=None, cache=None):
        conv_input = mx.concatenate([conv_state, mixed_qkv], axis=1)
        cache.update_window(0, conv_input)
        nn.silu(self._causal_conv1d_decode(conv_input))
        self._normalize_qk(q, k)
        gated_delta_update(q, k, v, a, b, A_log, dt_bias)
        cache.advance(S)
        return out

    def _normalize_qk(self, q, k):
        return q, k


class GDNProviderDiscoveryTests(unittest.TestCase):
    @contextmanager
    def _load_installer(self):
        mlx = types.ModuleType("mlx")
        mlx.__path__ = []
        core = types.ModuleType("mlx.core")
        mlx.core = core
        key = "minimlx_runtime.kernels.gdn_decode"
        sys.modules.pop(key, None)
        with patch.dict(sys.modules, {"mlx": mlx, "mlx.core": core}):
            module = importlib.import_module(key)
            try:
                yield module
            finally:
                sys.modules.pop(key, None)

    @staticmethod
    def _prepare_backend(layer_class, suffix, *, cache_argument):
        owner_name = f"test_gdn_backend_{suffix}"
        layer_name = f"test_gdn_layer_{suffix}"
        owner = types.ModuleType(owner_name)
        layer_module = types.ModuleType(layer_name)

        if cache_argument:
            def update(*args, cache=None, cache_index=1):
                return None
        else:
            def update(*args, use_kernel=True, state_steps=None):
                return None

        update.__module__ = owner_name
        owner.gated_delta_update = update
        owner.compute_g = lambda *args: None
        owner._compute_g_beta = lambda *args: (None, None)
        if cache_argument:
            owner._qwen3_5_advance_left_padding_info = lambda *args: None
            owner._qwen3_5_advance_lengths_info = lambda *args: None
        layer_module.gated_delta_update = update
        layer_class.__module__ = layer_name
        sys.modules[owner_name] = owner
        sys.modules[layer_name] = layer_module
        return owner, layer_module

    def test_discovers_mlx_lm_recurrence_from_loaded_layer(self):
        with self._load_installer() as installer:
            owner, layer_module = self._prepare_backend(
                _MLXLMGDN, "mlx_lm", cache_argument=False
            )
            original = owner.gated_delta_update
            layer = _MLXLMGDN()
            model = types.SimpleNamespace(
                model=types.SimpleNamespace(
                    layers=[types.SimpleNamespace(linear_attn=layer)]
                )
            )
            with patch.dict(
                "os.environ", {"MINIMLX_GDN_DECODE_CUSTOM_RECURRENCE": "1"}
            ):
                self.assertTrue(installer.install_gdn_decode_custom_recurrence(model))
                self.assertIsNot(owner.gated_delta_update, original)
                self.assertIs(owner.gated_delta_update, layer_module.gated_delta_update)
                self.assertTrue(installer.install_gdn_decode_custom_recurrence(model))

    def test_discovers_mixed_cache_recurrence_without_provider_imports(self):
        with self._load_installer() as installer:
            owner, layer_module = self._prepare_backend(
                _MixedCacheGDN, "mixed_cache", cache_argument=True
            )
            original = owner.gated_delta_update
            layer = _MixedCacheGDN()
            model = types.SimpleNamespace(
                language_model=types.SimpleNamespace(
                    model=types.SimpleNamespace(
                        layers=[types.SimpleNamespace(linear_attn=layer)]
                    )
                )
            )
            with patch.dict(
                "os.environ", {"MINIMLX_GDN_DECODE_CUSTOM_RECURRENCE": "1"}
            ):
                self.assertTrue(installer.install_gdn_decode_custom_recurrence(model))
                self.assertIsNot(owner.gated_delta_update, original)
                self.assertIs(owner.gated_delta_update, layer_module.gated_delta_update)
                self.assertTrue(installer.install_gdn_decode_custom_recurrence(model))


if __name__ == "__main__":
    unittest.main()
