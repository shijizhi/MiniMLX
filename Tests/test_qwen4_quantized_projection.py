import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch


def _load_module():
    mlx = types.ModuleType("mlx")
    mlx.__path__ = []
    core = types.ModuleType("mlx.core")
    nn = types.ModuleType("mlx.nn")

    class Module(dict):
        def __init__(self):
            super().__init__()

        def __setattr__(self, name, value):
            object.__setattr__(self, name, value)

    class QuantizedLinear(Module):
        def __init__(self, *, bits=4, group_size=64, mode="affine"):
            super().__init__()
            self.bits = bits
            self.group_size = group_size
            self.mode = mode
            class TensorRef:
                def __init__(self, shape):
                    self.shape = shape

                def __getitem__(self, item):
                    first = item[0] if isinstance(item, tuple) else item
                    if isinstance(first, slice):
                        start, stop, step = first.indices(self.shape[0])
                        rows = len(range(start, stop, step))
                    else:
                        rows = self.shape[0]
                    return TensorRef((rows, *self.shape[1:]))

            self.scales = TensorRef((2, 2))
            self.weight = TensorRef((2, 2))
            self.biases = None
            self.calls = []

        def __call__(self, x):
            self.calls.append(x)
            return "linear-result"

    nn.Module = Module
    nn.QuantizedLinear = QuantizedLinear
    mlx.core = core
    mlx.nn = nn

    module_name = "minimlx_runtime._test_qwen4_quantized_projection"
    module_path = (
        Path(__file__).parents[1]
        / "python/minimlx_runtime/qwen4_quantized_projection.py"
    )
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(
        sys.modules,
        {"mlx": mlx, "mlx.core": core, "mlx.nn": nn, module_name: module},
    ):
        spec.loader.exec_module(module)
    module._qwen4_affine4_verify = lambda *_args: None
    return module, QuantizedLinear


class Qwen4QuantizedProjectionTests(unittest.TestCase):
    def test_installs_only_on_the_three_legacy_compatibility_gates(self):
        module, linear_type = _load_module()
        gdn = types.SimpleNamespace(
            in_proj_a=linear_type(), in_proj_b=linear_type()
        )
        shared_gate = linear_type()
        layers = [
            types.SimpleNamespace(
                layer_type="linear_attention",
                linear_attn=gdn,
                mlp=types.SimpleNamespace(shared_expert_gate=shared_gate),
            ),
            types.SimpleNamespace(
                layer_type="full_attention",
                linear_attn=None,
                mlp=types.SimpleNamespace(shared_expert_gate=None),
            ),
        ]
        model = types.SimpleNamespace(layers=layers)

        self.assertEqual(module.install_qwen4_batch_invariant_projections(model), 3)
        self.assertIsInstance(gdn.in_proj_a, module.Qwen4BatchInvariantProjection)
        self.assertIsInstance(gdn.in_proj_b, module.Qwen4BatchInvariantProjection)
        self.assertIsInstance(
            layers[0].mlp.shared_expert_gate,
            module.Qwen4BatchInvariantProjection,
        )
        self.assertEqual(module.install_qwen4_batch_invariant_projections(model), 0)

    def test_wrapper_preserves_upstream_single_token_and_unsupported_paths(self):
        module, linear_type = _load_module()
        linear = linear_type()
        wrapped = module.Qwen4BatchInvariantProjection(linear)
        x = types.SimpleNamespace(ndim=3, shape=(1, 1, 8))

        self.assertEqual(wrapped(x), "linear-result")
        self.assertEqual(linear.calls, [x])
        self.assertEqual(wrapped.bits, 4)

    def test_multitoken_quantized_path_matches_gather_qmm_contract(self):
        module, linear_type = _load_module()

        class Array:
            def __init__(self, shape):
                self.shape = shape
                self.ndim = len(shape)
                self.squeeze_calls = 0

            def __getitem__(self, item):
                return self

            def squeeze(self, axis):
                self.squeeze_calls += 1
                return self

        x = Array((2, 3, 128))
        indices_seen = {}

        def gather_qmm(*args, **kwargs):
            indices_seen["args"] = args
            indices_seen["kwargs"] = kwargs
            return Array((2, 3, 1, 1, 8))

        module.mx.int32 = object()
        module.mx.zeros = lambda shape, dtype: Array(shape)
        module.mx.contiguous = lambda value: value
        module.mx.expand_dims = lambda value, _axes: value
        module.mx.gather_qmm = gather_qmm

        linear = linear_type()
        result = module._singleton_quantized_projection(linear, x)

        self.assertIsInstance(result, Array)
        self.assertEqual(result.squeeze_calls, 2)
        self.assertEqual(indices_seen["kwargs"]["rhs_indices"].shape, (2, 3, 1))
        self.assertEqual(
            {key: indices_seen["kwargs"][key] for key in (
                "transpose", "group_size", "bits", "mode", "sorted_indices"
            )},
            {
                "transpose": True,
                "group_size": 64,
                "bits": 4,
                "mode": "affine",
                "sorted_indices": False,
            },
        )
        self.assertEqual(linear.calls, [])

    def test_multitoken_path_falls_back_to_single_token_calls_without_gather_qmm(self):
        module, linear_type = _load_module()

        class Array:
            def __init__(self, shape):
                self.shape = shape
                self.ndim = len(shape)

            def __getitem__(self, item):
                start, stop, _step = item[1].indices(self.shape[1])
                return Array((self.shape[0], stop - start, self.shape[2]))

        class RecordingLinear(linear_type):
            def __call__(self, value):
                self.calls.append(value)
                return Array((value.shape[0], value.shape[1], 8))

        module.mx.contiguous = lambda value: value
        module.mx.concatenate = lambda values, axis: Array(
            (values[0].shape[0], sum(value.shape[axis] for value in values), 8)
        )
        linear = RecordingLinear()

        result = module._singleton_quantized_projection(linear, Array((2, 3, 128)))

        self.assertEqual(result.shape, (2, 3, 8))
        self.assertEqual([value.shape for value in linear.calls], [
            (2, 1, 128), (2, 1, 128), (2, 1, 128)
        ])

    def test_rejects_a_target_with_no_qwen4_gate_projections(self):
        module, _ = _load_module()
        with self.assertRaisesRegex(TypeError, "no compatible gate projections"):
            module.install_qwen4_batch_invariant_projections(
                types.SimpleNamespace(layers=[])
            )

    def test_wraps_merged_hyper_connection_rows_and_records_320_plus_4_split(self):
        module, linear_type = _load_module()
        down = linear_type()
        down.weight = type(down.weight)((324, 1280))
        down.scales = type(down.scales)((324, 320))
        down.biases = type(down.scales)((324, 320))
        up = linear_type()
        hyper = types.SimpleNamespace(
            lowrank=320,
            hc=4,
            input_mix_weight_down=down,
            input_mix_weight_up=up,
        )
        layer = types.SimpleNamespace(
            layer_type="full_attention",
            attn_hyper_connection=hyper,
            mlp_hyper_connection=None,
        )

        self.assertEqual(
            module.install_qwen4_batch_invariant_projections(
                types.SimpleNamespace(layers=[layer])
            ),
            2,
        )
        self.assertEqual(
            hyper.input_mix_weight_down.split_output_rows,
            (320, 4),
        )
        self.assertIsInstance(
            hyper.input_mix_weight_up,
            module.Qwen4BatchInvariantProjection,
        )

    def test_split_projection_uses_fast_path_for_down_and_rowwise_injection(self):
        module, linear_type = _load_module()
        linear = linear_type()
        linear.weight = type(linear.weight)((324, 1280))
        linear.scales = type(linear.scales)((324, 320))
        linear.biases = type(linear.scales)((324, 320))
        wrapper = module.Qwen4BatchInvariantProjection(
            linear, split_output_rows=(320, 4)
        )
        calls = []
        verifier = types.ModuleType("minimlx_runtime.qwen4_affine_verifier")

        def verify(view, _x):
            calls.append(view.weight.shape[0])
            return "optimized-down" if view.weight.shape[0] == 320 else None

        module._qwen4_affine4_verify = verify
        module._gather_quantized_rows = lambda *_args: "rowwise-injection"
        module.mx.concatenate = lambda values, axis: (tuple(values), axis)
        with patch.dict(sys.modules, {verifier.__name__: verifier}):
            result = wrapper(types.SimpleNamespace(ndim=3, shape=(1, 4, 10240)))

        self.assertEqual(calls, [320])
        self.assertEqual(
            result,
            (("optimized-down", "rowwise-injection"), -1),
        )


if __name__ == "__main__":
    unittest.main()
