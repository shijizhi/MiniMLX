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
    core.bfloat16 = "bf16"
    core.float16 = "fp16"
    core.gpu = "gpu"
    core.metal = types.SimpleNamespace(is_available=lambda: True)
    core.default_device = lambda: "gpu"
    core.contiguous = lambda value: value

    captured = {}

    def metal_kernel(**kwargs):
        captured.update(kwargs)

        def run(**call):
            captured["call"] = call
            return ["kernel-output"]

        return run

    core.fast = types.SimpleNamespace(metal_kernel=metal_kernel)
    mlx.core = core
    module_name = "minimlx_runtime._test_qwen4_affine_verifier"
    module_path = (
        Path(__file__).parents[1]
        / "python/minimlx_runtime/qwen4_affine_verifier.py"
    )
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {"mlx": mlx, "mlx.core": core, module_name: module}):
        spec.loader.exec_module(module)
    return module, captured, core


class Qwen4AffineVerifierTests(unittest.TestCase):
    def test_dispatches_supported_qwen4_shape_to_metal_kernel(self):
        module, captured, core = _load_module()

        class Tensor:
            def __init__(self, shape, dtype="bf16"):
                self.shape = shape
                self.dtype = dtype
                self.ndim = len(shape)

        linear = types.SimpleNamespace(
            bits=4,
            group_size=32,
            mode="affine",
            weight=Tensor((320, 1280)),
            scales=Tensor((320, 320)),
            biases=Tensor((320, 320)),
        )
        x = Tensor((1, 128, 10240))

        self.assertTrue(module.supports_qwen4_affine4_verifier(linear, x))
        self.assertEqual(module.qwen4_affine4_verify(linear, x), "kernel-output")
        self.assertEqual(captured["input_names"], ["x", "w", "scales", "biases"])
        self.assertIn("constant constexpr int GS = 32;", captured["header"])
        self.assertEqual(captured["call"]["grid"], (32, 80, 64))
        self.assertEqual(captured["call"]["threadgroup"], (32, 2, 1))
        self.assertEqual(
            captured["call"]["output_shapes"], [(1, 128, 320)]
        )
        self.assertIs(core.gpu, "gpu")

    def test_rejects_merged_324_row_projection_and_other_formats(self):
        module, _captured, _core = _load_module()

        class Tensor:
            def __init__(self, shape, dtype="bf16"):
                self.shape = shape
                self.dtype = dtype
                self.ndim = len(shape)

        def linear(rows=320, bits=4, group_size=32, mode="affine"):
            return types.SimpleNamespace(
                bits=bits,
                group_size=group_size,
                mode=mode,
                weight=Tensor((rows, 1280)),
                scales=Tensor((rows, 320)),
                biases=Tensor((rows, 320)),
            )

        x = Tensor((1, 128, 10240))
        group_64 = linear(group_size=64)
        group_64.scales = Tensor((320, 160))
        group_64.biases = Tensor((320, 160))
        self.assertTrue(module.supports_qwen4_affine4_verifier(group_64, x))
        for candidate in (
            linear(rows=324),
            linear(bits=8),
            linear(mode="mxfp4"),
        ):
            self.assertFalse(module.supports_qwen4_affine4_verifier(candidate, x))
            self.assertIsNone(module.qwen4_affine4_verify(candidate, x))

    def test_requires_input_width_and_quantization_dtype_to_match(self):
        module, _captured, core = _load_module()

        class Tensor:
            def __init__(self, shape, dtype="bf16"):
                self.shape = shape
                self.dtype = dtype
                self.ndim = len(shape)

        linear = types.SimpleNamespace(
            bits=4,
            group_size=32,
            mode="affine",
            weight=Tensor((320, 1280)),
            scales=Tensor((320, 320)),
            biases=Tensor((320, 320)),
        )
        self.assertFalse(
            module.supports_qwen4_affine4_verifier(
                linear, Tensor((1, 128, 10239))
            )
        )
        self.assertFalse(
            module.supports_qwen4_affine4_verifier(
                linear, Tensor((1, 128, 10240), dtype="fp16")
            )
        )
        core.default_device = lambda: "cpu"
        self.assertFalse(
            module.supports_qwen4_affine4_verifier(
                linear, Tensor((1, 128, 10240))
            )
        )


if __name__ == "__main__":
    unittest.main()
