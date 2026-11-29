import types
import unittest


class MLPProviderIndependenceTests(unittest.TestCase):
    def test_optimization_targets_only_classes_present_in_loaded_model(self):
        from minimlx_runtime.kernels.mlp import _qwen35_mlp_types

        class LoadedMLP:
            def __call__(self, value):
                return value

        mlp = LoadedMLP()
        mlp.gate_proj = object()
        mlp.up_proj = object()
        mlp.down_proj = object()
        model = types.SimpleNamespace(
            language_model=types.SimpleNamespace(
                model=types.SimpleNamespace(
                    layers=[types.SimpleNamespace(mlp=mlp)]
                )
            )
        )

        self.assertEqual(_qwen35_mlp_types(model), [LoadedMLP])

    def test_missing_mlp_layers_needs_no_provider_import(self):
        from minimlx_runtime.kernels.mlp import _qwen35_mlp_types
        self.assertEqual(_qwen35_mlp_types(object()), [])


if __name__ == "__main__":
    unittest.main()
