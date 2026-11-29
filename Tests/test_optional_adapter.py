import sys
import types
import unittest
from unittest.mock import patch

from minimlx_runtime.optional_adapter import run_optional_adapter


class OptionalAdapterTests(unittest.TestCase):
    def test_missing_optional_package_is_a_noop(self):
        self.assertEqual(
            run_optional_adapter(
                "minimlx_test_optional_package.adapter",
                "apply",
                object(),
            ),
            0,
        )

    def test_installed_adapter_return_value_is_normalized(self):
        module_name = "minimlx_test_optional_adapter"
        module = types.ModuleType(module_name)
        module.apply = lambda value, *, count: value + count
        with patch.dict(sys.modules, {module_name: module}):
            self.assertEqual(
                run_optional_adapter(module_name, "apply", 3, count=4), 7
            )

    def test_missing_dependency_inside_installed_adapter_is_not_suppressed(self):
        module_name = "minimlx_test_optional_adapter_broken"
        module = types.ModuleType(module_name)

        def apply():
            raise ModuleNotFoundError("missing runtime dependency", name="mlx_missing")

        module.apply = apply
        with patch.dict(sys.modules, {module_name: module}):
            with self.assertRaises(ModuleNotFoundError) as raised:
                run_optional_adapter(module_name, "apply")
        self.assertEqual(raised.exception.name, "mlx_missing")


if __name__ == "__main__":
    unittest.main()
