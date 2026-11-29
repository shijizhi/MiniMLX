import unittest
from types import SimpleNamespace

from minimlx_runtime.qwen35_mtp_target import Qwen35MLXMTPTarget


class Qwen35MLXMTPTargetTests(unittest.TestCase):
    def test_cache_factory_uses_outer_mlx_lm_model(self):
        cache = [object()]

        class InnerTextModel:
            # MLX-LM's Qwen3_5TextModel intentionally does not define
            # make_cache(); the public Qwen3.5 Model owns that factory.
            pass

        class OuterModel:
            def __init__(self):
                self.model = SimpleNamespace(language_model=InnerTextModel())
                self.args = SimpleNamespace(text=object())
                self.lm_head = object()

            def make_cache(self):
                return cache

        target = Qwen35MLXMTPTarget(OuterModel())

        self.assertIs(target.make_cache(), cache)


if __name__ == "__main__":
    unittest.main()
