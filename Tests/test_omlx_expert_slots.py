import unittest

from minimlx_runtime.omlx_expert_slots import _is_offloaded_switch_glu, _use_legacy_prefill


class ExpertSlotsTests(unittest.TestCase):
    def test_paged_layer_detection_does_not_require_provider_import(self):
        class OffloadedSwitchGLU:
            layer_id = 3
            activation = object()
            gate_proj = object()
            up_proj = object()
            down_proj = object()

        self.assertTrue(_is_offloaded_switch_glu(OffloadedSwitchGLU()))
        self.assertFalse(_is_offloaded_switch_glu(object()))

    def test_large_prefill_preserves_stable_expert_path(self):
        self.assertTrue(_use_legacy_prefill((1, 128, 2560)))
        self.assertFalse(_use_legacy_prefill((1, 8, 2560)))
        self.assertFalse(_use_legacy_prefill((1, 1, 2560)))


if __name__ == "__main__":
    unittest.main()
