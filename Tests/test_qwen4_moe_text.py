"""Small Qwen4-MoE target checks; no downloaded model is required."""
import unittest

from minimlx_runtime.adapters.mlx_lm_standard import StandardTextAdapter
from minimlx_runtime.types import ModelDescriptor


class Qwen4MoeTextRoutingTests(unittest.TestCase):
    def test_text_conversion_can_load_with_original_model_identity(self):
        descriptor = ModelDescriptor(
            model_dir='/models/qwen4', model_type='qwen4_moe',
            architecture='Qwen4MoeForConditionalGeneration', tokenizer_family='qwen',
            metadata={'has_vision': False},
        )
        self.assertTrue(StandardTextAdapter.can_load(descriptor))

    def test_multimodal_checkpoint_is_not_claimed_by_initial_text_route(self):
        descriptor = ModelDescriptor(
            model_dir='/models/qwen4', model_type='qwen4_moe',
            architecture='Qwen4MoeForConditionalGeneration', tokenizer_family='qwen',
            metadata={'has_vision': True},
        )
        self.assertFalse(StandardTextAdapter.can_load(descriptor))
