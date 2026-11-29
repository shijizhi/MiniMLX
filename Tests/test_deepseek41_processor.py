from __future__ import annotations

import unittest

import numpy as np
from PIL import Image

from minimlx_runtime.deepseek41_processor import (
    IMAGE_PLACEHOLDER,
    DeepSeek41Processor,
)


class _Tokenizer:
    unk_token_id = 0

    def apply_chat_template(self, messages, **_kwargs):
        return "|".join(message["content"] for message in messages)

    def encode(self, _text, add_special_tokens=False):
        return [11, 999, 12]

    def convert_tokens_to_ids(self, token):
        return 999 if token == IMAGE_PLACEHOLDER else 0


class DeepSeek41ProcessorTests(unittest.TestCase):
    def test_chat_template_inserts_checkpoint_image_placeholder_in_order(self):
        processor = DeepSeek41Processor(_Tokenizer(), {})
        prompt = processor.apply_chat_template(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "What is this?"},
                        {"type": "image_url", "image_url": {"url": "file:///tmp/image.png"}},
                    ],
                }
            ],
            tokenize=False,
            add_generation_prompt=True,
        )

        self.assertEqual(prompt, f"What is this?{IMAGE_PLACEHOLDER}")

    def test_numpy_processor_contract_emits_image_sentinels_and_metadata(self):
        processor = DeepSeek41Processor(
            _Tokenizer(),
            {
                "vision_patch_size": 14,
                "vision_downsample_ratio": 1,
                "vision_max_n_token": 384,
                "vision_min_pixels": 1,
                "vision_max_wh_ratio": 8,
            },
        )
        result = processor(
            "describe image",
            images=[Image.new("RGB", (28, 28), color=(127, 127, 127))],
            return_tensors="np",
        )

        self.assertEqual(result["input_ids"].ndim, 2)
        self.assertEqual(result["input_ids"].shape[0], 1)
        self.assertEqual(result["pixel_values"].shape, (4, 3, 14, 14))
        self.assertEqual(result["image_grid_hw"].tolist(), [[2, 2]])
        self.assertEqual(result["image_sample_indices"].tolist(), [0])
        self.assertEqual(result["image_offsets"].tolist(), [1])
        self.assertEqual(
            result["image_type_offsets"].tolist(),
            [0, result["image_types"].shape[0]],
        )
        self.assertEqual(result["image_permutations"].shape[0], 4)
        self.assertTrue(np.all(result["input_ids"] >= 0))


if __name__ == "__main__":
    unittest.main()
