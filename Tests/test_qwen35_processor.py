import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast

from minimlx_runtime.adapters.qwen35_processor import load_qwen35_image_processor


def _tokenizer():
    vocab = {
        "[UNK]": 0,
        "<|image_pad|>": 1,
        "<|video_pad|>": 2,
        "<|vision_start|>": 3,
        "<|vision_end|>": 4,
        "<|im_start|>": 5,
        "<|im_end|>": 6,
        "describe": 7,
        "this": 8,
        "image": 9,
    }
    tokenizer = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()
    chat_template = (
        "{% for message in messages %}{{ '<|im_start|>' + message['role'] + '\\n' }}"
        "{% for content in message['content'] %}"
        "{% if content['type'] == 'text' %}{{ content['text'] }}"
        "{% elif content['type'] == 'image' %}"
        "{{ '<|vision_start|><|image_pad|><|vision_end|>' }}{% endif %}"
        "{% endfor %}{{ '<|im_end|>\\n' }}{% endfor %}"
        "{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}"
    )
    return PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        unk_token="[UNK]",
        image_token="<|image_pad|>",
        video_token="<|video_pad|>",
        vision_start_token="<|vision_start|>",
        vision_end_token="<|vision_end|>",
        chat_template=chat_template,
        additional_special_tokens=["<|im_start|>", "<|im_end|>"],
    )


class Qwen35ImageProcessorTests(unittest.TestCase):
    def test_image_processing_uses_checkpoint_geometry_without_video_stack(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            model_dir = Path(temp_dir)
            (model_dir / "preprocessor_config.json").write_text(
                json.dumps(
                    {
                        "size": {"shortest_edge": 4096, "longest_edge": 1048576},
                        "patch_size": 16,
                        "temporal_patch_size": 2,
                        "merge_size": 2,
                        "image_mean": [0.5, 0.5, 0.5],
                        "image_std": [0.5, 0.5, 0.5],
                        "do_normalize": True,
                        "do_rescale": True,
                    }
                )
            )
            tokenizer = _tokenizer()
            processor = load_qwen35_image_processor(model_dir, tokenizer)
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "describe this image"},
                        {"type": "image"},
                    ],
                }
            ]
            prompt = processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            output = processor(
                text=prompt,
                images=[Image.fromarray(np.zeros((64, 64, 3), dtype=np.uint8))],
                return_tensors="np",
            )

        grid = output["image_grid_thw"][0]
        image_tokens = int(np.sum(output["input_ids"] == tokenizer.image_token_id))
        self.assertEqual(output["pixel_values"].shape[-1], 3 * 2 * 16 * 16)
        self.assertEqual(
            image_tokens,
            int(np.prod(grid)) // (2**2),
        )
        self.assertEqual(output["input_ids"].shape, output["attention_mask"].shape)
        self.assertNotIn("video_grid_thw", output)


if __name__ == "__main__":
    unittest.main()
