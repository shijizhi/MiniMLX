import json
import os
import unittest
from tempfile import TemporaryDirectory
from unittest.mock import patch


class MuseGlimmerTests(unittest.TestCase):
    def test_image_video_and_dflash_greedy_parity(self):
        try:
            import mlx.core as mx
        except ImportError as exc:
            self.skipTest(str(exc))
        from dataclasses import asdict
        from pathlib import Path

        import mlx.nn as nn
        from mlx.utils import tree_flatten
        from PIL import Image
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import PreTrainedTokenizerFast

        from minimlx_runtime.dflash2_model import DFlash2DraftModel, DFlashConfig
        from minimlx_runtime.muse_glimmer.model import Model
        from minimlx_runtime.runtime import Runtime
        from minimlx_runtime.types import (
            Acceleration, ContentPart, InferenceRequest, InputMessage, ModelTask, Modality, VideoFrame,
        )

        mx.random.seed(15)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            config = {
                "model_type": "muse_glimmer",
                "architectures": ["MuseGlimmerForConditionalGeneration"],
                "text_config": {
                    "model_type": "muse_glimmer_text", "hidden_size": 64,
                    "intermediate_size": 128, "vocab_size": 64, "num_hidden_layers": 4,
                    "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 32,
                    "max_position_embeddings": 131072, "sliding_window": 8, "bos_token_id": 1, "eos_token_id": 63,
                },
                "vision_config": {
                    "patch_size": 2, "patch_temporal": 2, "merge_size": 2,
                    "hidden_size": 16, "intermediate_size": 32, "num_hidden_layers": 2,
                    "num_attention_heads": 2, "pos_emb_height": 2, "pos_emb_width": 2,
                    "use_ij_pos_encoding": True, "video_compression_ratio": 4,
                },
                "image_token_id": 2, "video_token_id": 3, "projector_hidden_size": 32,
            }
            model = Model(config)
            mx.save_safetensors(str(root / "model.safetensors"), dict(tree_flatten(model.parameters())))
            (root / "config.json").write_text(json.dumps(config))
            (root / "processor_config.json").write_text(json.dumps({
                "image_processor": {"max_image_tokens": 4},
                "video_processor": {"max_video_frame_tokens": 2},
            }))
            vocab = {"[UNK]": 0, "hello": 1, "<|patch|>": 2, "<|video|>": 3, **{f"word{i}": i for i in range(4, 64)}}
            raw = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
            raw.pre_tokenizer = Whitespace()
            tokenizer = PreTrainedTokenizerFast(
                tokenizer_object=raw, unk_token="[UNK]", additional_special_tokens=["<|patch|>", "<|video|>"]
            )
            tokenizer.add_tokens(["<|patch|>", "<|video|>"])
            tokenizer.chat_template = "{% if messages[0].content is string %}{{ messages[0].content }}{% else %}{% for part in messages[0].content %}{% if part.type == 'image' %}<|patch|>{% elif part.type == 'video' %}<|video|>{% else %}{{ part.text }}{% endif %}{% endfor %}{% endif %}"
            tokenizer.save_pretrained(root)
            image = root / "image.png"
            Image.new("RGB", (8, 12), "red").save(image)
            runtime = Runtime()
            runtime.load(root)
            picture = ContentPart(Modality.IMAGE, uri=image.as_uri())
            video = ContentPart(Modality.VIDEO, frames=(
                VideoFrame(timestamp_seconds=0.0, uri=image.as_uri()),
                VideoFrame(timestamp_seconds=0.5, uri=image.as_uri()),
            ))
            for media in ((picture,), (video,), (picture, video)):
                request = InferenceRequest(
                    ModelTask.GENERATION, (InputMessage("user", (ContentPart(Modality.TEXT, text="hello"), *media)),),
                    options={"max_tokens": 3},
                )
                result = runtime.infer(request)
                self.assertEqual(len(result.payload.generated_tokens), 3)
                request = InferenceRequest(request.task, request.messages, options=request.options, stream=True)
                self.assertGreaterEqual(len(list(runtime.infer_stream(request))), 2)
                self.assertEqual(runtime.execution_plan.family_adapter, "muse-glimmer-mlx-lm")

            draft_dir = root / "draft"
            draft_dir.mkdir()
            draft_config = DFlashConfig(
                hidden_size=64, num_hidden_layers=1, num_attention_heads=2,
                num_key_value_heads=1, head_dim=32, intermediate_size=128, vocab_size=64,
                rms_norm_eps=1e-5, rope_theta=500000, max_position_embeddings=131072,
                block_size=5, target_layer_ids=(1, 3), num_target_layers=4, mask_token_id=61,
                layer_types=("sliding_attention",), sliding_window=8, conv_kernel_size=2,
                conv_group_size=4, selector_rank=8, selector_top_k=4, is_causal=False,
            )
            draft = DFlash2DraftModel(draft_config)
            raw_config = asdict(draft_config)
            raw_config.update(architectures=["DFlash2DraftModel"], model_type="qwen3", dflash_config=asdict(draft_config))
            quantization = {"bits": 4, "group_size": 64, "mode": "affine"}
            nn.quantize(draft, **quantization, class_predicate=lambda path, _: path == "fc")
            raw_config["quantization"] = quantization
            (draft_dir / "config.json").write_text(json.dumps(raw_config))
            mx.save_safetensors(str(draft_dir / "model.safetensors"), dict(tree_flatten(draft.parameters())))
            prompt = "hello " * 21
            expected = runtime.generate(prompt, max_tokens=24, prefill_step_size=4).generated_tokens
            with patch.dict(os.environ, {"MINIMLX_DFLASH_DRAFT_MODEL": str(draft_dir)}):
                accelerated = Runtime()
                accelerated.load(root)
                actual = accelerated.generate(prompt, max_tokens=24, prefill_step_size=4).generated_tokens
            self.assertEqual(expected, actual)
            self.assertEqual(accelerated.execution_plan.accelerations, {Acceleration.DFLASH})
