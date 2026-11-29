import unittest
import json
import sys
import types
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from minimlx_runtime.adapters.gemma4_unified import (
    Gemma4UnifiedAdapter,
    Gemma4UnifiedImageProcessor,
    _prepare_gemma4_request,
)
from minimlx_runtime.registry import CapabilityResolver, builtin_provider_registry
from minimlx_runtime.types import (
    ArtifactComponent,
    ComponentKind,
    ContentPart,
    InferenceRequest,
    InputMessage,
    ModelDescriptor,
    ModelTask,
    Modality,
    RuntimeEnvironment,
    SupportStatus,
)


class Gemma4UnifiedImageProcessorTests(unittest.TestCase):
    def setUp(self):
        self.processor = Gemma4UnifiedImageProcessor(
            {
                "image_token": None,
                "boi_token": None,
                "eoi_token": None,
                "vision_config": {
                    "patch_size": 16,
                    "pooling_kernel_size": 3,
                    "model_patch_size": 48,
                    "num_soft_tokens": 280,
                },
            },
            {
                "image_processor": {
                    "do_resize": True,
                    "do_rescale": True,
                    "rescale_factor": 1 / 255,
                    "max_soft_tokens": 280,
                    "model_patch_size": 48,
                    "patch_size": 16,
                    "pooling_kernel_size": 3,
                },
                "tokenizer_config": {
                    "image_token": "<|image|>",
                    "boi_token": "<|image>",
                    "eoi_token": "<image|>",
                },
            },
        )

    def test_uses_tokenizer_config_when_model_config_has_null_markers(self):
        prompt, media = self.processor(
            "Question: <|image|>", images=[np.zeros((224, 224, 3), dtype=np.uint8)]
        )

        self.assertEqual(prompt.count("<|image>"), 1)
        self.assertEqual(prompt.count("<|image|>"), 256)
        self.assertIn("<image|>", prompt)
        self.assertEqual(media["pixel_values"].shape, (1, 280, 6912))
        self.assertEqual(media["image_position_ids"].shape, (1, 280, 2))
        self.assertEqual(media["num_soft_tokens_per_image"], [256])

    def test_rejects_placeholder_image_count_mismatch(self):
        with self.assertRaisesRegex(ValueError, "do not match"):
            self.processor("Question without an image marker", images=[np.zeros((32, 32, 3))])

    def test_video_expands_one_marker_per_frame_and_emits_frame_positions(self):
        prompt, media = self.processor(
            "Summarize: <|video|>",
            images=[],
            videos=[(np.zeros((2, 224, 224, 3), dtype=np.uint8), 0.5)],
        )

        self.assertEqual(prompt.count("<|video|>"), 128)
        self.assertIn("00:00", prompt)
        self.assertIn("00:02", prompt)
        self.assertEqual(media["pixel_values"], None)
        self.assertEqual(media["pixel_values_videos"].shape, (2, 70, 6912))
        self.assertEqual(media["video_position_ids"].shape, (2, 70, 2))
        self.assertEqual(media["num_soft_tokens_per_frame"], [64])
        self.assertEqual(media["num_frames_per_video"], [2])


class Gemma4UnifiedProviderRouteTests(unittest.TestCase):
    def test_text_only_request_prepares_embeddings_without_media(self):
        class Tokenizer:
            def apply_chat_template(self, messages, **kwargs):
                self.template_options = kwargs
                return "hello"

            def encode(self, prompt, **kwargs):
                self.encoded = (prompt, kwargs)
                return [11, 12]

        class Processor:
            video_fps = 2.0
            video_num_frames = 32

            def __call__(self, prompt, *, images, videos):
                self.inputs = (prompt, images, videos)
                return prompt, {"pixel_values": None}

        tokenizer = Tokenizer()
        processor = Processor()
        embeddings = np.zeros((2, 4), dtype=np.float32)

        class Model:
            def embed_inputs(self, tokens, **kwargs):
                self.inputs = (tokens, kwargs)
                return embeddings

        model = Model()
        owner = SimpleNamespace(
            model=model,
            tokenizer=tokenizer,
            processor=processor,
            descriptor=SimpleNamespace(model_dir="/models/gemma4"),
        )
        mlx_core = types.ModuleType("mlx.core")
        mlx_core.array = lambda value: value
        mlx_core.eval = lambda *_values: None
        messages = [{"role": "user", "content": "hello"}]

        with patch.dict(sys.modules, {"mlx.core": mlx_core}):
            tokens, actual_embeddings, digest = _prepare_gemma4_request(
                owner, messages, [], None, None, None, {"enable_thinking": False}
            )

        self.assertEqual(tokens, [11, 12])
        self.assertIs(actual_embeddings, embeddings)
        self.assertEqual(model.inputs[0], [11, 12])
        self.assertEqual(model.inputs[1], {"pixel_values": None})
        self.assertEqual(processor.inputs[1:], ([], []))
        self.assertEqual(len(digest), 64)

    def test_text_image_and_video_default_to_one_mlx_lm_provider(self):
        descriptor = ModelDescriptor(
            model_dir="/models/gemma4-unified",
            model_type="gemma4_unified",
            architecture="Gemma4UnifiedForConditionalGeneration",
            tokenizer_family="gemma4",
            metadata={"has_vision": True},
            components=tuple(
                ArtifactComponent(kind.value, kind, kind.value)
                for kind in (
                    ComponentKind.TOKENIZER,
                    ComponentKind.TEXT_WEIGHTS,
                    ComponentKind.PROCESSOR,
                    ComponentKind.VISION_ENCODER,
                )
            ),
        )
        resolver = CapabilityResolver(builtin_provider_registry())
        expected_family = "gemma4-mlx-lm-vision"
        for modality in (Modality.TEXT, Modality.IMAGE, Modality.VIDEO):
            with self.subTest(modality=modality):
                part = (
                    ContentPart(Modality.TEXT, text="describe")
                    if modality is Modality.TEXT
                    else ContentPart(modality, uri="file:///tmp/input")
                )
                request = InferenceRequest(
                    ModelTask.GENERATION,
                    (InputMessage("user", (part,)),),
                )
                decision, plan = resolver.resolve(
                    descriptor,
                    request,
                    RuntimeEnvironment(
                        backends=frozenset({"mlx-lm"}),
                    ),
                )
                self.assertEqual(decision.status, SupportStatus.SUPPORTED)
                self.assertIsNotNone(plan)
                self.assertEqual(plan.family_adapter, expected_family)
                self.assertEqual(plan.backend_adapter, "gemma4-mlx-lm-vision-runtime")
                self.assertEqual(
                    set(plan.component_adapters.values()),
                    {
                        "gemma4-tokenizer-component",
                        "gemma4-text-weights-component",
                        "gemma4-processor-component",
                        "gemma4-vision-encoder-component",
                    },
                )

    def test_adapter_uses_current_mlx_lm_custom_loader_callback_contract(self):
        with TemporaryDirectory() as temporary_dir:
            root = Path(temporary_dir)
            (root / "config.json").write_text(
                json.dumps({"model_type": "gemma4_unified", "vision_config": {}})
            )
            (root / "processor_config.json").write_text(json.dumps({"image_processor": {}}))
            (root / "tokenizer_config.json").write_text(json.dumps({}))
            config = {
                "model_type": "gemma4_unified",
                "vision_config": {},
                "eos_token_id": [1],
            }
            loaded_model = object()
            loaded_tokenizer = object()
            loader = types.ModuleType("mlx_lm.utils")
            observed = {}

            def load_model(_root, **kwargs):
                observed["classes"] = kwargs["get_model_classes"](config=config)
                observed["lazy"] = kwargs["lazy"]
                observed["strict"] = kwargs["strict"]
                return loaded_model, config

            def load_tokenizer(_root, *, eos_token_ids):
                observed["eos_token_ids"] = eos_token_ids
                return loaded_tokenizer

            loader.load_model = load_model
            loader.load_tokenizer = load_tokenizer
            descriptor = ModelDescriptor(
                model_dir=str(root),
                model_type="gemma4_unified",
                architecture="Gemma4UnifiedForConditionalGeneration",
                tokenizer_family="gemma4",
                metadata={"has_vision": True, "total_weight_bytes": 1024},
            )
            expected_classes = (object, object)
            with (
                patch.dict(sys.modules, {"mlx_lm.utils": loader}),
                patch(
                    "minimlx_runtime.adapters.gemma4_unified._gemma4_model_classes",
                    return_value=expected_classes,
                ),
                patch(
                    "minimlx_runtime.api.memory.read_system_memory",
                    return_value=SimpleNamespace(
                        total_bytes=8 * 1024**3,
                        available_bytes=4 * 1024**3,
                    ),
                ),
                patch(
                    "minimlx_runtime.api.memory.memory_reserve_bytes",
                    return_value=1024,
                ),
            ):
                adapter = Gemma4UnifiedAdapter().load(descriptor)

        self.assertEqual(observed["classes"], expected_classes)
        self.assertFalse(observed["lazy"])
        self.assertTrue(observed["strict"])
        self.assertEqual(observed["eos_token_ids"], [1])
        self.assertIs(adapter.model, loaded_model)
        self.assertIs(adapter.tokenizer, loaded_tokenizer)


if __name__ == "__main__":
    unittest.main()
