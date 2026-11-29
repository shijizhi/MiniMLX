from dataclasses import replace
import json
import sys
import tempfile
import types
from types import SimpleNamespace
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from minimlx_runtime.adapters.qwen25_vl import Qwen25VLAdapter
from minimlx_runtime.adapters.mlx_lm_standard import StandardTextAdapter
from minimlx_runtime.registry import CapabilityResolver, builtin_provider_registry
from minimlx_runtime.types import (
    ArtifactComponent,
    CapabilityProfile,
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


class Qwen25VLAdapterTests(unittest.TestCase):
    def _descriptor(self):
        return ModelDescriptor(
            model_dir="/models/qwen2.5-vl",
            model_type="qwen2_5_vl",
            architecture="Qwen2_5_VLForConditionalGeneration",
            tokenizer_family="qwen",
            metadata={
                "repository_id": "mlx-community/Qwen2.5-VL-7B-Instruct-4bit",
                "has_vision": True,
                "has_video": True,
                "total_weight_bytes": 8 * 1024**3,
            },
            support=CapabilityProfile(
                tasks=frozenset({ModelTask.GENERATION}),
                input_modalities=frozenset(
                    {Modality.TEXT, Modality.IMAGE, Modality.VIDEO}
                ),
                output_modalities=frozenset({Modality.TEXT}),
            ),
            components=(
                ArtifactComponent("config", ComponentKind.CONFIG, "config.json"),
                ArtifactComponent("tokenizer", ComponentKind.TOKENIZER, "tokenizer.json"),
                ArtifactComponent("processor", ComponentKind.PROCESSOR, "processor_config.json"),
                ArtifactComponent("weights", ComponentKind.TEXT_WEIGHTS, "model.safetensors"),
                ArtifactComponent("vision", ComponentKind.VISION_ENCODER, "vision_tower"),
            ),
        )

    def _image_request(self):
        return InferenceRequest(
            ModelTask.GENERATION,
            (
                InputMessage(
                    "user",
                    (
                        ContentPart(Modality.TEXT, text="Describe this image"),
                        ContentPart(Modality.IMAGE, uri="file:///tmp/sample.png"),
                    ),
                ),
            ),
        )

    def test_adapter_matches_qwen25_vl_config_not_repository_name(self):
        self.assertTrue(Qwen25VLAdapter.can_load(self._descriptor()))
        wrong = replace(self._descriptor(), model_type="qwen2_vl")
        self.assertFalse(Qwen25VLAdapter.can_load(wrong))

    def test_media_semantic_key_changes_with_pixels_or_grid(self):
        import numpy as np

        pixels = np.arange(12, dtype=np.uint8).reshape(2, 2, 3)
        grid = np.asarray([[1, 2, 2]], dtype=np.int32)
        key = Qwen25VLAdapter._semantic_key("image", (pixels,), grid)
        self.assertEqual(key, Qwen25VLAdapter._semantic_key("image", (pixels.copy(),), grid))
        self.assertNotEqual(
            key,
            Qwen25VLAdapter._semantic_key("image", (pixels + 1,), grid),
        )
        self.assertNotEqual(
            key,
            Qwen25VLAdapter._semantic_key("image", (pixels,), np.asarray([[1, 1, 4]])),
        )

    def test_image_value_uses_shared_transport_image_parser(self):
        image = Image.new("RGB", (2, 2), "white")
        with patch("minimlx_runtime.adapters.qwen25_vl.image_input", return_value=image) as parse:
            result = Qwen25VLAdapter._image_value(object())

        parse.assert_called_once()
        self.assertEqual(result.mode, "RGB")
        self.assertEqual(result.size, (2, 2))

    def test_template_messages_preserve_legacy_image_first_order(self):
        normalized = Qwen25VLAdapter._template_messages(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "before"},
                        {"type": "image"},
                        {"type": "text", "text": "after"},
                    ],
                }
            ],
            image_count=2,
        )
        self.assertEqual(
            normalized[0]["content"],
            [
                {"type": "image"},
                {"type": "image"},
                {"type": "text", "text": "before after"},
            ],
        )

    def test_video_template_preserves_marker_order_and_rejects_mixed_media(self):
        messages = Qwen25VLAdapter._video_template_messages(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "first"},
                        {"type": "video"},
                        {"type": "text", "text": "second"},
                    ],
                }
            ],
            video_count=1,
        )
        self.assertEqual(
            messages[0]["content"],
            [
                {"type": "text", "text": "first"},
                {"type": "video"},
                {"type": "text", "text": "second"},
            ],
        )
        with self.assertRaisesRegex(NotImplementedError, "mixed image/video"):
            Qwen25VLAdapter._video_template_messages(
                [{"role": "user", "content": [{"type": "image"}, {"type": "video"}]}],
                video_count=1,
            )

    def test_mixed_template_preserves_image_video_and_text_order(self):
        normalized = Qwen25VLAdapter._mixed_template_messages(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "before"},
                        {"type": "image"},
                        {"type": "text", "text": "between"},
                        {"type": "video"},
                        {"type": "text", "text": "after"},
                    ],
                }
            ],
            image_count=1,
            video_count=1,
        )
        self.assertEqual(
            normalized[0]["content"],
            [
                {"type": "text", "text": "before"},
                {"type": "image"},
                {"type": "text", "text": "between"},
                {"type": "video"},
                {"type": "text", "text": "after"},
            ],
        )

    def test_mixed_template_rejects_missing_media_markers(self):
        with self.assertRaisesRegex(ValueError, "markers do not match"):
            Qwen25VLAdapter._mixed_template_messages(
                [{"role": "user", "content": "an attached image and clip"}],
                image_count=1,
                video_count=1,
            )

    def test_mixed_placeholder_expansion_uses_each_media_grid_in_order(self):
        expanded = Qwen25VLAdapter._expand_mixed_placeholders(
            "A<|image_pad|>B<|video_pad|>C<|image_pad|>",
            "<|image_pad|>",
            "<|video_pad|>",
            [(1, 4, 4), (1, 2, 4)],
            [(2, 2, 4)],
            merge_size=2,
        )
        self.assertEqual(
            expanded,
            "A" + "<|image_pad|>" * 4
            + "B" + "<|video_pad|>" * 4
            + "C" + "<|image_pad|>" * 2,
        )

    def test_mixed_placeholder_expansion_rejects_grid_count_mismatch(self):
        with self.assertRaisesRegex(ValueError, "do not match"):
            Qwen25VLAdapter._expand_mixed_placeholders(
                "<|image_pad|><|video_pad|>",
                "<|image_pad|>",
                "<|video_pad|>",
                [(1, 2, 2)],
                [],
                merge_size=2,
            )

    def test_mixed_prepare_injects_each_feature_span_into_target_embeddings(self):
        class Processor:
            image_token = "<|image_pad|>"
            video_token = "<|video_pad|>"
            image_token_id = 11
            video_token_id = 12

            def apply_chat_template(self, *_args, **_kwargs):
                return (
                    "A<|vision_start|><|image_pad|><|vision_end|>"
                    "B<|vision_start|><|video_pad|><|vision_end|>"
                )

        class ImageProcessor:
            def __call__(self, **_kwargs):
                return {
                    "pixel_values": np.zeros((1, 4), dtype=np.float32),
                    "image_grid_thw": np.asarray([[1, 2, 2]], dtype=np.int32),
                }

        class Tokenizer:
            _tokens = {
                "<|vision_start|>": 10,
                "<|image_pad|>": 11,
                "<|video_pad|>": 12,
                "<|vision_end|>": 13,
            }

            def encode(self, text, add_special_tokens=False):
                import re

                parts = re.split(r"(<\|[^|]+\|>)", text)
                tokens = []
                for part in parts:
                    if not part:
                        continue
                    if part in self._tokens:
                        tokens.append(self._tokens[part])
                    else:
                        tokens.extend(ord(char) for char in part)
                return tokens

        class FakeVisionTower:
            def __call__(self, _pixels, grids):
                rows = sum(int(np.prod(grid)) // 4 for grid in np.asarray(grids))
                return np.ones((rows, 2), dtype=np.float32)

        class LanguageModel:
            def embed_tokens(self, token_ids):
                return np.zeros((len(token_ids), 2), dtype=np.float32)

        fake_mlx = types.ModuleType("mlx")
        fake_core = types.ModuleType("mlx.core")
        fake_core.int32 = np.int32
        fake_core.array = np.asarray
        fake_core.concatenate = np.concatenate
        fake_mlx.core = fake_core

        adapter = Qwen25VLAdapter()
        adapter.processor = Processor()
        adapter.processor.image_processor = ImageProcessor()
        adapter.tokenizer = Tokenizer()
        adapter.vision_tower = FakeVisionTower()
        adapter.model = SimpleNamespace(
            model=SimpleNamespace(language_model=LanguageModel())
        )

        with tempfile.TemporaryDirectory() as temp:
            adapter.descriptor = SimpleNamespace(model_dir=temp)
            Path(temp, "config.json").write_text(
                json.dumps(
                    {
                        "vision_start_token_id": 10,
                        "vision_config": {
                            "patch_size": 14,
                            "temporal_patch_size": 2,
                            "spatial_merge_size": 2,
                        },
                    }
                )
            )
            with (
                patch.dict(
                    sys.modules,
                    {
                        "mlx": fake_mlx,
                        "mlx.core": fake_core,
                    },
                ),
                patch("minimlx_runtime.adapters.qwen25_vl.video_input", return_value=("clip", None, None)),
                patch("minimlx_runtime.adapters.qwen25_vl.decode_video_frames", return_value=([], None)),
                patch(
                    "minimlx_runtime.adapters.qwen35_video_processor.patchify_video_frames",
                    return_value=(np.zeros((2, 4), dtype=np.float32), np.asarray([[2, 2, 2]])),
                ),
                patch.object(Qwen25VLAdapter, "_image_value", return_value=Image.new("RGB", (2, 2))),
            ):
                result = adapter._prepare_mixed_multimodal(
                    [{"role": "user", "content": [{"type": "image"}, {"type": "video"}]}],
                    [object()],
                    [object()],
                    None,
                )

        prompt_tokens, embeddings, positions, deltas, semantic_key = result
        self.assertEqual(embeddings.shape, (len(prompt_tokens), 2))
        self.assertEqual(int(np.count_nonzero(embeddings[:, 0])), 3)
        self.assertEqual(positions.shape, (3, 1, len(prompt_tokens)))
        self.assertEqual(deltas.shape, (1, 1))
        self.assertTrue(semantic_key)

    def test_generation_input_dispatch_selects_joint_mixed_media_path(self):
        adapter = Qwen25VLAdapter()
        prepared = ([1, 2], np.zeros((2, 2)), np.zeros((3, 1, 2)), np.zeros((1, 1)), "key")
        with (
            patch.object(adapter, "_prepare_mixed_multimodal", return_value=prepared) as mixed,
            patch.object(adapter, "_prepare_multimodal", side_effect=AssertionError("image-only path selected")),
            patch.object(adapter, "_prepare_video_multimodal", side_effect=AssertionError("video-only path selected")),
        ):
            result = adapter._prepare_generation_inputs(
                [{"role": "user", "content": [{"type": "image"}, {"type": "video"}]}],
                [object()],
                [object()],
                None,
                None,
                None,
            )
        mixed.assert_called_once()
        self.assertEqual(result[0], prepared[0])
        self.assertEqual(result[-1], prepared[-1])

    def test_video_placeholders_expand_independently_by_grid(self):
        expanded = Qwen25VLAdapter._expand_video_placeholders(
            "A<|video_pad|>B<|video_pad|>C",
            "<|video_pad|>",
            [(2, 4, 6), (1, 2, 4)],
            merge_size=2,
        )
        self.assertEqual(
            expanded,
            "A" + "<|video_pad|>" * 12 + "B" + "<|video_pad|>" * 2 + "C",
        )

    def test_video_placeholder_expansion_rejects_marker_grid_mismatch(self):
        with self.assertRaisesRegex(ValueError, "markers do not match"):
            Qwen25VLAdapter._expand_video_placeholders(
                "<|video_pad|>", "<|video_pad|>", [], merge_size=2
            )

    def test_standard_adapter_forwards_explicit_upstream_model_alias(self):
        model, tokenizer = object(), object()
        load = Mock(return_value=(model, tokenizer))
        with patch.dict(sys.modules, {"mlx_lm": SimpleNamespace(load=load)}):
            adapter = StandardTextAdapter().load(
                self._descriptor(), model_config={"model_type": "qwen2_vl"}
            )
        self.assertIs(adapter.model, model)
        self.assertIs(adapter.tokenizer, tokenizer)
        self.assertEqual(load.call_args.args[0], "/models/qwen2.5-vl")
        self.assertEqual(load.call_args.kwargs["model_config"], {"model_type": "qwen2_vl"})

    def test_mlx_lm_route_is_default_even_when_mlx_vlm_is_installed(self):
        resolver = CapabilityResolver(builtin_provider_registry())
        decision, plan = resolver.resolve(
            self._descriptor(),
            self._image_request(),
            RuntimeEnvironment(backends=frozenset({"mlx-lm", "mlx-vlm"})),
        )
        self.assertEqual(decision.status, SupportStatus.SUPPORTED)
        self.assertEqual(plan.backend_adapter, "qwen25-mlx-lm-runtime")

    def test_same_mlx_lm_provider_owns_text_image_and_video_requests(self):
        resolver = CapabilityResolver(builtin_provider_registry())
        text_request = InferenceRequest(
            ModelTask.GENERATION,
            (InputMessage("user", (ContentPart(Modality.TEXT, text="hello"),)),),
        )
        video_request = InferenceRequest(
            ModelTask.GENERATION,
            (
                InputMessage(
                    "user",
                    (ContentPart(Modality.VIDEO, uri="file:///fixture.mp4"),),
                ),
            ),
        )
        installed = RuntimeEnvironment(backends=frozenset({"mlx-lm", "mlx-vlm"}))
        image_decision, image_plan = resolver.resolve(
            self._descriptor(),
            self._image_request(),
            installed,
        )
        text_decision, text_plan = resolver.resolve(
            self._descriptor(),
            text_request,
            installed,
        )
        video_decision, video_plan = resolver.resolve(
            self._descriptor(),
            video_request,
            installed,
        )
        self.assertEqual(image_decision.status, SupportStatus.SUPPORTED)
        self.assertEqual(text_decision.status, SupportStatus.SUPPORTED)
        self.assertEqual(video_decision.status, SupportStatus.SUPPORTED)
        self.assertEqual(image_plan.family_adapter, "qwen25-mlx-lm-vision")
        self.assertEqual(text_plan.family_adapter, image_plan.family_adapter)
        self.assertEqual(video_plan.family_adapter, image_plan.family_adapter)
        self.assertEqual(text_plan.backend_adapter, image_plan.backend_adapter)
        self.assertEqual(video_plan.backend_adapter, image_plan.backend_adapter)

    def test_mlx_lm_route_works_without_mlx_vlm_dependency_or_feature_flag(self):
        resolver = CapabilityResolver(builtin_provider_registry())
        decision, plan = resolver.resolve(
            self._descriptor(),
            self._image_request(),
            RuntimeEnvironment(backends=frozenset({"mlx-lm"})),
        )
        self.assertEqual(decision.status, SupportStatus.SUPPORTED)
        self.assertEqual(plan.backend_adapter, "qwen25-mlx-lm-runtime")
        self.assertEqual(plan.family_adapter, "qwen25-mlx-lm-vision")

    def test_default_route_accepts_video_modality(self):
        request = InferenceRequest(
            ModelTask.GENERATION,
            (
                InputMessage(
                    "user",
                    (
                        ContentPart(Modality.TEXT, text="Summarize this clip"),
                        ContentPart(Modality.VIDEO, uri="file:///tmp/clip.mp4"),
                    ),
                ),
            ),
        )
        decision, plan = CapabilityResolver(builtin_provider_registry()).resolve(
            self._descriptor(),
            request,
            RuntimeEnvironment(backends=frozenset({"mlx-lm"})),
        )
        self.assertEqual(decision.status, SupportStatus.SUPPORTED)
        self.assertEqual(plan.backend_adapter, "qwen25-mlx-lm-runtime")

    def test_default_route_accepts_multimodal_streaming(self):
        request = replace(self._image_request(), stream=True)
        decision, plan = CapabilityResolver(builtin_provider_registry()).resolve(
            self._descriptor(),
            request,
            RuntimeEnvironment(backends=frozenset({"mlx-lm"})),
        )
        self.assertEqual(decision.status, SupportStatus.SUPPORTED)
        self.assertEqual(plan.backend_adapter, "qwen25-mlx-lm-runtime")

    def test_multimodal_stream_uses_mlx_lm_embeddings_and_clears_mrope(self):
        from types import SimpleNamespace

        class PositionSentinel:
            def __getitem__(self, _key):
                return self

        adapter = Qwen25VLAdapter()
        adapter.model = object()
        adapter.tokenizer = object()
        adapter.descriptor = self._descriptor()
        positions = PositionSentinel()
        adapter._prepare_generation_inputs = lambda *_args: (
            [10, 11], "media-embeddings", positions, "rope-delta", "semantic-key"
        )
        adapter._prefix_generation_state = lambda _session, tokens, embeddings, _key: (
            tokens, embeddings, None, None
        )
        target = Mock()
        adapter._position_target = target
        calls = []

        def stream_generate(model, tokenizer, prompt, **kwargs):
            calls.append((model, tokenizer, prompt, kwargs))
            yield SimpleNamespace(text="A", token=12)
            yield SimpleNamespace(text="B", token=13)

        with patch.dict(
            sys.modules,
            {"mlx_lm": SimpleNamespace(stream_generate=stream_generate)},
        ):
            chunks = list(adapter.stream_multimodal([], [object()], max_tokens=2))

        self.assertEqual(
            chunks,
            [
                {"text": "A", "token_ids": [12]},
                {"text": "B", "token_ids": [13]},
            ],
        )
        target.set_multimodal_positions.assert_called_once_with(
            positions, "rope-delta"
        )
        target.clear_multimodal_positions.assert_called_once_with()
        self.assertEqual(calls[0][2], [10, 11])
        self.assertEqual(calls[0][3]["input_embeddings"], "media-embeddings")

    def test_multimodal_prefix_cache_slices_embeddings_and_mrope_positions(self):
        from types import SimpleNamespace

        class Positions:
            def __getitem__(self, key):
                return ("positions-suffix", key)

        adapter = Qwen25VLAdapter()
        adapter.model = object()
        adapter.tokenizer = object()
        adapter.descriptor = self._descriptor()
        adapter._prepare_generation_inputs = lambda *_args: (
            [10, 11, 12],
            "all-embeddings",
            Positions(),
            "rope-delta",
            "semantic-key",
        )
        cache = object()
        callback = object()
        adapter._prefix_generation_state = lambda _session, *_args: (
            [12], "suffix-embedding", cache, callback
        )
        target = Mock()
        adapter._position_target = target
        calls = []

        def stream_generate(model, tokenizer, prompt, **kwargs):
            calls.append((model, tokenizer, prompt, kwargs))
            yield SimpleNamespace(text="x", token=42, prompt_tps=1.0, generation_tps=1.0)

        with patch.dict(
            sys.modules,
            {"mlx_lm": SimpleNamespace(stream_generate=stream_generate)},
        ):
            list(adapter.stream_multimodal([], [object()], session_id="session-1"))

        target.set_multimodal_positions.assert_called_once_with(
            ("positions-suffix", (Ellipsis, slice(2, None))), "rope-delta"
        )
        self.assertEqual(calls[0][2], [12])
        self.assertEqual(calls[0][3]["input_embeddings"], "suffix-embedding")
        self.assertIs(calls[0][3]["prompt_cache"], cache)
        self.assertIs(calls[0][3]["prompt_progress_callback"], callback)

if __name__ == "__main__":
    unittest.main()
