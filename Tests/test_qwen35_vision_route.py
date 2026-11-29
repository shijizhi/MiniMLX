import unittest
import os
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from minimlx_runtime.adapters.qwen35_vision_backend import PreparedVisionInputs, Qwen35VisionBackend
from minimlx_runtime.adapters.qwen35 import Qwen35Adapter
from minimlx_runtime.registry import CapabilityResolver, builtin_provider_registry
from minimlx_runtime.types import (
    ArtifactComponent,
    Acceleration,
    CapabilityProfile,
    ComponentKind,
    ContentPart,
    InferenceRequest,
    InputMessage,
    ModelDescriptor,
    ModelTask,
    Modality,
    ExecutionPlan,
    RuntimeEnvironment,
    SupportStatus,
)


class Qwen35VisionRouteTests(unittest.TestCase):
    def test_mlx_lm_vision_route_installs_vision_cache_with_overlay(self):
        adapter = Qwen35Adapter()
        adapter.model = object()
        adapter._optimization_active = True
        from minimlx_runtime.adapters.qwen35_overlay import Qwen35PerformanceOverlay
        from minimlx_runtime.vision_feature_cache import VisionFeatureCache

        overlay = Qwen35PerformanceOverlay(adapter)
        adapter._optimization_overlay = overlay

        with patch.object(
            Qwen35PerformanceOverlay, "_install_gdn_decode_conv_silu"
        ) as install_kernel:
            adapter._enable_minimlx_vision_path()

        install_kernel.assert_called_once_with(adapter.model)
        self.assertIsInstance(adapter._vision_feature_cache, VisionFeatureCache)
        self.assertIs(adapter._vision_feature_cache, overlay._vision_feature_cache)
        adapter._vision_feature_cache.get(["same-image"])
        adapter._vision_feature_cache.put(["same-image"], object())
        self.assertEqual(
            overlay.vision_feature_cache_metrics(),
            {"hits": 0, "misses": 1, "stores": 1, "entries": 1},
        )
        self.assertTrue(adapter._minimlx_vision_active)
        self.assertTrue(adapter._multimodal_enabled)

    def test_mlx_lm_vision_route_without_overlay_stays_available(self):
        adapter = Qwen35Adapter()
        adapter._optimization_active = False

        adapter._enable_minimlx_vision_path()

        self.assertTrue(adapter._minimlx_vision_active)
        self.assertTrue(adapter._multimodal_enabled)

    def test_mtp_vision_route_can_configure_the_shared_overlay(self):
        adapter = Qwen35Adapter()
        adapter.model = object()
        plan = ExecutionPlan(
            phase="generation",
            accelerations=frozenset({Acceleration.MTP}),
            optimization_providers=("qwen35-performance-overlay",),
        )
        adapter._configure_optimization_overlay(plan)
        adapter._enable_minimlx_vision_path()

        self.assertTrue(adapter._optimization_active)
        self.assertIsNotNone(adapter._vision_feature_cache)

    def _descriptor(self):
        return ModelDescriptor(
            model_dir="/models/qwen35-vl",
            model_type="qwen3_5",
            architecture="Qwen3_5ForConditionalGeneration",
            tokenizer_family="qwen",
            metadata={
                "has_vision": True,
                "has_video": True,
                "hidden_size": 2560,
                "vocab_size": 152064,
            },
            support=CapabilityProfile(
                tasks=frozenset({ModelTask.GENERATION}),
                input_modalities=frozenset(
                    {Modality.TEXT, Modality.IMAGE, Modality.VIDEO}
                ),
                output_modalities=frozenset({Modality.TEXT}),
            ),
            components=(
                ArtifactComponent("tokenizer", ComponentKind.TOKENIZER, "tokenizer.json"),
                ArtifactComponent("weights", ComponentKind.TEXT_WEIGHTS, "model.safetensors"),
                ArtifactComponent("processor", ComponentKind.PROCESSOR, "processor_config.json"),
                ArtifactComponent("vision", ComponentKind.VISION_ENCODER, "vision_tower"),
            ),
        )

    def _request(self, modality):
        return InferenceRequest(
            ModelTask.GENERATION,
            (InputMessage("user", (ContentPart(modality, uri="file:///tmp/media"),)),),
        )

    def test_default_vision_route_uses_mlx_lm_without_vlm(self):
        decision, plan = CapabilityResolver(builtin_provider_registry()).resolve(
            self._descriptor(),
            self._request(Modality.IMAGE),
            RuntimeEnvironment(backends=frozenset({"mlx-lm"})),
        )
        self.assertEqual(decision.status, SupportStatus.SUPPORTED)
        self.assertEqual(plan.backend_adapter, "qwen35-minimlx-vision-runtime")
        self.assertEqual(plan.family_adapter, "qwen35-minimlx-vision")
        self.assertIn("qwen35-performance-overlay", plan.optimization_providers)

    def test_image_and_video_route_through_mlx_lm_without_vlm_dependency(self):
        resolver = CapabilityResolver(builtin_provider_registry())
        environment = RuntimeEnvironment(backends=frozenset({"mlx-lm"}))
        for modality in (Modality.IMAGE, Modality.VIDEO):
            with self.subTest(modality=modality):
                decision, plan = resolver.resolve(
                    self._descriptor(), self._request(modality), environment
                )
                self.assertEqual(decision.status, SupportStatus.SUPPORTED)
                self.assertEqual(plan.family_adapter, "qwen35-minimlx-vision")
                self.assertEqual(plan.backend_adapter, "qwen35-minimlx-vision-runtime")
                self.assertEqual(plan.baseline_provider, "qwen35-mlx-lm")

    def test_default_media_route_does_not_advertise_dflash(self):
        decision, _ = CapabilityResolver(builtin_provider_registry()).resolve(
            self._descriptor(),
            InferenceRequest(
                ModelTask.GENERATION,
                (InputMessage("user", (ContentPart(Modality.IMAGE, uri="file:///tmp/image"),)),),
                accelerations=frozenset({Acceleration.DFLASH}),
            ),
            RuntimeEnvironment(
                backends=frozenset({"mlx-lm", "dflash"}),
                accelerations=frozenset({Acceleration.DFLASH}),
            ),
        )
        self.assertEqual(decision.status, SupportStatus.UNSUPPORTED)
        self.assertIn("dflash", decision.reason)

    def test_default_media_route_keeps_mtp_as_an_independent_option(self):
        draft = ModelDescriptor(
            model_dir="/models/qwen35-mtp",
            model_type="qwen3_5_mtp",
            architecture="Qwen3_5MTPModel",
            tokenizer_family="qwen",
            metadata={"hidden_size": 2560, "vocab_size": 152064},
            components=(
                ArtifactComponent("draft", ComponentKind.DRAFT_WEIGHTS, "draft.safetensors"),
                ArtifactComponent("weights", ComponentKind.WEIGHTS_SHARD, "draft.safetensors"),
            ),
        )
        decision, plan = CapabilityResolver(builtin_provider_registry()).resolve(
            self._descriptor(),
            InferenceRequest(
                ModelTask.GENERATION,
                (InputMessage("user", (ContentPart(Modality.IMAGE, uri="file:///tmp/image"),)),),
                accelerations=frozenset({Acceleration.MTP}),
            ),
            RuntimeEnvironment(
                backends=frozenset({"mlx-lm"}),
                accelerations=frozenset({Acceleration.MTP}),
                acceleration_components={Acceleration.MTP: draft.model_dir},
                acceleration_artifacts={Acceleration.MTP: draft},
            ),
        )
        self.assertEqual(decision.status, SupportStatus.SUPPORTED)
        self.assertEqual(plan.family_adapter, "qwen35-minimlx-vision")
        self.assertEqual(plan.accelerations, frozenset({Acceleration.MTP}))
        self.assertEqual(
            plan.acceleration_adapters[Acceleration.MTP],
            "qwen35-mtp-draft-component",
        )

    def test_qwen38_27b_text_route_keeps_mtp_and_dflash_independent(self):
        target = self._descriptor()
        target = ModelDescriptor(
            **{
                **target.__dict__,
                "model_dir": "/models/mlx-community--Qwen3.8-27B-4bit",
                "metadata": {
                    **target.metadata,
                    "repository_id": "mlx-community/Qwen3.8-27B-4bit",
                    "hidden_size": 5120,
                },
            }
        )
        request = InferenceRequest(
            ModelTask.GENERATION,
            (InputMessage("user", (ContentPart(Modality.TEXT, text="hello"),)),),
        )
        for acceleration, model_type, architecture, component_name in (
            (
                Acceleration.MTP,
                "qwen3_5_mtp",
                "Qwen3_5MTPModel",
                "qwen35-mtp-draft-component",
            ),
            (
                Acceleration.DFLASH,
                "dflash2",
                "DFlash2DraftModel",
                "qwen35-dflash-draft-component",
            ),
        ):
            with self.subTest(acceleration=acceleration):
                draft = ModelDescriptor(
                    model_dir=f"/models/{model_type}",
                    model_type=model_type,
                    architecture=architecture,
                    tokenizer_family="qwen",
                    metadata={"hidden_size": 5120, "vocab_size": 152064},
                    components=(
                        ArtifactComponent("draft", ComponentKind.DRAFT_WEIGHTS, "draft.safetensors"),
                        ArtifactComponent("weight", ComponentKind.WEIGHTS_SHARD, "draft.safetensors"),
                    ),
                )
                decision, plan = CapabilityResolver(
                    builtin_provider_registry()
                ).resolve(
                    target,
                    InferenceRequest(
                        request.task,
                        request.messages,
                        accelerations=frozenset({acceleration}),
                    ),
                    RuntimeEnvironment(
                        backends=frozenset({"mlx-lm", "dflash"}),
                        accelerations=frozenset({acceleration}),
                        acceleration_components={acceleration: draft.model_dir},
                        acceleration_artifacts={acceleration: draft},
                    ),
                )
                self.assertEqual(decision.status, SupportStatus.SUPPORTED)
                self.assertEqual(plan.family_adapter, "qwen35-mlx-lm")
                self.assertEqual(plan.accelerations, frozenset({acceleration}))
                self.assertEqual(plan.acceleration_adapters[acceleration], component_name)

    def test_minimlx_vision_dispatch_works_without_legacy_vlm_adapter(self):
        adapter = Qwen35Adapter()
        adapter._multimodal_enabled = True
        adapter._minimlx_vision_active = True
        adapter._vision_backend = SimpleNamespace(
            generate_mlx_image_request=lambda *args, **kwargs: (args, kwargs),
            stream_mlx_image_request=lambda *args, **kwargs: iter(
                [{"event": "metadata"}, {"event": "delta", "text": "ok", "token_ids": [1]}]
            ),
        )

        result = adapter.generate_multimodal("messages", "images", session_id="s1")
        self.assertEqual(result[0], ("messages", "images"))
        self.assertEqual(result[1], {"session_id": "s1"})
        self.assertEqual(
            list(adapter.stream_multimodal("messages", "images")),
            [{"text": "ok", "token_ids": [1]}],
        )

    def test_minimlx_vision_can_call_loaded_mtp_loop_with_embeddings(self):
        adapter = Qwen35Adapter()
        adapter._mtp_enabled = True
        captured = {}

        class MTPBackend:
            def generate_greedy(self, *args, **kwargs):
                captured["args"] = args
                captured["kwargs"] = kwargs
                return "generated"

        adapter._mtp_backend = MTPBackend()
        embeddings = object()
        result = adapter.generate_greedy(
            [1, 2], 8, 4, on_token=lambda *_: None, input_embeddings=embeddings
        )
        self.assertEqual(result, "generated")
        self.assertEqual(captured["args"], ([1, 2], 8, 4))
        self.assertIs(captured["kwargs"]["input_embeddings"], embeddings)

    def test_multimodal_cache_key_tracks_media_but_not_prompt_prefix(self):
        backend = Qwen35VisionBackend(
            SimpleNamespace(descriptor=SimpleNamespace(model_dir="/models/qwen35"))
        )
        first = ContentPart(Modality.IMAGE, data_base64="aGVsbG8=")
        same = ContentPart(Modality.IMAGE, data_base64="aGVsbG8=")
        changed = ContentPart(Modality.IMAGE, data_base64="d29ybGQ=")

        self.assertEqual(
            backend._multimodal_prompt_cache_key([first], []),
            backend._multimodal_prompt_cache_key([same], []),
        )
        self.assertNotEqual(
            backend._multimodal_prompt_cache_key([first], []),
            backend._multimodal_prompt_cache_key([changed], []),
        )
        remote = ContentPart(Modality.IMAGE, uri="https://example.invalid/image.png")
        self.assertIsNone(
            backend._multimodal_prompt_cache_key([remote], [])
        )

    def test_prefix_apc_is_shared_across_sessions_and_can_run_without_session_id(self):
        class Cache:
            def __init__(self, model, max_bytes):
                self.model = model
                self.max_bytes = max_bytes
                self.cleared = False

            def clear(self):
                self.cleared = True

        module = types.ModuleType("minimlx_runtime.prompt_cache")
        module.PrefixCache = Cache
        host = SimpleNamespace(
            descriptor=SimpleNamespace(model_dir="/models/qwen35"),
            model=object(),
        )
        backend = Qwen35VisionBackend(host)
        with (
            patch.dict(sys.modules, {"minimlx_runtime.prompt_cache": module}),
            patch.dict(
                os.environ,
                {
                    "MINIMLX_ENABLE_PREFIX_APC": "1",
                    "MINIMLX_PREFIX_APC_MEMORY_GB": "0.25",
                },
            ),
        ):
            without_session = backend._session_prefix_cache(None, "media-key")
            with_session = backend._session_prefix_cache("session-2", "media-key")

        self.assertIs(without_session, with_session)
        self.assertIs(host._shared_prefix_cache, without_session)
        self.assertEqual(without_session.max_bytes, 250_000_000)
        self.assertFalse(hasattr(host, "_session_prefix_caches"))

    def test_image_prefix_boundary_is_before_generation_header(self):
        class Processor:
            def apply_chat_template(self, _messages, *, add_generation_prompt, **_kwargs):
                return "user message + assistant header" if add_generation_prompt else "user message"

            def __call__(self, *, text, **_kwargs):
                if text == "user message":
                    return {"input_ids": [[11, 12, 13]]}
                return {"input_ids": [[11, 12, 13, 14, 15]]}

        processor = Processor()
        prefix_len = Qwen35VisionBackend._image_cacheable_prefix_len(
            processor,
            [{"role": "user", "content": [{"type": "image"}]}],
            [object()],
            {},
            [[11, 12, 13, 14, 15]],
        )

        self.assertEqual(prefix_len, 3)

    def test_vision_route_uses_text_generator_for_text_only_requests(self):
        calls = []
        host = SimpleNamespace(
            format_messages=lambda messages, **_kwargs: "formatted text",
            generate=lambda *args, **kwargs: (args, kwargs),
            stream_generate=lambda *args, **kwargs: iter(
                [
                    {"event": "delta", "delta": "hello", "token_ids": [2]},
                    {"event": "done", "text": "hello"},
                ]
            ),
        )
        backend = Qwen35VisionBackend(host)
        result = backend.generate_mlx_image_request(
            [{"role": "user", "content": [{"type": "text", "text": "hi"}]}],
            [],
            12,
            128,
            session_id="s1",
        )
        self.assertEqual(result[0][0], "formatted text")
        self.assertEqual(result[0][4], "s1")
        chunks = list(
            backend.stream_mlx_image_request(
                [{"role": "user", "content": [{"type": "text", "text": "hi"}]}],
                [],
                12,
                128,
                session_id="s1",
            )
        )
        self.assertEqual(chunks, [{"event": "delta", "text": "hello", "token_ids": [2]}])

    def test_minimlx_image_preprocessing_does_not_import_mlx_vlm(self):
        class Cache:
            def __init__(self):
                self.values = {}

            def get(self, key):
                return self.values.get(key)

            def put(self, key, value):
                self.values[key] = value

        class Processor:
            def apply_chat_template(self, messages, **_kwargs):
                self.messages = messages
                return "<|vision_start|><|image_pad|><|vision_end|>"

            def __call__(self, **_kwargs):
                return {
                    "input_ids": [[1]],
                    "pixel_values": [[0.0]],
                    "attention_mask": [[1]],
                    "image_grid_thw": [[1, 1, 1]],
                }

        host = SimpleNamespace(
            _minimlx_vision_active=True,
            _vision_input_cache=Cache(),
            _vision_feature_cache=None,
            _optimization_overlay=None,
            descriptor=SimpleNamespace(model_dir=Path("/models/qwen35")),
        )
        backend = Qwen35VisionBackend(host)
        backend._image_input = lambda _part: object()
        backend._load_image_processor = lambda: Processor()
        backend._vision_input_cache_key = lambda *_args: "prepared-image"
        fake_mlx = types.ModuleType("mlx")
        fake_mlx.__path__ = []
        fake_core = types.ModuleType("mlx.core")
        fake_core.array = lambda value: ("mx-array", value)
        messages = [
            {
                "role": "user",
                "content": [{"type": "text", "text": "describe"}, {"type": "image"}],
            }
        ]
        image = ContentPart(Modality.IMAGE, uri="file:///tmp/image.png")
        with patch.dict(sys.modules, {"mlx": fake_mlx, "mlx.core": fake_core}):
            prompt, images, prepared, extra = backend._multimodal_context(
                messages, [image]
            )

        self.assertEqual(prompt, "<|vision_start|><|image_pad|><|vision_end|>")
        self.assertEqual(len(images), 1)
        self.assertIsInstance(prepared, PreparedVisionInputs)
        self.assertEqual(prepared.pixel_values, ("mx-array", [[0.0]]))
        self.assertEqual(extra["image_grid_thw"], ("mx-array", [[1, 1, 1]]))
        self.assertEqual(
            [part["type"] for part in backend._minimlx_image_processor.messages[0]["content"]],
            ["image", "text"],
        )

    def test_minimlx_video_route_uses_its_own_preprocessor(self):
        cache = types.SimpleNamespace(get=lambda _key: None, put=lambda *_args: None)
        host = SimpleNamespace(
            _minimlx_vision_active=True,
            _vision_input_cache=cache,
            _vision_feature_cache=None,
            _optimization_overlay=None,
            descriptor=SimpleNamespace(model_dir=Path("/models/qwen35")),
        )
        backend = Qwen35VisionBackend(host)
        prepared = PreparedVisionInputs(
            prompt="video prompt",
            input_ids=[[1, 2]],
            pixel_values=[[0.0]],
            attention_mask=None,
            extra={"video_grid_thw": [[2, 1, 1]]},
        )
        backend._prepare_minimlx_video_inputs = lambda *_args, **_kwargs: prepared
        with patch(
            "minimlx_runtime.adapters.qwen35_vision_backend._video_input",
            return_value=(["frame-1"], {"fps": 1}, None),
        ):
            prompt, images, actual, extra = backend._multimodal_context(
                [{"role": "user", "content": [{"type": "video"}]}],
                [],
                video_parts=[object()],
            )

        self.assertEqual(prompt, "video prompt")
        self.assertEqual(images, [])
        self.assertIs(actual, prepared)
        self.assertEqual(extra["video_grid_thw"], [[2, 1, 1]])


if __name__ == "__main__":
    unittest.main()
