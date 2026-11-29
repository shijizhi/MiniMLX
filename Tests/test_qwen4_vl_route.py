from dataclasses import replace
import unittest
from unittest.mock import patch

from minimlx_runtime.adapters.qwen4_vl import (
    Qwen4VLAdapter,
    require_qwen4_vision_tower_memory,
)
from minimlx_runtime.registry import CapabilityResolver, builtin_provider_registry
from minimlx_runtime.types import (
    Acceleration,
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


class Qwen4VisionRouteTests(unittest.TestCase):
    def test_mtp_state_is_exposed_to_shared_vision_backend(self):
        adapter = Qwen4VLAdapter()
        self.assertFalse(adapter._mtp_enabled)
        adapter._qwen4_mtp_draft_model = object()
        self.assertTrue(adapter._mtp_enabled)

    def test_qwen4_mtp_stream_exposes_native_event_generator(self):
        adapter = Qwen4VLAdapter()
        adapter.model = object()
        adapter.tokenizer = object()
        adapter._qwen4_mtp_draft_model = object()
        expected = iter(({"event": "delta", "delta": "ok", "token_ids": [7]},))
        with patch(
            "minimlx_runtime.qwen4_mtp_runtime.stream_greedy",
            return_value=expected,
        ) as stream_greedy:
            actual = adapter.stream_greedy(
                [1, 2], 8, 4, input_embeddings="prepared embeddings"
            )
        self.assertIs(actual, expected)
        stream_greedy.assert_called_once_with(
            adapter.model,
            adapter._qwen4_mtp_draft_model,
            adapter.tokenizer,
            [1, 2],
            8,
            4,
            input_embeddings="prepared embeddings",
        )

    def _descriptor(self):
        return ModelDescriptor(
            model_dir="/models/qwen4",
            model_type="qwen4_exp",
            architecture="Qwen4ExpForConditionalGeneration",
            tokenizer_family="qwen",
            metadata={
                "has_vision": True,
                "has_video": True,
                "hidden_size": 2560,
                "vocab_size": 248320,
            },
            support=CapabilityProfile(
                tasks=frozenset({ModelTask.GENERATION}),
                input_modalities=frozenset({Modality.TEXT, Modality.IMAGE, Modality.VIDEO}),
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

    def _request(self):
        return InferenceRequest(
            ModelTask.GENERATION,
            (InputMessage("user", (
                ContentPart(Modality.TEXT, text="Describe this image."),
                ContentPart(Modality.IMAGE, uri="file:///tmp/image.png"),
            )),),
        )

    def _text_request(self):
        return InferenceRequest(
            ModelTask.GENERATION,
            (InputMessage("user", (ContentPart(Modality.TEXT, text="Hello."),)),),
        )

    def _video_request(self):
        return InferenceRequest(
            ModelTask.GENERATION,
            (InputMessage("user", (
                ContentPart(Modality.TEXT, text="Summarize this video."),
                ContentPart(Modality.VIDEO, uri="file:///tmp/video.mp4"),
            )),),
        )

    def test_adapter_is_selected_from_qwen4_config_facts(self):
        self.assertTrue(Qwen4VLAdapter.can_load(self._descriptor()))
        self.assertFalse(
            Qwen4VLAdapter.can_load(replace(self._descriptor(), model_type="qwen3_5"))
        )

    def test_mlx_lm_vision_is_default_when_both_backends_are_available(self):
        decision, plan = CapabilityResolver(builtin_provider_registry()).resolve(
            self._descriptor(),
            self._request(),
            RuntimeEnvironment(backends=frozenset({"mlx-lm", "mlx-vlm"})),
        )
        self.assertEqual(decision.status, SupportStatus.SUPPORTED)
        self.assertEqual(plan.backend_adapter, "qwen4-mlx-lm-vision-runtime")

    def test_migrated_qwen4_family_cannot_fall_back_to_generic_vlm(self):
        registrations = builtin_provider_registry().registrations
        self.assertNotIn(
            "mlx-vlm-generation", {item.name for item in registrations}
        )

    def test_mlx_lm_vision_is_default_for_video(self):
        decision, plan = CapabilityResolver(builtin_provider_registry()).resolve(
            self._descriptor(),
            self._video_request(),
            RuntimeEnvironment(backends=frozenset({"mlx-lm", "mlx-vlm"})),
        )
        self.assertEqual(decision.status, SupportStatus.SUPPORTED)
        self.assertEqual(plan.backend_adapter, "qwen4-mlx-lm-vision-runtime")

    def test_mlx_lm_vision_is_selected_for_text_plus_image_messages(self):
        decision, plan = CapabilityResolver(builtin_provider_registry()).resolve(
            self._descriptor(),
            self._request(),
            RuntimeEnvironment(backends=frozenset({"mlx-lm", "mlx-vlm"})),
        )
        self.assertEqual(decision.status, SupportStatus.SUPPORTED)
        self.assertEqual(plan.family_adapter, "qwen4-mlx-lm-vision")
        self.assertEqual(plan.backend_adapter, "qwen4-mlx-lm-vision-runtime")

    def test_mlx_lm_vision_target_owns_text_only_load_lifecycle(self):
        decision, plan = CapabilityResolver(builtin_provider_registry()).resolve(
            self._descriptor(),
            self._text_request(),
            RuntimeEnvironment(backends=frozenset({"mlx-lm", "mlx-vlm"})),
        )
        self.assertEqual(decision.status, SupportStatus.SUPPORTED)
        self.assertEqual(plan.family_adapter, "qwen4-mlx-lm-vision")
        self.assertEqual(plan.backend_adapter, "qwen4-mlx-lm-vision-runtime")

    def test_default_route_uses_mlx_lm_and_mini_mlx_components(self):
        decision, plan = CapabilityResolver(builtin_provider_registry()).resolve(
            self._descriptor(),
            self._request(),
            RuntimeEnvironment(backends=frozenset({"mlx-lm"})),
        )
        self.assertEqual(decision.status, SupportStatus.SUPPORTED)
        self.assertEqual(plan.family_adapter, "qwen4-mlx-lm-vision")
        self.assertEqual(plan.backend_adapter, "qwen4-mlx-lm-vision-runtime")
        self.assertEqual(plan.component_adapters[ComponentKind.PROCESSOR], "qwen4-mlx-lm-processor-component")

    def test_default_route_accepts_video_through_minimlx_vision_backend(self):
        decision, plan = CapabilityResolver(builtin_provider_registry()).resolve(
            self._descriptor(),
            self._video_request(),
            RuntimeEnvironment(backends=frozenset({"mlx-lm"})),
        )
        self.assertEqual(decision.status, SupportStatus.SUPPORTED)
        self.assertEqual(plan.family_adapter, "qwen4-mlx-lm-vision")
        self.assertEqual(plan.backend_adapter, "qwen4-mlx-lm-vision-runtime")

    def test_video_route_keeps_mtp_selection_independent(self):
        draft = ModelDescriptor(
            model_dir="/models/qwen4-mtp",
            model_type="qwen4_exp_mtp",
            architecture="Qwen4ExpMTPForCausalLM",
            tokenizer_family="qwen",
            metadata={"hidden_size": 2560, "vocab_size": 248320},
            components=(
                ArtifactComponent(
                    "draft.safetensors",
                    ComponentKind.DRAFT_WEIGHTS,
                    "draft.safetensors",
                ),
                ArtifactComponent(
                    "draft.safetensors",
                    ComponentKind.WEIGHTS_SHARD,
                    "draft.safetensors",
                ),
            ),
        )
        decision, plan = CapabilityResolver(builtin_provider_registry()).resolve(
            self._descriptor(),
            self._video_request(),
            RuntimeEnvironment(
                backends=frozenset({"mlx-lm"}),
                accelerations=frozenset({Acceleration.MTP}),
                acceleration_components={Acceleration.MTP: "/models/qwen4-mtp"},
                acceleration_artifacts={Acceleration.MTP: draft},
            ),
        )
        self.assertEqual(decision.status, SupportStatus.SUPPORTED)
        self.assertEqual(plan.backend_adapter, "qwen4-mlx-lm-vision-runtime")
        self.assertEqual(plan.accelerations, frozenset({Acceleration.MTP}))

    def test_streaming_route_uses_mlx_lm_backend(self):
        request = replace(self._request(), stream=True)
        decision, plan = CapabilityResolver(builtin_provider_registry()).resolve(
            self._descriptor(),
            request,
            RuntimeEnvironment(
                backends=frozenset({"mlx-lm"}),
            ),
        )
        self.assertEqual(decision.status, SupportStatus.SUPPORTED)
        self.assertEqual(plan.backend_adapter, "qwen4-mlx-lm-vision-runtime")

    def test_stream_multimodal_exposes_only_delta_events(self):
        adapter = Qwen4VLAdapter()

        class Backend:
            def stream_mlx_image_request(self, *args, **kwargs):
                self.call = (args, kwargs)
                return iter(
                    (
                        {"event": "metadata", "prompt_token_ids": [1]},
                        {"event": "delta", "text": "hello", "token_ids": [2]},
                        {"event": "done", "result": None},
                    )
                )

        backend = Backend()
        adapter._vision_backend = backend
        chunks = list(adapter.stream_multimodal([{"role": "user"}], []))
        self.assertEqual(chunks, [{"text": "hello", "token_ids": [2]}])
        self.assertEqual(backend.call[0], ([{"role": "user"}], []))

    def test_stream_multimodal_requires_loaded_vision_backend(self):
        with self.assertRaisesRegex(RuntimeError, "vision backend is not loaded"):
            Qwen4VLAdapter().stream_multimodal([], [])

    def test_vision_tower_fails_closed_when_safe_memory_is_insufficient(self):
        memory = type("Memory", (), {"total_bytes": 64 * 1024**3, "available_bytes": 2 * 1024**3})()
        with self.assertRaisesRegex(RuntimeError, "do not have an SSD paging path"):
            require_qwen4_vision_tower_memory(memory, 2 * 1024**3)

    def test_vision_tower_rejects_unknown_memory_snapshot(self):
        memory = type("Memory", (), {"total_bytes": None, "available_bytes": None})()
        with self.assertRaisesRegex(RuntimeError, "Cannot verify available memory"):
            require_qwen4_vision_tower_memory(memory, 1)


if __name__ == "__main__":
    unittest.main()
