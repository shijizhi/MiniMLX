import unittest
from unittest.mock import patch

from minimlx_runtime.mlx_lm_processor_registry import processor_model_facts
from minimlx_runtime.registry import builtin_provider_registry
from minimlx_runtime.types import (
    ArtifactComponent,
    ComponentKind,
    ContentPart,
    InferenceRequest,
    InputMessage,
    ModelDescriptor,
    ModelTask,
    Modality,
)


class MLXLMProcessorRegistryTests(unittest.TestCase):
    def test_only_maps_model_identities_to_installed_processor_modules(self):
        facts = processor_model_facts(
            {"inkling2", "muse_spark"},
            {
                "inkling2_loop": "inkling2",
                "qwen2_5_vl": "qwen2_vl",
                "muse_spark": "muse_spark",
            },
            {
                ("custom_model", "CustomConditionalGeneration"): "muse_spark",
                ("missing_model", "MissingConditionalGeneration"): "not_installed",
            },
        )
        self.assertEqual(
            set(facts),
            {
                "inkling2",
                "inkling2_loop",
                "muse_spark",
                "custom_model",
                "CustomConditionalGeneration",
            },
        )

    def test_builtin_vision_routes_follow_upstream_processor_identities(self):
        from minimlx_runtime import registry
        from minimlx_runtime import mlx_lm_processor_registry

        with patch.object(
            mlx_lm_processor_registry,
            "installed_mlx_lm_vision_families",
            return_value=("future_processor_model", "FutureForConditionalGeneration"),
        ):
            providers = registry.builtin_provider_registry()

        expected = {"future_processor_model", "FutureForConditionalGeneration"}
        for name in ("mlx-lm-vision", "mlx-lm-vision-encoder-component"):
            registration = next(
                item for item in providers.registrations if item.name == name
            )
            self.assertEqual(set(registration.families), expected)
        self.assertNotIn(
            "mlx-vlm-generation",
            {item.name for item in providers.registrations},
        )

    def test_missing_upstream_processors_do_not_create_an_unrestricted_route(self):
        from minimlx_runtime import registry
        from minimlx_runtime import mlx_lm_processor_registry

        with patch.object(
            mlx_lm_processor_registry,
            "installed_mlx_lm_vision_families",
            return_value=(),
        ):
            providers = registry.builtin_provider_registry()
        registration = next(
            item for item in providers.registrations if item.name == "mlx-lm-vision"
        )
        self.assertEqual(
            registration.families,
            ("__no_installed_mlx_lm_vision_processor__",),
        )

    def test_generic_processor_route_does_not_claim_unimplemented_video(self):
        registration = next(
            item
            for item in builtin_provider_registry().registrations
            if item.name == "mlx-lm-vision"
        )
        self.assertIn(Modality.IMAGE, registration.input_modalities)
        self.assertNotIn(Modality.VIDEO, registration.input_modalities)

    def test_direct_processor_type_routes_only_when_processor_is_installed(self):
        providers = builtin_provider_registry()
        vision_provider = next(
            item
            for item in providers.registrations
            if item.name == "mlx-lm-vision"
        )
        request = InferenceRequest(
            ModelTask.GENERATION,
            (
                InputMessage(
                    "user",
                    (ContentPart(Modality.IMAGE, uri="file:///image.png"),),
                ),
            ),
        )
        descriptor = ModelDescriptor(
            model_dir="/models/custom-processor",
            model_type="custom_vision_model",
            architecture="CustomForConditionalGeneration",
            tokenizer_family="test",
            metadata={"processor_type": "inkling2"},
            components=(
                ArtifactComponent("tokenizer", ComponentKind.TOKENIZER, "tokenizer.json"),
                ArtifactComponent("weights", ComponentKind.TEXT_WEIGHTS, "model.safetensors"),
                ArtifactComponent("vision", ComponentKind.VISION_ENCODER, "vision"),
            ),
        )
        self.assertTrue(vision_provider.matches(descriptor, request))

        unsupported = ModelDescriptor(
            model_dir="/models/unavailable-processor",
            model_type="custom_vision_model",
            architecture="CustomForConditionalGeneration",
            tokenizer_family="test",
            metadata={"processor_type": "qwen2_vl"},
            components=(
                ArtifactComponent("tokenizer", ComponentKind.TOKENIZER, "tokenizer.json"),
                ArtifactComponent("weights", ComponentKind.TEXT_WEIGHTS, "model.safetensors"),
                ArtifactComponent("vision", ComponentKind.VISION_ENCODER, "vision"),
            ),
        )
        self.assertFalse(vision_provider.matches(unsupported, request))


if __name__ == "__main__":
    unittest.main()
