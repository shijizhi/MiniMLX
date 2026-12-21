import json
import tempfile
import unittest
from pathlib import Path

from minimlx_runtime.adapters.mlx_lm_standard import StandardTextAdapter
from minimlx_runtime.model_catalog import installed_mlx_lm_text_families
from minimlx_runtime.registry import CapabilityResolver, builtin_provider_registry, describe_model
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


class GenericMLXLMTextRouteTests(unittest.TestCase):
    def test_muse_glimmer_15_checkpoint_resolves_to_streaming_text_only(self):
        if "muse_glimmer" not in installed_mlx_lm_text_families():
            self.skipTest("installed mlx-lm lacks the Muse Glimmer model package")

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "config.json").write_text(json.dumps({
                "model_type": "muse_glimmer",
                "architectures": ["MuseGlimmerForConditionalGeneration"],
                "text_config": {
                    "model_type": "muse_glimmer_text",
                    "max_position_embeddings": 1048576,
                },
                "vision_config": {"patch_temporal": 2},
                "video_token_id": 200091,
            }))
            (root / "video_preprocessor_config.json").write_text("{}")
            (root / "tokenizer.json").write_text("{}")
            (root / "model.safetensors").touch()
            descriptor = describe_model(root)

        resolver = CapabilityResolver(builtin_provider_registry())
        environment = RuntimeEnvironment(backends=frozenset({"mlx-lm"}))
        text_message = InputMessage("user", (ContentPart(Modality.TEXT, text="hello"),))
        request = InferenceRequest(ModelTask.GENERATION, (text_message,), stream=True)
        decision, plan = resolver.resolve(descriptor, request, environment)

        self.assertEqual(decision.status, SupportStatus.SUPPORTED)
        self.assertEqual(plan.family_adapter, "mlx-lm-generic-causal-text")
        self.assertEqual(plan.backend_adapter, "mlx-lm-standard-runtime")
        self.assertTrue(StandardTextAdapter.can_load(descriptor))
        for modality in (Modality.IMAGE, Modality.VIDEO):
            with self.subTest(modality=modality):
                message = InputMessage("user", (ContentPart(modality, uri="file:///fixture"),))
                request = InferenceRequest(ModelTask.GENERATION, (message,))
                decision, plan = resolver.resolve(descriptor, request, environment)
                self.assertIsNot(decision.status, SupportStatus.SUPPORTED)
                self.assertIsNone(plan)
        request = InferenceRequest(
            ModelTask.GENERATION,
            (text_message,),
            accelerations=frozenset({Acceleration.DFLASH}),
        )
        decision, plan = resolver.resolve(descriptor, request, environment)
        self.assertIsNot(decision.status, SupportStatus.SUPPORTED)
        self.assertIsNone(plan)

    def test_installed_model_module_resolves_to_generic_mlx_lm_text(self):
        family = "afm7"
        if family not in installed_mlx_lm_text_families():
            self.skipTest("installed mlx-lm no longer includes the AFM7 model package")
        descriptor = ModelDescriptor(
            model_dir="/models/afm7-fixture",
            model_type=family,
            architecture="AFM7ForCausalLM",
            tokenizer_family="afm7",
            support=CapabilityProfile(
                tasks=frozenset({ModelTask.GENERATION}),
                input_modalities=frozenset({Modality.TEXT}),
                output_modalities=frozenset({Modality.TEXT}),
            ),
            components=(
                ArtifactComponent("tokenizer", ComponentKind.TOKENIZER, "tokenizer.json"),
                ArtifactComponent("weights", ComponentKind.TEXT_WEIGHTS, "model.safetensors"),
            ),
        )
        request = InferenceRequest(
            ModelTask.GENERATION,
            (InputMessage("user", (ContentPart(Modality.TEXT, text="hello"),)),),
        )
        decision, plan = CapabilityResolver(builtin_provider_registry()).resolve(
            descriptor,
            request,
            RuntimeEnvironment(backends=frozenset({"mlx-lm"})),
        )

        self.assertEqual(decision.status, SupportStatus.SUPPORTED)
        self.assertEqual(plan.family_adapter, "mlx-lm-generic-causal-text")
        self.assertEqual(plan.backend_adapter, "mlx-lm-standard-runtime")
        self.assertTrue(StandardTextAdapter.can_load(descriptor))

    def test_generic_mlx_lm_route_rejects_non_causal_architectures(self):
        registration = next(
            item
            for item in builtin_provider_registry().registrations
            if item.name == "mlx-lm-generic-causal-text"
        )
        descriptor = ModelDescriptor(
            model_dir="/models/afm7-vision-fixture",
            model_type="afm7",
            architecture="AFM7ForConditionalGeneration",
            tokenizer_family="afm7",
            support=CapabilityProfile(
                tasks=frozenset({ModelTask.GENERATION}),
                input_modalities=frozenset({Modality.TEXT}),
                output_modalities=frozenset({Modality.TEXT}),
            ),
        )
        request = InferenceRequest(
            ModelTask.GENERATION,
            (InputMessage("user", (ContentPart(Modality.TEXT, text="hello"),)),),
        )

        self.assertFalse(registration.matches(descriptor, request))


if __name__ == "__main__":
    unittest.main()
