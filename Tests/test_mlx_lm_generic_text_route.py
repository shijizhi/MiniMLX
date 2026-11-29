import unittest

from minimlx_runtime.adapters.mlx_lm_standard import StandardTextAdapter
from minimlx_runtime.model_catalog import installed_mlx_lm_text_families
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


class GenericMLXLMTextRouteTests(unittest.TestCase):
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
