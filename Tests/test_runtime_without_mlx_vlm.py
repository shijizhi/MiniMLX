import builtins
import ast
from importlib import metadata
from importlib.metadata import PackageNotFoundError
from pathlib import Path
import unittest
from unittest.mock import patch

from minimlx_runtime.runtime import Runtime
from minimlx_runtime.types import (
    ArtifactComponent,
    CapabilityProfile,
    ContentPart,
    ComponentKind,
    InferenceRequest,
    InputMessage,
    ModelDescriptor,
    ModelTask,
    Modality,
    RuntimeEnvironment,
    SupportStatus,
)


class RuntimeWithoutMLXVLMTests(unittest.TestCase):
    def test_runtime_sources_and_runtime_requirements_do_not_import_mlx_vlm(self):
        repository = Path(__file__).parents[1]
        runtime_package = repository / "python/minimlx_runtime"
        violations = []

        def is_legacy_module(name):
            return name == "mlx_vlm" or name.startswith("mlx_vlm.")

        for source in runtime_package.rglob("*.py"):
            tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if is_legacy_module(alias.name):
                            violations.append(f"{source}:{node.lineno}: import {alias.name}")
                elif isinstance(node, ast.ImportFrom) and is_legacy_module(node.module or ""):
                    violations.append(
                        f"{source}:{node.lineno}: from {node.module} import ..."
                    )
                elif isinstance(node, ast.Call):
                    function = node.func
                    called_name = (
                        function.id if isinstance(function, ast.Name)
                        else function.attr if isinstance(function, ast.Attribute)
                        else None
                    )
                    if called_name not in {"import_module", "find_spec", "__import__"}:
                        continue
                    if node.args and isinstance(node.args[0], ast.Constant):
                        module_name = node.args[0].value
                        if isinstance(module_name, str) and is_legacy_module(module_name):
                            violations.append(
                                f"{source}:{node.lineno}: {called_name}({module_name!r})"
                            )

        self.assertEqual(violations, [], "Runtime must not import mlx-vlm")
        requirements = (repository / "requirements-runtime.txt").read_text(
            encoding="utf-8"
        )
        self.assertNotRegex(requirements, r"(?im)^\s*mlx[-_]vlm(?:\s|[<>=!~;\[]|$)")

    def test_installed_mlx_vlm_does_not_gate_qwen25_mlx_lm_provider(self):
        original_version = metadata.version

        def package_version(name):
            if name == "mlx-vlm":
                return "0.7.2"
            return original_version(name)

        with patch("importlib.metadata.version", side_effect=package_version):
            runtime = Runtime()
            environment = runtime._environment()

        self.assertNotIn("mlx-vlm", environment.backends)
        qwen25 = next(
            provider
            for provider in runtime.providers.registrations
            if provider.name == "qwen25-mlx-lm-vision"
        )
        self.assertFalse(qwen25.required_features)

    def test_runtime_initializes_when_mlx_vlm_cannot_be_imported_or_detected(self):
        original_import = builtins.__import__
        original_version = metadata.version

        def guarded_import(name, *args, **kwargs):
            level = kwargs.get("level", args[3] if len(args) > 3 else 0)
            if (
                (level == 0 and (name == "mlx_vlm" or name.startswith("mlx_vlm.")))
                or (level > 0 and name == "mlx_vlm")
            ):
                raise ModuleNotFoundError(
                    "mlx-vlm adapter/package is unavailable", name="mlx_vlm"
                )
            return original_import(name, *args, **kwargs)

        def package_version(name):
            if name == "mlx-vlm":
                raise PackageNotFoundError(name)
            return original_version(name)

        with (
            patch("builtins.__import__", side_effect=guarded_import),
            patch("importlib.metadata.version", side_effect=package_version),
        ):
            runtime = Runtime()
            environment = runtime._environment()

        self.assertIn("mlx-lm", environment.backends)
        self.assertNotIn("mlx-vlm", environment.backends)
        self.assertIn("mlx-lm-vision-runtime", runtime.backend_adapters)
        self.assertIn("qwen25-mlx-lm-runtime", runtime.backend_adapters)
        self.assertIn("qwen4-mlx-lm-vision-runtime", runtime.backend_adapters)
        self.assertNotIn("mlx-vlm-runtime", runtime.backend_adapters)
        self.assertNotIn("deepseek41-mlx-vlm-runtime", runtime.backend_adapters)
        self.assertNotIn("mlx-vlm-generation", runtime.provider_adapter_factories)
        self.assertFalse(
            {
                "mlx-vlm-processor-component",
                "mlx-vlm-tokenizer-component",
                "mlx-vlm-text-weights-component",
                "mlx-vlm-vision-encoder-component",
                "mlx-vlm-generation",
                "deepseek41-mlx-vlm",
            }
            & {registration.name for registration in runtime.providers.registrations}
        )
        self.assertIn(
            "mlx-lm-vision",
            {registration.name for registration in runtime.providers.registrations},
        )

        descriptor = ModelDescriptor(
            model_dir="/models/qwen2.5-vl",
            model_type="qwen2_5_vl",
            architecture="Qwen2_5_VLForConditionalGeneration",
            tokenizer_family="qwen",
            metadata={"has_vision": True, "has_video": True},
            components=(
                ArtifactComponent("config", ComponentKind.CONFIG, "config.json"),
                ArtifactComponent("tokenizer", ComponentKind.TOKENIZER, "tokenizer.json"),
                ArtifactComponent("processor", ComponentKind.PROCESSOR, "processor_config.json"),
                ArtifactComponent("weights", ComponentKind.TEXT_WEIGHTS, "model.safetensors"),
                ArtifactComponent("vision", ComponentKind.VISION_ENCODER, "vision_tower"),
            ),
            support=CapabilityProfile(
                tasks=frozenset({ModelTask.GENERATION}),
                input_modalities=frozenset({Modality.TEXT, Modality.IMAGE}),
                output_modalities=frozenset({Modality.TEXT}),
            ),
        )
        image_request = InferenceRequest(
            ModelTask.GENERATION,
            (
                InputMessage(
                    "user", (ContentPart(Modality.IMAGE, uri="file:///image.png"),)
                ),
            ),
        )
        decision, plan = runtime.resolver.resolve(
            descriptor,
            image_request,
            environment,
        )
        self.assertEqual(decision.status, SupportStatus.SUPPORTED)
        self.assertEqual(plan.backend_adapter, "qwen25-mlx-lm-runtime")

        qwen4_descriptor = ModelDescriptor(
            model_dir="/models/qwen4",
            model_type="qwen4_exp",
            architecture="Qwen4ExpForConditionalGeneration",
            tokenizer_family="qwen",
            metadata={"has_vision": True, "has_video": True},
            components=(
                ArtifactComponent("config", ComponentKind.CONFIG, "config.json"),
                ArtifactComponent("tokenizer", ComponentKind.TOKENIZER, "tokenizer.json"),
                ArtifactComponent("processor", ComponentKind.PROCESSOR, "processor_config.json"),
                ArtifactComponent("weights", ComponentKind.TEXT_WEIGHTS, "model.safetensors"),
                ArtifactComponent("vision", ComponentKind.VISION_ENCODER, "vision_tower"),
            ),
            support=CapabilityProfile(
                tasks=frozenset({ModelTask.GENERATION}),
                input_modalities=frozenset({Modality.TEXT, Modality.IMAGE, Modality.VIDEO}),
                output_modalities=frozenset({Modality.TEXT}),
            ),
        )
        qwen4_decision, qwen4_plan = runtime.resolver.resolve(
            qwen4_descriptor,
            image_request,
            RuntimeEnvironment(backends=frozenset({"mlx-lm"})),
        )
        self.assertEqual(qwen4_decision.status, SupportStatus.SUPPORTED)
        self.assertEqual(qwen4_plan.backend_adapter, "qwen4-mlx-lm-vision-runtime")


if __name__ == "__main__":
    unittest.main()
