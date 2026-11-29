from __future__ import annotations

import json
import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from tools.legacy_deepseek_adapter import DeepSeek41Adapter
from minimlx_runtime.adapters.deepseek41_mlx_lm import DeepSeek41MLXLmAdapter
from minimlx_runtime.adapters.mlx_lm_standard import StandardTextAdapter
from minimlx_runtime.registry import (
    CapabilityResolver,
    ModelRegistry,
    builtin_provider_registry,
    describe_model,
)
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
    ExecutionPlan,
)
from minimlx_runtime.moe_offload_planner import MoEOffloadDecision


class DeepSeek41TextRouteTests(unittest.TestCase):
    def _descriptor(self, **metadata):
        return ModelDescriptor(
            model_dir="/models/deepseek-v4.1-text",
            model_type="deepseek_v41_text",
            architecture="DeepseekV41ForCausalLM",
            tokenizer_family="huggingface",
            metadata={
                "repository_id": "mlx-community/deepseek-v4.1-text",
                "is_deepseek41_flash": True,
                "has_vision": False,
                "has_video": False,
                "has_engram": False,
                "has_engram_config": False,
                "deepseek41_text_compatible": True,
                **metadata,
            },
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

    def test_compatible_text_only_checkpoint_uses_mlx_lm(self):
        descriptor = self._descriptor()
        self.assertTrue(StandardTextAdapter.can_load(descriptor))
        self.assertFalse(DeepSeek41Adapter.can_load(descriptor))
        self.assertEqual(
            ModelRegistry([DeepSeek41Adapter(), StandardTextAdapter()])
            .resolve(descriptor)
            .name,
            "mlx-lm-standard",
        )

        decision, plan = CapabilityResolver(builtin_provider_registry()).resolve(
            descriptor,
            InferenceRequest(
                ModelTask.GENERATION,
                (InputMessage("user", (ContentPart(Modality.TEXT, text="hello"),)),),
            ),
            RuntimeEnvironment(backends=frozenset({"mlx-lm"})),
        )
        self.assertEqual(decision.status, SupportStatus.SUPPORTED, decision.reason)
        self.assertEqual(plan.backend_adapter, "mlx-lm-standard-runtime")

    def test_legacy_vlm_install_does_not_steal_mlx_lm_text_route(self):
        decision, plan = CapabilityResolver(builtin_provider_registry()).resolve(
            self._descriptor(),
            InferenceRequest(
                ModelTask.GENERATION,
                (InputMessage("user", (ContentPart(Modality.TEXT, text="hello"),)),),
            ),
            RuntimeEnvironment(backends=frozenset({"mlx-lm", "mlx-vlm"})),
        )

        self.assertEqual(decision.status, SupportStatus.SUPPORTED, decision.reason)
        self.assertEqual(plan.backend_adapter, "mlx-lm-standard-runtime")
        self.assertEqual(plan.family_adapter, "mlx-lm-standard")

    def test_refuses_vision_video_and_engram_checkpoints(self):
        for metadata in (
            {"has_vision": True},
            {"has_video": True},
            {"has_engram": True},
            {"has_engram_config": True},
        ):
            with self.subTest(metadata=metadata):
                self.assertFalse(StandardTextAdapter.can_load(self._descriptor(**metadata)))

    def test_discovery_tracks_declared_engram_layers(self):
        with tempfile.TemporaryDirectory() as directory:
            model_dir = Path(directory)
            (model_dir / "config.json").write_text(
                json.dumps(
                    {
                        "model_type": "deepseek_v41_text",
                        "architectures": ["DeepseekV41ForCausalLM"],
                        "engram_layer_ids": [3],
                    }
                )
            )
            descriptor = describe_model(model_dir)

        self.assertTrue(descriptor.metadata["has_engram_config"])
        self.assertIn("engram_memory", descriptor.capabilities)
        self.assertFalse(StandardTextAdapter.can_load(descriptor))

    def test_nested_text_config_routes_text_only_deepseek_to_mlx_lm(self):
        with tempfile.TemporaryDirectory() as directory:
            model_dir = Path(directory)
            (model_dir / ".minimlx-repo-id").write_text("unrelated/repo-name")
            (model_dir / "config.json").write_text(
                json.dumps(
                    {
                        "model_type": "deepseek_v41",
                        "architectures": ["DeepseekV41ForCausalLM"],
                        "text_config": {
                            "model_type": "deepseek_v41_text",
                            "num_experts": 384,
                            "num_experts_per_tok": 6,
                        },
                    }
                )
            )
            descriptor = describe_model(model_dir)

        self.assertEqual(descriptor.metadata["text_model_type"], "deepseek_v41_text")
        self.assertTrue(descriptor.metadata["deepseek41_text_compatible"])
        self.assertTrue(StandardTextAdapter.can_load(descriptor))
        self.assertFalse(DeepSeek41Adapter.can_load(descriptor))

    def test_invalid_nested_text_config_fails_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            model_dir = Path(directory)
            (model_dir / "config.json").write_text(
                json.dumps(
                    {
                        "model_type": "deepseek_v41",
                        "architectures": ["DeepseekV41ForCausalLM"],
                        "text_config": "invalid",
                    }
                )
            )
            descriptor = describe_model(model_dir)

        self.assertEqual(descriptor.metadata["text_model_type"], "deepseek_v41")
        self.assertFalse(descriptor.metadata["deepseek41_text_compatible"])
        self.assertFalse(StandardTextAdapter.can_load(descriptor))

    def test_deepseek_vision_layers_discover_mlx_lm_vision_route(self):
        with tempfile.TemporaryDirectory() as directory:
            model_dir = Path(directory)
            (model_dir / "config.json").write_text(
                json.dumps(
                    {
                        "model_type": "deepseek_v41",
                        "architectures": ["DeepseekV4ForConditionalGeneration"],
                        "vision_n_layers": 12,
                        "vision_dim": 1024,
                        "text_config": {
                            "model_type": "deepseek_v41_text",
                            "hidden_size": 4096,
                            "vocab_size": 129280,
                        },
                    }
                )
            )
            (model_dir / "tokenizer.json").write_text("{}")
            (model_dir / "model.safetensors").touch()
            (model_dir / "model.safetensors.index.json").write_text(
                json.dumps(
                    {
                        "weight_map": {
                            "layers.0.ffn.gate.weight": "model.safetensors",
                            "vision.patch_embed.proj.weight": "model.safetensors",
                            "aligner.w1.weight": "model.safetensors",
                        }
                    }
                )
            )
            descriptor = describe_model(model_dir)

        self.assertTrue(descriptor.metadata["has_vision"])
        self.assertTrue(descriptor.metadata["deepseek41_vision_compatible"])
        self.assertFalse(descriptor.metadata["deepseek41_text_compatible"])
        self.assertTrue(DeepSeek41MLXLmAdapter.can_load(descriptor))
        decision, plan = CapabilityResolver(builtin_provider_registry()).resolve(
            descriptor,
            InferenceRequest(
                ModelTask.GENERATION,
                (
                    InputMessage(
                        "user",
                        (
                            ContentPart(Modality.TEXT, text="describe"),
                            ContentPart(Modality.IMAGE, data_base64="aW1hZ2U="),
                        ),
                    ),
                ),
            ),
            RuntimeEnvironment(backends=frozenset({"mlx-lm"})),
        )

        self.assertEqual(decision.status, SupportStatus.SUPPORTED, decision.reason)
        self.assertEqual(plan.family_adapter, "deepseek41-mlx-lm-vision")
        self.assertEqual(plan.backend_adapter, "deepseek41-mlx-lm-runtime")

    def test_deepseek_memory_fit_keeps_normal_mlx_lm_loading(self):
        descriptor = self._descriptor(total_weight_bytes=100)
        fake_mlx_lm = types.SimpleNamespace(load=Mock(return_value=(object(), object())))
        adapter = StandardTextAdapter()
        with (
            patch.dict(sys.modules, {"mlx_lm": fake_mlx_lm}),
            patch(
                "minimlx_runtime.deepseek41_mlx_lm.load_deepseek41_mlx_lm",
                return_value=(object(), object()),
            ) as deepseek_load,
            patch.object(
                StandardTextAdapter,
                "_plan_deepseek41_offload",
                return_value=MoEOffloadDecision(False, 1.0, 125, "fits"),
            ),
        ):
            adapter.load(descriptor)
        self.assertFalse(deepseek_load.call_args.kwargs["lazy"])

    def test_deepseek_paging_uses_lazy_mlx_lm_and_minimlx_expert_pager(self):
        descriptor = self._descriptor(total_weight_bytes=100)
        fake_mlx_lm = types.SimpleNamespace(load=Mock(return_value=(object(), object())))
        pager = types.ModuleType("minimlx_runtime.moe_offload_planner")
        calls = {}
        pager.apply_moe_expert_offload = lambda model, path, **kwargs: (
            calls.update(model=model, path=path, **kwargs) or 2
        )
        pager.materialize_offload_state = lambda _model: 2
        pager.release_moe_offload_stores = lambda _model: 2
        expert_store = Path(descriptor.model_dir) / ".minimlx-deepseek41-mlx-lm-experts"
        adapter = StandardTextAdapter()
        with (
            patch.dict(
                sys.modules,
                {
                    "mlx_lm": fake_mlx_lm,
                    "minimlx_runtime.omlx_kernels.moe_expert_offload": pager,
                },
            ),
            patch(
                "minimlx_runtime.deepseek41_mlx_lm.load_deepseek41_mlx_lm",
                return_value=(object(), object()),
            ) as deepseek_load,
            patch.object(
                StandardTextAdapter,
                "_plan_deepseek41_offload",
                return_value=MoEOffloadDecision(True, 0.2, 100, "needs paging"),
            ),
            patch(
                "minimlx_runtime.deepseek41_paging.build_deepseek_expert_store",
                return_value=expert_store,
            ) as build_store,
        ):
            adapter.load(descriptor, ExecutionPlan(phase="decode", backend_adapter="mlx-lm-standard-runtime"))
            self.assertTrue(deepseek_load.call_args.kwargs["lazy"])
            self.assertEqual(calls["resident_fraction"], 0.2)
            self.assertEqual(calls["path"], expert_store)
            build_store.assert_called_once_with(Path(descriptor.model_dir).resolve())
            adapter.unload()

    def test_deepseek_memory_planner_uses_checkpoint_pager_estimate(self):
        descriptor = self._descriptor(total_weight_bytes=1_000)
        estimator = Mock(side_effect=lambda _path, _full, resident_fraction: 100 + int(900 * resident_fraction))
        snapshot = types.SimpleNamespace(total_bytes=1_000, available_bytes=200)
        model_root = Path(tempfile.gettempdir()) / "deepseek-admission-test"
        with (
            patch(
                "minimlx_runtime.moe_offload_planner.estimate_offload_admission_bytes",
                estimator,
            ),
            patch.dict(os.environ, {"MINIMLX_DEEPSEEK41_OFFLOAD": "auto"}),
            patch("minimlx_runtime.api.memory.read_system_memory", return_value=snapshot),
            patch("minimlx_runtime.api.memory.memory_reserve_bytes", return_value=0),
        ):
            decision = StandardTextAdapter._plan_deepseek41_offload(
                descriptor, None, model_root
            )
        self.assertTrue(decision.use_offload)
        self.assertTrue(estimator.called)


if __name__ == "__main__":
    unittest.main()
