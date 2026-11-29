import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from minimlx_runtime.adapters.mlx_lm_standard import StandardTextAdapter, _expert_cache_bytes
from minimlx_runtime.registry import CapabilityResolver, builtin_provider_registry, describe_model
from minimlx_runtime.types import ModelTask, Modality, ModelStructure
from minimlx_runtime.types import (
    ComponentKind,
    ContentPart,
    InferenceRequest,
    InputMessage,
    RuntimeEnvironment,
    SupportStatus,
)


class Qwen38DiscoveryTests(unittest.TestCase):
    def test_paged_expert_cache_uses_12_gib_default_and_user_setting(self) -> None:
        with patch.dict("os.environ", {}, clear=True):
            self.assertEqual(_expert_cache_bytes(), 12 * 1024**3)
        with patch.dict("os.environ", {"MINIMLX_EXPERT_CACHE_GB": "16"}, clear=True):
            self.assertEqual(_expert_cache_bytes(), 16 * 1024**3)

    def test_qwen38_flash_next_is_marked_as_offload_candidate(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            model_dir = Path(directory)
            (model_dir / "config.json").write_text(
                json.dumps(
                    {
                        "model_type": "qwen3_next",
                        "architectures": ["Qwen3NextForCausalLM"],
                        "num_experts": 64,
                        "num_experts_per_tok": 4,
                    }
                )
            )
            (model_dir / "model-00001.safetensors").write_bytes(b"weights")
            (model_dir / ".minimlx-repo-id").write_text(
                "mlx-community/Qwen3.8-Flash-Next-4bit"
            )

            descriptor = describe_model(model_dir)

            self.assertTrue(descriptor.metadata["is_qwen38_flash_next"])
            self.assertEqual(descriptor.metadata["total_weight_bytes"], 7)
            self.assertIn("ssd_offload_candidate", descriptor.capabilities)
            self.assertIn(ModelStructure.MOE, descriptor.support.structures)
            self.assertEqual(descriptor.support.tasks, {ModelTask.GENERATION})
            self.assertEqual(descriptor.support.input_modalities, {Modality.TEXT})

    def test_standard_adapter_uses_lazy_loader_and_offload_session(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            model_dir = Path(directory)
            (model_dir / "config.json").write_text(
                json.dumps(
                    {
                        "model_type": "qwen3_next",
                        "architectures": ["Qwen3NextForCausalLM"],
                    }
                )
            )
            header = json.dumps(
                {"layer.weight": {"dtype": "U8", "shape": [2], "data_offsets": [0, 2]}},
                separators=(",", ":"),
            ).encode()
            (model_dir / "model-00001.safetensors").write_bytes(
                len(header).to_bytes(8, "little") + header + b"ok"
            )
            (model_dir / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"layer.weight": "model-00001.safetensors"}})
            )
            paged_root = model_dir / ".minimlx-ssd"
            (paged_root / "experts").mkdir(parents=True)
            (paged_root / "offload_index.json").write_text("{}")
            expert_header = json.dumps(
                {
                    "e0.gate_proj.weight": {
                        "dtype": "F16",
                        "shape": [2, 2],
                        "data_offsets": [0, 8],
                    }
                },
                separators=(",", ":"),
            ).encode()
            (paged_root / "experts" / "layer_0000.safetensors").write_bytes(
                len(expert_header).to_bytes(8, "little")
                + expert_header
                + b"\0" * 8
            )
            descriptor = describe_model(model_dir)
            seen: dict = {}
            fake_module = types.SimpleNamespace(
                load=lambda path, **kwargs: (
                    seen.update(path=path, kwargs=kwargs) or (object(), object())
                )
            )

            with patch.dict(sys.modules, {"mlx_lm": fake_module}), patch.dict(
                "os.environ",
                {
                    "MINIMLX_QWEN38_OFFLOAD": "auto",
                    "MINIMLX_QWEN38_CUSTOM_EXECUTOR": "0",
                },
                clear=False,
            ), patch(
                "minimlx_runtime.adapters.mlx_lm_standard.read_system_memory",
                return_value=types.SimpleNamespace(
                    total_bytes=32 * 1024**3,
                    available_bytes=0,
                ),
            ), patch(
                "minimlx_runtime.api.memory.memory_reserve_bytes",
                return_value=0,
            ):
                adapter = StandardTextAdapter().load(descriptor)

            self.assertTrue(seen["kwargs"]["lazy"])
            self.assertIsNotNone(adapter.offload_session)
            adapter.unload()

    def test_auto_mode_keeps_qwen38_in_regular_load_when_memory_is_sufficient(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            model_dir = Path(directory)
            (model_dir / "config.json").write_text(
                json.dumps(
                    {
                        "model_type": "qwen3_next",
                        "architectures": ["Qwen3NextForCausalLM"],
                        "num_experts": 64,
                        "num_experts_per_tok": 4,
                    }
                )
            )
            (model_dir / "model-00001.safetensors").write_bytes(b"weights")
            (model_dir / ".minimlx-repo-id").write_text(
                "mlx-community/Qwen3.8-Flash-Next-4bit"
            )
            descriptor = describe_model(model_dir)
            seen: dict = {}
            fake_module = types.SimpleNamespace(
                load=lambda path, **kwargs: (
                    seen.update(path=path, kwargs=kwargs) or (object(), object())
                )
            )
            snapshot = types.SimpleNamespace(
                total_bytes=1024,
                available_bytes=900,
            )

            with (
                patch.dict(sys.modules, {"mlx_lm": fake_module}),
                patch.dict("os.environ", {"MINIMLX_QWEN38_OFFLOAD": "auto"}),
                patch(
                    "minimlx_runtime.adapters.mlx_lm_standard.read_system_memory",
                    return_value=snapshot,
                ),
                patch(
                    "minimlx_runtime.api.memory.memory_reserve_bytes",
                    return_value=100,
                ),
            ):
                adapter = StandardTextAdapter().load(descriptor)

            self.assertEqual(seen["path"], str(model_dir.resolve()))
            self.assertFalse(seen["kwargs"].get("lazy", False))
            self.assertIsNone(adapter.offload_session)
            self.assertFalse((model_dir / ".minimlx-ssd").exists())
            adapter.unload()

    def test_qwen4_managed_ssd_checkpoint_uses_paged_executor(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory)
            config = {
                "model_type": "qwen4_exp",
                "architectures": ["Qwen4ExpForConditionalGeneration"],
                "text_config": {"num_experts": 8, "num_experts_per_tok": 2},
            }
            (source / "config.json").write_text(json.dumps(config))
            (source / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"model.layers.0.weight": "model.safetensors"}})
            )
            (source / "model.safetensors").write_bytes(b"source")
            paged = source / ".minimlx-ssd"
            (paged / "experts").mkdir(parents=True)
            (paged / "config.json").write_text(json.dumps(config))
            (paged / "resident-0001.safetensors").write_bytes(b"resident")
            (paged / "offload_index.json").write_text("{}")
            expert_header = json.dumps(
                {
                    "e0.gate_proj.weight": {
                        "dtype": "F16", "shape": [1], "data_offsets": [0, 2]
                    },
                    "e0.up_proj.weight": {
                        "dtype": "F16", "shape": [1], "data_offsets": [2, 4]
                    },
                    "e0.down_proj.weight": {
                        "dtype": "F16", "shape": [1], "data_offsets": [4, 6]
                    },
                },
                separators=(",", ":"),
            ).encode()
            expert_header += b" " * ((-len(expert_header)) % 8)
            (paged / "experts" / "layer_0000.safetensors").write_bytes(
                len(expert_header).to_bytes(8, "little")
                + expert_header
                + b"\0" * 6
            )
            descriptor = describe_model(paged)
            seen: dict = {}
            fake_mlx_lm = types.SimpleNamespace(
                load=lambda path, **kwargs: (
                    seen.update(normal_path=path, kwargs=kwargs)
                    or (object(), object())
                )
            )
            fake_executor = types.SimpleNamespace(
                load_qwen38_offload_model=lambda path, session, **kwargs: (
                    seen.update(paged_path=path, session=session)
                    or (object(), object())
                )
            )
            fake_projection = types.SimpleNamespace(
                install_qwen4_batch_invariant_projections=lambda _model: 0
            )

            with (
                patch.dict(sys.modules, {"mlx_lm": fake_mlx_lm}),
                patch.dict(
                    sys.modules,
                    {
                        "minimlx_runtime.qwen38_executor": fake_executor,
                        "minimlx_runtime.qwen4_quantized_projection": fake_projection,
                    },
                ),
                patch.dict("os.environ", {"MINIMLX_EXPERT_CACHE_GB": "1"}),
            ):
                adapter = StandardTextAdapter().load(descriptor)

            self.assertEqual(seen["paged_path"], str(paged.resolve()))
            self.assertNotIn("normal_path", seen)
            self.assertEqual(seen["session"].cache.capacity_bytes, 1024**3)
            self.assertIsNotNone(adapter.offload_session)
            adapter.unload()

    def test_qwen4_source_checkpoint_keeps_regular_mlx_lm_load(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            model_dir = Path(directory)
            (model_dir / "config.json").write_text(
                json.dumps({
                    "model_type": "qwen4_exp",
                    "architectures": ["Qwen4ExpForConditionalGeneration"],
                    "text_config": {"num_experts": 8, "num_experts_per_tok": 2},
                })
            )
            (model_dir / "model.safetensors").write_bytes(b"weights")
            (model_dir / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"model.layers.0.weight": "model.safetensors"}})
            )
            (model_dir / ".minimlx-ssd").mkdir()
            descriptor = describe_model(model_dir)
            seen: dict = {}
            fake_mlx_lm = types.SimpleNamespace(
                load=lambda path, **kwargs: (
                    seen.update(path=path, kwargs=kwargs) or (object(), object())
                )
            )
            fake_projection = types.SimpleNamespace(
                install_qwen4_batch_invariant_projections=lambda _model: 0
            )

            with patch.dict(
                sys.modules,
                {
                    "mlx_lm": fake_mlx_lm,
                    "minimlx_runtime.qwen4_quantized_projection": fake_projection,
                },
            ):
                adapter = StandardTextAdapter().load(descriptor)

            self.assertEqual(seen["path"], str(model_dir.resolve()))
            self.assertIsNone(adapter.offload_session)
            adapter.unload()

    def test_qwen4_exp_splits_text_and_vision_routes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            model_dir = Path(directory)
            (model_dir / "config.json").write_text(
                json.dumps(
                    {
                        "model_type": "qwen4_exp",
                        "architectures": ["Qwen4ExpForConditionalGeneration"],
                        "text_config": {"num_experts": 512, "num_experts_per_tok": 10},
                        "vision_config": {"depth": 2},
                    }
                )
            )
            for filename in (
                "tokenizer.json",
                "processor_config.json",
                "model.safetensors",
            ):
                (model_dir / filename).write_bytes(b"fixture")
            (model_dir / "model.safetensors.index.json").write_text(
                json.dumps(
                    {
                        "weight_map": {
                            "model.visual.patch_embed.weight": "model.safetensors",
                            "model.language_model.layers.0.weight": "model.safetensors",
                        }
                    }
                )
            )
            descriptor = describe_model(model_dir)
            request = InferenceRequest(
                ModelTask.GENERATION,
                (InputMessage("user", (ContentPart(Modality.TEXT, text="hello"),)),),
            )
            decision, plan = CapabilityResolver(builtin_provider_registry()).resolve(
                descriptor,
                request,
                RuntimeEnvironment(backends=frozenset({"mlx-vlm", "mlx-lm"})),
            )

            self.assertTrue(descriptor.metadata["is_qwen38_flash_next"])
            self.assertIn(ComponentKind.VISION_ENCODER, {
                component.kind for component in descriptor.components
            })
            self.assertEqual(decision.status, SupportStatus.SUPPORTED)
            self.assertEqual(plan.family_adapter, "qwen4-mlx-lm-vision")
            self.assertEqual(plan.backend_adapter, "qwen4-mlx-lm-vision-runtime")

            image_request = InferenceRequest(
                ModelTask.GENERATION,
                (InputMessage("user", (ContentPart(Modality.IMAGE, uri="file:///tmp/image.png"),)),),
            )
            image_decision, image_plan = CapabilityResolver(
                builtin_provider_registry()
            ).resolve(
                descriptor,
                image_request,
                RuntimeEnvironment(backends=frozenset({"mlx-vlm", "mlx-lm"})),
            )
            self.assertEqual(image_decision.status, SupportStatus.SUPPORTED)
            self.assertEqual(image_plan.family_adapter, "qwen4-mlx-lm-vision")
            self.assertEqual(image_plan.backend_adapter, "qwen4-mlx-lm-vision-runtime")

    def test_deepseek41_flash_is_detected_as_a_distinct_offload_family(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            model_dir = Path(directory)
            (model_dir / ".minimlx-repo-id").write_text(
                "deepseek-ai/DeepSeek-V4.1-Flash-1017"
            )
            (model_dir / "config.json").write_text(
                json.dumps(
                    {
                        "model_type": "deepseek_v41",
                        "architectures": ["DeepseekV41ForCausalLM"],
                        "text_config": {"num_experts": 384, "num_experts_per_tok": 6},
                        "vision_config": {"depth": 32},
                    }
                )
            )
            for filename in (
                "tokenizer.json",
                "processor_config.json",
                "model.safetensors",
                "model-engram-1-weight.safetensors",
                "model-sparse-indexer.safetensors",
                "model-dspark.safetensors",
            ):
                (model_dir / filename).write_bytes(b"fixture")
            (model_dir / "model.safetensors.index.json").write_text(
                json.dumps(
                    {
                        "weight_map": {
                            "model.layers.0.weight": "model.safetensors",
                            "model.visual.patch_embed.weight": "model.safetensors",
                            "model.engram.table": "model-engram-1-weight.safetensors",
                            "model.attention.indexer": "model-sparse-indexer.safetensors",
                            "model.dspark.draft": "model-dspark.safetensors",
                        }
                    }
                )
            )

            descriptor = describe_model(model_dir)

            self.assertTrue(descriptor.metadata["is_deepseek41_flash"])
            self.assertIn("engram_memory", descriptor.capabilities)
            self.assertIn("dspark_mtp", descriptor.capabilities)
            self.assertEqual(descriptor.metadata["num_experts"], 384)
            self.assertTrue(descriptor.metadata["has_engram"])
            self.assertTrue(descriptor.metadata["has_sparse_indexer"])
            self.assertTrue(descriptor.metadata["has_dspark"])
            self.assertIn("dspark_mtp", descriptor.capabilities)
            request = InferenceRequest(
                ModelTask.GENERATION,
                (InputMessage("user", (ContentPart(Modality.TEXT, text="hello"),)),),
            )
            decision, plan = CapabilityResolver(builtin_provider_registry()).resolve(
                descriptor,
                request,
                RuntimeEnvironment(backends=frozenset({"mlx-vlm"})),
            )
            self.assertEqual(decision.status, SupportStatus.DEPENDENCY_BLOCKED)

    def test_deepseek_repository_name_does_not_infer_model_capabilities(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            model_dir = Path(directory)
            (model_dir / ".minimlx-repo-id").write_text(
                "deepseek-ai/DeepSeek-V4.1-Flash-1017"
            )
            (model_dir / "config.json").write_text(
                json.dumps(
                    {
                        "model_type": "llama",
                        "architectures": ["LlamaForCausalLM"],
                    }
                )
            )

            descriptor = describe_model(model_dir)

        self.assertFalse(descriptor.metadata["is_deepseek41_flash"])
        self.assertNotIn("dspark_mtp", descriptor.capabilities)


if __name__ == "__main__":
    unittest.main()
