from __future__ import annotations

import json
import shutil
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
from safetensors.numpy import load_file, save_file

from minimlx_runtime.deepseek41_paging import (
    DeepSeekPagingFormatError,
    build_deepseek_expert_store,
    discover_deepseek_experts,
)
from minimlx_runtime.adapters.mlx_lm_standard import StandardTextAdapter
from minimlx_runtime.moe_offload_planner import MoEOffloadDecision
from minimlx_runtime.types import ExecutionPlan, ModelDescriptor


class DeepSeek41PagingDiscoveryTests(unittest.TestCase):
    def _checkpoint(
        self, root: Path, *, omit: str | None = None, scale_alias: str = "scale"
    ) -> dict[str, np.ndarray]:
        (root / "config.json").write_text(
            json.dumps(
                {
                    "model_type": "deepseek_v41",
                    "text_config": {
                        "model_type": "deepseek_v41_text",
                        "n_routed_experts": 2,
                        "num_experts_per_tok": 1,
                        "o_groups": 8,
                    },
                }
            )
        )
        tensors = {}
        for expert in range(2):
            for projection in ("w1", "w2", "w3"):
                for field in ("weight", "scale"):
                    source_field = scale_alias if field == "scale" else field
                    name = f"layers.0.ffn.experts.{expert}.{projection}.{source_field}"
                    if name == omit:
                        continue
                    tensors[name] = np.zeros((2, 4), dtype=np.uint8)
        save_file(tensors, str(root / "model.safetensors"))
        return tensors

    def test_discovers_complete_per_expert_deepseek_layout(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self._checkpoint(root)

            config, layers = discover_deepseek_experts(root)

        self.assertEqual(config["model_type"], "deepseek_v41")
        self.assertEqual(sorted(layers), [0])
        self.assertEqual(len(layers[0]), 12)

    def test_fails_closed_when_any_projection_scale_is_missing(self):
        missing = "layers.0.ffn.experts.1.w3.scale"
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self._checkpoint(root, omit=missing)

            with self.assertRaisesRegex(DeepSeekPagingFormatError, "incomplete expert tensors"):
                discover_deepseek_experts(root)

    def test_accepts_transformers_inverse_scale_alias(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self._checkpoint(root, scale_alias="weight_scale_inv")

            _, layers = discover_deepseek_experts(root)

        self.assertIn((1, "w3", "scale"), layers[0])
        self.assertEqual(
            layers[0][(1, "w3", "scale")][1],
            "layers.0.ffn.experts.1.w3.weight_scale_inv",
        )

    def test_rejects_engram_and_non_deepseek_configs(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self._checkpoint(root)
            config_path = root / "config.json"
            config = json.loads(config_path.read_text())
            config["text_config"]["engram_layer_ids"] = [3]
            config_path.write_text(json.dumps(config))

            with self.assertRaisesRegex(DeepSeekPagingFormatError, "Engram"):
                discover_deepseek_experts(root)

    def test_builder_writes_stacked_sidecar_in_mlx_lm_target_layout(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self._checkpoint(root)

            mlx = types.ModuleType("mlx")
            mlx.__path__ = []
            mx = types.ModuleType("mlx.core")
            mx.array = lambda value: np.asarray(value)
            mx.stack = np.stack
            mx.eval = lambda _values: None
            mx.clear_cache = lambda: None
            mx.save_safetensors = lambda path, values, metadata=None: save_file(
                values, path, metadata=metadata
            )
            mlx.core = mx

            def sanitize(_model, weights):
                converted = {}
                for source, target in (
                    ("w1", "gate_proj"),
                    ("w2", "down_proj"),
                    ("w3", "up_proj"),
                ):
                    for field, output_field in (("weight", "weight"), ("scale", "scales")):
                        converted[
                            f"model.layers.0.mlp.experts.switch_mlp.{target}.{output_field}"
                        ] = np.stack(
                            [
                                weights[f"layers.0.ffn.experts.{expert}.{source}.{field}"]
                                for expert in range(2)
                            ]
                        )
                return converted

            mlx_lm = types.ModuleType("mlx_lm")
            mlx_lm.__path__ = []
            mlx_lm_models = types.ModuleType("mlx_lm.models")
            mlx_lm_models.__path__ = []
            mlx_deepseek = types.ModuleType("mlx_lm.models.deepseek_v41")
            mlx_deepseek.__path__ = []
            checkpoint = types.ModuleType("mlx_lm.models.deepseek_v41.checkpoint")
            checkpoint.sanitize = sanitize

            with patch.dict(
                sys.modules,
                {
                    "mlx": mlx,
                    "mlx.core": mx,
                    "mlx_lm": mlx_lm,
                    "mlx_lm.models": mlx_lm_models,
                    "mlx_lm.models.deepseek_v41": mlx_deepseek,
                    "mlx_lm.models.deepseek_v41.checkpoint": checkpoint,
                },
            ):
                output = build_deepseek_expert_store(root)
                self.assertEqual(build_deepseek_expert_store(root), output)
                (output / "experts" / "layer_0000.safetensors").unlink()
                with self.assertRaisesRegex(
                    DeepSeekPagingFormatError, "incomplete or corrupt"
                ):
                    build_deepseek_expert_store(root)
                shutil.rmtree(output)

            # Rebuild after proving that a stale manifest does not mask missing shards.
            with patch.dict(
                sys.modules,
                {
                    "mlx": mlx,
                    "mlx.core": mx,
                    "mlx_lm": mlx_lm,
                    "mlx_lm.models": mlx_lm_models,
                    "mlx_lm.models.deepseek_v41": mlx_deepseek,
                    "mlx_lm.models.deepseek_v41.checkpoint": checkpoint,
                },
            ):
                output = build_deepseek_expert_store(root)

            tensors = load_file(str(output / "experts" / "layer_0000.safetensors"))
            expected = "model.layers.0.mlp.experts.switch_mlp.gate_proj.weight"
            self.assertIn(expected, tensors)
            self.assertEqual(tensors[expected].shape, (2, 2, 4))
            self.assertIn(
                "model.layers.0.mlp.experts.switch_mlp.down_proj.scales", tensors
            )
            self.assertNotIn(
                "language_model.layers.0.ffn.experts.1.gate_proj.weight",
                tensors,
            )

    def test_low_memory_adapter_uses_minimlx_sidecar_and_releases_store(self):
        with tempfile.TemporaryDirectory() as directory:
            model_root = Path(directory)
            descriptor = ModelDescriptor(
                model_dir=str(model_root),
                model_type="deepseek_v41_text",
                architecture="DeepseekV41ForCausalLM",
                tokenizer_family="huggingface",
                metadata={
                    "is_deepseek41_flash": True,
                    "deepseek41_text_compatible": True,
                    "total_weight_bytes": 100,
                },
            )
            plan = ExecutionPlan(
                phase="decode", backend_adapter="mlx-lm-standard-runtime"
            )
            expert_store = model_root / ".minimlx-deepseek41-mlx-lm-experts"
            expert_store.mkdir()
            calls = {}
            pager = types.ModuleType("minimlx_runtime.omlx_kernels.moe_expert_offload")
            pager.apply_moe_expert_offload = lambda model, path, **kwargs: (
                calls.update(model=model, path=path, **kwargs) or 2
            )
            pager.materialize_offload_state = lambda _model: 2
            pager.release_moe_offload_stores = Mock(return_value=1)
            adapter = StandardTextAdapter()
            model = object()
            fake_mlx_lm = types.ModuleType("mlx_lm")
            fake_mlx_lm.load = Mock()

            with (
                patch.dict(sys.modules, {"mlx_lm": fake_mlx_lm}),
                patch(
                    "minimlx_runtime.deepseek41_mlx_lm.load_deepseek41_mlx_lm",
                    return_value=(model, object()),
                ) as deepseek_load,
                patch.object(
                    StandardTextAdapter,
                    "_plan_deepseek41_offload",
                    return_value=MoEOffloadDecision(True, 0.2, 100, "fits with paging"),
                ),
                patch(
                    "minimlx_runtime.deepseek41_paging.build_deepseek_expert_store",
                    return_value=expert_store,
                ) as build_store,
                patch.dict(
                    sys.modules,
                    {"minimlx_runtime.omlx_kernels.moe_expert_offload": pager},
                ),
            ):
                adapter.load(descriptor, plan)
                self.assertTrue(adapter._deepseek41_offload_active)
                self.assertEqual(deepseek_load.call_args.args[0], str(model_root))
                self.assertTrue(deepseek_load.call_args.kwargs["lazy"])
                build_store.assert_called_once_with(model_root.resolve())
                self.assertIs(calls["model"], model)
                self.assertEqual(calls["path"], expert_store)
                self.assertEqual(calls["resident_fraction"], 0.2)
                adapter.unload()

            pager.release_moe_offload_stores.assert_called_once_with(model)

    def test_high_memory_adapter_keeps_regular_load_without_building_sidecar(self):
        with tempfile.TemporaryDirectory() as directory:
            model_root = Path(directory)
            descriptor = ModelDescriptor(
                model_dir=str(model_root),
                model_type="deepseek_v41_text",
                architecture="DeepseekV41ForCausalLM",
                tokenizer_family="huggingface",
                metadata={
                    "is_deepseek41_flash": True,
                    "deepseek41_text_compatible": True,
                    "total_weight_bytes": 100,
                },
            )
            adapter = StandardTextAdapter()
            fake_mlx_lm = types.ModuleType("mlx_lm")
            fake_mlx_lm.load = Mock()
            with (
                patch.dict(sys.modules, {"mlx_lm": fake_mlx_lm}),
                patch(
                    "minimlx_runtime.deepseek41_mlx_lm.load_deepseek41_mlx_lm",
                    return_value=(object(), object()),
                ) as deepseek_load,
                patch.object(
                    StandardTextAdapter,
                    "_plan_deepseek41_offload",
                    return_value=None,
                ),
                patch(
                    "minimlx_runtime.deepseek41_paging.build_deepseek_expert_store"
                ) as build_store,
            ):
                adapter.load(descriptor)

            deepseek_load.assert_called_once_with(str(model_root), lazy=False)
            build_store.assert_not_called()

if __name__ == "__main__":
    unittest.main()
