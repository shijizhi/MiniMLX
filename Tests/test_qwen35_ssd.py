import tempfile
import unittest
import json
from pathlib import Path
from types import ModuleType, SimpleNamespace
import sys
from unittest.mock import patch

from minimlx_runtime.adapters.qwen35 import Qwen35Adapter
from minimlx_runtime.adapters.mlx_lm_standard import StandardTextAdapter
from minimlx_runtime.moe_offload_planner import MoEOffloadDecision
from minimlx_runtime.types import Acceleration, ExecutionPlan


class Qwen35PagingTests(unittest.TestCase):
    def test_qwen35_pager_maps_the_mlx_lm_model_tree_only(self):
        from minimlx_runtime.qwen35_paging import (
            qwen35_expert_checkpoint_prefix,
        )

        checkpoint_path = (
            "language_model.model.layers.7.mlp.switch_mlp.gate_proj.weight"
        )

        class Store:
            def has(self, name):
                return name == checkpoint_path

        self.assertEqual(
            qwen35_expert_checkpoint_prefix(
                Store(), "model.language_model.layers.7.mlp.switch_mlp"
            ),
            "language_model.model.layers.7.mlp.switch_mlp",
        )
        # The old VLM tree alias is no longer part of the production pager.
        legacy_vlm_path = "model.model.language_model.layers.7.mlp.switch_mlp"
        self.assertEqual(
            qwen35_expert_checkpoint_prefix(Store(), legacy_vlm_path), legacy_vlm_path
        )

    def test_mtp_and_dflash_conflict_fails_before_model_inspection(self):
        adapter = Qwen35Adapter()
        plan = SimpleNamespace(
            accelerations=frozenset({Acceleration.MTP, Acceleration.DFLASH}),
        )

        with self.assertRaisesRegex(ValueError, "select one acceleration"):
            adapter.load(None, plan)

        self.assertIsNone(adapter.model)
        self.assertIsNone(adapter._mtp_draft_model)
        self.assertIsNone(adapter._dflash_draft_model)

    @staticmethod
    def _write_safetensors(path: Path, tensors: dict[str, tuple[str, list[int], bytes]]) -> None:
        header = {"__metadata__": {"format": "mlx"}}
        payload = bytearray()
        for name, (dtype, shape, data) in tensors.items():
            start = len(payload)
            payload.extend(data)
            header[name] = {
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [start, len(payload)],
            }
        encoded = json.dumps(header, separators=(",", ":")).encode()
        encoded += b" " * ((-len(encoded)) % 8)
        path.write_bytes(len(encoded).to_bytes(8, "little") + encoded + payload)

    def test_qwen35_repacker_keeps_nonexpert_weights_and_stores_stacks_by_layer(self):
        from minimlx_runtime.qwen35_paging import _tensor_header, prepare_qwen35_ssd_checkpoint

        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory)
            (source / "config.json").write_text(json.dumps({
                "model_type": "qwen3_5_moe",
                "text_config": {"num_experts": 2},
            }))
            tensors = {
                "language_model.model.embed_tokens.weight": ("U8", [2], b"ab"),
                "mtp.layers.0.weight": ("U8", [1], b"m"),
            }
            weight_map = {
                "language_model.model.embed_tokens.weight": "model-00001.safetensors",
                "mtp.layers.0.weight": "model-00001.safetensors",
            }
            for projection in ("gate_proj", "up_proj", "down_proj"):
                for field, dtype, payload in (
                    ("weight", "U8", b"12"),
                    ("scales", "F32", b"12345678"),
                ):
                    name = (
                        "language_model.model.layers.0.mlp.switch_mlp."
                        f"{projection}.{field}"
                    )
                    tensors[name] = (dtype, [2, 1, 1], payload)
                    weight_map[name] = "model-00001.safetensors"
            self._write_safetensors(source / "model-00001.safetensors", tensors)
            (source / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))

            managed = prepare_qwen35_ssd_checkpoint(source)

            resident_header = _tensor_header(managed / "model-resident-0001.safetensors")[1]
            expert_header = _tensor_header(managed / "model-experts-layer-0000.safetensors")[1]
            self.assertIn("mtp.layers.0.weight", resident_header)
            self.assertIn("language_model.model.embed_tokens.weight", resident_header)
            self.assertIn(
                "language_model.model.layers.0.mlp.switch_mlp.gate_proj.weight",
                expert_header,
            )
            self.assertEqual(json.loads((managed / "offload_index.json").read_text())["layers"], [0])

    def test_qwen35_moe_memory_fit_keeps_standard_load_without_importing_pager(self):
        with tempfile.TemporaryDirectory() as directory:
            model_dir = Path(directory)
            (model_dir / "model-00001.safetensors").write_bytes(b"weights")
            descriptor = SimpleNamespace(
                model_type="qwen3_5_moe",
                metadata={"total_weight_bytes": 7},
            )
            snapshot = SimpleNamespace(
                total_bytes=1024,
                available_bytes=900,
            )
            with (
                patch(
                    "minimlx_runtime.api.memory.read_system_memory",
                    return_value=snapshot,
                ),
                patch(
                    "minimlx_runtime.api.memory.memory_reserve_bytes",
                    return_value=100,
                ),
            ):
                decision = Qwen35Adapter._plan_qwen35_offload(
                    model_dir,
                    descriptor,
                    dflash_draft_path=None,
                )
            self.assertFalse(decision.use_offload)
            self.assertEqual(decision.reason, "full model fits the safe memory budget")

    def test_qwen35_mtp_paging_admission_counts_the_external_draft(self):
        with tempfile.TemporaryDirectory() as directory:
            model_root = Path(directory) / "target"
            draft_root = Path(directory) / "draft"
            model_root.mkdir()
            draft_root.mkdir()
            (model_root / "model-00001.safetensors").write_bytes(b"t" * 100)
            (draft_root / "draft.safetensors").write_bytes(b"d" * 20)
            descriptor = SimpleNamespace(
                model_type="qwen3_5_moe",
                metadata={"total_weight_bytes": 100},
            )
            snapshot = SimpleNamespace(total_bytes=1000, available_bytes=100)
            with (
                patch.dict("os.environ", {"MINIMLX_QWEN35_OFFLOAD": "auto"}),
                patch(
                    "minimlx_runtime.moe_offload_planner.estimate_offload_admission_bytes",
                    side_effect=lambda _root, _total, resident_fraction: int(
                        30 + 70 * resident_fraction
                    ),
                ),
                patch(
                    "minimlx_runtime.api.memory.read_system_memory",
                    return_value=snapshot,
                ),
                patch(
                    "minimlx_runtime.api.memory.memory_reserve_bytes",
                    return_value=0,
                ),
            ):
                decision = Qwen35Adapter._plan_qwen35_offload(
                    model_root,
                    descriptor,
                    dflash_draft_path=None,
                    mtp_draft_path=str(draft_root),
                )

            self.assertTrue(decision.use_offload)
            self.assertLessEqual(decision.estimated_peak_bytes, 100)

            snapshot.available_bytes = 1000
            with (
                patch.dict("os.environ", {"MINIMLX_QWEN35_OFFLOAD": "auto"}),
                patch(
                    "minimlx_runtime.moe_offload_planner.estimate_offload_admission_bytes",
                    side_effect=lambda _root, _total, resident_fraction: int(
                        30 + 70 * resident_fraction
                    ),
                ),
                patch(
                    "minimlx_runtime.api.memory.read_system_memory",
                    return_value=snapshot,
                ),
                patch(
                    "minimlx_runtime.api.memory.memory_reserve_bytes",
                    return_value=0,
                ),
            ):
                resident_decision = Qwen35Adapter._plan_qwen35_offload(
                    model_root,
                    descriptor,
                    dflash_draft_path=None,
                    mtp_draft_path=str(draft_root),
                )
            self.assertFalse(resident_decision.use_offload)
            self.assertEqual(resident_decision.reason, "full model fits the safe memory budget")
            self.assertEqual(resident_decision.estimated_peak_bytes, 150)

    def test_qwen35_mtp_target_loads_lazy_and_attaches_the_expert_pager(self):
        from minimlx_runtime.adapters.qwen35_mtp import Qwen35MTPBackend

        model = object()
        tokenizer = object()
        baseline = SimpleNamespace(model=model, tokenizer=tokenizer, unload=lambda: None)
        draft = SimpleNamespace(validate_target_compatibility=lambda _model: None)
        target_lm = object()
        target_module = ModuleType("minimlx_runtime.qwen35_mtp_target")
        target_module.Qwen35MLXMTPTarget = lambda target: (
            self.assertIs(target, model) or target_lm
        )
        drafter_module = ModuleType("minimlx_runtime.qwen35_mtp_drafter")
        drafter_module.load_qwen35_mtp_drafter = lambda _path: draft
        host = SimpleNamespace(_apply_qwen35_paging=lambda *_args: 3)
        decision = MoEOffloadDecision(True, 0.25, 80, "low memory")
        descriptor = SimpleNamespace(model_dir="/models/qwen35")
        plan = ExecutionPlan(phase="decode")

        with (
            patch(
                "minimlx_runtime.adapters.mlx_lm_standard.StandardTextAdapter.load",
                return_value=baseline,
            ) as load_target,
            patch.dict(
                sys.modules,
                {
                    target_module.__name__: target_module,
                    drafter_module.__name__: drafter_module,
                },
            ),
        ):
            backend = Qwen35MTPBackend(host)
            backend.load(
                descriptor,
                "/models/qwen35-mtp",
                plan,
                offload_decision=decision,
                offload_root=Path("/models/qwen35"),
            )

        self.assertTrue(load_target.call_args.kwargs["lazy"])
        self.assertIs(host.model, model)
        self.assertIs(host._mtp_target_language_model, target_lm)

    def test_qwen35_mtp_paging_failure_releases_target_and_draft(self):
        from minimlx_runtime.adapters.qwen35_mtp import Qwen35MTPBackend

        model = object()
        cleanup = []
        baseline = SimpleNamespace(
            model=model,
            tokenizer=object(),
            unload=lambda: cleanup.append("target"),
        )
        draft = SimpleNamespace(
            validate_target_compatibility=lambda _model: None,
            unload=lambda: cleanup.append("draft"),
        )
        drafter_module = ModuleType("minimlx_runtime.qwen35_mtp_drafter")
        drafter_module.load_qwen35_mtp_drafter = lambda _path: draft
        target_module = ModuleType("minimlx_runtime.qwen35_mtp_target")
        target_module.Qwen35MLXMTPTarget = lambda _model: object()
        paging_module = ModuleType(
            "minimlx_runtime.omlx_kernels.moe_expert_offload"
        )
        paging_module.release_moe_offload_stores = lambda target: cleanup.append(
            ("pager", target)
        )
        host = SimpleNamespace(_apply_qwen35_paging=lambda *_args: 0)

        with (
            patch(
                "minimlx_runtime.adapters.mlx_lm_standard.StandardTextAdapter.load",
                return_value=baseline,
            ),
            patch.dict(
                sys.modules,
                {
                    drafter_module.__name__: drafter_module,
                    target_module.__name__: target_module,
                    paging_module.__name__: paging_module,
                },
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, "no supported paged expert"):
                Qwen35MTPBackend(host).load(
                    SimpleNamespace(model_dir="/models/qwen35"),
                    "/models/qwen35-mtp",
                    offload_decision=MoEOffloadDecision(True, 0.1, 90, "low memory"),
                    offload_root=Path("/models/qwen35"),
                )

        self.assertEqual(cleanup, [("pager", model), "target", "draft"])

    def test_standard_mlx_lm_loader_can_keep_weights_lazy_for_paging_hooks(self):
        with tempfile.TemporaryDirectory() as directory:
            seen = {}
            fake_mlx_lm = SimpleNamespace(
                load=lambda path, **kwargs: (
                    seen.update(path=path, kwargs=kwargs)
                    or (object(), object())
                )
            )
            descriptor = SimpleNamespace(
                model_dir=directory,
                model_type="qwen3_5_moe",
                architecture="Qwen3_5MoeForConditionalGeneration",
                metadata={},
            )
            with patch.dict(sys.modules, {"mlx_lm": fake_mlx_lm}):
                adapter = StandardTextAdapter().load(descriptor, lazy=True)
            self.assertTrue(seen["kwargs"]["lazy"])
            self.assertEqual(seen["path"], directory)
            adapter.unload()

    def test_managed_pager_without_source_checkpoint_uses_minimlx_loader(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory)
            managed = source / ".minimlx-ssd"
            managed.mkdir()
            (managed / "offload_index.json").write_text('{"layers":[0],"num_experts":2}')
            descriptor = SimpleNamespace(
                model_dir=str(managed),
                model_type="qwen3_5_moe",
                architecture="Qwen3_5MoeForConditionalGeneration",
                metadata={},
            )
            plan = ExecutionPlan(phase="decode", backend_adapter="qwen35-mlx-lm")
            adapter = Qwen35Adapter()
            baseline_model, tokenizer = object(), object()
            baseline = SimpleNamespace(
                model=baseline_model,
                tokenizer=tokenizer,
                _dflash_draft_model=None,
                unload=lambda: None,
            )
            offload_module = ModuleType("minimlx_runtime.omlx_kernels.moe_expert_offload")
            calls = {}
            offload_module.apply_moe_expert_offload = lambda model, path, **kwargs: (
                calls.update(model=model, path=path, **kwargs) or 1
            )
            offload_module.materialize_offload_state = lambda _model: 1
            offload_module.release_moe_offload_stores = lambda _model: 0
            with (
                patch.object(
                    Qwen35Adapter,
                    "_plan_qwen35_offload",
                    return_value=MoEOffloadDecision(False, 1.0, 10, "fits"),
                ),
                patch.object(
                    StandardTextAdapter, "load", autospec=True, return_value=baseline
                ) as load_text,
                patch.dict(sys.modules, {"minimlx_runtime.omlx_kernels.moe_expert_offload": offload_module}),
            ):
                self.assertIs(adapter.load(descriptor, plan), adapter)
            self.assertEqual(
                Path(load_text.call_args.args[1].model_dir).resolve(), managed.resolve()
            )
            self.assertTrue(load_text.call_args.kwargs["lazy"])
            self.assertEqual(calls["path"], managed.resolve())
            self.assertEqual(calls["resident_fraction"], 1.0)
            adapter.unload()

    def test_low_memory_text_route_uses_mlx_lm_lazy_load_and_minimlx_pager(self):
        with tempfile.TemporaryDirectory() as directory:
            model_dir = Path(directory)
            (model_dir / "model-00001.safetensors").write_bytes(b"source")
            descriptor = SimpleNamespace(
                model_dir=directory,
                model_type="qwen3_5_moe",
                architecture="Qwen3_5MoeForConditionalGeneration",
                metadata={"total_weight_bytes": 6},
            )
            baseline = SimpleNamespace(
                model=object(),
                tokenizer=object(),
                _dflash_draft_model=None,
                unload=lambda: None,
            )
            offload_module = ModuleType(
                "minimlx_runtime.omlx_kernels.moe_expert_offload"
            )
            calls = {}
            offload_module.apply_moe_expert_offload = lambda *args, **kwargs: (
                calls.update(apply=(args, kwargs)) or 40
            )
            offload_module.materialize_offload_state = lambda model: calls.update(
                materialized=model
            ) or 40
            offload_module.release_moe_offload_stores = lambda model: calls.update(
                released=model
            ) or 0
            plan = ExecutionPlan(phase="decode", backend_adapter="qwen35-mlx-lm")

            with (
                patch.object(
                    Qwen35Adapter,
                    "_plan_qwen35_offload",
                    return_value=MoEOffloadDecision(
                        True, 0.2, 50, "low memory"
                    ),
                ),
                patch.object(
                    StandardTextAdapter,
                    "load",
                    autospec=True,
                    return_value=baseline,
                ) as load,
                patch.dict(
                    sys.modules,
                    {
                        "minimlx_runtime.omlx_kernels.moe_expert_offload": offload_module,
                    },
                ),
            ):
                adapter = Qwen35Adapter().load(descriptor, plan)

            self.assertTrue(load.call_args.kwargs["lazy"])
            self.assertEqual(calls["apply"][1]["resident_fraction"], 0.2)
            self.assertIs(calls["materialized"], adapter.model)
            self.assertIs(adapter.model, baseline.model)
            adapter.unload()

    def test_dflash_draft_is_reused_from_standard_adapter_without_mtp_conflict(self):
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "model-00001.safetensors").write_bytes(b"target")
            dflash_model = object()
            baseline = SimpleNamespace(
                model=object(),
                tokenizer=object(),
                _dflash_draft_model=dflash_model,
                unload=lambda: None,
            )
            descriptor = SimpleNamespace(
                model_dir=directory,
                model_type="qwen3_5",
                architecture="Qwen3_5ForConditionalGeneration",
                metadata={},
            )
            plan = ExecutionPlan(
                phase="decode",
                backend_adapter="qwen35-mlx-lm",
                accelerations=frozenset({Acceleration.DFLASH}),
                acceleration_components={Acceleration.DFLASH: "/draft"},
            )
            with (
                patch.object(
                    Qwen35Adapter,
                    "_plan_qwen35_offload",
                    return_value=None,
                ),
                patch.object(
                    StandardTextAdapter, "load", autospec=True, return_value=baseline
                ),
            ):
                adapter = Qwen35Adapter().load(descriptor, plan)
            self.assertTrue(adapter._dflash_enabled)
            self.assertIs(adapter._dflash_draft_model, dflash_model)
            adapter.unload()

    def test_managed_ssd_target_can_keep_external_mtp_enabled(self):
        with tempfile.TemporaryDirectory() as directory:
            model_root = Path(directory) / "qwen3_5_moe"
            managed_root = model_root / ".minimlx-ssd"
            managed_root.mkdir(parents=True)
            (managed_root / "offload_index.json").write_text('{"layers":[0]}')
            descriptor = SimpleNamespace(
                model_dir=str(managed_root),
                model_type="qwen3_5_moe",
                architecture="Qwen3_5MoeForConditionalGeneration",
                metadata={},
            )
            plan = ExecutionPlan(
                phase="decode",
                accelerations=frozenset({Acceleration.MTP}),
                acceleration_components={Acceleration.MTP: "/draft"},
            )
            decision = MoEOffloadDecision(True, 0.25, 50, "low memory")
            adapter = Qwen35Adapter()
            with (
                patch.object(
                    Qwen35Adapter,
                    "_plan_qwen35_offload",
                    return_value=decision,
                ) as planner,
                patch.object(adapter, "_load_mtp_backend", return_value=adapter) as loader,
                patch.object(
                    Qwen35Adapter, "_require_qwen35_mtp_memory"
                ) as full_memory_check,
            ):
                self.assertIs(adapter.load(descriptor, plan), adapter)

            planner.assert_called_once_with(
                managed_root.resolve(),
                descriptor,
                dflash_draft_path=None,
                mtp_draft_path="/draft",
            )
            loader.assert_called_once_with(
                descriptor,
                "/draft",
                plan,
                offload_decision=decision,
                offload_root=managed_root.resolve(),
            )
            full_memory_check.assert_not_called()


if __name__ == "__main__":
    unittest.main()
