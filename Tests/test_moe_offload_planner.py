import builtins
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from minimlx_runtime.moe_offload_planner import (
    choose_resident_fraction,
    estimate_offload_admission_bytes,
)


class MoEOffloadPlannerTests(unittest.TestCase):
    @staticmethod
    def _write_safetensors_header(path, tensors):
        header = json.dumps(tensors, separators=(",", ":")).encode()
        path.write_bytes(len(header).to_bytes(8, "little") + header)

    def test_keeps_full_model_when_safe_memory_is_sufficient(self):
        def estimate(_fraction):
            raise AssertionError("full-load decision should not scan expert metadata")

        decision = choose_resident_fraction(
            full_weight_bytes=80,
            draft_weight_bytes=0,
            safe_available_bytes=100,
            expert_cache_bytes=20,
            estimate_model_bytes=estimate,
        )
        self.assertFalse(decision.use_offload)
        self.assertEqual(decision.resident_fraction, 1.0)

    def test_selects_largest_residency_that_fits_memory_and_cache_caps(self):
        estimate = lambda fraction: 40 + int(60 * fraction)
        decision = choose_resident_fraction(
            full_weight_bytes=100,
            draft_weight_bytes=0,
            safe_available_bytes=100,
            expert_cache_bytes=12,
            estimate_model_bytes=estimate,
        )
        self.assertTrue(decision.use_offload)
        self.assertGreaterEqual(decision.resident_fraction, 0.21)
        self.assertLessEqual(decision.resident_fraction, 0.22)
        self.assertLessEqual(decision.estimated_peak_bytes, 100)

    def test_fails_when_minimum_resident_set_does_not_fit(self):
        with self.assertRaisesRegex(MemoryError, "minimum resident MoE set"):
            choose_resident_fraction(
                full_weight_bytes=100,
                draft_weight_bytes=10,
                safe_available_bytes=50,
                expert_cache_bytes=10,
                estimate_model_bytes=lambda _fraction: 40,
            )

    def test_explicit_override_can_request_paging_when_full_model_fits(self):
        decision = choose_resident_fraction(
            full_weight_bytes=80,
            draft_weight_bytes=0,
            safe_available_bytes=100,
            expert_cache_bytes=20,
            estimate_model_bytes=lambda fraction: 40 + int(40 * fraction),
            force_offload=True,
        )
        self.assertTrue(decision.use_offload)

    def test_checkpoint_estimate_is_pure_python_and_matches_pager_residency_floor(self):
        with tempfile.TemporaryDirectory() as directory:
            model_dir = Path(directory)
            (model_dir / "config.json").write_text(
                json.dumps({"num_experts_per_tok": 2})
            )
            tensors = {"__metadata__": {"format": "mlx"}}
            offset = 0
            for projection in ("gate_proj", "up_proj", "down_proj"):
                for field in ("weight", "scales"):
                    size = 16
                    tensors[
                        f"model.layers.0.mlp.experts.switch_mlp.{projection}.{field}"
                    ] = {
                        "dtype": "U8",
                        "shape": [16, 1, 1],
                        "data_offsets": [offset, offset + size],
                    }
                    offset += size
            self._write_safetensors_header(model_dir / "model.safetensors", tensors)

            original_import = builtins.__import__

            def no_mlx_import(name, *args, **kwargs):
                if name == "mlx" or name.startswith("mlx."):
                    raise AssertionError("the admission estimator imported MLX")
                return original_import(name, *args, **kwargs)

            with patch("builtins.__import__", side_effect=no_mlx_import):
                estimate = estimate_offload_admission_bytes(
                    model_dir, full_size=1_000, resident_fraction=0.0
                )

        # top_k=2 is smaller than the runtime's minimum resident set of 8;
        # half of each projection table (48 bytes total) remains resident.
        self.assertEqual(estimate, 952)

    def test_checkpoint_estimate_does_not_discount_incomplete_expert_sets(self):
        with tempfile.TemporaryDirectory() as directory:
            model_dir = Path(directory)
            tensors = {}
            offset = 0
            for projection in ("gate_proj", "up_proj"):
                for field in ("weight", "scales"):
                    size = 16
                    tensors[
                        f"model.layers.0.mlp.experts.switch_mlp.{projection}.{field}"
                    ] = {
                        "dtype": "U8",
                        "shape": [16, 1, 1],
                        "data_offsets": [offset, offset + size],
                    }
                    offset += size
            self._write_safetensors_header(model_dir / "model.safetensors", tensors)

            self.assertEqual(
                estimate_offload_admission_bytes(model_dir, full_size=1_000),
                1_000,
            )

    def test_mtp_resident_mode_does_not_discount_embedded_draft_experts(self):
        with tempfile.TemporaryDirectory() as directory:
            model_dir = Path(directory)
            tensors = {}
            offset = 0
            for prefix in (
                "model.layers.0.mlp.experts.switch_mlp",
                "model.layers.0.mtp.mlp.experts.switch_mlp",
            ):
                for projection in ("gate_proj", "up_proj", "down_proj"):
                    for field in ("weight", "scales"):
                        size = 16
                        tensors[f"{prefix}.{projection}.{field}"] = {
                            "dtype": "U8",
                            "shape": [16, 1, 1],
                            "data_offsets": [offset, offset + size],
                        }
                        offset += size
            self._write_safetensors_header(model_dir / "model.safetensors", tensors)

            all_pageable = estimate_offload_admission_bytes(
                model_dir, full_size=1_000, resident_fraction=0.0
            )
            draft_resident = estimate_offload_admission_bytes(
                model_dir,
                full_size=1_000,
                resident_fraction=0.0,
                mtp_resident=True,
            )

        self.assertEqual(all_pageable, 904)
        self.assertEqual(draft_resident, 952)


if __name__ == "__main__":
    unittest.main()
