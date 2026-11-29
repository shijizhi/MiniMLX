import json
import os
import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from minimlx_runtime.offload import MmapWeightStore, build_paged_expert_index
from minimlx_runtime.qwen38_executor import (
    LazySwitchLinear,
    _offload_array_mx,
    _fold_paged_qwen4_norm_weights,
    _should_fold_paged_qwen4_norm_weights,
    _load_safetensors_tensor_mx,
)


class _FakeArray:
    def __init__(self, value):
        self.value = np.asarray(value)
        self.view_dtype = None

    def view(self, dtype):
        self.view_dtype = dtype
        return self


class _FakeMX:
    bfloat16 = object()

    @staticmethod
    def array(value):
        return _FakeArray(value)


class _FakeStore:
    @staticmethod
    def region(_name):
        return type("Region", (), {"dtype": "BF16"})()


class _FakeSession:
    store = _FakeStore()


class Qwen38SelectiveTensorReadTests(unittest.TestCase):
    def test_paged_qwen4_norm_weights_are_folded_after_sanitization(self):
        weights = {
            "model.layers.0.attn_hyper_connection.hc_norm.weight": np.array(
                [-0.25, 0.0, 0.5], dtype=np.float32
            ),
            "model.layers.0.self_attn.q_norm.weight": np.array(
                [-0.1, 0.1], dtype=np.float32
            ),
            "model.layers.0.mlp.gate.weight": np.array([2.0], dtype=np.float32),
        }

        _fold_paged_qwen4_norm_weights(weights, enabled=True)

        np.testing.assert_array_equal(
            weights["model.layers.0.attn_hyper_connection.hc_norm.weight"],
            np.array([0.75, 1.0, 1.5], dtype=np.float32),
        )
        np.testing.assert_array_equal(
            weights["model.layers.0.self_attn.q_norm.weight"],
            np.array([0.9, 1.1], dtype=np.float32),
        )
        np.testing.assert_array_equal(
            weights["model.layers.0.mlp.gate.weight"],
            np.array([2.0], dtype=np.float32),
        )

    def test_paged_qwen4_norm_fold_can_be_disabled(self):
        weights = {"model.layers.0.hc_norm.weight": np.array([0.25])}

        _fold_paged_qwen4_norm_weights(weights, enabled=False)

        np.testing.assert_array_equal(weights["model.layers.0.hc_norm.weight"], [0.25])

    def test_paged_qwen4_fold_only_compensates_when_sanitizer_loses_ple_signal(self):
        paged_legacy_weights = {
            "language_model.model.layers.0.hc_norm.weight": np.array([0.25])
        }
        paged_hf_weights = {
            "model.language_model.model.layers.0.hc_norm.weight": np.array([0.25])
        }
        ordinary_weights = {
            "language_model.model.layers.0.hc_norm.weight": np.array([0.25]),
            "language_model.model.layers.1.ple.ple_embedding.ngram_embedding.shards.0.weight": np.array([1.0]),
        }

        self.assertTrue(
            _should_fold_paged_qwen4_norm_weights(
                {"model_type": "qwen4_exp"}, {"manifest": "ple-store.json"}, paged_legacy_weights
            )
        )
        self.assertFalse(
            _should_fold_paged_qwen4_norm_weights(
                {"model_type": "qwen4_exp"}, {"manifest": "ple-store.json"}, paged_hf_weights
            )
        )
        self.assertFalse(
            _should_fold_paged_qwen4_norm_weights(
                {"model_type": "qwen4_exp"}, None, paged_legacy_weights
            )
        )
        self.assertFalse(
            _should_fold_paged_qwen4_norm_weights(
                {"model_type": "qwen3_5"}, {"manifest": "ple-store.json"}, paged_legacy_weights
            )
        )
        self.assertFalse(
            _should_fold_paged_qwen4_norm_weights(
                {"model_type": "qwen4_exp"}, {"manifest": "ple-store.json"}, ordinary_weights
            )
        )

    def _write_tensor(self, dtype, shape, payload):
        header = {
            "tensor": {
                "dtype": dtype,
                "shape": shape,
                "data_offsets": [0, len(payload)],
            }
        }
        encoded = json.dumps(header, separators=(",", ":")).encode()
        encoded += b" " * ((-len(encoded)) % 8)
        temporary = tempfile.NamedTemporaryFile(suffix=".safetensors", delete=False)
        temporary.close()
        path = Path(temporary.name)
        path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + payload)
        self.addCleanup(path.unlink, missing_ok=True)
        return path, 8 + len(encoded), header["tensor"]

    def test_bfloat16_payload_is_read_as_uint16_and_viewed_as_mlx_bfloat16(self):
        payload = struct.pack("<HH", 0x3F80, 0x4000)
        path, data_base, spec = self._write_tensor("BF16", [2], payload)
        fd = os.open(path, os.O_RDONLY)
        self.addCleanup(os.close, fd)

        value = _load_safetensors_tensor_mx(_FakeMX, fd, "tensor", spec, data_base)

        np.testing.assert_array_equal(
            value.value, np.array([0x3F80, 0x4000], dtype=np.uint16)
        )
        self.assertIs(value.view_dtype, _FakeMX.bfloat16)

    def test_offloaded_bfloat16_scale_is_viewed_as_mlx_bfloat16(self):
        raw = np.array([0x3F80, 0x4000], dtype=np.uint16)

        value = _offload_array_mx(_FakeMX, _FakeSession(), "expert.scales", raw)

        np.testing.assert_array_equal(value.value, raw)
        self.assertIs(value.view_dtype, _FakeMX.bfloat16)

    def test_rejects_tensor_byte_length_that_disagrees_with_shape(self):
        path, data_base, spec = self._write_tensor("BF16", [2], b"\0\0")
        fd = os.open(path, os.O_RDONLY)
        self.addCleanup(os.close, fd)

        with self.assertRaisesRegex(ValueError, "byte length does not match shape"):
            _load_safetensors_tensor_mx(_FakeMX, fd, "tensor", spec, data_base)

    def test_lazy_expert_names_match_managed_pager_index_layout(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            expert_dir = root / "experts"
            expert_dir.mkdir()
            payload = b"\0" * 12
            tensors = {}
            offset = 0
            for name in (
                "e7.gate_proj.weight",
                "e7.gate_proj.scales",
                "e7.up_proj.weight",
                "e7.down_proj.weight",
            ):
                tensors[name] = {
                    "dtype": "U8",
                    "shape": [3],
                    "data_offsets": [offset, offset + 3],
                }
                offset += 3
            encoded = json.dumps(tensors, separators=(",", ":")).encode()
            encoded += b" " * ((-len(encoded)) % 8)
            (expert_dir / "layer_0000.safetensors").write_bytes(
                struct.pack("<Q", len(encoded)) + encoded + payload
            )

            index_path = build_paged_expert_index(root)
            store = MmapWeightStore.from_index(root, index_path)
            layer = LazySwitchLinear(
                session=None,
                experts_prefix="model.layers.0.mlp.experts",
                projection="gate_proj",
                num_experts=512,
                group_size=32,
                bits=4,
                mode="affine",
            )

            expected = "model.layers.0.mlp.experts.7.gate_proj.scales"
            self.assertEqual(layer.tensor_name(7, "scales"), expected)
            self.assertEqual((layer.group_size, layer.bits, layer.mode), (32, 4, "affine"))
            self.assertTrue(store.has_region(expected))
            self.assertFalse(
                store.has_region("model.layers.0.mlp.experts.gate_proj.7.scales")
            )

    def test_qwen4_expert_index_uses_mlx_lm_switch_mlp_names(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "config.json").write_text(json.dumps({"model_type": "qwen4_exp"}))
            expert_dir = root / "experts"
            expert_dir.mkdir()
            entries = {
                "e7.gate_proj.weight": {
                    "dtype": "U8", "shape": [3], "data_offsets": [0, 3]
                },
                "e7.up_proj.weight": {
                    "dtype": "U8", "shape": [3], "data_offsets": [3, 6]
                },
                "e7.down_proj.weight": {
                    "dtype": "U8", "shape": [3], "data_offsets": [6, 9]
                },
            }
            encoded = json.dumps(entries, separators=(",", ":")).encode()
            encoded += b" " * ((-len(encoded)) % 8)
            (expert_dir / "layer_0002.safetensors").write_bytes(
                struct.pack("<Q", len(encoded)) + encoded + b"\0" * 9
            )

            index_path = build_paged_expert_index(root)
            store = MmapWeightStore.from_index(root, index_path)

            self.assertTrue(
                store.has_region("model.layers.2.mlp.switch_mlp.7.gate_proj.weight")
            )
            self.assertFalse(
                store.has_region("model.layers.2.mlp.experts.7.gate_proj.weight")
            )


if __name__ == "__main__":
    unittest.main()
