import json
import math
import struct
import tempfile
import unittest
from pathlib import Path

from minimlx_runtime.offload import MmapWeightStore, build_paged_expert_index
from minimlx_runtime.qwen4_paging import prepare_qwen4_ssd_checkpoint
from minimlx_runtime.qwen35_vision_checkpoint import (
    inspect_qwen35_vision_checkpoint,
    qwen35_vision_tensor_shapes,
)


def _write_checkpoint_shard(path: Path, tensors: dict[str, tuple[list[int], bytes]]) -> None:
    header = {"__metadata__": {"format": "mlx"}}
    cursor = 0
    payload = bytearray()
    for name, (shape, value) in tensors.items():
        header[name] = {
            "dtype": "U8",
            "shape": shape,
            "data_offsets": [cursor, cursor + len(value)],
        }
        cursor += len(value)
        payload.extend(value)
    encoded = json.dumps(header, separators=(",", ":")).encode()
    encoded += b" " * ((-len(encoded)) % 8)
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + payload)


class Qwen4PagingTests(unittest.TestCase):
    def _source(self, root: Path, *, ple_bits: int = 4) -> Path:
        root.mkdir()
        prefix = "language_model.model.layers.0.mlp"
        tensors = {
            "language_model.model.embed_tokens.weight": ([2, 2], b"1234"),
            f"{prefix}.switch_mlp.gate_proj.weight": ([2, 2], b"abcd"),
            f"{prefix}.switch_mlp.up_proj.weight": ([2, 2], b"efgh"),
            f"{prefix}.switch_mlp.down_proj.weight": ([2, 2], b"ijkl"),
            "language_model.model.layers.0.ple.ple_embedding.ngram_embedding.shards.0.weight": (
                [2, 2], b"mnop"
            ),
            "language_model.model.layers.0.ple.ple_embedding.ngram_embedding.shards.0.scales": (
                [2, 2], b"qrst"
            ),
            "language_model.model.layers.0.ple.ple_embedding.ngram_embedding.shards.0.biases": (
                [2, 2], b"uvwx"
            ),
        }
        vision_config = {
            "hidden_size": 2,
            "intermediate_size": 2,
            "depth": 0,
            "patch_size": 1,
            "temporal_patch_size": 1,
            "in_channels": 1,
            "num_heads": 1,
            "spatial_merge_size": 1,
            "num_position_embeddings": 1,
            "out_hidden_size": 2,
        }
        for name, shape in qwen35_vision_tensor_shapes(vision_config).items():
            tensors[name] = (list(shape), b"0" * math.prod(shape))
        config = {
            "model_type": "qwen4_exp",
            "text_config": {"num_experts": 2},
            "vision_config": vision_config,
        }
        config["quantization_config"] = {
            "language_model.model.layers.0.ple.ple_embedding.ngram_embedding.shards.0": {
                "bits": ple_bits,
                "group_size": 32,
                "mode": "affine",
            }
        }
        (root / "config.json").write_text(json.dumps(config))
        shard = root / "model.safetensors"
        _write_checkpoint_shard(shard, tensors)
        (root / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {name: shard.name for name in tensors}})
        )
        return root

    def test_repacker_indexes_qwen4_switch_mlp_experts_without_materializing(self):
        with tempfile.TemporaryDirectory() as directory:
            source = self._source(Path(directory) / "model")

            paged = prepare_qwen4_ssd_checkpoint(source)
            index = build_paged_expert_index(paged)
            store = MmapWeightStore.from_index(paged, index)

            self.assertTrue((paged / "resident-0001.safetensors").is_file())
            self.assertTrue(
                store.has_region("model.layers.0.mlp.switch_mlp.1.gate_proj.weight")
            )
            self.assertFalse(
                store.has_region("model.layers.0.mlp.experts.1.gate_proj.weight")
            )
            paged_index = json.loads(
                (paged / "model.safetensors.index.json").read_text()
            )
            self.assertEqual(
                paged_index["weight_map"]["vision_tower.patch_embed.proj.bias"],
                "resident-0001.safetensors",
            )
            self.assertEqual(
                inspect_qwen35_vision_checkpoint(
                    paged, json.loads((paged / "config.json").read_text())["vision_config"]
                )["tensor_count"],
                len(qwen35_vision_tensor_shapes(json.loads(
                    (paged / "config.json").read_text()
                )["vision_config"])),
            )
            self.assertNotIn(
                "language_model.model.layers.0.ple.ple_embedding.ngram_embedding.shards.0.weight",
                paged_index["weight_map"],
            )
            self.assertTrue(
                (paged / ".minimlx-ssd-manifest.json").is_file()
            )

    def test_repacker_refuses_to_drop_unsupported_ple_quantization(self):
        with tempfile.TemporaryDirectory() as directory:
            source = self._source(Path(directory) / "model", ple_bits=8)

            with self.assertRaisesRegex(ValueError, "refusing to drop unsupported PLE"):
                prepare_qwen4_ssd_checkpoint(source)

            self.assertFalse((source / ".minimlx-ssd").exists())


if __name__ == "__main__":
    unittest.main()
