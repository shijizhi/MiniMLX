import unittest
import io
import json
import struct
import tempfile
from pathlib import Path
from unittest.mock import patch

from minimlx_runtime.qwen35_vision_checkpoint import (
    SafeTensorRawReader,
    qwen35_vision_tensor_shapes,
)


class Qwen35VisionCheckpointTests(unittest.TestCase):
    def test_raw_reader_preserves_bfloat16_payload_as_uint16_bits(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "bf16.safetensors"
            payload = bytes.fromhex("803f2040")
            header = json.dumps(
                {"vision.weight": {"dtype": "BF16", "shape": [2], "data_offsets": [0, 4]}},
                separators=(",", ":"),
            ).encode()
            padding = (-len(header)) % 8
            header += b" " * padding
            path.write_bytes(struct.pack("<Q", len(header)) + header + payload)

            with SafeTensorRawReader(path) as reader:
                dtype, shape, actual = reader.read_tensor("vision.weight")

        self.assertEqual(dtype, "BF16")
        self.assertEqual(shape, (2,))
        self.assertEqual(actual, payload)

    def test_raw_reader_rejects_payload_size_that_disagrees_with_shape(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "invalid.safetensors"
            header = json.dumps(
                {"vision.weight": {"dtype": "BF16", "shape": [2], "data_offsets": [0, 2]}},
                separators=(",", ":"),
            ).encode()
            header += b" " * ((-len(header)) % 8)
            path.write_bytes(struct.pack("<Q", len(header)) + header + b"\x00\x00")

            with SafeTensorRawReader(path) as reader:
                with self.assertRaisesRegex(ValueError, "byte length"):
                    reader.read_tensor("vision.weight")

    def test_raw_reader_closes_file_when_header_json_is_invalid(self):
        handle = io.BytesIO(struct.pack("<Q", 1) + b"{")
        reader = SafeTensorRawReader("invalid.safetensors")
        with patch.object(Path, "open", return_value=handle):
            with self.assertRaisesRegex(ValueError, "invalid safetensors header"):
                reader.__enter__()
        self.assertTrue(handle.closed)
        self.assertIsNone(reader._file)

    def test_schema_tracks_patch_embedding_blocks_and_merger(self):
        config = {
            "hidden_size": 12,
            "intermediate_size": 24,
            "depth": 2,
            "patch_size": 4,
            "temporal_patch_size": 2,
            "in_channels": 3,
            "num_heads": 3,
            "spatial_merge_size": 2,
            "num_position_embeddings": 64,
            "out_hidden_size": 32,
        }
        shapes = qwen35_vision_tensor_shapes(config)
        self.assertEqual(len(shapes), 33)
        self.assertEqual(
            shapes["vision_tower.patch_embed.proj.weight"], (12, 2, 4, 4, 3)
        )
        self.assertEqual(shapes["vision_tower.blocks.1.attn.qkv.weight"], (36, 12))
        self.assertEqual(shapes["vision_tower.merger.linear_fc1.weight"], (48, 48))
        self.assertEqual(shapes["vision_tower.merger.linear_fc2.weight"], (32, 48))

    def test_qwen35_9b_vision_schema_has_expected_tensor_count(self):
        config = {
            "hidden_size": 1152,
            "intermediate_size": 4304,
            "depth": 27,
            "patch_size": 16,
            "temporal_patch_size": 2,
            "in_channels": 3,
            "num_heads": 16,
            "spatial_merge_size": 2,
            "num_position_embeddings": 2304,
            "out_hidden_size": 4096,
        }
        shapes = qwen35_vision_tensor_shapes(config)
        self.assertEqual(len(shapes), 333)
        self.assertEqual(
            shapes["vision_tower.patch_embed.proj.weight"], (1152, 2, 16, 16, 3)
        )

    def test_qwen4_exp_vision_config_uses_qwen3vl_tower_schema(self):
        # Qwen4-Exp's VLM VisionConfig subclasses Qwen3-VL's config, and its
        # VisionModel is a no-op subclass of the same Qwen3-VL tower. Keep the
        # distinct text-width projection explicit in the checkpoint contract.
        config = {
            "hidden_size": 1152,
            "intermediate_size": 4304,
            "depth": 27,
            "patch_size": 16,
            "temporal_patch_size": 2,
            "in_channels": 3,
            "num_heads": 16,
            "spatial_merge_size": 2,
            "num_position_embeddings": 2304,
            "out_hidden_size": 2560,
            "deepstack_visual_indexes": [],
        }
        shapes = qwen35_vision_tensor_shapes(config)
        self.assertEqual(len(shapes), 333)
        self.assertEqual(
            shapes["vision_tower.merger.linear_fc2.weight"], (2560, 4608)
        )


if __name__ == "__main__":
    unittest.main()
