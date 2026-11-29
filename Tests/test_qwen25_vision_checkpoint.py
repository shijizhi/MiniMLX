import json
import tempfile
import unittest
from pathlib import Path

from safetensors.numpy import save_file

from minimlx_runtime.qwen25_vision_checkpoint import (
    inspect_qwen25_vision_checkpoint,
    qwen25_vision_tensor_shapes,
)


class Qwen25VisionCheckpointTests(unittest.TestCase):
    def test_schema_matches_qwen25_vl_vision_module_layout(self):
        config = {
            "hidden_size": 12,
            "intermediate_size": 24,
            "depth": 2,
            "patch_size": 4,
            "temporal_patch_size": 2,
            "in_chans": 3,
            "num_heads": 3,
            "spatial_merge_size": 2,
            "out_hidden_size": 32,
        }
        shapes = qwen25_vision_tensor_shapes(config)
        self.assertEqual(len(shapes), 30)
        self.assertEqual(shapes["vision_tower.patch_embed.proj.weight"], (12, 2, 4, 4, 3))
        self.assertEqual(shapes["vision_tower.blocks.1.mlp.down_proj.weight"], (12, 24))
        self.assertEqual(shapes["vision_tower.merger.mlp.0.weight"], (48, 48))
        self.assertEqual(shapes["vision_tower.merger.mlp.2.weight"], (32, 48))

    def test_inspector_validates_exact_names_shapes_and_bytes(self):
        config = {
            "hidden_size": 4,
            "intermediate_size": 8,
            "depth": 1,
            "patch_size": 2,
            "temporal_patch_size": 2,
            "in_channels": 3,
            "num_heads": 2,
            "spatial_merge_size": 2,
            "out_hidden_size": 6,
        }
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            shapes = qwen25_vision_tensor_shapes(config)
            shard_name = "model-00001-of-00001.safetensors"
            save_file(
                {key: __import__("numpy").zeros(shape, dtype="float16") for key, shape in shapes.items()},
                str(root / shard_name),
            )
            (root / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {key: shard_name for key in shapes}})
            )
            result = inspect_qwen25_vision_checkpoint(root, config)
        self.assertEqual(result["tensor_count"], len(shapes))
        self.assertEqual(result["dtype_counts"], {"F16": len(shapes)})
        self.assertEqual(result["total_bytes"], sum(__import__("math").prod(s) * 2 for s in shapes.values()))


if __name__ == "__main__":
    unittest.main()
