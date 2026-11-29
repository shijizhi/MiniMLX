"""CPU contract comparison with the installed mlx-vlm Qwen2.5 video processor."""

import ast
import importlib.metadata
import math
from pathlib import Path
from typing import List, Optional, Tuple
import unittest

import numpy as np
from PIL import Image
from unittest.mock import patch

from minimlx_runtime.adapters.qwen35_video_processor import patchify_video_frames


def _load_reference_processor():
    """Load only the upstream NumPy/PIL processor methods, avoiding MLX init."""
    try:
        distribution = importlib.metadata.distribution("mlx-vlm")
    except importlib.metadata.PackageNotFoundError as exc:
        raise unittest.SkipTest(
            "legacy processor comparison requires the optional mlx-vlm reference package"
        ) from exc
    source = Path(
        distribution.locate_file(
            "mlx_vlm/models/qwen3_vl/processing_qwen3_vl.py"
        )
    )
    tree = ast.parse(source.read_text())
    selected_names = {
        "_smart_resize_video",
        "_resize_video_frames",
        "Qwen3VLVideoProcessor",
    }
    selected = [
        node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.ClassDef))
        and node.name in selected_names
    ]
    if {node.name for node in selected} != selected_names:
        raise AssertionError("installed Qwen3-VL video processor API changed")
    module = ast.Module(body=selected, type_ignores=[])
    ast.fix_missing_locations(module)
    namespace = {
        "np": np,
        "math": math,
        "Image": Image,
        "List": List,
        "Optional": Optional,
        "Tuple": Tuple,
        "BaseVideoProcessor": object,
    }
    exec(compile(module, str(source), "exec"), namespace)
    return namespace["Qwen3VLVideoProcessor"]


class Qwen25VideoProcessorContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reference_processor = _load_reference_processor()

    def test_missing_legacy_dependency_skips_reference_only_comparison(self):
        with patch(
            "importlib.metadata.distribution",
            side_effect=importlib.metadata.PackageNotFoundError("mlx-vlm"),
        ):
            with self.assertRaises(unittest.SkipTest):
                _load_reference_processor()

    def _compare(self, frames):
        vision = {
            "patch_size": 14,
            "temporal_patch_size": 2,
            "spatial_merge_size": 2,
        }
        processor_config = {
            "size": {"shortest_edge": 3136, "longest_edge": 12845056},
            "image_mean": [0.5, 0.5, 0.5],
            "image_std": [0.5, 0.5, 0.5],
            "do_rescale": True,
            "rescale_factor": 1 / 255,
            "do_normalize": True,
        }
        reference = self.reference_processor(
            patch_size=14,
            temporal_patch_size=2,
            merge_size=2,
            min_pixels=3136,
            max_pixels=12845056,
            image_mean=processor_config["image_mean"],
            image_std=processor_config["image_std"],
            do_rescale=True,
            rescale_factor=1 / 255,
            do_normalize=True,
        )(videos=[frames])
        actual_patches, actual_grid = patchify_video_frames(
            frames, vision, processor_config, round_frames_up=True
        )
        np.testing.assert_array_equal(
            actual_grid, np.asarray(reference["video_grid_thw"])
        )
        np.testing.assert_array_equal(
            actual_patches, np.asarray(reference["pixel_values_videos"])
        )

    def test_odd_frame_count_matches_upstream_video_patches(self):
        frames = np.random.default_rng(42).integers(
            0, 256, (5, 224, 336, 3), dtype=np.uint8
        )
        self._compare(frames)

    def test_even_frame_count_matches_upstream_video_patches(self):
        frames = np.random.default_rng(7).integers(
            0, 256, (6, 196, 280, 3), dtype=np.uint8
        )
        self._compare(frames)


if __name__ == "__main__":
    unittest.main()
