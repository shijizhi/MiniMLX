import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from minimlx_runtime.adapters.qwen35_video_processor import (
    patchify_video_frames,
    select_video_processor_config,
    smart_resize_video,
    video_frame_timestamps,
    video_placeholder,
)
from minimlx_runtime.adapters.qwen35_vision_backend import Qwen35VisionBackend
from minimlx_runtime.media import decode_video_frames


class Qwen35VideoProcessorTests(unittest.TestCase):
    def test_video_settings_do_not_inherit_image_pixel_budgets(self):
        selected = select_video_processor_config(
            {"image_processor": {"size": {"shortest_edge": 4096}}},
            {},
            {"size": {"shortest_edge": 2048}},
        )
        self.assertEqual(selected, {"size": {"shortest_edge": 2048}})

        selected = select_video_processor_config(
            {"video_processor": {"fps": 1.5, "size": {"shortest_edge": 8000}}},
            {"fps": 3.0},
            {"size": {"shortest_edge": 2048}},
        )
        self.assertEqual(selected, {"fps": 1.5, "size": {"shortest_edge": 8000}})

        selected = select_video_processor_config(
            {}, {"fps": 3.0}, {"size": {"shortest_edge": 2048}}
        )
        self.assertEqual(selected, {"fps": 3.0})

    def test_video_resize_matches_temporal_and_spatial_factors(self):
        height, width = smart_resize_video(
            4, 64, 96, temporal_factor=2, factor=32,
            min_pixels=32 * 32 * 4, max_pixels=32 * 32 * 64,
        )
        self.assertEqual(height % 32, 0)
        self.assertEqual(width % 32, 0)
        self.assertLessEqual(4 * height * width, 32 * 32 * 64)

    def test_qwen25_resize_uses_upstream_ceil_temporal_rounding(self):
        default = smart_resize_video(
            5, 64, 96, temporal_factor=2, factor=28,
            min_pixels=3136, max_pixels=12845056,
        )
        qwen25 = smart_resize_video(
            5, 64, 96, temporal_factor=2, factor=28,
            min_pixels=3136, max_pixels=12845056, round_frames_up=True,
        )
        self.assertEqual(default, (56, 84))
        self.assertEqual(qwen25, (56, 84))

    def test_video_patchify_emits_conv3d_flattened_patch_contract(self):
        frames = [
            np.full((64, 64, 3), fill_value=index * 40, dtype=np.uint8)
            for index in range(4)
        ]
        patches, grid = patchify_video_frames(
            frames,
            {"patch_size": 16, "temporal_patch_size": 2, "spatial_merge_size": 2},
            {
                "size": {"shortest_edge": 32 * 32 * 4, "longest_edge": 32 * 32 * 64},
                "do_rescale": True,
                "do_normalize": False,
            },
        )
        grid_t, grid_h, grid_w = map(int, grid[0])
        self.assertEqual(grid_t, 2)
        self.assertEqual(patches.shape, (grid_t * grid_h * grid_w, 3 * 2 * 16 * 16))
        self.assertEqual(patches.dtype, np.float32)

    def test_video_patchify_honors_top_level_hf_pixel_budgets(self):
        # Recent processor_config.json files place these at the top level.
        # A 128x128 frame is already above min_pixels=4096 and must not be
        # enlarged to the generic 128*32*32 fallback (which changes video
        # marker count and the target model's prompt tokens).
        frames = [np.zeros((128, 128, 3), dtype=np.uint8) for _ in range(4)]
        patches, grid = patchify_video_frames(
            frames,
            {"patch_size": 16, "temporal_patch_size": 2, "spatial_merge_size": 2},
            {"min_pixels": 4096, "max_pixels": 25165824},
        )
        self.assertEqual(grid.tolist(), [[2, 8, 8]])
        self.assertEqual(patches.shape, (2 * 8 * 8, 3 * 2 * 16 * 16))

    def test_configured_video_pixel_cap_limits_per_frame_resolution(self):
        frames = [np.zeros((512, 512, 3), dtype=np.uint8) for _ in range(8)]
        uncapped, uncapped_grid = patchify_video_frames(
            frames,
            {"patch_size": 16, "temporal_patch_size": 2, "spatial_merge_size": 2},
            {"size": {"shortest_edge": 32768, "longest_edge": 32 * 32 * 768}},
        )
        capped, capped_grid = patchify_video_frames(
            frames,
            {"patch_size": 16, "temporal_patch_size": 2, "spatial_merge_size": 2},
            {
                "size": {"shortest_edge": 32768, "longest_edge": 32 * 32 * 768},
                "cap_pixels_per_frame": True,
                "max_video_tokens": 32,
            },
        )
        self.assertGreater(uncapped.shape[0], capped.shape[0])
        self.assertGreater(np.prod(uncapped_grid[0]), np.prod(capped_grid[0]))

    def test_timestamps_and_placeholder_follow_temporal_patch_groups(self):
        times = video_frame_timestamps([0, 2, 4, 6], 2.0, temporal_patch_size=2)
        self.assertEqual(times, [0.5, 2.5])
        prompt_fragment = video_placeholder(
            grid_thw=(2, 4, 6), timestamps=times, spatial_merge_size=2
        )
        self.assertEqual(prompt_fragment.count("<1.0 seconds>"), 0)
        self.assertEqual(prompt_fragment.count("<|vision_start|>"), 2)
        self.assertEqual(prompt_fragment.count("<|video_pad|>"), 12)
        self.assertTrue(prompt_fragment.startswith("<0.5 seconds>"))

    def test_placeholder_rejects_grid_timestamp_mismatch(self):
        with self.assertRaisesRegex(ValueError, "timestamps"):
            video_placeholder(grid_thw=(2, 4, 4), timestamps=[0.5])

    def test_local_video_decode_samples_rgb_frames_and_releases_decoder(self):
        class Capture:
            released = False
            position = 0

            def isOpened(self):
                return True

            def get(self, prop):
                return {1: 6, 2: 2.0}[prop]

            def set(self, prop, value):
                self.position = int(value)

            def read(self):
                return True, np.full((2, 3, 3), [1, 2, 3], dtype=np.uint8)

            def release(self):
                self.released = True

        capture = Capture()
        cv2 = types.ModuleType("cv2")
        cv2.CAP_PROP_FRAME_COUNT = 1
        cv2.CAP_PROP_FPS = 2
        cv2.CAP_PROP_POS_FRAMES = 3
        cv2.COLOR_BGR2RGB = 4
        cv2.VideoCapture = lambda _path: capture
        cv2.cvtColor = lambda frame, _mode: frame[..., ::-1]
        with patch.dict(sys.modules, {"cv2": cv2}):
            frames, metadata = decode_video_frames("clip.mp4", max_frames=4)

        self.assertEqual(frames.shape, (4, 2, 3, 3))
        self.assertEqual(frames[0, 0, 0].tolist(), [3, 2, 1])
        self.assertEqual(metadata["frames_indices"], [0, 2, 3, 5])
        self.assertEqual(metadata["fps"], 2.0)
        self.assertTrue(capture.released)

    def test_local_video_decode_can_sample_temporal_groups(self):
        class Capture:
            released = False

            def __init__(self):
                self.position = 0

            def isOpened(self):
                return True

            def get(self, prop):
                return {1: 10, 2: 2.0}[prop]

            def set(self, _prop, value):
                self.position = int(value)

            def read(self):
                return True, np.zeros((2, 2, 3), dtype=np.uint8)

            def release(self):
                self.released = True

        capture = Capture()
        cv2 = types.ModuleType("cv2")
        cv2.CAP_PROP_FRAME_COUNT = 1
        cv2.CAP_PROP_FPS = 2
        cv2.CAP_PROP_POS_FRAMES = 3
        cv2.COLOR_BGR2RGB = 4
        cv2.VideoCapture = lambda _path: capture
        cv2.cvtColor = lambda frame, _mode: frame
        with patch.dict(sys.modules, {"cv2": cv2}):
            frames, metadata = decode_video_frames(
                "clip.mp4", target_fps=1.5, min_frames=4,
                max_frames=10, frame_factor=2,
            )
        self.assertEqual(frames.shape[0] % 2, 0)
        self.assertEqual(len(metadata["frames_indices"]) % 2, 0)
        self.assertTrue(capture.released)

    def test_minimlx_backend_builds_video_prompt_and_grid_without_vlm(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            model_dir = Path(temp_dir)
            (model_dir / "config.json").write_text(json.dumps({
                "image_token_id": 11,
                "video_token_id": 12,
                "vision_start_token_id": 13,
                "vision_config": {
                    "patch_size": 16,
                    "temporal_patch_size": 2,
                    "spatial_merge_size": 2,
                },
            }))
            (model_dir / "processor_config.json").write_text(json.dumps({
                "video_processor": {
                    "size": {"shortest_edge": 4096, "longest_edge": 32768},
                    "do_rescale": True,
                    "do_normalize": False,
                }
            }))
            tokenizer = SimpleNamespace(
                video_token="<|video_pad|>",
                vision_start_token="<|vision_start|>",
                vision_end_token="<|vision_end|>",
                apply_chat_template=lambda messages, **_kwargs: " ".join(
                    item.get("text", "")
                    for message in messages
                    for item in message["content"]
                ),
                encode=lambda text, **_kwargs: [len(text)],
            )
            host = SimpleNamespace(
                descriptor=SimpleNamespace(model_dir=str(model_dir)),
                tokenizer=tokenizer,
                _minimlx_vision_active=True,
            )
            backend = Qwen35VisionBackend(host)
            mlx = types.ModuleType("mlx")
            mlx.__path__ = []
            mlx_core = types.ModuleType("mlx.core")
            mlx_core.array = np.asarray
            mlx.core = mlx_core
            messages = [{"role": "user", "content": [
                {"type": "text", "text": "Summarize this clip."},
                {"type": "video"},
            ]}]
            frames = np.zeros((2, 64, 64, 3), dtype=np.uint8)
            metadata = {"frames_indices": [0, 1], "fps": 2.0}
            with (
                patch.dict(sys.modules, {"mlx": mlx, "mlx.core": mlx_core}),
                patch(
                    "minimlx_runtime.adapters.qwen35_vision_backend._video_input",
                    return_value=(frames, metadata, None),
                ),
            ):
                prompt, _images, prepared, _extra = backend._multimodal_context(
                    messages, [], video_parts=["video"]
                )

        self.assertEqual(prompt, prepared.prompt)
        self.assertIn(
            "<0.2 seconds><|vision_start|><|video_pad|><|video_pad|><|video_pad|><|video_pad|><|vision_end|>",
            prepared.prompt,
        )
        self.assertEqual(prepared.extra["video_grid_thw"].tolist(), [[1, 4, 4]])
        self.assertEqual(prepared.pixel_values.shape, (16, 1536))
        self.assertEqual(prepared.input_ids.shape, (1, 1))


if __name__ == "__main__":
    unittest.main()
