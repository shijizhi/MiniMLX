import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from minimlx_runtime.media import video_input
from minimlx_runtime.types import ContentPart, Modality, VideoFrame


class VideoInputTests(unittest.TestCase):
    def test_timestamped_file_uri_frames_are_loaded_as_rgb_arrays(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            first = root / "red.png"
            second = root / "blue.png"
            Image.new("RGB", (16, 12), (255, 0, 0)).save(first)
            Image.new("RGB", (10, 12), (0, 0, 255)).save(second)
            request = ContentPart(
                Modality.VIDEO,
                frames=(
                    VideoFrame(0.0, uri=first.as_uri()),
                    VideoFrame(0.5, uri=second.as_uri()),
                ),
            )

            frames, metadata, temporary_path = video_input(request)

        self.assertIsNone(temporary_path)
        self.assertEqual(frames.shape, (2, 12, 16, 3))
        self.assertEqual(metadata["frames_indices"], [0, 1])
        self.assertEqual(metadata["width"], 16)
        self.assertEqual(metadata["height"], 12)
        np.testing.assert_array_equal(frames[0, 0, 0], [255, 0, 0])
        np.testing.assert_array_equal(frames[1, 0, 4], [0, 0, 255])


if __name__ == "__main__":
    unittest.main()
