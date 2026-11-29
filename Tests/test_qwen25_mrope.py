import unittest

from minimlx_runtime.qwen25_mrope import (
    qwen25_mrope_axis_selector,
    qwen25_mrope_positions,
)


class Qwen25MRoPETests(unittest.TestCase):
    def test_chunked_axis_selector_matches_qwen25_sections(self):
        selector = qwen25_mrope_axis_selector((2, 3, 3), 8)
        self.assertEqual(selector, [0, 0, 1, 1, 1, 2, 2, 2])

    def test_image_spatial_positions_and_text_continuation(self):
        token_ids = [10, 11, 90, 20, 20, 20, 20, 91, 12]
        positions, deltas = qwen25_mrope_positions(
            [token_ids],
            image_grid_thw=[(1, 4, 4)],
            image_token_id=20,
            video_token_id=21,
            vision_start_token_id=90,
            spatial_merge_size=2,
        )
        self.assertEqual(positions[0][0], [0, 1, 2, 3, 3, 3, 3, 5, 6])
        self.assertEqual(positions[1][0], [0, 1, 2, 3, 3, 4, 4, 5, 6])
        self.assertEqual(positions[2][0], [0, 1, 2, 3, 4, 3, 4, 5, 6])
        self.assertEqual(deltas, [[-2]])

    def test_video_temporal_axis_increments_across_frames(self):
        token_ids = [90, 21, 21, 21, 21, 21, 21, 21, 21]
        positions, _ = qwen25_mrope_positions(
            [token_ids],
            video_grid_thw=[(2, 2, 2)],
            image_token_id=20,
            video_token_id=21,
            vision_start_token_id=90,
            spatial_merge_size=1,
        )
        self.assertEqual(positions[0][0], [0, 1, 1, 1, 1, 2, 2, 2, 2])
        self.assertEqual(positions[1][0], [0, 1, 1, 2, 2, 1, 1, 2, 2])

    def test_left_padding_is_preserved_and_context_is_compacted(self):
        positions, deltas = qwen25_mrope_positions(
            [[0, 10, 90, 20, 20, 20, 20]],
            attention_mask=[[0, 1, 1, 1, 1, 1, 1]],
            image_grid_thw=[(1, 2, 2)],
            image_token_id=20,
            video_token_id=21,
            vision_start_token_id=90,
            spatial_merge_size=1,
        )
        self.assertEqual([axis[0][0] for axis in positions], [1, 1, 1])
        self.assertEqual(
            [axis[0][1:] for axis in positions],
            [[0, 1, 2, 2, 2, 2], [0, 1, 2, 2, 3, 3], [0, 1, 2, 3, 2, 3]],
        )
        self.assertEqual(deltas, [[-2]])


if __name__ == "__main__":
    unittest.main()
