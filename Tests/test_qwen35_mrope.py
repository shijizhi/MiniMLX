import unittest

from minimlx_runtime.qwen35_mrope import (
    qwen35_image_context_window,
    qwen35_mrope_axis_selector,
    qwen35_mrope_positions,
)


class Qwen35MRoPETests(unittest.TestCase):
    def test_interleaved_frequency_axis_matches_qwen_section_layout(self):
        self.assertEqual(
            qwen35_mrope_axis_selector((11, 11, 10), 32),
            [0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0,
             1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1],
        )

    def test_image_grid_expands_to_three_axis_positions(self):
        image = 20
        vision_start = 10
        tokens = [1, vision_start, image, image, image, image, 11, 2, 3]

        positions, deltas = qwen35_mrope_positions(
            [tokens],
            image_grid_thw=[(1, 4, 4)],
            image_token_id=image,
            video_token_id=21,
            vision_start_token_id=vision_start,
            spatial_merge_size=2,
        )

        self.assertEqual(
            positions,
            [
                [[0, 1, 2, 2, 2, 2, 4, 5, 6]],
                [[0, 1, 2, 2, 3, 3, 4, 5, 6]],
                [[0, 1, 2, 3, 2, 3, 4, 5, 6]],
            ],
        )
        self.assertEqual(deltas, [[-2]])

    def test_video_grid_expands_to_timestamped_frame_markers(self):
        positions, deltas = qwen35_mrope_positions(
            [[1, 10, 21, 11, 9, 10, 21, 11, 2]],
            video_grid_thw=[(2, 2, 2)],
            image_token_id=20,
            video_token_id=21,
            vision_start_token_id=10,
            spatial_merge_size=2,
        )
        self.assertEqual(len(positions), 3)
        self.assertTrue(all(len(axis[0]) == 9 for axis in positions))
        self.assertEqual(positions[0][0][2], 2)
        self.assertEqual(positions[0][0][6], 6)
        self.assertEqual(deltas, [[0]])

    def test_padding_preserves_original_columns_and_text_path(self):
        positions, deltas = qwen35_mrope_positions(
            [[0, 7, 8], [7, 8, 0]],
            attention_mask=[[0, 1, 1], [1, 1, 0]],
            image_token_id=20,
            video_token_id=21,
            vision_start_token_id=10,
            spatial_merge_size=2,
        )
        self.assertEqual(positions, [[[1, 0, 1], [0, 1, 1]]] * 3)
        self.assertEqual(deltas, [[0], [0]])

    def test_rejects_grid_marker_mismatch(self):
        with self.assertRaisesRegex(ValueError, "more image markers"):
            qwen35_mrope_positions(
                [[10, 20]],
                image_token_id=20,
                video_token_id=21,
                vision_start_token_id=10,
                spatial_merge_size=2,
            )

    def test_context_window_drops_only_images_fully_before_suffix(self):
        image = 20
        vision_start = 10
        tokens = [
            vision_start, image, image, image, image, 11, 1,
            vision_start, image, image, image, image, 11, 9,
        ]
        start, retained = qwen35_image_context_window(
            tokens,
            [(1, 4, 4), (1, 4, 4)],
            limit=7,
            image_token_id=image,
            vision_start_token_id=vision_start,
            spatial_merge_size=2,
        )
        self.assertEqual(start, 7)
        self.assertEqual(retained, [(1, 4, 4)])

    def test_context_window_rejects_cutting_an_image_block(self):
        tokens = [10, 20, 20, 20, 20, 11, 1]
        with self.assertRaisesRegex(ValueError, "truncate an image token block"):
            qwen35_image_context_window(
                tokens,
                [(1, 4, 4)],
                limit=3,
                image_token_id=20,
                vision_start_token_id=10,
                spatial_merge_size=2,
            )


if __name__ == "__main__":
    unittest.main()
