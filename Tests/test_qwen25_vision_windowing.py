import unittest

import numpy as np

from minimlx_runtime.qwen25_vision_windowing import (
    qwen25_inverse_window_index,
    qwen25_window_index,
)


class Qwen25VisionWindowingTests(unittest.TestCase):
    def test_single_window_keeps_row_major_patch_group_order(self):
        index, cu_seqlens = qwen25_window_index(
            [(1, 4, 4)], window_size=56, spatial_merge_size=2, patch_size=14
        )
        np.testing.assert_array_equal(index, np.arange(4))
        np.testing.assert_array_equal(cu_seqlens, [0, 16])

    def test_two_by_two_windows_match_qwen25_patch_group_order(self):
        index, cu_seqlens = qwen25_window_index(
            [(1, 8, 8)], window_size=56, spatial_merge_size=2, patch_size=14
        )
        np.testing.assert_array_equal(
            index,
            [0, 1, 4, 5, 2, 3, 6, 7, 8, 9, 12, 13, 10, 11, 14, 15],
        )
        np.testing.assert_array_equal(cu_seqlens, [0, 16, 32, 48, 64])

    def test_multiple_windows_are_a_full_permutation_and_have_valid_lengths(self):
        index, cu_seqlens = qwen25_window_index(
            [(1, 16, 16)], window_size=56, spatial_merge_size=2, patch_size=14
        )
        self.assertEqual(index.size, 64)
        np.testing.assert_array_equal(np.sort(index), np.arange(64))
        self.assertEqual(cu_seqlens[0], 0)
        self.assertEqual(cu_seqlens[-1], 256)
        self.assertTrue(np.all(np.diff(cu_seqlens) > 0))
        restored = index[qwen25_inverse_window_index(index)]
        np.testing.assert_array_equal(restored, np.arange(64))

    def test_multiple_frames_and_images_use_disjoint_index_ranges(self):
        index, cu_seqlens = qwen25_window_index(
            [(2, 8, 8), (1, 4, 4)],
            window_size=56,
            spatial_merge_size=2,
            patch_size=14,
        )
        self.assertEqual(index.size, 36)
        np.testing.assert_array_equal(np.sort(index), np.arange(36))
        self.assertEqual(cu_seqlens[-1], 144)

    def test_invalid_grids_and_non_permutation_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "divisible"):
            qwen25_window_index(
                [(1, 3, 4)], window_size=56, spatial_merge_size=2, patch_size=14
            )
        with self.assertRaisesRegex(ValueError, "permutation"):
            qwen25_inverse_window_index(np.asarray([0, 0]))


if __name__ == "__main__":
    unittest.main()
