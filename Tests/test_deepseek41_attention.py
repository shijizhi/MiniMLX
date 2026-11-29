from __future__ import annotations

import unittest

import numpy as np

from minimlx_runtime.deepseek41_attention import deepseek41_image_window_indices
from minimlx_runtime.deepseek41_mlx_lm import deepseek41_model_args_config


def _legacy_vlm_mask(input_ids, *, vocab_size, window_size, max_image_tokens):
    """NumPy transcription of the locked mlx-vlm mask construction."""
    ids = np.asarray(input_ids)
    batch, length = ids.shape
    positions = np.arange(length, dtype=np.int32)[None, :]
    is_start = ids == vocab_size
    is_end = ids == vocab_size + 4
    valid = (np.cumsum(is_start, axis=1) > np.cumsum(is_end, axis=1)) | is_end
    starts = np.maximum.accumulate(np.where(is_start, positions, 0), axis=1)
    left = np.minimum((positions - starts) * valid, max_image_tokens - 1)
    ends = np.where(is_end, positions, length)
    ends = np.minimum.accumulate(ends[:, ::-1], axis=1)[:, ::-1]
    right = np.minimum(ends - positions, max_image_tokens) * valid
    left_extension = np.maximum(left - (window_size - 1), 0)
    starts = np.maximum(positions - (window_size - 1) - left_extension, 0)
    ends = positions + right
    key_positions = np.arange(length)[None, None, :]
    image_mask = (key_positions >= starts[..., None]) & (key_positions <= ends[..., None])

    causal = key_positions <= positions[..., None]
    causal &= key_positions >= np.maximum(positions - window_size + 1, 0)[..., None]
    image_rows = np.any(ids >= vocab_size, axis=1)
    return np.where(image_rows[:, None, None], image_mask, causal)


class DeepSeek41ImageAttentionTests(unittest.TestCase):
    def _assert_matches_legacy(self, input_ids, *, window=3, max_image_tokens=4):
        indices = deepseek41_image_window_indices(
            input_ids,
            vocab_size=100,
            window_size=window,
            max_image_tokens=max_image_tokens,
        )
        actual = np.zeros((len(input_ids), input_ids.shape[1], input_ids.shape[1]), dtype=bool)
        for batch_idx in range(indices.shape[0]):
            for query_idx in range(indices.shape[1]):
                row = indices[batch_idx, query_idx]
                row = row[row >= 0]
                actual[batch_idx, query_idx, row] = True
        expected = _legacy_vlm_mask(
            input_ids,
            vocab_size=100,
            window_size=window,
            max_image_tokens=max_image_tokens,
        )
        np.testing.assert_array_equal(actual, expected)

    def test_image_rows_match_legacy_visibility_and_text_rows_stay_causal(self):
        ids = np.array(
            [
                [7, 8, 100, 101, 102, 104, 9, 10],
                [7, 8, 9, 10, 11, 12, 13, 14],
            ],
            dtype=np.int32,
        )
        self._assert_matches_legacy(ids)

    def test_multiple_image_spans_match_legacy_visibility(self):
        ids = np.array([[100, 101, 104, 3, 100, 102, 103, 104]], dtype=np.int32)
        self._assert_matches_legacy(ids, window=2, max_image_tokens=3)

    def test_empty_sequence_has_empty_index_tensor(self):
        result = deepseek41_image_window_indices(
            np.empty((2, 0), dtype=np.int32),
            vocab_size=100,
            window_size=3,
            max_image_tokens=4,
        )
        self.assertEqual(result.shape, (2, 0, 0))
        self.assertEqual(result.dtype, np.int32)

    def test_mlx_lm_args_keep_top_level_vision_and_nested_text_settings(self):
        result = deepseek41_model_args_config(
            {
                "model_type": "deepseek_v41",
                "vision_n_layers": 12,
                "vision_max_n_token": 384,
                "text_config": {
                    "hidden_size": 4096,
                    "vocab_size": 129280,
                    "model_type": "deepseek_v41_text",
                },
            }
        )
        self.assertEqual(result["model_type"], "deepseek_v41")
        self.assertEqual(result["hidden_size"], 4096)
        self.assertEqual(result["vision_n_layers"], 12)
        self.assertEqual(result["vision_max_n_token"], 384)
        self.assertEqual(result["num_hash_layers"], 3)
        self.assertNotIn("text_config", result)

        text_only = deepseek41_model_args_config(
            {"model_type": "deepseek_v41_text", "hidden_size": 4096}
        )
        self.assertEqual(text_only["num_hash_layers"], 0)


if __name__ == "__main__":
    unittest.main()
