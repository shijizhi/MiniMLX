import unittest

from minimlx_runtime.multimodal_session_cache import SessionPromptCacheState


class SessionPromptCacheStateTests(unittest.TestCase):
    def test_empty_state_has_no_prefix(self):
        state = SessionPromptCacheState()

        self.assertIsNone(state.cache)
        self.assertIsNone(state.token_ids)
        self.assertEqual(state.find_prefix_length([1, 2, 3]), 0)

    def test_finds_shared_prefix_and_handles_divergence(self):
        state = SessionPromptCacheState()
        cache = [object()]
        state.update([1, 2, 3, 4], cache)

        self.assertIs(state.cache, cache)
        self.assertEqual(state.token_ids, [1, 2, 3, 4])
        self.assertEqual(state.find_prefix_length([1, 2, 8]), 2)
        self.assertEqual(state.find_prefix_length([1, 2, 3, 4, 5]), 4)
        self.assertEqual(state.find_prefix_length([7, 2, 3]), 0)

    def test_update_copies_token_ids_and_replaces_cache(self):
        state = SessionPromptCacheState()
        ids = [11, 12]
        first_cache = [object()]
        state.update(ids, first_cache)
        ids.append(13)

        self.assertEqual(state.token_ids, [11, 12])
        second_cache = [object(), object()]
        state.update([21, 22], second_cache)
        self.assertIs(state.cache, second_cache)
        self.assertEqual(state.find_prefix_length([21, 22, 23]), 2)


if __name__ == "__main__":
    unittest.main()
