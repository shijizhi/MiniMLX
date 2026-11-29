import unittest

from tools.check_qwen4_batch_mtp import context_prompt


class _CharacterTokenizer:
    def __init__(self):
        self.longest_input = 0

    def encode(self, text, *, add_special_tokens=False):
        self.longest_input = max(self.longest_input, len(text))
        return list(text)

    @staticmethod
    def decode(tokens):
        return "".join(tokens)


class Qwen4MTPBenchmarkPromptTests(unittest.TestCase):
    def test_prompt_builder_uses_only_a_bounded_context_window(self):
        tokenizer = _CharacterTokenizer()
        prompt = context_prompt("0123456789" * 100_000, tokenizer, 32)

        self.assertEqual(len(prompt), 32)
        self.assertLessEqual(tokenizer.longest_input, 32 * 8)

    def test_short_corpus_repeats_until_the_requested_token_count(self):
        prompt = context_prompt("abc", _CharacterTokenizer(), 8)

        self.assertEqual(len(prompt), 8)
        self.assertEqual(prompt, "bcabcabc")

    def test_prompt_builder_rejects_empty_input(self):
        with self.assertRaisesRegex(ValueError, "corpus is empty"):
            context_prompt("", _CharacterTokenizer(), 8)


if __name__ == "__main__":
    unittest.main()
