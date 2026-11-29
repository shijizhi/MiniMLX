import unittest


class RawCompletionTokenizationTests(unittest.TestCase):
    def test_uses_mlx_lm_bos_inference_for_plain_prompt(self):
        from tools.legacy_vlm_adapter import _encode_raw_completion

        class Tokenizer:
            bos_token = "<s>"

            def __init__(self):
                self.calls = []

            def encode(self, text, **kwargs):
                self.calls.append((text, kwargs))
                return [1, 2]

        tokenizer = Tokenizer()
        prompt, ids = _encode_raw_completion(
            tokenizer,
            [
                {"role": "user", "content": [{"type": "text", "text": "alpha"}]},
                {"role": "assistant", "content": [{"type": "text", "text": "beta"}]},
            ],
        )

        self.assertEqual(prompt, "alpha\nbeta")
        self.assertEqual(ids, [1, 2])
        self.assertEqual(tokenizer.calls, [("alpha\nbeta", {"add_special_tokens": True})])

    def test_does_not_duplicate_existing_bos(self):
        from tools.legacy_vlm_adapter import _encode_raw_completion

        class Tokenizer:
            bos_token = "<s>"

            def encode(self, text, **kwargs):
                self.call = (text, kwargs)
                return [1]

        tokenizer = Tokenizer()
        prompt, _ = _encode_raw_completion(
            tokenizer,
            [{"role": "user", "content": [{"type": "text", "text": "<s>hello"}]}],
        )

        self.assertEqual(prompt, "<s>hello")
        self.assertEqual(tokenizer.call, ("<s>hello", {"add_special_tokens": False}))

    def test_missing_bos_uses_mlx_lm_default(self):
        from tools.legacy_vlm_adapter import _encode_raw_completion

        class Tokenizer:
            bos_token = None

            def encode(self, text, **kwargs):
                self.call = (text, kwargs)
                return []

        tokenizer = Tokenizer()
        _encode_raw_completion(tokenizer, [{"content": [{"type": "text", "text": "x"}]}])
        self.assertEqual(tokenizer.call, ("x", {"add_special_tokens": True}))


if __name__ == "__main__":
    unittest.main()
