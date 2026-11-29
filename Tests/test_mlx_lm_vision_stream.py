import sys
import json
import os
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from minimlx_runtime.adapters.mlx_lm_vision import MLXLMVisionAdapter
from minimlx_runtime.types import ModelDescriptor


class MLXLMVisionStreamTests(unittest.TestCase):
    def test_processor_discovery_uses_upstream_registry_and_model_remapping(self):
        package = MLXLMVisionAdapter._processor_package(
            {"model_type": "inkling2_loop"}
        )
        self.assertEqual(package, "inkling2")
        self.assertIsNone(
            MLXLMVisionAdapter._processor_package({"model_type": "unknown_vision"})
        )

        with tempfile.TemporaryDirectory() as model_dir:
            Path(model_dir, "config.json").write_text(
                json.dumps(
                    {
                        "model_type": "inkling2_loop",
                        "architectures": ["Inkling2LoopForConditionalGeneration"],
                    }
                )
            )
            descriptor = ModelDescriptor(
                model_dir=model_dir,
                model_type="inkling2_loop",
                architecture="Inkling2LoopForConditionalGeneration",
                tokenizer_family="huggingface",
                metadata={"has_vision": True},
            )
            self.assertTrue(MLXLMVisionAdapter.can_load(descriptor))

    def test_image_loading_uses_the_upstream_helper_protocol(self):
        processor = object()
        source = object()
        calls = []
        processors = types.ModuleType("mlx_lm.processors")
        processors.load_image = lambda actual_processor, actual_source: calls.append(
            (actual_processor, actual_source)
        ) or "rgb-image"
        mlx_lm = types.ModuleType("mlx_lm")
        mlx_lm.__path__ = []
        adapter = self._adapter()
        adapter.processor = processor  # Deliberately has no load_image method.
        with patch.dict(
            sys.modules,
            {"mlx_lm": mlx_lm, "mlx_lm.processors": processors},
        ):
            image = adapter._load_processor_image(source)
        self.assertEqual(image, "rgb-image")
        self.assertEqual(calls, [(processor, source)])

    def test_default_prefix_cache_is_scoped_to_session_and_clearable(self):
        created = []

        class Cache:
            def __init__(self, model, max_bytes):
                self.model = model
                self.max_bytes = max_bytes
                self.cleared = False
                created.append(self)

            def clear(self):
                self.cleared = True

        prompt_cache_module = types.ModuleType("minimlx_runtime.prompt_cache")
        prompt_cache_module.PrefixCache = Cache
        mlx_lm = types.ModuleType("mlx_lm")
        mlx_lm.__path__ = []
        adapter = self._adapter()
        adapter._prefix_cache_for_request = MLXLMVisionAdapter._prefix_cache_for_request.__get__(
            adapter, MLXLMVisionAdapter
        )
        with patch.dict(
            sys.modules,
            {
                "mlx_lm": mlx_lm,
                "minimlx_runtime.prompt_cache": prompt_cache_module,
            },
        ), patch.dict(
            os.environ,
            {"MINIMLX_ENABLE_PREFIX_APC": "0", "MINIMLX_ENABLE_VLM_APC": "0"},
        ):
            first = adapter._prefix_cache_for_request("session-a")
            second = adapter._prefix_cache_for_request("session-b")
            self.assertIsNot(first, second)
            self.assertIs(first, adapter._prefix_cache_for_request("session-a"))
            adapter.clear_session("session-a")
            after_session_clear = adapter._prefix_cache_for_request("session-a")
            adapter.unload()

        self.assertIsNot(first, after_session_clear)
        self.assertEqual(len(created), 3)
        self.assertTrue(all(cache.cleared for cache in created))

    def test_opt_in_apc_shares_bounded_cache_across_sessions(self):
        created = []

        class Cache:
            def __init__(self, model, max_bytes):
                self.model = model
                self.max_bytes = max_bytes
                self.cleared = False
                created.append(self)

            def clear(self):
                self.cleared = True

        prompt_cache_module = types.ModuleType("minimlx_runtime.prompt_cache")
        prompt_cache_module.PrefixCache = Cache
        mlx_lm = types.ModuleType("mlx_lm")
        mlx_lm.__path__ = []
        adapter = self._adapter()
        adapter._prefix_cache_for_request = MLXLMVisionAdapter._prefix_cache_for_request.__get__(
            adapter, MLXLMVisionAdapter
        )
        with patch.dict(
            sys.modules,
            {
                "mlx_lm": mlx_lm,
                "minimlx_runtime.prompt_cache": prompt_cache_module,
            },
        ), patch.dict(
            os.environ,
            {
                "MINIMLX_ENABLE_PREFIX_APC": "1",
                "MINIMLX_ENABLE_VLM_APC": "0",
                "MINIMLX_PREFIX_APC_MEMORY_GB": "0.25",
            },
        ):
            first = adapter._prefix_cache_for_request("session-a")
            second = adapter._prefix_cache_for_request("session-b")
            adapter.clear_session("session-a")
            after_session_clear = adapter._prefix_cache_for_request(None)
            adapter.unload()

        self.assertIs(first, second)
        self.assertIs(second, after_session_clear)
        self.assertEqual(len(created), 1)
        self.assertEqual(created[0].max_bytes, 250_000_000)
        self.assertTrue(created[0].cleared)

    def test_legacy_vlm_apc_settings_remain_compatible(self):
        created = []

        class Cache:
            def __init__(self, model, max_bytes):
                self.max_bytes = max_bytes
                created.append(self)

            def clear(self):
                pass

        prompt_cache_module = types.ModuleType("minimlx_runtime.prompt_cache")
        prompt_cache_module.PrefixCache = Cache
        mlx_lm = types.ModuleType("mlx_lm")
        mlx_lm.__path__ = []
        adapter = self._adapter()
        adapter._prefix_cache_for_request = MLXLMVisionAdapter._prefix_cache_for_request.__get__(
            adapter, MLXLMVisionAdapter
        )
        with patch.dict(
            sys.modules,
            {
                "mlx_lm": mlx_lm,
                "minimlx_runtime.prompt_cache": prompt_cache_module,
            },
        ), patch.dict(
            os.environ,
            {
                "MINIMLX_ENABLE_VLM_APC": "1",
                "MINIMLX_VLM_APC_MEMORY_GB": "0.125",
            },
        ):
            os.environ.pop("MINIMLX_ENABLE_PREFIX_APC", None)
            cache = adapter._prefix_cache_for_request("legacy-session")

        self.assertIs(cache, created[0])
        self.assertEqual(cache.max_bytes, 125_000_000)

    def _adapter(self, model_type="muse_spark"):
        adapter = MLXLMVisionAdapter()
        adapter.model = object()
        adapter.tokenizer = object()
        adapter.descriptor = SimpleNamespace(model_type=model_type)
        adapter._test_embedding = object()
        adapter._prepare_image_request = lambda *_args: (
            [1, 2], adapter._test_embedding, "media-key"
        )
        adapter._prefix_cache_for_request = lambda *_args: None
        return adapter

    def test_stream_uses_mlx_lm_embeddings_and_yields_each_delta(self):
        calls = []

        def stream_generate(model, tokenizer, prompt, **kwargs):
            calls.append((model, tokenizer, prompt, kwargs))
            yield SimpleNamespace(text="A", token=3)
            yield SimpleNamespace(text="B", tokens=[4, 5])

        mlx_lm = types.ModuleType("mlx_lm")
        mlx_lm.stream_generate = stream_generate
        adapter = self._adapter()
        with patch.dict(sys.modules, {"mlx_lm": mlx_lm}):
            chunks = list(adapter.stream_multimodal([], [object()], max_tokens=2))

        self.assertEqual(chunks, [
            {"text": "A", "token_ids": [3]},
            {"text": "B", "token_ids": [4, 5]},
        ])
        self.assertEqual(calls[0][2], [1, 2])
        self.assertIs(calls[0][3]["input_embeddings"], adapter._test_embedding)

    def test_gemma_style_visual_prefill_keeps_the_prompt_in_one_chunk(self):
        calls = []

        def stream_generate(model, tokenizer, prompt, **kwargs):
            calls.append((prompt, kwargs))
            yield SimpleNamespace(text="ok", token=9, prompt_tps=0, generation_tps=0)

        mlx_lm = types.ModuleType("mlx_lm")
        mlx_lm.stream_generate = stream_generate
        adapter = self._adapter("gemma4_unified")
        adapter.requires_full_multimodal_prefill = True
        adapter._prepare_image_request = lambda *_args: (
            [1, 2, 3, 4, 5], ["e1", "e2", "e3", "e4", "e5"], "media"
        )
        adapter._prefix_generation_state = lambda _sid, tokens, embeddings, _key: (
            tokens, embeddings, None, None
        )
        with patch.dict(sys.modules, {"mlx_lm": mlx_lm}):
            adapter.generate_multimodal([], [object()], prefill_step_size=2)

        self.assertEqual(calls[0][1]["prefill_step_size"], 5)

    def test_inkling_stream_hides_framing_markers_across_chunks(self):
        mlx_lm = types.ModuleType("mlx_lm")
        mlx_lm.stream_generate = lambda *_args, **_kwargs: iter(
            [
                SimpleNamespace(text="preamble<|content_", token=1),
                SimpleNamespace(text="text|>hello<|end_m", token=2),
                SimpleNamespace(text="essage|>hidden", token=3),
            ]
        )
        adapter = self._adapter("inkling2_loop")
        with patch.dict(sys.modules, {"mlx_lm": mlx_lm}):
            chunks = list(adapter.stream_multimodal([], [object()]))

        self.assertEqual("".join(chunk["text"] for chunk in chunks), "hello")
        self.assertEqual([chunk["token_ids"] for chunk in chunks], [[1], [2], [3]])

    def test_session_prefix_cache_is_shared_by_non_streaming_generation(self):
        saved = []
        cached = object()

        class Prefix:
            def lookup(self, tokens, *, semantic_key):
                self.lookup_args = (tokens, semantic_key)
                return 2, cached

            def put(self, tokens, cache, *, semantic_key):
                saved.append((tokens, cache, semantic_key))

        prefix = Prefix()
        adapter = self._adapter()
        adapter._prepare_image_request = lambda *_args: (
            [1, 2, 3], ["e1", "e2", "e3"], "stable-media"
        )
        adapter._prefix_cache_for_request = lambda *_args: prefix
        calls = []

        def stream_generate(model, tokenizer, prompt, **kwargs):
            calls.append((prompt, kwargs))
            kwargs["prompt_progress_callback"](1, 1)
            yield SimpleNamespace(
                text="answer", token=9, prompt_tps=0, generation_tps=0
            )

        mlx_lm = types.ModuleType("mlx_lm")
        mlx_lm.stream_generate = stream_generate
        with patch.dict(sys.modules, {"mlx_lm": mlx_lm}):
            result = adapter.generate_multimodal(
                [], [object()], session_id="chat-1"
            )

        self.assertEqual(calls[0][0], [3])
        self.assertEqual(calls[0][1]["input_embeddings"], ["e3"])
        self.assertIs(calls[0][1]["prompt_cache"], cached)
        self.assertEqual(prefix.lookup_args, ([1, 2, 3], "stable-media"))
        self.assertEqual(saved, [([1, 2, 3], cached, "stable-media")])
        self.assertEqual(result[2], "answer")


if __name__ == "__main__":
    unittest.main()
