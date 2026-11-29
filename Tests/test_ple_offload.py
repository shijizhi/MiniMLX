import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from minimlx_runtime.ple_offload import (
    PLE_MARKER,
    install_paged_ple_embeddings,
    prepare_paged_ple_view,
    supports_paged_ple,
)


class PagedPLETests(unittest.TestCase):
    def test_paged_heads_ignore_checkpoint_alignment_tail(self):
        embedding = SimpleNamespace(
            head_vocab_sizes=[3, 4], ngram_embedding=[object(), object()]
        )
        model = SimpleNamespace(
            model=SimpleNamespace(
                layers=[SimpleNamespace(ple=SimpleNamespace(ple_embedding=embedding))]
            )
        )
        store = SimpleNamespace(row_count=8, closed=False, close=lambda: None)

        class FakeHead:
            def __init__(self, store, row_offset, row_count):
                self.store = store
                self.row_offset = row_offset
                self.row_count = row_count

        with (
            patch("minimlx_runtime.ple_offload.QuantizedPLEStore", return_value=store),
            patch("minimlx_runtime.ple_offload._PagedPLEHead", FakeHead),
        ):
            result = install_paged_ple_embeddings(model, "unused-manifest")

        self.assertIs(result, store)
        self.assertEqual(
            [(head.row_offset, head.row_count) for head in embedding.ngram_embedding],
            [(0, 3), (3, 4)],
        )

    def test_paged_ple_rejects_store_smaller_than_configured_heads(self):
        embedding = SimpleNamespace(
            head_vocab_sizes=[3, 4], ngram_embedding=[object(), object()]
        )
        model = SimpleNamespace(
            model=SimpleNamespace(
                layers=[SimpleNamespace(ple=SimpleNamespace(ple_embedding=embedding))]
            )
        )
        store = SimpleNamespace(row_count=6, close=lambda: setattr(store, "closed", True))
        store.closed = False

        with (
            patch("minimlx_runtime.ple_offload.QuantizedPLEStore", return_value=store),
            self.assertRaisesRegex(ValueError, "layout does not match"),
        ):
            install_paged_ple_embeddings(model, "unused-manifest")

        self.assertTrue(store.closed)

    def test_detects_supported_and_mixed_ple_layouts(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder)
            paged = source / ".minimlx-ssd"
            paged.mkdir()
            names = ["model" + PLE_MARKER + str(i) for i in range(2)]
            (source / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {name + ".weight": "weights" for name in names}}))
            quant = {"bits": 4, "group_size": 32, "mode": "affine"}
            config = {"model_type": "qwen4_exp", "quantization": quant}
            (source / "config.json").write_text(json.dumps(config))
            self.assertTrue(supports_paged_ple(paged))
            quant[names[1]] = {"bits": 4, "group_size": 16, "mode": "nvfp4"}
            (source / "config.json").write_text(json.dumps(config))
            self.assertFalse(supports_paged_ple(paged))

    def test_view_links_weights_and_keeps_source_unchanged(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder)
            paged = source / ".minimlx-ssd"
            (paged / "experts").mkdir(parents=True)
            (source / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"model" + PLE_MARKER + "0.weight": "source.safetensors"}}))
            config = {"model_type": "qwen4_exp", "text_config": {}, "quantization": {"bits": 4, "model" + PLE_MARKER + "0": {"bits": 4}}}
            (paged / "config.json").write_text(json.dumps(config))
            (source / "config.json").write_text(json.dumps(config))
            (paged / "offload_index.json").write_text('{}')
            (paged / "tokenizer.json").write_text('{}')
            (paged / "resident-0001.safetensors").write_bytes(b"weights")
            (paged / "experts/layer_0000.safetensors").write_bytes(b"experts")
            def build(original, output, cache_rows):
                self.assertEqual(original, source.resolve())
                self.assertEqual(cache_rows, 8192)
                output.write_text(json.dumps({"source_root": os.path.relpath(original, output.parent)}))
            with patch("minimlx_runtime.ple_offload.build_quantized_ple_manifest", build):
                view = prepare_paged_ple_view(paged)
                self.assertEqual(prepare_paged_ple_view(paged), view)
            self.assertEqual(os.stat(paged / "resident-0001.safetensors").st_ino, os.stat(view / "resident-0001.safetensors").st_ino)
            self.assertEqual(os.stat(paged / "experts/layer_0000.safetensors").st_ino, os.stat(view / "experts/layer_0000.safetensors").st_ino)
            self.assertEqual(json.loads((paged / "config.json").read_text()), config)
            generated = json.loads((view / "config.json").read_text())
            self.assertEqual(generated["text_config"]["ple_storage"]["manifest"], "ple-store.json")
            self.assertFalse(any(PLE_MARKER in key for key in generated["quantization"]))
            manifest = json.loads((view / "ple-store.json").read_text())
            self.assertEqual((view / manifest["source_root"]).resolve(), source.resolve())


if __name__ == "__main__":
    unittest.main()
