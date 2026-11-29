import json
import os
import tempfile
from types import SimpleNamespace
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np

from minimlx_runtime.qwen4_mtp import (
    embedded_mtp_source,
    merge_qwen4_mtp_block_inject_weights,
    resolve_qwen4_mtp_draft,
)
from minimlx_runtime.types import Acceleration


class EmbeddedMTPTests(unittest.TestCase):
    def test_qwen4_mtp_sanitizer_merges_block_inject_like_mlx_lm(self):
        weights = {
            "layers.0.attn_hyper_connection.input_mix_weight_down.weight": np.array(
                [[1.0, 2.0]]
            ),
            "layers.0.attn_hyper_connection.block_inject_weight.weight": np.array(
                [[3.0, 4.0], [5.0, 6.0]]
            ),
        }
        sanitized = merge_qwen4_mtp_block_inject_weights(
            weights, np.concatenate
        )

        self.assertNotIn(
            "layers.0.attn_hyper_connection.block_inject_weight.weight", sanitized
        )
        np.testing.assert_array_equal(
            sanitized[
                "layers.0.attn_hyper_connection.input_mix_weight_down.weight"
            ],
            np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]),
        )

    def test_requires_configuration_and_actual_mtp_weights(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder)
            config = {"model_type": "qwen4_exp", "text_config": {"mtp_num_hidden_layers": 1}}
            (source / "config.json").write_text(json.dumps(config))
            index = source / "model.safetensors.index.json"
            index.write_text(json.dumps({"weight_map": {"model.layers.0.weight": "a"}}))
            self.assertIsNone(embedded_mtp_source(source))
            index.write_text(json.dumps({"weight_map": {"mtp.fc_hidden.weight": "a"}}))
            self.assertEqual(embedded_mtp_source(source), source)
            self.assertEqual(embedded_mtp_source(source / ".minimlx-ssd"), source)
            config["text_config"]["mtp_num_hidden_layers"] = 0
            (source / "config.json").write_text(json.dumps(config))
            self.assertIsNone(embedded_mtp_source(source))

    def test_embedded_mtp_is_config_driven_and_respects_selected_mode(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder)
            (source / "config.json").write_text(
                json.dumps({
                    "model_type": "qwen4_exp",
                    "text_config": {"mtp_num_hidden_layers": 2},
                })
            )
            (source / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"language_model.mtp.layers.0.weight": "model.safetensors"}})
            )

            # No model-repository identity is involved in capability detection.
            self.assertEqual(resolve_qwen4_mtp_draft(source), (source, True))
            self.assertIsNone(
                resolve_qwen4_mtp_draft(
                    source,
                    SimpleNamespace(accelerations=frozenset({Acceleration.DFLASH})),
                )
            )
            with self.assertRaisesRegex(ValueError, "select one acceleration"):
                resolve_qwen4_mtp_draft(
                    source,
                    SimpleNamespace(
                        accelerations=frozenset({Acceleration.MTP, Acceleration.DFLASH})
                    ),
                )
            configured = Path(folder) / "external-draft"
            plan = SimpleNamespace(
                accelerations=frozenset({Acceleration.MTP}),
                acceleration_components={Acceleration.MTP: str(configured)},
            )
            self.assertEqual(
                resolve_qwen4_mtp_draft(source, plan), (configured.resolve(), False)
            )
            with patch.dict(os.environ, {"MINIMLX_DISABLE_EMBEDDED_MTP": "1"}):
                self.assertIsNone(resolve_qwen4_mtp_draft(source))
                self.assertEqual(
                    resolve_qwen4_mtp_draft(source, plan),
                    (configured.resolve(), False),
                )


if __name__ == "__main__":
    unittest.main()
