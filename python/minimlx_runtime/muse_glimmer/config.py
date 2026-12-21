# Adapted from MLX-VLM (MIT), see licenses/MLX-VLM-MIT.txt.
import math
from dataclasses import dataclass
from typing import Dict, List, Optional

def video_pool_factor(ratio: int) -> int:
    if not isinstance(ratio, int) or ratio < 1 or math.isqrt(ratio) ** 2 != ratio:
        raise ValueError("video_compression_ratio must be a positive perfect square.")
    return math.isqrt(ratio)


@dataclass
class VisionConfig:
    model_type: str = "muse_glimmer_vision"
    patch_size: int = 14
    patch_temporal: int = 2
    merge_size: int = 2
    use_ij_pos_encoding: bool = False
    video_compression_ratio: int = 1
    pos_emb_height: int = 32
    pos_emb_width: int = 32
    hidden_size: int = 1536
    intermediate_size: int = 8960
    num_attention_heads: int = 16
    num_hidden_layers: int = 50
    hidden_act: str = "gelu"
    layer_norm_eps: float = 1e-5
    max_position_embeddings: int = 1024
    rope_parameters: Optional[Dict] = None
    layer_types: Optional[List[str]] = None

    def __post_init__(self):
        video_pool_factor(self.video_compression_ratio)
        if self.rope_parameters is None:
            self.rope_parameters = {"rope_theta": 10000.0, "rope_type": "default"}
        if self.layer_types is None:
            self.layer_types = [
                (
                    "full_attention"
                    if (idx + 1) % 4 == 0 or idx == self.num_hidden_layers - 1
                    else "window_attention"
                )
                for idx in range(self.num_hidden_layers)
            ]
