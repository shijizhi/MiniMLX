"""MiniCPM-OCR checkpoint configuration values used by MiniMLX components."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class MiniCPMOCRVisionConfig:
    """SigLIP vision tower configuration from MiniCPM-V 4.6/OCR checkpoints."""

    model_type: str = "minicpmv4_6_vision"
    hidden_size: int = 1152
    intermediate_size: int = 4304
    num_hidden_layers: int = 27
    num_attention_heads: int = 16
    num_channels: int = 3
    image_size: int = 448
    patch_size: int = 14
    hidden_act: str = "gelu_pytorch_tanh"
    layer_norm_eps: float = 1e-6
    attention_dropout: float = 0.0
    window_kernel_size: tuple[int, int] = (2, 2)

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "MiniCPMOCRVisionConfig":
        allowed = cls.__dataclass_fields__
        values = {key: item for key, item in value.items() if key in allowed}
        if "window_kernel_size" in values:
            values["window_kernel_size"] = tuple(values["window_kernel_size"])
        return cls(**values)

    @property
    def window_hidden_size(self) -> int:
        return self.hidden_size * self.window_kernel_size[0] * self.window_kernel_size[1]

    @property
    def window_intermediate_size(self) -> int:
        return (
            self.intermediate_size
            * self.window_kernel_size[0]
            * self.window_kernel_size[1]
        )
