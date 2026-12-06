# Copyright © 2026 Apple Inc.

# Official Qwen4-MoE text implementation; see UPSTREAM.md.

from .config import ModelArgs
from .model import Model

__all__ = [
    "Model",
    "ModelArgs",
]
