"""Load PP-DocLayoutV3 from a local MLX checkpoint without mlx-vlm."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .config import ModelConfig
from .pp_doclayout_v3 import Model


def model_classes(config: dict[str, Any]):
    if str(config.get("model_type", "")).lower() != "pp_doclayout_v3":
        raise ValueError("layout checkpoint must declare model_type=pp_doclayout_v3")
    return Model, ModelConfig


def load_layout_model(path: str | Path):
    from mlx_lm.utils import load_model
    from ..api.memory import memory_reserve_bytes, read_system_memory

    root = Path(path).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"PP-DocLayoutV3 checkpoint directory not found: {root}")
    weight_files = list(root.glob("model*.safetensors"))
    if not weight_files:
        raise FileNotFoundError(f"no model*.safetensors weights found in {root}")
    weight_bytes = sum(file.stat().st_size for file in weight_files)
    memory = read_system_memory()
    if memory.total_bytes is None or memory.available_bytes is None:
        raise RuntimeError("MiniMLX could not verify memory before loading PP-DocLayoutV3")
    safe_available = max(
        0, memory.available_bytes - memory_reserve_bytes(memory.total_bytes)
    )
    if int(weight_bytes * 1.25) > safe_available:
        raise RuntimeError(
            "PP-DocLayoutV3 does not fit the safe available memory budget. "
            "Close other apps or unload the current model first."
        )
    model, _ = load_model(
        root,
        lazy=False,
        strict=True,
        get_model_classes=model_classes,
    )
    return model


class PPDocLayoutV3Detector:
    """Convert PP-DocLayoutV3 detections to MiniMLX pixel-space regions."""

    def __init__(self, model, *, confidence: float = 0.35, image_size: int = 1024):
        if (
            isinstance(confidence, bool)
            or not isinstance(confidence, (int, float))
            or not 0 <= confidence <= 1
        ):
            raise ValueError("confidence must be between zero and one")
        if (
            isinstance(image_size, bool)
            or not isinstance(image_size, int)
            or image_size < 256
            or image_size > 2048
        ):
            raise ValueError("image_size must be between 256 and 2048")
        self.model = model
        self.confidence = confidence
        self.image_size = image_size

    def unload(self) -> None:
        self.model = None
        try:
            import mlx.core as mx

            mx.clear_cache()
        except ImportError:
            pass

    def detect(self, image):
        from ..document_layout import DocumentRegion

        if self.model is None:
            raise RuntimeError("PP-DocLayoutV3 detector has been unloaded")
        detections = self.model.detect(
            image,
            conf=self.confidence,
            img_size=self.image_size,
        )
        width, height = image.size
        ordered = []
        for item in detections:
            # Upstream's viewer schema is normalized [y0,x0,y1,x1] on 0..1000.
            y0, x0, y1, x1 = (float(value) for value in item["bbox"])
            box = (
                max(0, min(width, round(x0 * width / 1000))),
                max(0, min(height, round(y0 * height / 1000))),
                max(0, min(width, round(x1 * width / 1000))),
                max(0, min(height, round(y1 * height / 1000))),
            )
            if box[2] <= box[0] or box[3] <= box[1]:
                continue
            ordered.append(
                (
                    max(1, int(item.get("reading_order", len(ordered) + 1))),
                    DocumentRegion(
                        box=box,
                        label=str(item.get("label", "text")),
                        # Filled with a compact one-based rank below. The
                        # detector's raw ranks are positions among all decoder
                        # queries and can have gaps after confidence filtering.
                        reading_order=1,
                        score=float(item["score"]) if item.get("score") is not None else None,
                    ),
                )
            )
        ordered.sort(key=lambda entry: entry[0])
        return [
            DocumentRegion(
                box=region.box,
                label=region.label,
                reading_order=index,
                score=region.score,
            )
            for index, (_, region) in enumerate(ordered, start=1)
        ]
