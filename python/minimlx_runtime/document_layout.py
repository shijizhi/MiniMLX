"""Model-neutral layout records and region geometry for document OCR.

The layout detector is deliberately a separate stage from text recognition:
detectors return page regions and reading order, while the selected vision
language adapter transcribes each crop. This module owns the boundary between
those stages and contains no mlx-vlm or model-family dependency.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Protocol


@dataclass(frozen=True)
class DocumentRegion:
    """A detector result with a pixel-space box on the original page."""

    box: tuple[int, int, int, int]  # left, top, right, bottom
    label: str
    reading_order: int
    score: float | None = None
    text: str = ""

    def __post_init__(self) -> None:
        if len(self.box) != 4:
            raise ValueError("region box must contain left, top, right, bottom")
        left, top, right, bottom = self.box
        if any(isinstance(value, bool) or not isinstance(value, int) for value in self.box):
            raise ValueError("region box coordinates must be integers")
        if left < 0 or top < 0 or right <= left or bottom <= top:
            raise ValueError("region box must have positive area and non-negative origin")
        if not isinstance(self.label, str) or not self.label:
            raise ValueError("region label must be non-empty text")
        if (
            isinstance(self.reading_order, bool)
            or not isinstance(self.reading_order, int)
            or self.reading_order < 1
        ):
            raise ValueError("reading_order must be a positive integer")
        if self.score is not None and (
            isinstance(self.score, bool)
            or not isinstance(self.score, (int, float))
            or not math.isfinite(self.score)
            or not 0 <= self.score <= 1
        ):
            raise ValueError("region score must be finite and between zero and one")

    def clipped(self, width: int, height: int) -> "DocumentRegion | None":
        left, top, right, bottom = self.box
        box = (
            min(max(left, 0), width),
            min(max(top, 0), height),
            min(max(right, 0), width),
            min(max(bottom, 0), height),
        )
        if box[2] <= box[0] or box[3] <= box[1]:
            return None
        return DocumentRegion(box, self.label, self.reading_order, self.score, self.text)

    def normalized(self, width: int, height: int) -> tuple[float, float, float, float]:
        """Return [y0, x0, y1, x1] on the common 0..1000 document scale."""
        left, top, right, bottom = self.box
        return (
            round(top * 1000 / height, 1),
            round(left * 1000 / width, 1),
            round(bottom * 1000 / height, 1),
            round(right * 1000 / width, 1),
        )

    def as_dict(self, width: int, height: int) -> dict[str, Any]:
        return {
            "bbox": list(self.normalized(width, height)),
            "label": self.label,
            "reading_order": self.reading_order,
            "score": self.score,
            "text": self.text,
        }


class DocumentLayoutDetector(Protocol):
    """Inference boundary for a future MiniMLX-native layout model provider."""

    def detect(self, image: Any) -> list[DocumentRegion]: ...


def validate_regions(
    regions: list[DocumentRegion], width: int, height: int
) -> tuple[DocumentRegion, ...]:
    """Clip, discard invalid/out-of-page detections, and order deterministically."""
    valid = []
    for region in regions:
        if not isinstance(region, DocumentRegion):
            raise TypeError("layout detector must return DocumentRegion values")
        clipped = region.clipped(width, height)
        if clipped is not None:
            valid.append(clipped)
    return tuple(sorted(valid, key=lambda item: (item.reading_order, item.box[1], item.box[0])))

