"""Backend-neutral validation and normalization for image and video inputs."""

from __future__ import annotations

import base64
import os
import tempfile
from io import BytesIO
from pathlib import Path
from typing import Any


def image_input(part: Any) -> Any:
    """Validate and decode a transport image for a model processor."""
    max_bytes = max(1, int(os.environ.get("MINIMLX_MAX_IMAGE_BYTES", str(16 * 1024 * 1024))))
    max_pixels = max(1, int(os.environ.get("MINIMLX_MAX_IMAGE_PIXELS", str(40 * 1000 * 1000))))

    def decode(raw: bytes):
        if len(raw) > max_bytes:
            raise ValueError(f"image exceeds MINIMLX_MAX_IMAGE_BYTES ({max_bytes})")
        from PIL import Image

        image = Image.open(BytesIO(raw))
        image.load()
        if image.width * image.height > max_pixels:
            raise ValueError(f"image exceeds MINIMLX_MAX_IMAGE_PIXELS ({max_pixels})")
        return image

    def validate_file(path: Path) -> None:
        try:
            if path.stat().st_size > max_bytes:
                raise ValueError(f"image exceeds MINIMLX_MAX_IMAGE_BYTES ({max_bytes})")
            from PIL import Image

            with Image.open(path) as image:
                image.load()
                if image.width * image.height > max_pixels:
                    raise ValueError(f"image exceeds MINIMLX_MAX_IMAGE_PIXELS ({max_pixels})")
        except OSError as exc:
            raise ValueError(f"cannot read image file: {path}") from exc

    if part.uri is not None:
        from urllib.parse import unquote, urlparse

        parsed = urlparse(part.uri)
        if parsed.scheme == "data" and ";base64" in parsed.path:
            try:
                return decode(base64.b64decode(parsed.path.split(",", 1)[1], validate=True))
            except (ValueError, base64.binascii.Error) as exc:
                raise ValueError("invalid base64 data URI image") from exc
        if parsed.scheme == "file":
            path = Path(unquote(parsed.path))
            validate_file(path)
            return str(path)
        if parsed.scheme in {"http", "https"} and os.environ.get("MINIMLX_ALLOW_REMOTE_IMAGES") != "1":
            raise ValueError("remote images are disabled; use a local URI or base64 payload")
        return part.uri
    if part.data_base64 is not None:
        try:
            return decode(base64.b64decode(part.data_base64, validate=True))
        except (ValueError, base64.binascii.Error) as exc:
            raise ValueError("invalid base64 image payload") from exc
    raise ValueError("image content requires a URI or base64 payload")


def video_input(part: Any) -> tuple[Any, dict[str, Any] | None, str | None]:
    """Validate and normalize a video reference or timestamped frames."""
    if part.frames is None:
        if part.uri is not None:
            from urllib.parse import unquote, urlparse

            parsed = urlparse(part.uri)
            if parsed.scheme in ("", "file"):
                path = unquote(parsed.path) if parsed.scheme == "file" else part.uri
                if not Path(path).is_file():
                    raise ValueError(f"video file does not exist: {path}")
                max_bytes = max(1, int(os.environ.get("MINIMLX_MAX_VIDEO_BYTES", str(128 * 1024 * 1024))))
                if Path(path).stat().st_size > max_bytes:
                    raise ValueError(f"video exceeds MINIMLX_MAX_VIDEO_BYTES ({max_bytes})")
                return str(path), None, None
            raise ValueError("remote videos are disabled; use a local URI or base64 payload")
        raw = base64.b64decode(part.data_base64 or "", validate=True)
        max_bytes = max(1, int(os.environ.get("MINIMLX_MAX_VIDEO_BYTES", str(128 * 1024 * 1024))))
        if len(raw) > max_bytes:
            raise ValueError(f"video exceeds MINIMLX_MAX_VIDEO_BYTES ({max_bytes})")
        suffix = {"video/mp4": ".mp4", "video/quicktime": ".mov", "video/webm": ".webm"}.get(
            part.mime_type, ".mp4"
        )
        with tempfile.NamedTemporaryFile(prefix="minimlx-video-", suffix=suffix, delete=False) as stream:
            stream.write(raw)
            path = stream.name
        return path, None, path

    import numpy as np
    from PIL import Image

    frames = []
    for frame_part in part.frames:
        frame = image_input(frame_part)
        if isinstance(frame, (str, os.PathLike)):
            with Image.open(frame) as image:
                frame = image.convert("RGB").copy()
        else:
            frame = frame.convert("RGB")
        frames.append(frame)
    max_pixels = max(1, int(os.environ.get("MINIMLX_MAX_IMAGE_PIXELS", str(40 * 1000 * 1000))))
    if any(frame.width * frame.height > max_pixels for frame in frames):
        raise ValueError(f"video frame exceeds MINIMLX_MAX_IMAGE_PIXELS ({max_pixels})")
    width = max(frame.width for frame in frames)
    height = max(frame.height for frame in frames)
    normalized = []
    for frame in frames:
        if frame.size != (width, height):
            canvas = Image.new("RGB", (width, height))
            canvas.paste(frame, ((width - frame.width) // 2, (height - frame.height) // 2))
            frame = canvas
        normalized.append(np.asarray(frame))
    timestamps = [float(frame.timestamp_seconds) for frame in part.frames]
    if timestamps != sorted(timestamps):
        raise ValueError("video frame timestamps must be in chronological order")
    gaps = [right - left for left, right in zip(timestamps, timestamps[1:]) if right > left]
    fps = (len(timestamps) - 1) / (timestamps[-1] - timestamps[0]) if len(timestamps) > 1 and timestamps[-1] > timestamps[0] else 1.0
    indices = [round(timestamp * fps) for timestamp in timestamps]
    metadata = {
        "total_num_frames": max(indices, default=0) + 1,
        "fps": fps or 1.0,
        "frames_indices": indices,
        "width": width,
        "height": height,
        "duration": timestamps[-1] + (min(gaps) if gaps else 1.0),
    }
    return np.stack(normalized), metadata, None


def decode_video_frames(
    source: str | Any,
    metadata: dict[str, Any] | None = None,
    *,
    target_fps: float = 2.0,
    min_frames: int = 4,
    max_frames: int | None = None,
    frame_factor: int = 1,
) -> tuple[Any, dict[str, Any]]:
    """Decode a local video into uniformly sampled RGB frames.

    This function is only used by MiniMLX-owned model processors. OpenCV is a
    direct runtime dependency because MiniMLX no longer relies on the
    transitive OpenCV installation that used to come from mlx-vlm.
    """
    import numpy as np

    if not isinstance(source, str):
        if metadata is None:
            raise ValueError("timestamped video frames require sampling metadata")
        return np.asarray(source), metadata

    import cv2

    capture = cv2.VideoCapture(source)
    if not capture.isOpened():
        capture.release()
        raise ValueError(f"cannot open video file: {source}")
    try:
        total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        source_fps = float(capture.get(cv2.CAP_PROP_FPS))
        if total <= 0:
            raise ValueError("video file does not report a valid frame count")
        if source_fps <= 0:
            source_fps = 24.0
        cap = max(1, int(max_frames or 768))
        minimum = max(1, int(min_frames))
        if frame_factor <= 0:
            raise ValueError("frame_factor must be positive")
        minimum = ((minimum + frame_factor - 1) // frame_factor) * frame_factor
        cap = (cap // frame_factor) * frame_factor
        if cap < frame_factor:
            raise ValueError("max_frames is smaller than the required frame factor")
        sampled_count = min(
            max(int(total / source_fps * target_fps), minimum), cap, total
        )
        sampled_count = (sampled_count // frame_factor) * frame_factor
        if sampled_count < frame_factor:
            raise ValueError("video has too few frames for the configured frame factor")
        indices = np.linspace(0, total - 1, sampled_count).round().astype(int).tolist()
        frames = []
        for index in indices:
            capture.set(cv2.CAP_PROP_POS_FRAMES, index)
            ok, frame = capture.read()
            if not ok or frame is None:
                raise ValueError(f"could not decode video frame {index}")
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    finally:
        capture.release()
    return np.stack(frames), {
        "total_num_frames": total,
        "fps": source_fps,
        "frames_indices": indices,
        "width": int(frames[0].shape[1]),
        "height": int(frames[0].shape[0]),
        "duration": total / source_fps,
    }
