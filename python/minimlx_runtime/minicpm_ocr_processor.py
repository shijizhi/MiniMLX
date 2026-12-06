"""Torch-free MiniCPM-OCR 1.0 image slicing and placeholder expansion."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


class MiniCPMOCRProcessor:
    """Prepare OCR images in MiniCPM's patch-packed 4x visual-token format."""

    def __init__(self, model_dir: str | Path, tokenizer, config: dict[str, Any]):
        root = Path(model_dir)
        preprocessor_path = root / "preprocessor_config.json"
        processor_path = root / "processor_config.json"
        self.preprocessor = self._read(preprocessor_path)
        self.processor_config = self._read(processor_path)
        values = {**self.processor_config, **self.preprocessor}
        self.tokenizer = tokenizer
        self.patch_size = int(values.get("patch_size", config.get("patch_size", 14)))
        self.scale_resolution = int(values.get("scale_resolution", 448))
        self.max_slice_nums = int(values.get("max_slice_nums", config.get("max_slice_nums", 9)))
        self.slice_mode = bool(values.get("slice_mode", config.get("slice_mode", True)))
        self.downsample_mode = str(values.get("downsample_mode", config.get("downsample_mode", "4x")))
        self.disable_small_image_upsize = bool(values.get("disable_small_image_upsize", False))
        self.adaptive_small_image_upsize = bool(values.get("adaptive_small_image_upsize", False))
        self.small_image_upsize = str(
            values.get(
                "small_image_upsize",
                "adaptive" if self.adaptive_small_image_upsize else (
                    "never" if self.disable_small_image_upsize else "always"
                ),
            )
        ).lower()
        if self.small_image_upsize not in {"always", "never", "adaptive"}:
            raise ValueError("small_image_upsize must be 'always', 'never', or 'adaptive'")
        self.adaptive_upsize_font_px = float(values.get("adaptive_upsize_font_px", 12.0))
        self.adaptive_upsize_dense_per_kpx = float(values.get("adaptive_upsize_dense_per_kpx", 2.0))
        self.adaptive_upsize_tiny_pixels = int(values.get("adaptive_upsize_tiny_pixels", 6272))
        self.adaptive_upsize_tiny_target_resolution = int(values.get("adaptive_upsize_tiny_target_resolution", 84))
        self.mean = np.asarray(values.get("image_mean", [0.5] * 3), dtype=np.float32).reshape(1, 1, 3)
        self.std = np.asarray(values.get("image_std", [0.5] * 3), dtype=np.float32).reshape(1, 1, 3)
        tok_cfg = self._read(root / "tokenizer_config.json")
        self.image_token = str(values.get("image_token", tok_cfg.get("image_token", "<|image_pad|>")))
        self.image_start = str(values.get("im_start", values.get("image_start", "<image>")))
        self.image_end = str(values.get("im_end", values.get("image_end", "</image>")))
        self.slice_start = str(values.get("slice_start", "<slice>"))
        self.slice_end = str(values.get("slice_end", "</slice>"))
        self.image_id_start = str(values.get("im_id_start", "<image_id>"))
        self.image_id_end = str(values.get("im_id_end", "</image_id>"))
        self.use_image_id = bool(values.get("use_image_id", True))
        unk = tok_cfg.get("unk_token", "<unk>")
        self.unk_token = str(unk.get("content", "<unk>")) if isinstance(unk, dict) else str(unk)

    @staticmethod
    def _read(path: Path) -> dict[str, Any]:
        try:
            value = json.loads(path.read_text())
        except FileNotFoundError:
            return {}
        if not isinstance(value, dict):
            raise ValueError(f"{path.name} must contain a JSON object")
        return value

    def _align(self, value: int, mode: str) -> int:
        # 4x uses only the 2x2 feature merger; 16x applies an additional
        # 2x2 ViT merger before the final feature merger.
        multiple = self.patch_size * (2 if mode == "4x" else 4)
        return max(round(value / multiple) * multiple, multiple)

    def _resize(self, size: tuple[int, int], *, mode: str, upscale: bool, resolution: int | None = None):
        width, height = size
        resolution = int(resolution or self.scale_resolution)
        if width * height > resolution**2 or upscale:
            ratio = width / max(height, 1)
            height = int(resolution / math.sqrt(max(ratio, 1e-6)))
            width = int(height * ratio)
        return self._align(width, mode), self._align(height, mode)

    def _adaptive_resolution(self, image: Image.Image) -> int | None:
        if self.small_image_upsize == "never":
            return None
        if self.small_image_upsize == "always":
            return self.scale_resolution
        try:
            import cv2
        except ImportError as exc:
            raise RuntimeError("MiniCPM-OCR adaptive image upscaling requires OpenCV") from exc
        with image.convert("L") as gray_image:
            gray = np.asarray(gray_image, dtype=np.uint8)
        height, width = gray.shape
        _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
        if float(np.mean(mask > 0)) > 0.5:
            mask = cv2.bitwise_not(mask)
        count, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        heights = []
        for x, y, w, h, area in stats[1:count]:
            if area >= 3 and h >= 2 and w < 0.9 * width and h < 0.9 * height:
                heights.append(int(h))
        font_size = float(np.median(heights)) if heights else 0.0
        density = len(heights) * 1000.0 / max(width * height, 1)
        if 0 < font_size <= self.adaptive_upsize_font_px and density >= self.adaptive_upsize_dense_per_kpx:
            return self.scale_resolution
        if width * height < self.adaptive_upsize_tiny_pixels:
            return self.adaptive_upsize_tiny_target_resolution
        return None

    def _grid(self, image: Image.Image, *, slice_mode: bool, max_slice_nums: int):
        width, height = image.size
        ratio = width * height / float(self.scale_resolution**2)
        multiple = min(math.ceil(ratio), max_slice_nums)
        if not slice_mode or multiple <= 1:
            return None
        best_grid = (1, 1)
        min_error = float("inf")
        log_ratio = math.log(width / max(height, 1))
        for count in (multiple - 1, multiple, multiple + 1):
            if count <= 1 or count > max_slice_nums:
                continue
            for rows in range(1, count + 1):
                if count % rows != 0:
                    continue
                columns = count // rows
                error = abs(log_ratio - math.log(columns / rows))
                if error < min_error or (error == min_error and rows > best_grid[0]):
                    best_grid = (rows, columns)
                    min_error = error
        return best_grid

    def _adaptive_tile(self, image: Image.Image, grid: tuple[int, int], row: int,
                       column: int, base_tile: Image.Image, *, mode: str):
        grid_y, grid_x = grid
        left = round(image.width * column / grid_x)
        right = round(image.width * (column + 1) / grid_x)
        top = round(image.height * row / grid_y)
        bottom = round(image.height * (row + 1) / grid_y)
        cell = image.crop((left, top, right, bottom))
        if cell.width < 1 or cell.height < 1 or cell.width * cell.height > self.scale_resolution**2:
            cell.close()
            return base_tile
        try:
            resolution = self._adaptive_resolution(cell)
        except Exception:
            cell.close()
            raise
        if resolution == self.scale_resolution:
            cell.close()
            return base_tile
        target = self._resize(
            cell.size,
            mode=mode,
            upscale=resolution is not None,
            resolution=resolution or self.scale_resolution,
        )
        if target[0] * target[1] >= base_tile.width * base_tile.height:
            cell.close()
            return base_tile
        if target == cell.size:
            base_tile.close()
            return cell
        try:
            resized = cell.resize(target, Image.Resampling.BICUBIC)
        finally:
            cell.close()
        base_tile.close()
        return resized

    def _slices(self, image: Image.Image, *, mode: str, slice_mode: bool, max_slice_nums: int):
        grid = self._grid(image, slice_mode=slice_mode, max_slice_nums=max_slice_nums)
        resolution = self._adaptive_resolution(image) if grid is None else None
        if grid is None:
            if resolution is None:
                # Keep native resolution for adaptive/disabled small-image upsize,
                # while still shrinking pages that exceed the model scale.
                resolution = self.scale_resolution if image.width * image.height > self.scale_resolution**2 else max(image.size)
                upscale = False
            else:
                upscale = True
            target = self._resize(image.size, mode=mode, upscale=upscale, resolution=resolution)
            return [image.resize(target, Image.Resampling.BICUBIC)], None
        source = None
        refined = None
        patches: list[Image.Image] = []
        try:
            source = image.resize(
                self._resize(image.size, mode=mode, upscale=False, resolution=self.scale_resolution),
                Image.Resampling.BICUBIC,
            )
            gy, gx = grid
            # Align the full refined canvas to the grid, then resize each grid cell
            # toward the slice budget, matching MiniCPM-OCR's get_refine_size rule.
            refine_width = max(round(image.width / gx) * gx, gx)
            refine_height = max(round(image.height / gy) * gy, gy)
            tile_width, tile_height = self._resize(
                (refine_width // gx, refine_height // gy),
                mode=mode,
                upscale=True,
                resolution=self.scale_resolution,
            )
            refine_width, refine_height = tile_width * gx, tile_height * gy
            refined = image.resize((refine_width, refine_height), Image.Resampling.BICUBIC)
            for y in range(gy):
                for x in range(gx):
                    patches.append(
                        refined.crop((x * tile_width, y * tile_height, (x + 1) * tile_width, (y + 1) * tile_height))
                    )
            if self.small_image_upsize == "adaptive":
                adjusted: list[Image.Image] = []
                try:
                    for row in range(gy):
                        for column, tile in enumerate(patches[row * gx:(row + 1) * gx]):
                            adjusted.append(
                                self._adaptive_tile(image, grid, row, column, tile, mode=mode)
                            )
                except Exception:
                    for patch in adjusted:
                        patch.close()
                    raise
                patches = adjusted
            return [source, *patches], grid
        except Exception:
            if source is not None:
                source.close()
            for patch in patches:
                patch.close()
            raise
        finally:
            if refined is not None:
                refined.close()

    def _pixels(self, image: Image.Image, *, mode: str):
        image = image.convert("RGB")
        try:
            width, height = image.size
            values = np.asarray(image, dtype=np.float32) / 255.0
            values = ((values - self.mean) / self.std).transpose(2, 0, 1)
            h = (height // self.patch_size) * self.patch_size
            w = (width // self.patch_size) * self.patch_size
            values = values[:, :h, :w]
            packed = values.reshape(3, h // self.patch_size, self.patch_size, w // self.patch_size, self.patch_size)
            packed = packed.transpose(0, 2, 1, 3, 4).reshape(3, self.patch_size, -1)
            target = np.asarray([h // self.patch_size, w // self.patch_size], dtype=np.int32)
            divisor = 2 if mode == "4x" else 4
            if target[0] % divisor or target[1] % divisor:
                raise ValueError(f"MiniCPM OCR patch grid {target.tolist()} is not divisible by {divisor}")
            token_count = int(target[0] // divisor * (target[1] // divisor))
            return packed.astype(np.float32), target, token_count
        finally:
            image.close()

    def __call__(self, prompt: str, *, images: list[np.ndarray], downsample_mode: str | None = None,
                 slice_mode: bool | None = None, max_slice_nums: int | None = None, **_kwargs):
        if not images:
            raise ValueError("MiniCPM-OCR requires at least one image")
        mode = downsample_mode or self.downsample_mode
        if mode not in ("4x", "16x"):
            raise ValueError("MiniCPM-OCR downsample_mode must be '4x' or '16x'")
        use_slices = self.slice_mode if slice_mode is None else bool(slice_mode)
        max_slices = self.max_slice_nums if max_slice_nums is None else int(max_slice_nums)
        if max_slices < 1:
            raise ValueError("max_slice_nums must be at least 1")
        placeholders = [self.image_token, "<image>"]
        marker = next((value for value in placeholders if prompt.count(value) == len(images)), None)
        if marker is None:
            raise ValueError(
                "MiniCPM-OCR chat template must provide exactly one image placeholder per image"
            )

        pixel_values = []
        target_sizes = []
        placeholder_counts = []
        grids = []
        for image_index, source in enumerate(images):
            if isinstance(source, Image.Image):
                image = source.convert("RGB")
            else:
                source_image = Image.fromarray(np.asarray(source).astype(np.uint8))
                try:
                    image = source_image.convert("RGB")
                finally:
                    source_image.close()
            try:
                if image.width * image.height > 120_000_000:
                    raise ValueError("MiniCPM-OCR image exceeds the 120 megapixel decode limit")
                slices, grid = self._slices(image, mode=mode, slice_mode=use_slices, max_slice_nums=max_slices)
                try:
                    packed = [self._pixels(part, mode=mode) for part in slices]
                    pixel_values.extend(item[0] for item in packed)
                    target_sizes.extend(item[1] for item in packed)
                    placeholder_counts.append([item[2] for item in packed])
                    grids.append(grid)
                finally:
                    for part in slices:
                        part.close()
            finally:
                image.close()

        counts = iter(placeholder_counts)
        image_index = 0
        def replace(_match):
            nonlocal image_index
            current_index = image_index
            image_index += 1
            counts_for_image = next(counts)
            chunks = []
            if self.use_image_id:
                chunks.append(f"{self.image_id_start}{current_index}{self.image_id_end}")
            chunks.append(f"{self.image_start}{self.unk_token * counts_for_image[0]}{self.image_end}")
            grid = grids[current_index]
            if grid is not None:
                slice_tokens = iter(counts_for_image[1:])
                gy, gx = grid
                for row in range(gy):
                    chunks.extend(
                        f"{self.slice_start}{self.unk_token * next(slice_tokens)}{self.slice_end}"
                        for _ in range(gx)
                    )
                    if row + 1 < gy:
                        chunks.append("\n")
            return "".join(chunks)
        # Avoid format-string interpretation of chat content; replace one marker at a time.
        rebuilt = []
        parts = prompt.split(marker)
        for index, part in enumerate(parts):
            rebuilt.append(part)
            if index < len(images):
                rebuilt.append(replace(None))
        expanded = "".join(rebuilt)

        ids = self.tokenizer.encode(expanded, add_special_tokens=False)
        try:
            start_ids = {
                int(self.tokenizer.convert_tokens_to_ids(self.image_start)),
                int(self.tokenizer.convert_tokens_to_ids(self.slice_start)),
            }
            end_ids = {
                int(self.tokenizer.convert_tokens_to_ids(self.image_end)),
                int(self.tokenizer.convert_tokens_to_ids(self.slice_end)),
            }
        except (TypeError, ValueError) as exc:
            raise ValueError("MiniCPM-OCR image/slice marker tokens are missing from the tokenizer") from exc
        unk_id = getattr(self.tokenizer, "unk_token_id", None)
        if unk_id is not None and any(token_id == int(unk_id) for token_id in start_ids | end_ids):
            raise ValueError("MiniCPM-OCR image/slice marker tokens are missing from the tokenizer")
        bounds = []
        index = 0
        while index < len(ids):
            if ids[index] not in start_ids:
                index += 1
                continue
            end = index + 1
            while end < len(ids) and ids[end] not in end_ids:
                end += 1
            if end >= len(ids):
                raise ValueError("MiniCPM-OCR image placeholder markers were lost during tokenization")
            bounds.append((index + 1, end))
            index = end + 1
        expected_token_counts = [count for group in placeholder_counts for count in group]
        if len(bounds) != len(expected_token_counts):
            raise ValueError(f"expected {len(expected_token_counts)} OCR image/slice spans, got {len(bounds)}")
        if any(end - start != expected for (start, end), expected in zip(bounds, expected_token_counts)):
            raise ValueError("MiniCPM-OCR image token count does not match patch features")
        return expanded, {
            "pixel_values": [pixel_values],
            "tgt_sizes": [np.stack(target_sizes).astype(np.int32)],
            "image_bound": [np.asarray(bounds, dtype=np.int32)],
            "downsample_mode": mode,
        }
