"""Document OCR orchestration over MiniMLX's existing image inference route.

This module deliberately keeps document handling separate from a model's
vision implementation. A model adapter receives one rendered page at a time;
the orchestration layer owns PDF/image decoding, limits, ordering, and result
assembly. This mirrors the staged OCR design used by MLX-VLM without importing
or depending on it.
"""

from __future__ import annotations

import base64
import io
import math
import mimetypes
import os
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from .types import (
    ContentPart,
    GenerationPayload,
    InferenceRequest,
    InputMessage,
    ModelTask,
    Modality,
)
from .document_layout import DocumentLayoutDetector, DocumentRegion, validate_regions

DEFAULT_MAX_DOCUMENT_BYTES = 64 * 1024 * 1024
DEFAULT_MAX_DOCUMENT_PAGES = 100
DEFAULT_MAX_PAGE_PIXELS = 24_000_000
DEFAULT_RENDER_DPI = 180
MAX_RENDER_DPI = 400


def _encode_page(image) -> bytes:
    """Encode within the existing image transport's byte and pixel budgets."""
    image = image.convert("RGB")
    try:
        pixel_limit = min(
            DEFAULT_MAX_PAGE_PIXELS,
            max(1, int(os.environ.get("MINIMLX_MAX_IMAGE_PIXELS", "40000000"))),
        )
        if image.width * image.height > pixel_limit:
            scale = math.sqrt(pixel_limit / (image.width * image.height))
            resized = image.resize((max(1, int(image.width * scale)), max(1, int(image.height * scale))))
            image.close()
            image = resized
        byte_limit = max(1, int(os.environ.get("MINIMLX_MAX_IMAGE_BYTES", str(16 * 1024 * 1024))))
        for _ in range(5):
            buffer = io.BytesIO()
            image.save(buffer, format="JPEG", quality=90, optimize=True)
            encoded = buffer.getvalue()
            if len(encoded) <= byte_limit:
                return encoded
            scale = math.sqrt(byte_limit / len(encoded)) * 0.9
            resized = image.resize((max(1, int(image.width * scale)), max(1, int(image.height * scale))))
            image.close()
            image = resized
        raise ValueError("rendered page exceeds MINIMLX_MAX_IMAGE_BYTES after resizing")
    finally:
        image.close()


@dataclass(frozen=True)
class OCRPage:
    page_number: int
    markdown: str
    prompt_tokens: int
    completion_tokens: int
    metrics: dict[str, float]
    image_width: int
    image_height: int
    regions: tuple[DocumentRegion, ...] = ()
    layout_detected: bool = False


@dataclass(frozen=True)
class OCRDocument:
    filename: str
    mime_type: str
    page_count: int
    markdown: str
    pages: tuple[OCRPage, ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "filename": self.filename,
            "mime_type": self.mime_type,
            "page_count": self.page_count,
            "markdown": self.markdown,
            "pages": [
                {
                    "page_number": page.page_number,
                    "markdown": page.markdown,
                    "usage": {
                        "prompt_tokens": page.prompt_tokens,
                        "completion_tokens": page.completion_tokens,
                    },
                    "metrics": page.metrics,
                    "layout_detected": page.layout_detected,
                    "regions": [
                        region.as_dict(
                            page.image_width,
                            page.image_height,
                        )
                        for region in page.regions
                    ],
                }
                for page in self.pages
            ],
        }


def _page_prompt(mode: str, page_number: int, page_count: int, instructions: str) -> str:
    task = {
        "document": "Transcribe this document page faithfully.",
        "table": "Extract the tables on this page. Preserve rows, columns, headers, and cell text; return Markdown tables.",
        "formula": "Transcribe the equations on this page in LaTeX and preserve nearby labels and explanatory text.",
    }.get(mode)
    if task is None:
        raise ValueError("mode must be one of: document, table, formula")
    return "\n".join((
        task,
        "Return the page content, not a summary. Preserve the original language, spelling, numbers, punctuation, and reading order.",
        "Represent tables as Markdown tables, equations as LaTeX, and headings/lists with suitable Markdown. Describe a figure only when it contains meaningful document information.",
        "Do not invent text that is not visible. Mark genuinely unreadable spans as [unclear]. Return only the transcription.",
        f"Page {page_number} of {page_count}.",
        f"Additional instruction: {instructions}" if instructions else "",
    )).strip()


def _region_prompt(label: str, page_number: int, instructions: str) -> str:
    """Use OCR-specific task prompts for detector-classified page regions."""
    label_key = label.strip().lower().replace("_", "-").replace(" ", "-")
    task = {
        "table": "Table Recognition:",
        "formula": "Formula Recognition:",
        "display-formula": "Formula Recognition:",
        "seal": "Seal Recognition:",
        "chart": "Chart to Table:",
    }.get(label_key, "Text Recognition:")
    lines = [
        task,
        "Transcribe only the visible content in this crop. Preserve its original language and exact wording.",
        "For tables, preserve row and column structure. For formulas, return complete LaTeX. Do not summarize or invent missing content.",
        f"Source page: {page_number}.",
    ]
    if instructions:
        lines.append(f"Additional instruction: {instructions.strip()}")
    return "\n".join(lines)


def _validate_document(data: bytes, filename: str, mime_type: str | None) -> tuple[str, str]:
    if not isinstance(data, bytes) or not data:
        raise ValueError("document must contain non-empty bytes")
    if len(data) > DEFAULT_MAX_DOCUMENT_BYTES:
        raise ValueError(
            f"document exceeds the {DEFAULT_MAX_DOCUMENT_BYTES // (1024 * 1024)} MiB limit"
        )
    safe_name = Path(filename or "document").name[:255] or "document"
    if mime_type is not None and not isinstance(mime_type, str):
        raise ValueError("mime_type must be text")
    detected = (mime_type or mimetypes.guess_type(safe_name)[0] or "").lower()
    if detected == "application/x-pdf":
        detected = "application/pdf"
    if detected not in {"application/pdf", "image/png", "image/jpeg", "image/webp", "image/tiff", "image/bmp"}:
        raise ValueError("supported document types are PDF, PNG, JPEG, WebP, TIFF, and BMP")
    if detected == "application/pdf" and b"%PDF-" not in data[:1024]:
        raise ValueError("PDF content does not have a valid PDF signature")
    return safe_name, detected


def _open_image_pages(data: bytes, max_pages: int):
    try:
        from PIL import Image, ImageOps
    except ImportError as exc:
        raise RuntimeError("Pillow is required for image OCR") from exc
    try:
        image = Image.open(io.BytesIO(data))
        page_count = int(getattr(image, "n_frames", 1))
        if page_count > max_pages:
            image.close()
            raise ValueError(f"image document has {page_count} pages; maximum is {max_pages}")
        if image.width * image.height > 120_000_000:
            image.close()
            raise ValueError("image page is too large to decode safely (maximum 120 megapixels)")
        def encode_pages():
            try:
                for index in range(page_count):
                    try:
                        image.seek(index)
                        if image.width * image.height > 120_000_000:
                            raise ValueError(f"image page {index + 1} is too large to decode safely")
                        page = ImageOps.exif_transpose(image.copy())
                        yield _encode_page(page)
                    except ValueError:
                        raise
                    except Exception as exc:
                        raise ValueError(f"could not decode image page {index + 1}: {exc}") from exc
            finally:
                image.close()
        return page_count, encode_pages()
    except ValueError:
        raise
    except OSError as exc:
        raise ValueError(f"could not decode image document: {exc}") from exc
    except Exception as exc:
        raise ValueError(f"could not decode image document: {exc}") from exc


def _render_pdf_pages(data: bytes, max_pages: int, dpi: int):
    try:
        import pypdfium2 as pdfium
    except ImportError as exc:
        raise RuntimeError("PDF OCR requires pypdfium2 in the MiniMLX runtime") from exc
    try:
        document = pdfium.PdfDocument(data)
    except Exception as exc:
        raise ValueError(f"could not open PDF document: {exc}") from exc
    try:
        page_count = len(document)
        if page_count < 1:
            raise ValueError("PDF contains no pages")
        if page_count > max_pages:
            raise ValueError(f"PDF has {page_count} pages; maximum is {max_pages}")
    except Exception:
        document.close()
        raise
    scale = dpi / 72.0

    def render_pages():
        try:
            for index in range(page_count):
                page = document[index]
                try:
                    try:
                        width, height = page.get_size()
                        if width <= 0 or height <= 0:
                            raise ValueError(f"PDF page {index + 1} has invalid dimensions")
                        page_scale = min(scale, math.sqrt(DEFAULT_MAX_PAGE_PIXELS / (width * height)))
                        bitmap = page.render(scale=page_scale)
                        try:
                            image = bitmap.to_pil()
                            yield _encode_page(image)
                        finally:
                            bitmap.close()
                    except ValueError:
                        raise
                    except Exception as exc:
                        raise ValueError(f"could not render PDF page {index + 1}: {exc}") from exc
                finally:
                    page.close()
        finally:
            document.close()

    return page_count, render_pages()


def _infer_ocr_image(
    runtime,
    image_bytes: bytes,
    *,
    prompt: str,
    max_tokens: int,
    context_tokens: int | None,
    max_context_tokens: int | None,
):
    encoded = base64.b64encode(image_bytes).decode("ascii")
    request = InferenceRequest(
        task=ModelTask.GENERATION,
        messages=(InputMessage(
            role="user",
            content=(
                ContentPart(Modality.TEXT, text=prompt),
                ContentPart(Modality.IMAGE, data_base64=encoded, mime_type="image/jpeg"),
            ),
        ),),
        options={
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "context_tokens": context_tokens,
            "max_context_tokens": max_context_tokens,
        },
    )
    result = runtime.infer(request)
    if not isinstance(result.payload, GenerationPayload):
        raise RuntimeError("OCR model returned a non-generation result")
    return result


def _encode_crop(image, box: tuple[int, int, int, int]) -> bytes:
    crop = image.crop(box)
    try:
        return _encode_page(crop)
    finally:
        crop.close()


def ocr_document(
    runtime,
    data: bytes,
    *,
    filename: str = "document",
    mime_type: str | None = None,
    mode: str = "document",
    instructions: str = "",
    max_tokens: int = 4096,
    max_pages: int = DEFAULT_MAX_DOCUMENT_PAGES,
    render_dpi: int = DEFAULT_RENDER_DPI,
    context_tokens: int | None = None,
    max_context_tokens: int | None = None,
) -> OCRDocument:
    """OCR a PDF or image document with the currently loaded vision model.

    Processing is page-serial by design: it preserves document order and keeps
    image working memory bounded on Apple Silicon unified memory.
    """
    filename, mime_type = _validate_document(data, filename, mime_type)
    if runtime.adapter is None:
        raise RuntimeError("load() must be called before OCR")
    if not runtime.descriptor or not runtime.descriptor.metadata.get("has_vision"):
        raise ValueError("document OCR requires a loaded vision-language model")
    if mode not in {"document", "table", "formula"}:
        raise ValueError("mode must be one of: document, table, formula")
    if isinstance(max_pages, bool) or not isinstance(max_pages, int) or not 1 <= max_pages <= DEFAULT_MAX_DOCUMENT_PAGES:
        raise ValueError(f"max_pages must be between 1 and {DEFAULT_MAX_DOCUMENT_PAGES}")
    if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens <= 0:
        raise ValueError("max_tokens must be a positive integer")
    if isinstance(render_dpi, bool) or not isinstance(render_dpi, int) or not 72 <= render_dpi <= MAX_RENDER_DPI:
        raise ValueError(f"render_dpi must be between 72 and {MAX_RENDER_DPI}")
    if not isinstance(instructions, str) or len(instructions) > 4000:
        raise ValueError("instructions must be text of at most 4000 characters")
    for name, value in (
        ("context_tokens", context_tokens),
        ("max_context_tokens", max_context_tokens),
    ):
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, int) or value <= 0
        ):
            raise ValueError(f"{name} must be a positive integer when provided")

    page_count, page_images = (
        _render_pdf_pages(data, max_pages, render_dpi)
        if mime_type == "application/pdf"
        else _open_image_pages(data, max_pages)
    )
    pages: list[OCRPage] = []
    layout_detector: DocumentLayoutDetector | None = getattr(
        runtime, "document_layout_detector", None
    )
    if layout_detector is not None and not callable(getattr(layout_detector, "detect", None)):
        raise TypeError("document_layout_detector must provide detect(image)")
    try:
        for page_number, image_bytes in enumerate(page_images, start=1):
            try:
                from PIL import Image

                with Image.open(io.BytesIO(image_bytes)) as source_image:
                    image = source_image.convert("RGB")
            except Exception as exc:
                raise ValueError(f"could not decode rendered page {page_number}: {exc}") from exc
            try:
                width, height = image.size
                regions: tuple[DocumentRegion, ...] = ()
                if layout_detector is not None:
                    regions = validate_regions(layout_detector.detect(image), width, height)
                # Without a layout model, recognize the page as a whole. Never
                # synthesize boxes from generated Markdown or claim layout results.
                work = (
                    [(region, _encode_crop(image, region.box)) for region in regions]
                    if regions
                    else [(None, image_bytes)]
                )
                recognized: list[str] = []
                region_results: list[DocumentRegion] = []
                prompt_tokens = completion_tokens = 0
                metrics: dict[str, float] = {}
                for region, crop_bytes in work:
                    prompt = _page_prompt(
                        mode,
                        page_number,
                        page_count,
                        instructions.strip(),
                    )
                    if region is not None:
                        prompt = _region_prompt(
                            region.label,
                            page_number,
                            instructions,
                        )
                    result = _infer_ocr_image(
                        runtime,
                        crop_bytes,
                        prompt=prompt,
                        max_tokens=max_tokens,
                        context_tokens=context_tokens,
                        max_context_tokens=max_context_tokens,
                    )
                    text = result.payload.text.strip()
                    recognized.append(text)
                    prompt_tokens += int(result.usage.get("prompt_tokens", 0))
                    completion_tokens += int(result.usage.get("completion_tokens", 0))
                    for name, value in result.metrics.items():
                        if isinstance(value, (int, float)):
                            metrics[name] = metrics.get(name, 0.0) + float(value)
                    if region is not None:
                        region_results.append(replace(region, text=text))
            finally:
                image.close()
            pages.append(OCRPage(
                page_number=page_number,
                markdown="\n\n".join(text for text in recognized if text),
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                metrics=metrics,
                image_width=width,
                image_height=height,
                regions=tuple(region_results),
                layout_detected=bool(layout_detector and regions),
            ))
    finally:
        close = getattr(page_images, "close", None)
        if callable(close):
            close()
    markdown = "\n\n".join(
        f"<!-- page:{page.page_number} -->\n\n{page.markdown}" for page in pages
    )
    return OCRDocument(filename, mime_type, page_count, markdown, tuple(pages))
