# Document OCR

MiniMLX exposes document transcription through its existing image-capable MLX inference route. The document layer owns file decoding, page rendering, order, limits, and result assembly; the selected model adapter owns image preprocessing and inference. This keeps model execution behind MiniMLX's MLX-LM-oriented boundary and does not add an `mlx-vlm` dependency.

The separation follows two patterns in `mlx-vlm`: MiniCPM-OCR performs a page-to-Markdown task with its model-specific processor, while structured OCR pipelines separate layout and reading-order detection from region recognition. MiniMLX has its own PP-DocLayoutV3 detector, `minicpm_ocr` family adapter, MLX-LM Qwen3.5 text route, and OCR image-slicing components. It does not install or import `mlx-vlm`. The MiniCPM-OCR 4-bit MLX checkpoint and PP-DocLayoutV3 MLX checkpoint have both been loaded and exercised through the runtime, including a two-page PDF and the `/v1/ocr` route. This verifies the integration path; it is not a broad OCR accuracy benchmark.

## Supported inputs

- PDF documents, rendered page by page with PDFium.
- PNG, JPEG, WebP, TIFF (including multipage), and BMP images.
- Per-page Markdown output and a combined Markdown document.
- `document`, `table`, and `formula` extraction instructions.

The currently loaded model must support image input. This API does not silently switch models or load a second OCR model. For dense documents, OCR quality depends on the selected model's visual resolution and context limits; low-resolution or unclear regions may be transcribed incorrectly.

Processing is sequential to bound working memory and preserve page order. By default, the recognizer processes each whole page and returns no region boxes. For a local PP-DocLayoutV3 MLX checkpoint, attach the built-in detector:

MiniCPM-OCR uses the checkpoint's `downsample_mode` by default (`4x` unless configured otherwise). The processor supports both `4x` and `16x`, validates patch-grid alignment for the selected mode, and calculates visual placeholder counts from the actual resized patches. Processor options such as slice mode, maximum slice count, and adaptive small-image upscaling are read from the model's processor configuration. Adaptive upscaling requires OpenCV, which is included in MiniMLX's runtime dependencies.

```python
runtime.load_document_layout_model("/path/to/pp-doclayout-v3-mlx")
```

The detector returns pixel-space `DocumentRegion` values with labels, confidence, and reading order; MiniMLX crops each region, runs recognition, and returns the recognized text and boxes. A custom detector can still be attached through `Runtime.set_document_layout_detector`. Scanned PDFs are rasterized; embedded PDF text is not extracted as a shortcut, so selectable text and scanned pages follow the same visual path.

## Runtime API

```python
from pathlib import Path
from minimlx_runtime import Runtime

runtime = Runtime()
runtime.load("/path/to/nativ-community--MiniCPM-OCR-1.0-4bit")
runtime.load_document_layout_model("/path/to/HashNuke--pp-doclayout-v3-mlx")
result = runtime.ocr_document(
    Path("report.pdf").read_bytes(),
    filename="report.pdf",
    mime_type="application/pdf",
    mode="document",
    max_tokens=4096,
)
print(result.markdown)
```

`result.pages` preserves page boundaries and includes per-page token usage and inference metrics. `result.as_dict()` returns a JSON-compatible value.

The optional layout stage uses a MiniMLX-owned contract, independent of any model library:

```python
from minimlx_runtime.document_layout import DocumentRegion

class MyLayoutDetector:
    def detect(self, image):
        # left, top, right, bottom in page pixels; reading_order starts at 1.
        return [DocumentRegion((40, 80, 900, 360), "text", 1, 0.97)]

runtime.set_document_layout_detector(MyLayoutDetector())
```

When starting the HTTP API from the command line, enable the bundled layout detector with `--layout-model-dir`:

```bash
minimlx-runtime api /path/to/nativ-community--MiniCPM-OCR-1.0-4bit \
  --layout-model-dir /path/to/HashNuke--pp-doclayout-v3-mlx
```

The layout checkpoint is loaded alongside the recognition model and remains resident for `/v1/ocr` requests. It is optional; without it, OCR still runs on each page as a whole. Both models are checked against available unified memory before loading.

The MiniCPM-OCR example uses the 4-bit MLX checkpoint `nativ-community/MiniCPM-OCR-1.0-4bit`; its model card reports a 2.16 GB download. The optional layout detector uses `HashNuke/pp-doclayout-v3-mlx` (about 133 MB). Both recognition and layout weights stay local; no remote OCR service is used.

## HTTP API

`POST /v1/ocr` accepts base64 file content. The endpoint shares the loaded model and API authentication/memory admission controls with chat inference.

```json
{
  "model": "YOUR_MODEL_ID",
  "filename": "report.pdf",
  "mime_type": "application/pdf",
  "file_base64": "JVBERi0x...",
  "mode": "document",
  "max_tokens": 4096,
  "render_dpi": 180
}
```

The response contains `result.markdown` and an ordered `result.pages` array. Each page has its page number, Markdown, token usage, generation metrics, and a `regions` array (empty if no layout detector is attached). Detected regions include normalized `[y0, x0, y1, x1]` boxes on a 0–1000 scale, label, reading order, confidence, and recognized text. `mode` may be `document`, `table`, or `formula`; `instructions` adds a short user instruction. PDF rendering defaults to 180 DPI and accepts 72–400 DPI. A document is limited to 64 MiB and 100 pages by default; per-page image pixel and transport limits are applied before inference.

## Design references

- [MLX-VLM MiniCPM-OCR](https://github.com/Neywa-Labs/mlx-vlm/blob/main/mlx_vlm/models/minicpm_ocr/README.md) — model-specific full-page OCR and image slicing.
- [MLX-VLM IndicOCR](https://github.com/Neywa-Labs/mlx-vlm/blob/main/mlx_vlm/models/indic_ocr/README.md) — layout detection, reading order, region recognition, Markdown and JSON output.
- [pypdfium2](https://github.com/pypdfium2-team/pypdfium2) — PDF page rendering.

## Desktop defaults and advanced overrides

MiniCPM-OCR is an end-to-end page recognizer. Its normal pipeline needs no external layout detector; an empty `regions` array in that mode is expected. MiniMLX never assumes that every OCR model needs PP-DocLayoutV3.

In **Models → model configuration → Advanced → Document OCR**, **Automatic** inherits the checkpoint's declared pipeline. **Off** explicitly disables an external detector. To opt into region recognition, download `HashNuke/pp-doclayout-v3-mlx` in Models and select it in this setting. Layout checkpoints are managed as auxiliary models, not standalone generation models. Saving settings for the running model restarts its API service with the selection.

A checkpoint can declare an included local detector in `config.json` using `"minimlx_ocr": {"layout_model": "layout"}`. The path is relative to that checkpoint and must remain inside it. This is MiniMLX metadata, not a standard Hugging Face field; existing checkpoints without it keep their native full-page pipeline. A missing declared detector produces a startup error. Explicit desktop or CLI overrides take precedence over checkpoint defaults. No model is downloaded implicitly.
