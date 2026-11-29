# MiniMLX v0.2.0

MiniMLX 0.2.0 broadens local model support and moves multimodal inference onto the MLX-LM runtime, while keeping the desktop workflow straightforward.

- Run image and video models through the MLX-LM based runtime and MiniMLX media components, without bundling the separate `mlx-vlm` runtime.
- Use automatic memory-aware loading: load model weights normally when unified memory is sufficient, or use MiniMLX SSD expert paging when it is not.
- Configure compatible MTP or DFlash draft models independently for supported targets.
- Use the Qwen3.5 vision route with repeated-image feature caching and streaming generation.
- Run Inkling 2 Mini text generation on Apple Silicon.
- See the app version directly in Settings.

## Install

Download `MiniMLX-0.2.0-arm64.dmg`, open it, and drag MiniMLX into Applications. Models are downloaded separately. An Apple Silicon Mac is required. The release DMG is signed and notarized by Apple; use the accompanying SHA-256 file to verify the download.

## Validation notes

The Qwen3.5-9B image route was compared with the previous route for repeated OCR and streaming output. Qwen2.5-VL-7B covers the separate processor and media path. Qwen4-Exp route, paging, MRoPE, and MTP contracts are covered by automated tests; a full Qwen4 checkpoint run was not part of this release validation. DeepSeek V4.1's very large checkpoint has not been validated on the available hardware.
