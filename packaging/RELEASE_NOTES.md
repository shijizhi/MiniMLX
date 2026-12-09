# MiniMLX 0.1.5 — Qwen4 SSD memory expansion

Qwen4-35B-A3B text models can now use SSD-backed loading when unified memory is insufficient.

- Keep ordinary loading when the complete model fits in memory.
- When it does not fit, first move the PLE embedding table to SSD and read only the required rows.
- If more memory must be saved, page routed experts as well. The low-memory Qwen4-MoE expert cache defaults to 2 GiB and can be adjusted in model settings.
- Support the group-64 affine PLE layout used by `mlx-community/Qwen4-35B-A3B-4bit-text`.
- Preserve the public API model name when using a managed PLE view, and keep managed views out of the model inventory.
- Include expert-cache memory in loading estimates using the same units as the runtime.

## Install

Download `MiniMLX-0.1.5-arm64.dmg`, open it, and drag MiniMLX into Applications. The Apple Silicon installation image is signed and Apple-notarized. Model weights are downloaded separately.

Use `mlx-community/Qwen4-35B-A3B-4bit-text` from Models. MiniMLX chooses the loading mode automatically. PLE-only views reuse source files through hard links; combined expert paging requires additional disk space. A smaller-memory machine still needs enough RAM for resident weights, runtime buffers, context, and the expert cache; SSD paging does not guarantee that every configuration will fit.

## Validation

The desktop's 44 tests and six Python routing/PLE tests passed. A small group-64 quantized Qwen4 model passed strict loading, PLE-only paging, combined PLE/expert paging, and cached-decoding checks. Both paged modes matched the resident prefill output exactly in that fixture. Full 35B inference speed and behavior on a genuinely low-memory Mac have not been measured; this release makes no throughput claim. MTP and image/video input for the new Qwen4-MoE route remain outside this update.

## 中文

新增 Qwen4-35B-A3B 文本模型的 SSD 分页加载：内存足够时普通加载，不足时先分页 PLE 嵌入表，仍不足再分页专家权重。低内存模式的专家缓存默认 2GiB，可在模型设置中调整。已通过小型量化模型的严格加载与数值一致性验证；完整 35B 模型在小内存机器上的实际性能尚未实测。
