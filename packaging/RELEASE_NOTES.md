# MiniMLX v0.1.6

## Qwen4 DFlash2 support

Pair `mlx-community/Qwen4-35B-A3B-4bit-text` with
`RadixArk/Qwen4-35B-A3B-Dflash2` to accelerate text generation. Download the
paired draft from Models, select it in the target model's **Draft model**
setting, save, and reload the model/service.

- Recognize the draft from checkpoint architecture and compatibility metadata.
- Support resident loading, PLE-only SSD paging, and combined PLE/expert paging.
- Correct the next-layer hidden-state taps required by the trained draft.
- Commit accepted KV/QSA/GDN/PLE state without replaying the complete target.
- Submit draft and cache work asynchronously and fuse small pointwise operations.
- Keep the default verification width at 5 and the draft weights in BF16.

## Performance and validation

On an M5 Pro with 64 GB, a fixed Python-code prompt A/B against the corrected
synchronous DFlash path measured 72.76 → 80.53 token/s at 1K and
108.71 → 113.97 token/s at 8K (medians of two warmed alternating runs).
These are workload-specific examples, not a universal speedup or a comparison
against plain decoding. Complete 128-token output hashes matched in each A/B.
The raw data and reproduction command are in
[the optimization report](https://github.com/shijizhi/MiniMLX/blob/v0.1.6/Benchmarks/Qwen4_DFlash2_Optimization.md).

Small-model checks cover accepted-prefix state, greedy acceptance/rejection,
sampling, EOS, cancellation, Runtime loading, streaming and benchmarks across
all three loading modes. Full-model performance was measured with resident
loading; full 35B throughput on a genuinely low-memory Mac remains unmeasured.

## Install

Download `MiniMLX-0.1.6-arm64.dmg`, open it, and drag MiniMLX into Applications.
The Apple Silicon DMG is Developer ID signed and Apple notarized. Model weights
are downloaded separately. Existing users should quit the app before replacing it.

## 中文

新增 Qwen4-35B-A3B 配套 DFlash2 加速。请在模型设置中选择
`RadixArk/Qwen4-35B-A3B-Dflash2`，保存并重新加载模型。
支持普通加载、PLE 分页及 PLE/专家联合分页；内存足够时仍优先普通加载。
修正隐藏状态采集位置，优化缓存提交、异步执行和算子融合。
固定提示对照已验证完整输出一致，实际收益随任务和接受率变化。
