# DeepSeek V4.1 Flash 1017 分层加载研究

## 结论

DeepSeek V4.1 Flash 1017 可以复用 MiniMLX 的 SSD 分层、专家缓存、mmap
索引和预取抽象，但不能复用 Qwen3.8-Flash-Next 的执行器。两者的权重命名、
注意力、路由和推理协议不同，应建立独立的 `deepseek41` family adapter。

## 模型事实

- 1017 是 2026-10-17 的权重更新，配置和架构与首发 V4.1 Flash 保持兼容。
- 552B backbone，约 8B prompt active、16B output active。
- Causal Encoder–Decoder：20 层 causal encoder + 20 层 decoder。
- 约 196B 参数的 Engram/N-gram 表，两个主要表约 183 GiB，不能作为普通常驻权重处理。
- 使用 compressed sparse attention / 双级 indexer，而不是 Qwen3.8 的 QSA 实现。
- 使用 4 路 Hyper-Connections。
- DSpark 是三阶段、每层 128 experts、每 token 激活 3 个的 draft head。
- 1017 checkpoint 是混合 MXFP4 experts、MXFP8 dense weights、UE8M0 scales，embedding
  和 LM head 保持 BF16。

## 与 Qwen3.8 的共同层

```text
ModelDescriptor
  → offload capability detection
  → ResidentMemoryPlanner
  → MmapWeightStore
  → HotExpertCache / EngramPageCache
  → PrefetchScheduler
  → family-specific executor
```

共同的安全原则：完整常驻权重能放入安全预算时直接加载；只有预算不足时才启用
SSD offload。Engram 表必须有独立的 page budget，不能和普通 expert cache 共用一个
不透明的容量值。

## 初始调研提案（不是当前迁移验收清单）

下列组件来自最初的架构推演，不能据此扩展本次 `mlx-vlm` 替换范围。迁移验收只要求
保留旧 VLM 实际具备的能力；旧实现没有相应的配置/权重/执行契约时，不把它们设为
阻塞项。

1. `DeepSeek41TensorLayout`：可能用于更全面的 checkpoint 结构清单；当前专家分页发现器
   只识别已验证所需的 routed-expert tensors。
2. `EngramPageStore`：当前不属于迁移门槛；锁定的旧 VLM 没有已确认的 Engram 执行契约。
3. `DeepSeek41Router`：当前 MiniMLX target 已补 image-aware routing；checkpoint 数值仍待验证。
4. 独立的 `DeepSeek41CEDCache`：当前复用 MLX-LM cache；仅在旧路径对照证明缺少状态时再扩展。
5. `DSparkExecutor`：当前 MLX-LM/VLM 对照未证明它是旧路径支持能力，不纳入本迁移验收。

## 当前阶段

模型能力检查后的实现边界需要与最初方案区分：锁定的 MLX-LM 包含 `deepseek_v41`
文本 target，但标准 sanitizer 会丢弃视觉和 Engram 权重。当前 MiniMLX
`DeepSeek41MLXLmAdapter` 使用 MLX-LM 的 target/layers/cache，并通过 MiniMLX-owned
model class、vision tower、aligner、processor 与 image-aware attention/router bridge
补齐视觉输入路径；生产路径不再调用 mlx-vlm。

低内存 expert 路径由 MiniMLX builder 建立 `.minimlx-deepseek41-mlx-lm-experts`
sidecar，并把通用 MiniMLX pager 接到该 MLX-LM target；sidecar 使用 MLX-LM stacked
expert 权重布局。只有内存规划选择 SSD 分页时才构建 sidecar，内存足够时仍走普通
加载。旧的 `python -m mlx_vlm moe_offload` repacker 与 VLM native pager 回退已删除。
这条路径目前只有 synthetic schema/lifecycle headless 覆盖，没有真实 checkpoint 或
Metal 输出验收。Engram 配置仍被拒绝；`DeepSeek41TensorLayout` 与 `EngramPageStore`
尚未连接到 forward，因此不能声称 MiniMLX 已实现 Engram SSD 分页。

### mlx-vlm 移除专项：媒体 target 的接口差异

2026-11-26 对照锁定安装源码后，确认 MLX-LM `deepseek_v41` 与 mlx-vlm `deepseek_v4`
不能只通过给 MLX-LM target 加一个 `inputs_embeds` 参数互换。MLX-LM TextModel 从
token ID 内部做 embedding，并生成因果 `window_idx`；VLM 路径还要接受图像 sentinel
embedding、构造图像区间双向局部 attention mask，并对带图像的增量 cache prefill
拒绝继续执行。两套逐层接口分别依赖 MLX-LM `LayerCache`/compressed sparse indices
和 VLM 的显式 mask/causal 参数，因此需先确认两者 target 层和权重映射的逐项对应，
再实现 MiniMLX-owned bridge。不得仅凭 `deepseek_v41` family 名、相近 checkpoint
key 或 headless 路由测试切换视觉请求。

当前环境没有 Metal device，也没有本地 DeepSeek V4.1 checkpoint；现有静态源码核查
只能定义适配边界，不能验证 checkpoint 映射、视觉 logits、cache 事务或分页行为。

要完成 DeepSeek V4.1 的 VLM 替换，仍需用真实检查点验收 MiniMLX/MLX-LM 图像生成与
cache 行为、内存足够时的普通加载，以及内存不足时真实生效的 routed-expert SSD 分页。
这些仍是后续目标，不由 tensor-layout fixture 或静态路由测试替代。Engram SSD 分页不在
此迁移门槛内，因为旧 VLM 路径没有已确认的 Engram 支持。

## 参考

- DeepSeek V4.1 Flash 1017 model card：<https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017>
- vLLM recipe：<https://github.com/vllm-project/recipes/blob/main/models/deepseek-ai/DeepSeek-V4.1-Flash.yaml>
- DeepSeek 官方介绍：<https://www.deepseek.com/en/news/deepseek-v4-1-flash/>
- Strata guide：<https://www.stratat.com/en/guides/deepseek-v4-1-flash-1017>
