# mlx-vlm 依赖移除路线

路线按 MiniMLX 的程序子系统和真实能力缺口推进，不从模型列表出发，也不预设 MLX-LM 没有等价接口。逐项对照和本地源码证据见 [`MLX_VLM_Dependency_Audit.md`](MLX_VLM_Dependency_Audit.md)。

## 范围约束

唯一目标是**以 MLX-LM 替换 mlx-vlm，同时保留 MiniMLX 已承诺的模型与运行能力**。每个代码切片必须指向当前 `mlx_vlm` 的具体导入、调用、provider 路由或打包依赖，并说明它如何改用 MLX-LM 已有实现；只有上游确实缺少的部分，才补最小的 MiniMLX 适配。不得借迁移名义扩展模型范围、另起性能/架构实验，或做与移除 mlx-vlm 无直接关系的优化。未迁移能力继续由现有实现承接，直到 MLX-LM 路径完成等价验收；禁止为了提前删依赖而静默缩减支持范围。

## 当前状态（2026-11-29）

### 当前结论

- 生产 Runtime 和 Rust crates 当前没有可执行的 `mlx_vlm` 导入或 provider fallback；`requirements-runtime.txt`、`pyproject.toml` 与 `tools/bootstrap_venv.sh` 均不声明或安装 `mlx-vlm`。打包脚本会从 staged site-packages 清除模块/metadata，并 fail-closed 检查依赖。剩余命中属于该发布断言、开发用旧路线对照工具、来源/许可证说明或 benchmark 示例文本，不会把 VLM 带入推理运行时；adapted code 的 NOTICE 与 MIT license 按归属要求保留。
- 模型级视觉迁移样本为本机原生 MLX、约 7–9B 级 checkpoint：`Qwen3.5-9B-4bit`（约 5.54 GiB 权重）覆盖 Qwen3.5 vision/MTP，`Qwen2.5-VL-7B-Instruct-4bit`（约 5.25 GiB 权重）覆盖 Qwen2.5-VL。比较入口逐 shard 确认 `format=mlx`；最新 Qwen3.5-9B overlay-on Metal 对照中，两轮 OCR 的 prompt/generated token IDs 与 legacy 完全一致、重复稳定，streaming 一致，特征缓存实际计数为 miss=1/store=1/hit=1。此前 0.8B 结果只算 smoke。当前普通 shell 无 Metal，后续设备级对照由用户终端运行。
- 当前源码完整 Python unittest 429 项通过；本轮阻断 `mlx_vlm` import 与 distribution 后，完整 suite 426 项通过、1 项旧 processor reference 按预期跳过；Qwen4 路由/paging/MRoPE/MTP 与无 VLM Runtime 聚焦测试 35 项通过，`git diff --check` 通过。Qwen2.5-VL-7B 单图、双图、时间戳视频及对应 streaming 曾与 legacy 路线对照稳定；混合图像+视频仍有旧路线空输出、新路线返回内容的已知差异。
- 纯 Python MoE admission estimator 拆分之前的临时 ad-hoc app `/private/tmp/minimlx-vlm-removal-current-20261129/MiniMLX.app` 与 DMG `/private/tmp/minimlx-vlm-removal-current-20261129/MiniMLX-0.1.2-test-arm64.dmg` 已完成签名和无 VLM 内容审计；它们不包含下文新加的估算器拆分代码。按当前源码重建新临时包的自动审批请求因审批服务连接错误而未执行，因此不能把旧 DMG 当作本次工作树的构建产物。该旧 ad-hoc DMG 未 Developer ID 签名或公证，不能公开发布。许可文件 `MLX-VLM-MIT.txt` 保留用于移植代码的法律归属，不含 VLM 运行时。
- 2026-11-28 使用当前工作树再次构建 `.app`：最新为 `/private/tmp/minimlx-vlm-removal-package/MiniMLX-vision-index.app`。`codesign --verify --deep --strict` 通过；运行内嵌 Python 验证 `mlx`/`mlx_lm` 存在、`mlx_vlm` module/distribution/依赖声明缺席，runtime 无 `.pyc/.pyo`，且包含当前 Qwen4 SSD vision-index 代码。本轮 DMG 构建在 `hdiutil create` 阶段仍失败，错误为“设备未配置”；该 ad-hoc app 不是公开发布物，DMG 与 Developer ID 签名/公证发布物验收仍未完成。
- 剩余工作按**不同实现路径和功能边界**验收，不要求把每个模型逐一完整跑测。Qwen3.5-9B 已覆盖原生 MLX-LM 视觉、overlay、重复图像缓存和 streaming；Qwen2.5-VL-7B 已覆盖另一 processor/媒体路径；Qwen4-Exp 的 route/paging/MRoPE/MTP 结构合同也已通过。本机当前执行环境没有 Metal device，因此没有运行 Qwen4 大 checkpoint 的模型级生成；按用户确定的范围，这不是移除 `mlx-vlm` 运行时依赖的阻塞条件，也不会据合同结果宣称 Qwen4 模型级视觉验收通过。DeepSeek checkpoint 约 313 GB，本机条件不适合实测；其真实模型支持单独标记为未做 checkpoint 级验证，不作为依赖移除阻塞条件。旧 VLM 对照工具及来源/许可证说明按需保留，不会被带入 production runtime。
- 缓存范围已按实际调用链收窄：锁定的 mlx-vlm 0.7.2 虽定义了 `APCManager`/`DiskBlockStore`，仓库的 legacy adapter 并未实例化它们；其真实请求路径使用 `prompt_cache_state`，由 MiniMLX 的 `SessionPromptCacheState` 与 `PrefixCache` 承接。生产迁移路径以媒体语义键隔离，并提供有界内存/LRU 与 unload 清理；Qwen3.5 视觉特征缓存已有 9B Metal 命中验证。后续只验证使用不同缓存/状态实现的高风险路径，不再逐模型重复检查同一 cache 代码。

### 迁移过程记录（按记录时点；仅作为历史证据）

- 约 8B 原生 MLX checkpoint 是迁移的模型级调试主样本：Qwen3.5 使用本机 `Qwen3.5-9B-4bit`，Qwen2.5-VL 使用 `Qwen2.5-VL-7B-Instruct-4bit`。0.8B 结果仅用于轻量冒烟，不作为迁移验收。具体 7–9B 对照结果和限制见下方 2026-11-28 记录。当前执行环境无 Metal device，无法在本会话重跑设备推理；Python headless suite 的结果见下方记录。
- 为移除 `mlx-vlm` 后仍可运行完整 headless suite，Qwen2.5 旧视频处理器 CPU 对照测试现在把 `mlx-vlm` 作为可选 reference：reference distribution 缺失时仅 skip 该项，并有合成用例覆盖；本环境仍安装 reference，因此原比较照常执行。完整 Python headless suite 389 项通过（1.671 秒），未加载模型 checkpoint。
- 在独立 Python 进程中同时屏蔽 `mlx_vlm` 的所有 import 与 `mlx-vlm` distribution 查询后，完整 headless suite 为 386 项通过、1 项跳过（旧 processor 对照），未加载模型 checkpoint。这比仅运行 no-VLM Runtime 用例更强地验证了开发测试集可在不安装该依赖的环境中执行。
- 将生产 Runtime 中最后一条用户可见的“VLM generation”错误提示改为准确的“Multimodal generation”，并更新 Qwen3.5 单实例路由注释；no-VLM Runtime 与 architecture tests 103 项通过，`git diff --check` 通过。
- 当时遵守的“小模型限制”（已被用户后续明确修正）：本轮没有加载任何模型权重。为 Qwen4 quantized projection 增加无 `gather_qmm` fallback 测试；并增加静态 AST 回归检查，遍历整个 runtime 包、阻止普通或动态 `mlx_vlm` 导入，并确认 `requirements-runtime.txt` 不声明该依赖。定向测试通过，完整 Python headless suite 为 385 项通过（1.644 秒）；删除 GPUI 翻译表中唯一未使用的 `VLM MTP` 标签后，`cargo test --workspace --locked` 55 项通过。打包脚本 `bash -n` 与 `git diff --check` 通过。测试仍不能替代 Metal 上的真实 kernel 数值对照。
- 本轮修复了 Qwen3.5/3.6 外置 MTP 与 SSD 专家分页之间的加载冲突：模型 adapter 先用 target 与 MTP draft 总权重调用现有内存规划；低内存时 MLX-LM target 以 lazy 模式加载，再由 MiniMLX 挂接并物化专家分页；内存足够时继续普通驻留加载。managed-only 分页目录不再因选择 MTP 被提前拒绝。新增合成权重/adapter 合同测试覆盖准入预算、普通加载决策、lazy target + pager 接线、managed-only 路由及分页失败时释放 target/draft；Qwen3.5 SSD 聚焦 10 项通过，全量 Python headless suite 388 项通过（最近复跑 1.773 秒）。按用户约束没有加载大模型；该组合无法用现有 0.8B checkpoint 做实机验证，因为该小模型没有匹配的 MTP drafter 和 MoE 专家结构；不下载或加载更大的模型。
- 按本轮最新源码重新运行 `tools/package_macos.sh`：staging 依赖断言、Rust release build、Info.plist lint、`.app` 签名及独立 `codesign --verify --deep --strict` 均通过。新 `.app` 位于 `/private/tmp/minimlx-current-source-audit-mtp-ssd/MiniMLX.app`；用其捆绑 Python 核验 `mlx=True`、`mlx_lm=True`、`mlx_vlm=None`，distribution metadata 缺失，且没有包声明 `mlx-vlm`。其后创建 DMG 再次因系统 `hdiutil create` 报“设备未配置”失败；当前源码未产出 DMG。
- 本次检查确认 `python/minimlx_runtime` 没有可执行的 `mlx_vlm` import；旧 VLM adapter/对照实现只在 `tools/`，其它命中是来源说明、测试夹具或 benchmark corpus。Runtime/provider registry 不再选择 legacy provider；已删除生产 Runtime 中最后一个 `_vlm_enabled` 文本生成分支，纯文本固定调用 MLX-LM adapter。
- DeepSeek paging 中只供 legacy VLM 对照 adapter 使用的 checkpoint-path resolver 已从 runtime 移到 `tools/legacy_deepseek_adapter.py`；MLX-LM 生产 route 不再携带旧模型模块树 alias。DeepSeek paging/route 与无 VLM Runtime 测试共 20 项通过，未加载模型权重。
- 2026-11-28 最新核验：Python headless suite 最近一次为 388 项通过（1.773 秒；不加载模型 checkpoint）；`cargo test --workspace --locked` 此前通过 55 项（GPUI 43、protocol 12）。Runtime AST 无可执行 VLM 导入，且新增回归测试会阻止导入或 runtime requirements 依赖回归。当前源码临时打包通过 staging 依赖断言、Rust release build、Info.plist lint 和 app ad-hoc 签名校验；`hdiutil create` 退出码为 1，且最小空白镜像同样失败，未产出新 DMG。Qwen4 视觉 parity、DeepSeek 真实 checkpoint 与当前源码 DMG 仍未闭环。
- 使用新增的 `MINIMLX_APP_OUTPUT` 生成并保留当前源码的 ad-hoc `.app` 后，独立 `codesign --verify --deep --strict` 通过；从 app bundle 内嵌 Python 检查到 `mlx`/`mlx_lm` 存在、`mlx_vlm` 模块和 distribution 均不存在，所有 distribution requirements 中也没有 `mlx-vlm`。这证明当前 app bundle 不携带 VLM 运行时；它不是可公开分发的签名/公证包，且当前源码 DMG 仍因 `hdiutil` 系统错误未生成。
- 更新了当前模型接入规范与全类型架构文档：视觉 target 明确为 MLX-LM，缺失的 processor/vision/input-embedding 能力由最小 MiniMLX 组件补齐；旧 ADR 明确标记为历史记录，避免其原 VLM backend 决策被误读为当前路由。
- `requirements-runtime.txt` 已不含 `mlx-vlm`；DMG staging 会从临时 runtime 副本剔除开发环境残留的模块和 distribution metadata，并在继续打包前检查两者均不可见。此前保留的测试 DMG（SHA-256 `fa55a966cf3c16b3ac6f42e60e6ff2f65ae7ecdf1fed9d85a7f05e621745a095`）在生成时曾通过包内 Python 运行时和签名检查，并确认无 `mlx_vlm` 模块/metadata；本轮 `hdiutil verify` 再次确认其镜像校验和有效。该镜像早于当前源码变更，不能证明当前源码包内容；当前新源码打包通过 staging 检查、Rust release build 和 app ad-hoc 签名，但未能创建新 DMG。正式 Developer ID 签名/公证产物未在本轮构建。
- 随后按当前工作区重跑打包：staged Python 通过 MLX/MLX-LM 存在且无 mlx-vlm module/distribution 的断言，Rust release build、app ad-hoc 签名与 `codesign --verify --deep --strict` 通过；DMG 创建阶段，系统 `hdiutil` 报“设备未配置”。独立创建最小空白 DMG 也复现同一系统错误，因此本次未能生成新的镜像；此前已生成并核验的临时 DMG 仍是上项所记录的证据。已从打包脚本移除 `hdiutil -quiet`，以便之后直接显示系统错误。
- **当前有效的模型级验证标准（取代此前“小模型优先”的临时约束）：**主要使用约 7–9B、目标架构匹配且 safetensors metadata 明确为 `format=mlx` 的原生 MLX checkpoint；本机已有 Qwen3.5-9B 与 Qwen2.5-VL-7B。0.8B 只做快速 smoke，不能代表 7–9B 的视觉、MTP 或 SSD 行为。当前执行环境导入 `mlx.core` 报告无 Metal device，因此本会话不能重跑设备推理；这不是 checkpoint 格式或模型失败证据。
- 在不加载权重的前提下，对该 0.8B 检查点的真实 `config.json` 运行发现与路由解析：文本请求解析到 `qwen35-mlx-lm`，图像和视频请求解析到 `qwen35-minimlx-vision`，三条路径均仅要求 MLX-LM；此结果验证 metadata/registry 选路，不代替实际推理。
- 当前全量 headless suite 383 项通过，覆盖 DeepSeek paging/provider、MLX-LM vision/text route、无 VLM Runtime 及已有加速契约，并包含 Qwen4 sampled-MTP、PLE padding、SSD 选择性 BF16 读取合同，以及同一 Qwen3.8-27B target 下 MTP/DFlash 分别可选的 resolver 回归；headless suite 不替代真实权重、输出或 cache 等价验收。
- Qwen4 MTP 的 greedy 与 sampled round loop、target hidden/logits bridge 和 cache transaction 均由 MiniMLX 实现并调用 MLX-LM target/cache；不再依赖 VLM round/batch verifier。Flash Next MTP+SSD 已通过本机真实 checkpoint 的 16-token greedy 输出一致性验证；同 prompt 的 mlx-vlm 参考对照也为 0 接受，因此该数值不能作为迁移回归或等价性阻断项。随后按生产路径用 128-token 分块 `MTPPromptPrimer` 复核，MTP 候选序列与 mlx-vlm 参考完全一致；单次 512-token prefill 的诊断结果不代表生产路径。该样本仍没有 MTP 接受收益；非贪心 MTP 与完整 cache 行为仍按各模型能力矩阵验收。
- 本机 Inkling 2 Mini checkpoint 已通过 `MLXLMVisionAdapter` 完成真实权重加载、文本生成和图像问答；图像请求使用 MLX-LM processor/vision embeddings，经 `Runtime.infer()` 返回非空可见回答，运行进程未导入 `mlx_vlm`。短 token 上限若截断在 `content_thinking` 会按协议得到空可见文本；足够预算时正常到达 `content_text`。该 smoke 验证 Inkling 路径，不替代与旧 provider 的 token/cache 等价性对照或性能结论。
- DeepSeek 图文路径已接入 MLX-LM DeepSeek target 和 MiniMLX resolver/runtime：保留上游 attention/cache/expert 执行，并补图像 embedding、image-aware `window_idx`、图像 token router 输入、vision/aligner 权重入口及本地 processor。发现器覆盖原始 `layers.*` 文本权重名；低内存分支仅在内存规划选择 SSD paging 时构建 MiniMLX sidecar，再按 MLX-LM stacked keys 接入通用 pager，足内存仍直接普通加载。DeepSeek 聚焦 23 项与全量 headless suite 356 项通过，但没有 Metal/真实 DeepSeek 权重验证，不能视为设备可用。范围复核发现锁定的 mlx-vlm DeepSeek `ModelConfig` 没有 Engram execution/config contract，`LanguageModel.sanitize()` 会丢弃 `mtp.*`；因此 Engram/DSpark 不是复刻旧 VLM 路径所需的迁移验收项，除非另有独立产品支持要求。
- 本轮完成 Gemma4 修复后的完整 Metal 对照：8 组生成 case 的 prompt token IDs、generated token IDs 与归一化输出均与 legacy 一致；视频与 OCR streaming 文本一致。颜色 gold probe 两条路径均返回 pink 并共同未通过 gold needle，属于共同模型结果，不是迁移差异。结果记录见下方最新验收条目。
- Qwen2.5-VL 本地 7B 4-bit checkpoint 的 Metal 对照重复 2 轮：单图、双图、时间戳视频 generation，以及单图/视频 streaming 的 prompt（generation）、generated token 和文本均一致，且重复输出稳定。混合图像+视频 generation/streaming 的 prompt IDs 相同，但 legacy mlx-vlm 两轮均返回空结果，MLX-LM/MiniMLX 两轮都稳定地产生相同非空文本；这是已知旧路径行为差异，不是新路径回归。本次命令为 `tools/compare_qwen25_vision_routes.py --repeat 2 --max-tokens 24`，不据此主张所有输入严格 parity。
- Qwen4-Exp 加速能力核对：resolver 中 MTP 与 DFlash 是独立的 `Acceleration` 组件选择，不通过互斥的模型名开关判断；Qwen3.5 provider 声明 MTP、DFlash 两者，Qwen4 provider 声明当前已实现的 MTP。Qwen4-Exp 实际加载仍由 MLX-LM target 承载。Flash-Next 内存充足时使用原始 checkpoint 的常规 `mlx_lm.load()`；仅在预算判定需要分页时进入 managed `.minimlx-ssd` 专家/PLE 路径。已检查的 106GB `.minimlx-ssd` 是该 Flash-Next checkpoint 的专用副本，不是通用 Qwen4-Exp paging 实现。MTP/DFlash 不改变加载模式决策。Qwen4 视觉迁移还未完成旧 provider 等价验收：本轮修复了视觉 provider 暴露 MTP 状态、MTP hook 动态读取位置感知 target、QSA MRoPE 宽度及 `argpartition` 索引 dtype；同一已加载 target、同图同提示的普通解码与 MTP 16-token IDs 已逐 token 一致，但两者的共同可见输出重复不可读，不能证明视觉答案正确或与旧 VLM 等价。
- 上游接口复核：当前锁定的 MLX-LM `qwen4_exp.Model.__call__(inputs, cache=None, input_embeddings=None)` 与 MiniMLX position-aware target 的调用签名一致；MLX-LM 提供完整 Qwen4-Exp 层、混合 cache、loader 和权重树，MiniMLX wrapper 只在多模态调用期间补三轴位置和 position-aware QSA。旧 mlx-vlm Qwen4 vision class 明确直接继承其 Qwen3-VL `VisionModel`；MiniMLX tower 的 patch projection、位置插值、合并与 vision block 运算对应同一 Qwen3-VL 实现。此源码对照未发现可据此修复的结构差异，不能替代 Metal 上逐阶段 tensor 对照；Qwen4 视觉错误输出仍是删除旧 provider 前的真实阻断项。
- 为避免只凭最终生成结果猜测，`tools/compare_qwen4_vision_routes.py --diagnose-stages` 现可在旧/新路由的隔离进程中输出 prompt、input IDs、processor pixels/grid、vision tower features、文本 embedding、注入后 embeddings、MRoPE positions/deltas 与按生产 128-token chunk/cache 路径计算的 prefill logits，并报告第一处不一致。各阶段 array 会临时导出供主进程计算最大/平均绝对差和余弦相似度；MiniMLX 诊断复用已加载的 vision tower，避免重复占用显存。工具已通过静态编译与 CLI/help 检查；当前环境无 Metal，尚未执行该诊断。
- 上次全量 headless suite 为 364 项通过；本轮新增 MTP primer 用例后，MTP primer、Qwen4 MTP、SSD offload、Qwen3.8 executor 与检查脚本相关 31 项通过。Qwen3.8-27B 与 Qwen3.5-35B 的新旧视觉路径对照均重复两轮并逐 token 一致。Flash Next MTP+SSD 实机复验已完成输出一致性检查；剩余工作只处理现有支持矩阵中直接阻挡“MLX-LM 替换 mlx-vlm”的缺口，并核验当前源码对应的无 VLM 发布 runtime。没有验收证据的能力不得标记为完成；不扩展模型范围或开展独立性能实验。

### 2026-11-27：DeepSeek vision attachment 与 VLM wrapper 解耦

- 将 MiniMLX runtime 中的 `replace_vlm_vision_modules(model)` 改为显式的 `install_deepseek41_vision(model, vision, aligner)`；运行时 vision module 不再探测 VLM model 的 `vision`/`aligner` 字段或从其 wrapper 推断配置。旧 VLM 对照工具负责把 baseline checkpoint 中的权重数组交给 MiniMLX vision components。
- `test_deepseek41_text_route` 9 项通过；相关文件 `py_compile` 和 `git diff --check` 通过。DeepSeek paging discovery/builder 的 4 个纯格式用例通过；同一测试进程继续进入依赖 MLX/nanobind 的旧 adapter 用例时，由于环境无可用 Metal device，出现重复 DeviceType 注册并以 134 退出，因此该轮不能作为 DeepSeek adapter 或 target 的实机验证。
- 这一步只拆掉 MiniMLX runtime 对旧 VLM wrapper 布局的直接耦合；未把视觉组件接入 MLX-LM target，也未补 image-aware attention/router 或 DeepSeek provider，迁移仍未完成。对锁定 mlx-vlm 0.7.2 源码的边界复核还发现：DeepSeek `ModelConfig` 没有 Engram 字段/执行模块，`LanguageModel.sanitize()` 会跳过 `mtp.*` 权重；Engram/DSpark 不作为旧 VLM 路径等价替换的必需条件。

### 2026-11-27：DeepSeek image attention 合同核验

- 针对 MLX-LM DeepSeek `Attention` 使用 `window_idx` 稀疏索引、而 mlx-vlm 旧路径使用 image-aware mask 的差异，新增 MiniMLX-owned NumPy 和 MLX 索引构造器。索引规则直接对应锁定 mlx-vlm 的 `get_image_visible` / `create_image_attention_mask`，不再以“图像 token 只看自身 span”的简化规则代替旧合同。
- 新增 3 项 headless 合同测试：用 NumPy 逐元素对照旧 mask，覆盖含图像 sentinel 的行、混合 batch 中纯文本行、多图像 span 和空序列。`PYTHONPATH=python .venv/bin/python -m unittest Tests.test_deepseek41_attention -v` 通过；模块编译和 `git diff --check` 通过。
- 后续已将该 MLX 索引接入 MiniMLX 的 MLX-LM DeepSeek decoder；冷 prefill 有图像 sentinel 时使用原可见性，非图像 batch row 保持因果窗口，图像请求进入 MLX-LM `DecoderLayer` 前会校验 vision config、merged embeddings 与 cache offset。MLX-LM `MoE`/expert 实现不变，只在其 router 边界传入 token IDs，并保留旧路径 `tid2eid`/`bias_vl` 语义；同时把 vision/aligner 模块与对应原始权重交给 MiniMLX target 参数树，并兼容 MLX-LM 单 prompt `embed_inputs` 的一维 token 输入。
- 路由和权重加载代码当前尚无真实 checkpoint/Metal 验证；本轮 13 项 attention/config/text-route headless 测试通过，静态编译和 `git diff --check` 通过。尚未完成 DeepSeek provider 路由、普通加载/SSD 分页，以及 MTP/DFlash 能力矩阵验证；不能据此宣称图像模型已可用。下一步优先做没有 Metal 依赖的 provider/config/权重键测试，再安排实际模型验收。

### 2026-11-27：DeepSeek MLX-LM provider 路由接通

- DeepSeek 图文 adapter 现继承通用 MLX-LM vision generation contract，并用 MiniMLX `DeepSeek41Processor` 生成图像 sentinel、patch 张量和索引元数据；目标模型的 `embed_inputs` 把图像信息合入 embedding，后续仍使用 MLX-LM `stream_generate`。processor 的 NumPy 输出不再导入/初始化 Metal，便于无设备环境校验输入契约。
- Runtime 和 resolver 已注册专用 `deepseek41-mlx-lm-vision` provider，且在通用 MLX-LM processor 路由之前匹配；请求会进入此前接通的正常加载或 MiniMLX SSD 专家分页决策。发现器曾因仅匹配 `model.layers.*` 而漏掉该 checkpoint 的原始 `layers.*` 文本权重，已补齐并加路由回归。
- `Tests.test_deepseek41_processor`、`Tests.test_deepseek41_attention`、`Tests.test_deepseek41_text_route` 共 15 项通过；目标文件 `py_compile` 和 `git diff --check` 通过。当前会话没有可用 Metal 设备，也没有可加载的 DeepSeek checkpoint，因此这些结果只证明 processor/registry/loader-selection 的 headless contract，不证明真实模型权重、图像输出或 cache 等价。下一步仍聚焦本次替换：逐项完成 DeepSeek 与已迁移视觉 provider 的既有路径矩阵，再做无 mlx-vlm 环境打包验收。

### 2026-11-27：DeepSeek MLX-LM SSD 分页接线修正

- 复核生产 loader 后发现，虽然 DeepSeek expert sidecar 和普通/分页规划已存在，MLX-LM loader 分支却把原始逐专家 checkpoint 直接交给只识别堆叠 MLX 权重的通用 pager，且分页路径没有生成 sidecar。该路径因此不能可靠实现低内存加载。
- 现将 `build_deepseek_expert_store()` 接入 MLX-LM 分页分支：仅在内存规划要求 paging 时，使用 MLX-LM sanitizer 写入模型目录内的 sidecar，再将 sidecar 交给通用 pager；足内存分支不触碰 sidecar，继续普通加载。分页测试已从旧 `tools/legacy_*` adapter 改为覆盖实际 `StandardTextAdapter`，检查 lazy load、sidecar 使用和卸载释放。
- DeepSeek paging/route/processor/attention 聚焦测试 23 项通过，全量 `unittest discover` 353 项通过；目标文件 `py_compile`、打包脚本 `bash -n` 和 `git diff --check` 通过。测试不覆盖 Metal 下 sanitizer 权重转换与真实专家按需读取；设备验证仍待执行。

## 已拆分

- 图像/视频 URI、base64、字节/像素限制与输入归一化已迁到 MiniMLX 中立的 `python/minimlx_runtime/media.py`。
- Qwen3.5 coordinator 不再继承 `MLXVLMAdapter`，视觉和 MTP 走独立、按需创建的 backend。
- Qwen3.5 vision 与 MTP 代码分别位于 `adapters/qwen35_vision_backend.py`、`adapters/qwen35_mtp.py`。图像与视频请求现在默认走 MiniMLX processor/vision tower/MRoPE 加 MLX-LM `input_embeddings` generation；普通 target 加载继续使用原有足内存加载或 SSD 分页决策。文本请求仍单独选择 Qwen35 MLX-LM text provider，因此文本 DFlash 与视觉 MTP 能力互不混用。该路径覆盖图片/视频普通生成、流式 adapter 接口和安全 suffix context truncation；视频上下文超限、图像+视频混合和多模态 DFlash 仍明确拒绝。此次默认路由切换已经通过 headless 路由测试，但视觉 tower/target 的 Metal 输出、cache 与 checkpoint 对照尚未验证，需在设备上验收。
- Qwen3.5 视频的解码/抽帧、Torch-free 时空 patchify、配置优先级、时间戳占位符、grid 与视觉特征填入已接入 MiniMLX opt-in 候选路径，视频 MRoPE 和 MTP greedy 也复用这条路径。但还没有 Metal 端到端验收；context 超限会 fail-closed，image+video 混合和 DFlash 多模态未实现。不得将此候选路径记为已发布/默认视频支持。
- Inkling 2 路径已抽成 MLX-LM processor → `model.embed_inputs` → `stream_generate(input_embeddings=...)` 的共用 provider，并纳入当前 MLX-LM processor registry 中的 Muse Spark 路由；处理器发现现在读取锁定安装包自身的 `PROCESSORS` 与模型重映射表，并与实际存在的 processor 模块交叉验证，不再由 MiniMLX 维护重复的 model_type 名单。普通及流式生成共用 MiniMLX 有界 `PrefixCache`，cache key 同时纳入模型和处理后的图像像素摘要；默认按 session 隔离，adapter unload 时释放。显式启用 `MINIMLX_ENABLE_PREFIX_APC=1` 后才跨 session 共享内存快照，并按设置的内存预算淘汰；旧 `MINIMLX_ENABLE_VLM_APC` 与 `MINIMLX_VLM_APC_MEMORY_GB` 仍作兼容别名。尚未运行 Metal 模型验证。
- Qwen4-Exp 内嵌 MTP 权重拆分与 drafter 结构已移入 MiniMLX：drafter 使用 MLX-LM 官方 Qwen4-Exp DecoderLayer、CacheList/KVCache 与量化 loader；移植了仅依赖 MLX 的 autoregressive drafter session base。serial verifier 按 token 记录/恢复 MLX-LM 的 KVCache、CacheList、ArraysCache 状态；greedy 与 sampled round loop 由 MiniMLX 驱动 MLX-LM target，batch verifier 不再用于此路径。Headless contracts 覆盖接受/拒绝、预算、EOS、采样入口与缓存事务接口；cache 底层写入语义、norm/权重映射和 MTP 输出仍需 Metal checkpoint 验证。
- Qwen4 SSD 专家读取现由 MiniMLX 的 MLX-LM executor 用有界线程池并行读同一轮实际命中的 weight/scales/biases；专家 cache 已加锁，offload session 在 adapter 卸载或模型加载失败时关闭线程池并清空缓存。新增了 headless 多张量并发读取/关闭生命周期用例并通过。MLX-LM 路由尚未切换，未作 Metal 行为验收。
- adapter package 使用惰性导入，避免加载无关 backend。
- 通用多模态 adapter 的会话级 prompt-prefix state 已迁到 MiniMLX 的 `multimodal_session_cache.py`；`mlx_vlm.generate.PromptCacheState` 只负责保存完整 token/cache、查询公共 token 前缀和更新状态，现由 MiniMLX 实现相同的窄契约，普通与流式请求共用。3 项单测、静态编译和 diff 检查通过。该切片只移除一个 VLM generation helper 依赖；模型加载、processor、generation loop 和可选 VLM APC 仍未迁移，不能据此删除运行时依赖。
- 通用 adapter 的 `MINIMLX_RAW_COMPLETION=1` 纯文本分支已改用其 tokenizer `encode()`，BOS 推断与锁定 MLX-LM `stream_generate()` 一致；不再调用 `mlx_vlm.utils.prepare_inputs/should_add_special_tokens`。此改动只覆盖显式 raw-completion 文本入口，不改变多模态消息模板或模型 forward。3 项 tokenizer contract tests 与会话 cache tests 共 6 项通过。通用视觉 adapter 的加载/processor/generation 仍依赖 mlx-vlm。
- 通用 VLM fallback 现在按 MLX-LM 已安装 vision processor registry 动态排除其已接管的模型身份，并排除已由 MiniMLX+MLX-LM 专用 provider 承接的 Qwen2.5-VL、Qwen3.5、Qwen4-Exp、Gemma4 Unified。这样这些家族即使未来专用 provider 因能力约束无法匹配，也不会悄悄重新落回 VLM；DeepSeek 与其他未迁移身份仍保留 fallback。Qwen4 路由用例验证其不会匹配 legacy fallback。此项只收紧已迁移家族的路由边界，尚未移除通用 VLM provider。
- 补充验证 DeepSeek V4.1 的 MLX-LM 纯文本入口：即使运行环境同时安装 `mlx-lm` 与 `mlx-vlm`，明确无视觉/视频/Engram 的 checkpoint 仍解析到 `mlx-lm-standard-runtime`，不被高优先级 DeepSeek VLM provider 抢走。DeepSeek text route 9 项测试通过；这只验证路由，不验证本机尚无的真实 DeepSeek checkpoint。DeepSeek 多模态与 Engram 仍是 legacy VLM 剩余路径。
- DMG 脚本会复制整个开发环境 `site-packages`，所以即便 `requirements-runtime.txt` 没有 mlx-vlm，开发环境残留也可能进入发布包。现加入打包前检查：若复制后的 runtime 含 `mlx_vlm` 模块目录或 distribution metadata，立即拒绝生成 DMG。该检查防止未完成迁移时误发含 VLM 的包；当前开发环境仍安装 mlx-vlm，故正式打包会被有意拦截，直到 runtime 迁移并清理干净。
- Qwen2.5-VL 已迁移为默认走 MiniMLX processor/vision tower + MLX-LM target；路由不再依赖 `MINIMLX_QWEN25_MLX_LM` 或 feature flag。mlx-vlm 仍作为低优先级兼容 provider 存在，以便尚未设备验收的请求可回退；单/双图短 greedy 请求此前已与 legacy 输出逐 token 相同，但本次 video、混合媒体、stream/cache 和 MTP/DFlash 组合尚未在 Metal 上完整对照。高内存与 SSD 行为沿用已核实的 Qwen2.5 限制：该 family 两条路径均完整加载权重，尚无 SSD paging。
- Qwen2.5-VL 的 Apple Silicon 对照工具现覆盖单图/双图/单视频/混合图像+视频生成，以及图像/视频/混合媒体 streaming；逐项比较 legacy 与 MLX-LM route 的 prompt token IDs、generated token IDs 和文本。当前环境无 Metal，工具扩展已通过语法检查与 `--help`，实际模型对照待设备运行。
- 通用 `mlx-lm-vision` registry 原先声明支持 VIDEO，但 `MLXLMVisionAdapter._prepare_image_request` 会明确拒绝 `video_parts`。现已把通用 provider 限定为 TEXT/IMAGE；Qwen2.5/Qwen3.5 等有单独视频实现的 provider 仍声明 VIDEO，未迁移视频的家族可继续落到兼容 VLM provider。针对 registry、通用 vision stream、Qwen2.5/Qwen3.5/Qwen4 vision routes 的 40 项 focused tests 和 305 项全量 headless suite 通过；无 Metal 数值变化涉及本次 registry 修正。
- 修正了 Qwen3.5 loader 中过期的说明：opt-in MLX-LM provider 已覆盖 image 与 video preprocessing；仍需 Metal 输出/cache 对照后才能替换默认 legacy route。新增 `test_runtime_without_mlx_vlm.py`，在拦截绝对 `mlx_vlm` import 且模拟 distribution 未安装时初始化 Runtime，并确认 MLX-LM vision/text backends 保持可用。全量 headless suite 306 项通过；这证明启动路径不强制 import 第三方包，但 legacy adapter/registry/requirements 仍在，尚未移除依赖。
- Runtime 的 legacy adapter 发现已改为看 `mlx-vlm` distribution：未安装时不导入或实例化 `MLXVLMAdapter`/`DeepSeek41Adapter`，也不注册其 backend、provider factory、component loader 和 executor；MLX-LM adapters 保持不变。缺包回归同时拦截第三方绝对导入和内部 legacy adapter 相对导入，focused test 与全量 306 项通过。仍需验证无 VLM 的真实安装包/DMG，并最终删除 legacy registry 与依赖声明。
- 2026-11-26：进一步让 provider registry 与 Runtime 的依赖发现一致。无 `mlx-vlm` 时不再暴露四类 legacy component provider 及 `qwen35-vlm`、`qwen38-vlm`、`deepseek41-mlx-vlm`、通用 `mlx-vlm-generation` 路由；MLX-LM provider 保留。Runtime 将检测结果显式传入 registry，避免重复探测。缺包解析回归和 Qwen35/Qwen4/MLX-LM registry 聚焦 21 项通过。安装了 `mlx-vlm` 的过渡环境仍保留其它家族的兼容路由；Qwen3.5 专用 VLM provider 已删除，Qwen2.5/Qwen4/DeepSeek 与通用 provider、发布依赖仍未迁移，目标未完成。
- 2026-11-26：Qwen4-Exp IMAGE/VIDEO 已由 MLX-LM/MiniMLX provider 默认承接，删除其冗余 `qwen38-vlm` provider 和 Runtime alias；TEXT 继续走 MLX-LM standard provider。Qwen3.8 discovery、Qwen4 vision、无 VLM Runtime 和 architecture suites 共 116 项通过。通用 VLM fallback 仍承接其它尚未迁移的模型家族；该路由清理不代表 Metal 视觉数值对照已完成。
- 2026-11-26：标准文本 provider 不再只依赖 MiniMLX 手写 family 白名单。注册时从已安装 MLX-LM 包发现同时含 `model.py`/`config.py` 的模型模块；新增 generic causal-text route 仅匹配 `ForCausalLM`、仅处理 TEXT，并由 `StandardTextAdapter.can_load()` 再核对 MLX-LM loader 模块。组件路由同步可发现这些模块；已有命名/加速路由保持原样。AFM7 新增路由回归，并验证 conditional-generation 架构不误入该 route；118 项相关测试及 317 项全量 headless suite、编译和 diff check 通过。此为静态路由验证，未在无 Metal 的会话中加载模型权重；视觉请求仍由各自 vision provider 或兼容 fallback 承担。
- 同一缺包回归补充了 resolver 验证：`mlx-lm` only 环境启用 Qwen2.5 opt-in feature 后，图像请求解析为 `qwen25-mlx-lm-runtime`，不依赖 VLM backend。该测试验证 route resolution，不代表真实视觉 Metal 输出已完成比较。

### Gemma4 Unified 迁移候选（2026-11-26）

- `Gemma4UnifiedAdapter` 以 MLX-LM Gemma4 text model/loader 为基础，只补齐 Unified checkpoint 中被 MLX-LM loader 过滤的 vision 权重、图像/视频 patchify 与 embedding 注入。此前受 feature gate 保护；现已把 TEXT/IMAGE/VIDEO 的同一 provider 提升为默认路由，移除 `MINIMLX_GEMMA4_MLX_LM_VISION` gate。通用 VLM provider 仍为尚未迁移的其它 family 保留，不再是本机 Gemma4 的默认执行路径。
- loader 在完整加载前执行安全可用内存检查；估算不适配时明确报出该 candidate 尚无 MiniMLX SSD pager，不会绕过普通加载/分页决策或假称支持低内存。该 family 的迁移尚未证明原 VLM route 曾提供 SSD 专家分页，需以原实现实际代码为准。
- 当前 provider 未声明 MTP 或 DFlash acceleration，因此请求这些加速时应由 resolver 明确拒绝，而不能静默退化成普通生成。其支持状态需要与 MLX-LM target/模型配置逐项核实后独立加入，不得把 MTP 与 DFlash 合并或互斥处理。
- 已有处理器、loader callback、文本准备和默认路由 contract 用例；新增本机 checkpoint 的 tokenizer/processor CPU 合同验证与新旧 provider 对照脚本。尚未完成 Metal 上的 checkpoint load、image/video generation、cache/stream 等价核验。默认 provider 已切到 MLX-LM，但该 family 的设备验收仍未完成；整体目标仍聚焦替换 mlx-vlm 路径，不扩展到其它研究主题。

## 当前子系统工作

### MLX-LM 视觉边界核对（2026-11-26）

- 针对锁定的 MLX-LM revision `e2b5bbd3bd9d186dea895e60802aa765e70b9d93`，直接读取其 `mlx_lm.processors.PROCESSORS`、模型重映射表和已安装的 `processor.py` 文件。该版本只有 `inkling2`、`muse_spark` 两个官方视觉 processor；Qwen2.5-VL 不在其中。`mlx_lm.models.qwen2_vl.Model` 是语言 target：接受 `input_embeddings` 并调用 Qwen2 target/cache，但不含视觉塔或 processor。Qwen2.5 的迁移边界因此是 MLX-LM target/cache + MiniMLX 最小 processor/vision/embedding glue，不能误称为 MLX-LM 已原生提供整条视觉链路，也不应继续让 VLM 担任 target。
- Qwen2.5-VL 的 `Qwen25VLAdapter` 现在是默认 provider，即使安装 mlx-vlm 也会优先走 MLX-LM target；低优先级 legacy provider 暂留，直到当前未覆盖的媒体/cache/加速组合完成 Metal 对照。该 loader 在可用内存不足时拒绝加载；本机依赖审计也确认旧 Qwen2.5 VLM 路径同样完整加载 checkpoint，不提供此模型的 SSD 专家分页。因此当前切片继续核对同一 adapter 的 target、媒体输入/输出与 cache 契约，不扩展成新的 dense paging 实现。
- 处理器库存会随锁定的 MLX-LM revision 改变；`mlx_lm_processor_registry.py` 已从安装包动态读取，不应另建静态名单。后续家族迁移只在确认 MLX-LM 的 target、processor、cache 分别覆盖什么之后，补最薄的 MiniMLX glue。

1. **MLX-LM 官方多模态流程**：已完成 provider 泛化的静态接线；后续核对输入模板、stop、上下文截断、stream 结果并移除重叠的 VLM 路由。
2. **Cache/APC**：对照 MLX-LM 的 `make_prompt_cache`、`LRUPromptCache` 等接口，并确认它们能否接入 MiniMLX 当前生成入口，再决定复用或加薄适配层。
3. **MTP**：复用 MLX-LM Qwen4-Exp target forward、模型层和 cache 对象；上游 sanitizer 明确丢弃 MTP 权重，也没有内嵌 MTP drafter/loop。迁移重点是正确复现 MTP round 和 `KVCache` + GDN/PLE `ArraysCache` 的事务提交/回滚，不可只 trim KV。MiniMLX serial exact verifier 使用自有 snapshot transaction；其 Metal 上 cache rollback 与输出一致性已有 Flash Next 短生成验证。更正此前审计：当前锁定的本地 mlx-vlm 0.7.2 源码**包含** `Qwen4ExpBatchInvariantForward`，并由 `_speculative_verify()` 调用；MiniMLX 删除的是直接依赖该 VLM 类的 batch 实验路径，当前保留 serial exact。若要维持旧 batch verifier 的吞吐，仍需迁为 MiniMLX-owned 算法并验证逐 token/cache 等价。MTP 与 DFlash 保持并列。
4. **MoE/PLE SSD**：复用 MLX-LM routed layers、Qwen4-Exp/DeepSeek forward 和 MiniMLX 已有磁盘存储，只补上游确实缺少的分页接合。Qwen3.5 的 `omlx_kernels/moe_expert_offload.py` 已能按权重布局识别 MLX-LM `SwitchGLU` 并从原始 safetensors 按需读取，覆盖 Qwen3.5 key-prefix 和混合量化检查；Qwen35 coordinator 已连到该 pager，并按系统安全可用内存决定普通加载或 lazy 加载后启用 SSD 专家分页。分支已通过 headless 用例验证；真实权重装配、分页结果和卸载行为仍需 Apple Silicon 验证。
5. **Kernel hook**：对比 MLX-LM 类和参数契约，共用数学实现，去掉不必要的 VLM module-path 特例。
6. **移除过渡依赖**：上述使用路径完成切换后，再删除 `mlx-vlm` adapter、runtime aliases、registry/version gates 和 packaging 引用。

## 结论纪律

- 同名 helper 不存在，不等于功能不存在；要检查上游调用方和可组合的底层 API。
- 把“上游已提供”“原语已提供但行为需适配”“核实后确认缺失”分开记录。
- 静态源码检查不等于运行迁移完成；未在 Metal 上验证的路径明确标注未验证。
- 迁移完成前保留兼容 provider，避免无意删掉用户当前依赖的模型功能。

## 完成目标的分阶段计划

终点是用 MLX-LM 替换 `mlx-vlm`，保留已承诺能力，并从干净安装与最终发布物中移除 VLM。以下状态以当前代码为准；旧的逐日审计记录保留在后文作历史证据。

### 验收策略

以独立代码路径和风险边界作为验收单位，不按模型目录逐一重复跑全套测试。至少覆盖：一条标准 MLX-LM 视觉路径、一条有 MiniMLX 专用视觉/overlay 的路径、每种独立的 SSD/加速状态路径；其他同一路径模型由 metadata/registry/processor contracts 覆盖。只有发生独立 loader、权重映射或状态结构的模型族才需要额外针对性验证。超出本机资源条件的 DeepSeek 大 checkpoint 不要求本机实测；该家族能力另行注明未做真实 checkpoint 验收，不能将其代码合同夸大成模型已验证。

| 阶段 | 当前状态 | 完成前还需做 |
|---|---|---|
| MLX-LM target、processor、generation 与 Runtime 路由 | 生产 Runtime 无可执行 `mlx_vlm` import/fallback，`requirements-runtime.txt` 无此依赖；当前 Python suite 429 项通过；Qwen3.5-9B overlay-on 设备 OCR/token/stream/cache 对照通过；Qwen2.5-VL-7B 已覆盖标准多媒体路径 | 保留 mixed image/video 的 legacy 空输出差异记录；代码变更后重跑全量 suite；无需对同一实现路径上的每个模型重复实测 |
| Qwen4 普通加载与 SSD paging | Route/paging/MRoPE/MTP contracts 已通过；内存规划分支保持够内存普通加载、不足时 MiniMLX SSD pager | 本机无可用 Metal 会话，Qwen4 大 checkpoint 端到端未运行；该模型级验证不作为本次依赖移除门槛，不能据此宣称 Qwen4 实机视觉已验收 |
| MTP 与 DFlash | MTP greedy/sampled loops 由 MiniMLX 驱动 MLX-LM target；registry 分开选择 acceleration components；Qwen3.5 MTP + vision 共享 overlay/cache 的 headless 路由回归通过；GDN prefill overlay 已改用 MLX-LM 0.32 API | 只对不同 drafter/cache 状态实现做代表性组合验证；不支持的组合须显式拒绝 |
| DeepSeek V4.1 图文路径 | MiniMLX/MLX-LM 的 resolver、processor 与普通/SSD 路径有结构合同；本机没有可承载的真实 checkpoint | 不作为移除 `mlx-vlm` runtime dependency 的本机实测门槛；模型级能力单独标注未验证，未来有合适硬件/checkpoint 时再验 |

#### Qwen2.5-VL Metal 对照补充（2026-11-27）

- 在本地 `mlx-community/Qwen2.5-VL-7B-Instruct-4bit` checkpoint 上运行 `tools/compare_qwen25_vision_routes.py --repeat 2 --max-tokens 24`。单图、双图、时间戳视频 generation，以及单图/视频 streaming 的旧 mlx-vlm 与 MLX-LM/MiniMLX 比较字段两轮均一致且重复稳定。
- 混合图像+视频 generation 与 streaming 的 prompt IDs 相同；旧 mlx-vlm 两轮都返回空 token/text，MLX-LM/MiniMLX 两轮都返回相同非空文本。因此它证明新路径没有复现 legacy 的空输出，不构成这两项的严格输出 parity。
- 本轮输出耗时仅用于 comparator 记录，不据此主张性能差异，也不改变其它模型尚未完成设备验证的状态。
| 依赖与发布物 | `requirements-runtime.txt` 不含 `mlx-vlm`；当前源码 ad-hoc app 与 DMG 已通过签名、镜像校验、内嵌 Runtime 和无 VLM 内容审计 | 正式公开发布时再完成 Developer ID 签名/公证和 GUI 启动验收；这些属于发行准备，不是源码依赖迁移的阻塞项 |

### 当前生产代码中剩余的替换入口

运行时和 registry 已不再选择 legacy VLM provider；剩余工作按独立实现路径与发布边界推进，不做逐模型全量重复测试：

1. **独立 target/状态路径**：重点看 Qwen4-Exp 专用 target/vision、SSD pager 与不同 speculative cache 状态；通用 MLX-LM 视觉和 Qwen3.5 专用视觉路径已有 7–9B 实机代表样本。
2. **DeepSeek V4.1 能力状态**：当前机器无法承载约 313 GB checkpoint，不将其要求为本次移除运行时依赖的设备测试；保留其真实模型支持未完成/未验证的标记，待有合适机器或目标 checkpoint 环境时另行处理。
3. **发布物**：当前源码 ad-hoc app/DMG 已直接审计通过，包含 MLX 与 MLX-LM，不含 `mlx_vlm` module/distribution/requirements；Developer ID 签名、公证和 GUI 启动属于正式发行流程，留待需要发布时处理。

`tools/legacy_*` 和对照工具中的 VLM 引用只服务迁移对比，不属于 Runtime 或 app 包。按当前约定，生产运行时替换、代表性视觉路径、Qwen4 的 headless 独立路径合同、无 VLM 全量测试和当前源码 app/DMG 内容审计均已闭环；DeepSeek checkpoint 级验证、Qwen4 大模型 Metal 推理及正式公证发行不属于本次依赖移除验收范围，相关能力未验证状态继续保留。

### 当前工作切片

#### Qwen4-Exp 图像迁移切片（2026-11-26）

- Qwen4 position-aware sparse QSA/MRoPE 由 `qwen4-mlx-lm-vision` provider 承接；它使用 MLX-LM Qwen4 target、MiniMLX Qwen3-VL processor/vision tower，并由 MiniMLX 组装 image/video embeddings。
- 该路由现在是 Qwen4-Exp 的默认 provider，不再要求 `MINIMLX_QWEN4_MLX_LM_VISION=1`。IMAGE/TEXT/VIDEO 共用一个加载实例；视频解码、patchify、timestamp/MRoPE 和 input-embedding generation 均走 MiniMLX/MLX-LM。Qwen4 MTP 与视觉路由保持独立；DFlash 没有接入这条 family。
- resolver 覆盖默认图像/视频选择、MTP artifact 共存、streaming 选择以及无 mlx-vlm runtime 时的路由。19 项 Qwen4 route/MRoPE/MTP/无 VLM runtime focused tests 通过；编译和 diff check 通过。该切换尚未在 Metal checkpoint 上对照生成、cache rollback 和 QSA dense/sparse 数值；Qwen4 vision tower 仍在加载前按系统内存 fail-closed admission，没有自己的 SSD paging 路径。`tools/compare_qwen4_vision_routes.py` 是同机对照入口。

#### Qwen3.5 图像/视频路由切片（2026-11-26）

- `qwen35-minimlx-vision` 已成为 Qwen3.5 IMAGE/VIDEO 的默认 provider，移除了该路由的 feature flag，并删除专用 `qwen35-vlm` provider 与其 `Qwen35Adapter` VLM loader。TEXT 仍命中 `qwen35-mlx-lm`，以保留 DFlash 文本路径；IMAGE/VIDEO 由同一个加载后的 adapter 通过 MLX-LM target 处理，并允许 MTP。headless 路由测试覆盖无 VLM 环境、MTP 保持可选及媒体 DFlash 拒绝。Metal 前向与真实 checkpoint 输出/cache 对照尚未验证；Qwen35 的独立 VLM fallback 已移除，但通用 VLM provider/包依赖尚在。
- 媒体 provider 仅声明 MTP，按已配置的 MTP draft 与现有 MiniMLX greedy loop 工作；媒体 DFlash 请求 fail closed。Qwen3.5 文本路由原有 MTP/DFlash 独立配置未改。
- 4 项早期 route 用例曾覆盖默认旧路由和 opt-in candidate；后续已将该 provider 提升为默认路由并补齐 Runtime alias、普通/流式请求、MTP embedding 转发及 session prefix-cache 入口。当前状态是默认 MLX-LM/MiniMLX 路由已接通，但这条迁移尚未完成 Metal 上真实 checkpoint 的生成、MTP token/cache 等价验收。

#### Qwen3.5 vision runtime/cache closure（2026-11-26）

- 修复了 MiniMLX vision candidate 的 dispatch 闸门和图片 MTP greedy 转发；同一个 vision-enabled adapter 处理 text-only alias 时，现在转回 MLX-LM text generation。
- 普通视觉生成的会话 cache 已迁到 MiniMLX `PrefixCache` + MLX-LM `prompt_cache`：cache hit 时一并切片 prompt embeddings 和 Qwen3.5 MRoPE positions，媒体语义键必须匹配。内容身份稳定的 inline base64 与本地文件可缓存；远程 URL 不复用 KV。MTP 的 draft/target cache 事务保持独立，不混入普通 prefix cache。
- Inkling 2/Muse Spark 的通用 MLX-LM vision adapter 已补 `stream_multimodal`，真实逐 token 消费上游 `stream_generate` 与 processor embeddings；Inkling framing marker 用增量滤镜清理。Runtime 结束事件现在对没有 vision feature cache 指标的 provider 使用空 metrics，避免候选适配器缺失该可选方法时报错。
- `Tests.test_mlx_lm_vision_stream`、`Tests.test_qwen35_vision_route`、`Tests.test_prompt_cache`、`Tests.test_support_architecture_unittest` 共 118 项通过。MLX-LM 原生视觉 provider 的普通和流式生成共用 MiniMLX 会话 prefix-cache 事务，具备媒体语义键、clone/restore、预算淘汰及 session/unload 生命周期；Metal 端到端与多轮 MRoPE/cache 输出仍待设备比较。mlx-vlm APC 的共享块/SSD cache manager 未由本产品 legacy request path 调用，不作为此迁移的能力门槛。Qwen3.5 IMAGE/VIDEO 已是默认 MiniMLX + MLX-LM 路由。
- 后续将 MLX-LM processor 路由改为读取其安装包的注册表、模型 remapping 与 processor 模块清单，不再在 MiniMLX 中另维护 Inkling/Muse 型号映射。对照 MLX-LM `Processor` protocol 时发现 `load_image` 并非 processor 必需成员（Muse Spark 未实现该方法），已改用官方 `mlx_lm.processors.load_image(processor, source)`，并新增发现及协议用例。缓存生命周期依旧默认按 session 隔离；迁移自旧可选 APC 的跨 session 共享仅在 `MINIMLX_ENABLE_PREFIX_APC=1` 时开启，预算可配置，旧 VLM APC 环境变量兼容。PrefixCache 加入并发锁和 LRU 更新，以 semantic key 隔离媒体；session 清理仅清除该 session 缓存，adapter unload 清除全部。cache/vision 聚焦 13 项、全量 headless suite 276 项通过，静态编译及 `git diff --check` 通过。当前仍未运行 Metal 验证。上游锁定版本只注册 Inkling 2、Muse Spark 两种 processor。

#### Cache/API 核对（2026-11-25）

- 在锁定的 MLX-LM 0.32.3.dev28 源码中，`LRUPromptCache` 是 `mlx_lm.server` 使用的服务层结构：它以模型对象和 token 列表做 trie 查询，返回克隆的 prompt cache，并依赖可 trim cache 的能力。
- `mlx_lm.generate.stream_generate()` 本身没有 `LRUPromptCache` 或共享 APC 参数；普通 `generate_step()` 接收单请求 `prompt_cache`，由 MLX-LM server 负责对 LRU cache 查找、插入和淘汰。因此不能把 server cache 当作视觉生成器 `apc_manager` 的直接替代。
- MiniMLX `clone_cache()` 已改为递归克隆 MLX-LM cache 的公开 `state` 结构，以覆盖 `CacheList` 中嵌套的 KV/Arrays cache、`None` 槽位和标量/类型元数据；此前只浅层映射 list/tuple 会把嵌套 composite state 误传给 `mx.array`。新增 headless 回归用例覆盖复合 cache 克隆和结构不匹配。
- MiniMLX `PrefixCache` 已处理 exact-token/最长前缀命中；cache snapshot 通过 MLX-LM cache `state` 递归 clone/restore，Qwen3.5 多模态缓存 key 纳入模型与媒体身份，且受内存上限和 LRU 管理。相关 composite-cache、媒体路由、淘汰、session/unload headless tests 已覆盖，设备输出对照仍待验收。
- 锁定 mlx-vlm 版本的 `APCManager`/SSD block store 是独立实现，但本产品 legacy adapter/request path 不创建或传递该 manager；不能将上游未使用的内部能力误判为已承诺产品能力。当前需要保留并验证的是 MiniMLX 实际使用的有界 session/共享 prefix cache，不扩展实现 APC SSD tier。

#### APC 与 MLX-LM cache API 对照（2026-11-26）

- 锁定版 MLX-LM 的 `LRUPromptCache` 是 server 侧缓存容器：以 model object + token trie 查找 exact/longest prefix，返回 `copy.deepcopy` 后的 cache；`trim_prompt_cache` 只对可 trim cache 生效。`mlx_lm.generate.stream_generate()` 接受调用方提供的单请求 `prompt_cache`，不接收 `LRUPromptCache` 或 APC manager。
- 上游 `mlx-vlm.apc` 定义了图像/媒体 hash、分块 KV、checkpoint 和可选 SSD tier；但锁定版本中该实现没有被 MiniMLX 当前实际调用的 legacy adapter/request path 引用。产品路径使用的是 `prompt_cache_state`，并非 APCManager。
- 当前 cache 迁移验收聚焦真实调用的行为：文本 token 前缀、媒体语义 key、MLX-LM cache clone/restore、预算淘汰、并发安全、session 清理和 adapter unload。若之后要把 APCManager 或磁盘 cache tier 变成产品能力，应单独提出范围，不作为删除现有 mlx-vlm 调用链的隐性前置条件。

### 当前剩余工作（以本轮代码状态为准）

1. **核实替换边界**：逐一对照已承诺的模型/输入能力与当前 MLX-LM/MiniMLX provider；任何仍依赖 legacy adapter 才能工作的能力都必须迁移或有明确的产品支持范围依据，不能靠关闭旧路由算作完成。
2. **补齐真实运行验收**：在 Metal 设备检查已迁移视觉 family 的权重加载、固定输入输出、缓存与 stream；分别验证 MTP、DFlash，及内存足够时普通加载/内存不足时 SSD 分页的模型生命周期。
3. **清除发布残留**：确保干净安装和最终 DMG 不含 `mlx-vlm` distribution/module；评估 legacy 对照工具是否保留为开发工具，删除运行时不再需要的兼容代码、错误依赖说明和陈旧文档。

#### 当前实现边界

当前 Runtime/registry 已将已登记视觉路由切到 MLX-LM/MiniMLX；无匹配 provider 的请求会明确失败。MLX-LM 仍负责 target/processor registry/cache/generation contract，MiniMLX 只补其尚未提供的视觉组件和输入桥接。MTP 与 DFlash 是独立 acceleration 选择，SSD paging 仍由内存规划决定，不因迁移强制改变加载方式。真实 Metal parity 与无 VLM 发布包验证未完成，因此整体迁移保持进行中。

#### 本轮确认：视频迁移的实际边界（2026-11-26）

- Qwen3VL 的已安装 Transformers processor 会把每个采样帧渲染成时间戳文本，随后追加 `vision_start_token + video_token × (grid_h × grid_w / merge_size²) + vision_end_token`。时间戳由采样帧索引和视频 FPS 得出，并按 temporal patch size 成对平均；这与“把视频当成多张图片”不等价。
- 上游 `Qwen3VLVideoProcessor` 的 patchify 是确定的时空排列：补齐 temporal patch size 后按 `grid_t, grid_h, grid_w, merge, channel, temporal, patch_h, patch_w` 排列；处理器实现直接依赖 Torch。MiniMLX tower 的 `Conv3d` 接口可接收其扁平 patch 向量，MRoPE 能消费对应 video grid；真正缺的是 Torch-free processor、视频 prompt 展开和特征注入/截断的端到端胶水。
- 仓库 `video_input()` 已有文件/URI 大小校验与 timestamped frames 归一化，但文件抽帧依赖旧 VLM 的 `prepare_inputs`；当前虚拟环境中的 OpenCV 是 VLM 的传递依赖。移除 VLM 后若选择 OpenCV，必须把它改为 MiniMLX 明确管理的依赖并评估 DMG 体积；不能把本机当前可 import 当成发布环境保证。
- 当前 MiniMLX image-only processor 将 `video_processor=None` 传给 `Qwen3VLProcessor`，但只对图片请求使用。视频分支仍从 `mlx_vlm.utils.prepare_inputs` 和 VLM chat-template helper 进入；MiniMLX 的图像 opt-in 路径遇到视频会明确抛 `NotImplementedError`。这确认为阶段 5 的硬阻塞项。
- 随后接入 MiniMLX 视频路径：`media.decode_video_frames()` 通过显式声明的 OpenCV 依赖按 processor FPS 抽样本地文件，并保证 BGR→RGB、metadata 和 decoder release；timestamped frames 与文件共用 processor。Qwen3.5 MiniMLX vision route 现在能拼出 timestamped video prompt、video grid 与 MLX input embeddings，复用 MRoPE/MLX-LM generation；MTP greedy 复用相同 embeddings，DFlash 仍明确拒绝多模态。新增 decoder、prompt/grid 路由 headless 覆盖及视频 MRoPE case；相关测试通过。当前仅 `MINIMLX_QWEN35_MINIMLX_VISION=1` opt-in 可走此候选路径，普通图像/视频仍默认走旧 provider；Metal 权重前向、目标输出一致性、文件编解码和性能尚未验证。视频上下文超过限制时暂时安全拒绝；混合图像+视频保持明确拒绝。

- 已检查 MLX-LM 锁定 revision `e2b5bbd3bd9d186dea895e60802aa765e70b9d93` 中 Qwen4-Exp `Model`、层实现、`make_cache()` 和 cache state/trim 接口。target forward 可以迁移；checkpoint sanitizer 丢弃 MTP 权重，MLX-LM 没有对应的 embedded-MTP drafter/round loop。
- Qwen4 `ArraysCache` 保存 GDN/PLE 时间状态，官方 cache API 没提供 speculative start/commit/abort。后续事务实现要在 snapshot/restore、prefix replay 或专用 cache update 之间根据逐层 forward 语义选择，不能把普通 KV trim 误当成完整回滚。
- MiniMLX 新增 `speculative_cache.py`，serial verifier 在每个已验证 token 后记录 cache 状态，按接受前缀恢复；当前这是待验证的事务方案。MLX-LM `KVCache` 的预分配数组会原位写入，快照保留的数组引用是否仍能表示先前前缀，必须在本机用 reject 后继续 decode 对照验证。未验证之前不得将这段实现当作完成的回滚保证。
- 更正本条较早的源码审计：当前 `.venv` 的 `mlx-vlm 0.7.2` `mlx_vlm/models/qwen4_exp/language.py` 实际定义 `Qwen4ExpBatchInvariantForward`，并在 `LanguageModel._speculative_verify()` 中调用；“该类不存在”的旧结论错误。先前删除的 MiniMLX batch verifier 因直接继承/导入该 VLM 私有类及 VLM cache transaction helper，确实不能留在无 VLM runtime 中。当前 MLX-LM/MiniMLX serial exact 路径保留 MTP 功能；与旧 batch verifier 的性能差异及完整 cache 等价仍需单独评估，不得再以“上游类不存在”作为删除理由。
- Qwen3.8 Flash Next 已有 `qwen38_executor.py`，使用 MLX-LM `_get_classes`/Qwen4-Exp model 类装配 SSD lazy experts。低内存入口选择 managed `.minimlx-ssd`，MiniMLX 从 per-layer expert safetensors 建立 layer-qualified mmap index；PLE view 中构造 MLX-LM model 时不分配 resident n-gram tables，并从 resident safetensors 中排除 PLE table shards；足内存仍指向原始 checkpoint 的常规 `mlx_lm.load`。Qwen4 TEXT 走 MLX-LM standard provider，IMAGE/VIDEO 走 MLX-LM/MiniMLX vision provider，冗余 `qwen38-vlm` route 已移除；尚未做 Metal 验收，不能视作运行迁移完成。
- Qwen3.5 的 MLX-LM `utils.load(..., lazy=True)` 可加载模型而不先求值所有参数；`StandardTextAdapter` 现暴露可选 lazy 参数。Qwen35 coordinator 已增加按安全可用内存与专家缓存上限选择 resident fraction 的路径，并在必要时加载原始 checkpoint、安装 MiniMLX pager、物化其驻留槽位；足内存仍普通加载，DFlash 草稿计入 admission 且由标准 adapter 独立加载。旧 VLM 格式副本仍保留兼容后备，MTP 低内存路径还未迁移。planner、fake-loader 和 headless offload 分支已通过单元级验证；没有实际 MLX/Metal 模型验证。
- 本轮逐项核对 Qwen3.5 MTP 上游边界：锁定 MLX-LM Qwen3.5 checkpoint sanitizer 明确过滤 `mtp.*`，MLX-LM 有标准 target/layers/cache，但没有 MTP drafter/round loop。新增 `qwen35_mtp_drafter.py`：用 MLX-LM `load_model(get_model_classes=...)`、官方 Qwen3.5 `DecoderLayer` 和 `KVCache` 构建 MiniMLX 自有 drafter loader；本机已下载的 MTP checkpoint 键布局与 loader 预期吻合。随后新增 MLX-LM target facade 和按 token 记录的 GDN `ArraysCache`/KV cache transaction；Qwen3.5 MTP 现已通过 `StandardTextAdapter` 加载 target，并在 MiniMLX 内执行 greedy draft → verify → accept/cache-commit 的 serial loop，不再在该 MTP 路径中导入 VLM 生成器或私有 verifier。代码只通过 `py_compile` 与 `git diff --check` 静态检查；当前环境无法验证 Metal 上的权重加载、cache rollback 数值正确性或生成质量/速度。MTP 与 DFlash 仍分别由独立分支处理；MTP 仍拒绝会超出安全可用内存的加载，SSD-backed MTP 未接入。
- Qwen3.5 MTP registry 之前仍有 `mlx-vlm==0.7.2` acceleration version gate 和 dependency gate，虽然后端代码已迁走；本轮已删除该 gate，MTP 现在由 Qwen35 adapter 的 `mlx-lm` dependency 覆盖，DFlash 仍只要求 `dflash`。
- Qwen3.5 vision overlay 之前直接创建 `mlx_vlm.vision_cache.VisionFeatureCache`；现已替换为 MiniMLX 的 `vision_feature_cache.py`，保留来源键、LRU 容量和模型卸载清理接口。vision processor、encoder 和 VLM generation 仍未迁移，所以这一项只表示缓存依赖已剥离。
- 本轮把 Qwen3.5/3.6 SSD 副本创建从 `mlx_vlm.moe_offload.repack` 换为 MiniMLX 流式 safetensors repacker：常驻张量（包括 MTP head）与每层 stacked expert shard 都写成 `model*.safetensors`，并生成改写后的 weight map，使 MLX-LM 官方 loader 能读取完整量化结构；低内存时先以 lazy 方式装配，再由 MiniMLX pager 替换 routed experts。足内存且原始权重可用时仍走 MLX-LM 普通加载；managed 副本路径也调用同一个 MLX-LM loader，DFlash draft 仍由标准 adapter 独立加载。Qwen3.5 SSD headless 用例 7 项通过，静态编译和 `git diff --check` 通过；尚未在 Metal 上验证权重装载、模型输出、分页或内存行为。
- 本轮将旧测试边界更新为组合式 Qwen3.5 adapter、MLX-LM MTP dependency gate 与 MiniMLX-owned PLE builder；内存 admission 用例改为可确实越过默认安全预算的输入。完整 headless 测试套件当前 188/188 通过，`git diff --check` 通过。当前环境没有 Metal device，尚未执行权重级推理与 cache rollback 数值验收。
- 本轮把 Qwen4 MTP draft 选择从 `is_qwen38_flash_next` 身份标记中拆出：`resolve_qwen4_mtp_draft()` 根据 execution plan、显式 draft 路径、或 checkpoint 配置 `mtp_num_hidden_layers` 与权重索引解析来源；显式选择 DFlash 时不自动加载内嵌 MTP。MiniMLX-owned `qwen4_mtp_runtime.py` 使用 MLX-LM target/cache 和 MiniMLX drafter 执行 hidden-aware serial exact greedy rounds，不导入 VLM speculative helpers；target、draft cache 按已接受前缀提交。Qwen4 纯文本由 MLX-LM standard adapter 处理，视觉请求仍走 VLM；MTP 采样参数非默认时暂由 MLX-LM 普通生成处理，采样式 speculative walk 尚未迁移。Qwen4 discovery、MTP acceptance、runtime contract 测试通过；当前进程没有 Metal device，不能据此声称 target/draft 权重加载、hybrid-cache rollback 或生成输出等价已验证。
- 2026-11-26：移除 MiniMLX 对 Qwen4 VLM batch verifier 的直接继承/导入及 `MINIMLX_QWEN4_MTP_BATCH_VERIFY` 开关；该路径还依赖 VLM cache transaction helper，而旧检查脚本直接调用 VLM 生成器。`tools/check_qwen4_batch_mtp.py` 现检查 MiniMLX serial exact 路径；`tools/benchmark_qwen4_mtp.py` 读取 drafter 自身的 accept/draft 计数，不再引用 VLM speculative stats。后续源码复核确认 VLM 0.7.2 有该 batch-invariant class，因此本条表达的是“MiniMLX 移除了 VLM 依赖”，不是“上游没有实现”。与 DFlash 的独立选择和 SSD 加载策略未改变。
- Qwen3.5 performance overlay 的 GDN decode fusion 原先探测了不存在的 `mlx_lm.models.gated_delta` 路径；本轮按锁定 MLX-LM 实现改为 `mlx_lm.layers.recurrent` 与 `mlx_lm.models.qwen3_5.layers`，供 MLX-LM 的 recurrent primitive 和 Qwen layer alias 安装同一 dispatch。自定义 recurrence 仍是 opt-in；Q/K norm fusion 目前只适用于旧 VLM class，因为 MLX-LM 在调用 recurrent primitive 前已完成归一化。Metal kernel 数值及路由未在当前无 Metal device 的环境验证。
- 本轮按锁定源码核查了 Qwen3.5 图像请求的文本 target 接口：MLX-LM 的 `Qwen3_5TextModel.__call__` 有 `input_embeddings`，但没有 `position_ids`；MLX-LM Qwen3-Next `Attention` 只使用一维 `nn.RoPE`。VLM 的 Qwen3.5 attention 则将 `(3, batch, sequence)` 位置传入 interleaved MRoPE，并按图像/视频 grid 展开时空坐标。因此将视觉特征直接送入 MLX-LM `stream_generate(input_embeddings=...)` 不是正确迁移。下一步顺序已调整为：实现可注入多模态位置的 Qwen3.5 full-attention 兼容层（复用 MLX-LM 的投影、GDN/MLP、cache 与权重装配），实现 MRoPE index/delta 和 prefill→decode 位置续接，再接入 MiniMLX vision tower/图像 embedding 替换；单图、多图通过对照后再做视频。文本基线保持不变，未完成端到端验收前不切换图像路由。
- 已新增纯 Python `qwen35_mrope_positions()`，按 image/video grid 生成 `(3,batch,sequence)` 的轴位置和 rope delta；`qwen35_mrope_axis_selector()` 对应 Qwen interleaved 频率轴选择。4 个不依赖 Metal 的单测覆盖 patch 坐标、频率轴布局、padding 映射与 marker/grid mismatch。位置函数尚未接入 generation；不代表 target attention、decode 位置续接或图像推理已迁移。
- 已新增 `qwen35_mrope_runtime.py` 的候选 attention/target facade：复用已加载 MLX-LM attention 投影权重，在 full-attention 层应用 Qwen interleaved MRoPE；position-aware forward 继续调用原有 GDN、MLP/MoE 和 MLX-LM mask/cache，并提供图像 prompt 分块 prefill 位置游标及基于 rope delta 的 decode 位置续接。该模块目前未被任何 adapter 安装，且此 sandbox import `mlx.core` 即因无 Metal device 失败；所以现阶段只有语法检查，尚未完成 MLX 数值、单 token decode 对照、上下文 chunking 或真实图片生成验证。正式接入前必须先在有 Metal 的 M5 Pro 上验证 full-attention logits 与 VLM 基线，并确认 text-only logits 与 MLX-LM 一致。
- 已新增 `qwen35_vision.py` MiniMLX-owned vision tower 与 selective loader，以及纯 Python/safetensors header 检查 `qwen35_vision_checkpoint.py`。本地 Qwen3.5-9B 和 35B 两个 MLX checkpoint 的 333 个 vision tensor key/shape 均匹配；tower 权重为 BF16，约 0.85/0.83 GiB。tower forward 和模型路径仍未通过 Metal 验证；实现采用 mlx-vlm Qwen3-VL vision 结构并已保留 MIT attribution。
- 本轮将 Qwen3.5 processor → MiniMLX vision tower → 图像 token embedding scatter → position-aware MLX-LM target → `mlx_lm.stream_generate(input_embeddings=...)` 接入 opt-in 路由。`Runtime.load()` 的初始请求是文本，因此开关在文本 target 成功加载后启用视觉 facade，并将同一 adapter 注册为后续 image resolution 的 family/backend；target 仍经 Qwen3.5 原加载器，普通加载/SSD 分页决策不变。默认不设置时保留 VLM 路径。图像生成和流式输出复用同一 MLX-LM stream；target 安装/还原及 EOS 状态恢复位于 `try/finally` 生命周期内。安全 suffix 截断同步裁剪 token 与 embeddings，移除完整落在窗口外的 image grid 并重算 MRoPE，切入 image token block 时明确报错。图像 MTP 贪心生成和 token streaming 复用 MiniMLX MTP loop：position-aware target 动态解析，target prefill 与 drafter priming 对图像位置使用同一视觉 embeddings，并在流结束或取消时等待 MTP worker 清理后撤销 MRoPE facade。图像 DFlash 与视频仍明确不支持。新增 headless routing、MTP embedding handoff/streaming 与位置边界测试；Qwen3.5 的该候选现已成为默认视觉路由；全量测试结果及 Metal 验证状态以本轮记录为准。
- 2026-11-26：移除 `parallel_experts.py` 和 `omlx_expert_slots.py` 对 `mlx_vlm.models.switch_layers.OffloadedSwitchGLU` 的导入。两者现在在加载后的 pager 模块上检查最小结构契约；并行 wrapper 按实际基础类型生成，并在关闭时恢复原类型。测试夹具不再需要注册 `mlx_vlm` 模块，覆盖精确逐行投影、结构发现和关闭恢复。相关目标测试 113 项通过；全量 headless 测试 204 项通过，`git diff --check` 通过。此改动只移除了两个 expert helper 的 VLM 类路径耦合；其上层 `mlx_vlm` provider 仍存在，Metal 加载/推理仍未验证。
- 同日继续迁移 Q4 MLP hooks：`_qwen35_mlp_types(model)` 现在从实际加载的 decoder layers 获取 MLP 类型，Q4 quantized/dense/native fusion 只 patch 当前 target 的类；删除了对 `mlx_vlm.models.qwen3_5.language.Qwen3_5MLP` 的静态导入。MLX imports 延迟到设备执行函数，provider-independent 类发现有 headless 覆盖。目标测试 117 项、全量测试 207 项通过，`git diff --check` 通过。该 hook 仍需在 Apple Silicon 验证 kernel 数值和启用路由。
- FA256 prefill hook 不再主动 import `mlx_lm.models.base` 与 `mlx_vlm.models.base`；它从 `sys.modules` 查找已加载且提供 `scaled_dot_product_attention` 的 `*.models.base`，并将同一函数对象的模块别名同步替换。该方式继续覆盖实际模型已绑定的 base 实现，同时移除优化模块对 VLM 包的导入要求；当前仍需 Apple Silicon 做 FA256 数值和路由验证。

### 迁移时的发布约束

本轮补充：`tools/check_mtp_runtime.py` 原先只探测 mlx-vlm 的 Qwen3.5 drafter、round loop 和 target 私有接口；现改为检查 MiniMLX 自有 drafter、MLX-LM target facade 与 cache transaction，不再要求 mlx-vlm 安装。它仍需在有 Metal 的机器上运行才能报告运行环境状态。`benchmark_context_matrix.py` 的 MTP 基准强制选用迁移后的 MLX-LM 文本/MTP 路径；删除了依赖已移除 VLM verifier 的无效 A/B 选项、统计导入和两份从未安装的 VLM speculative hook，实现普通 MTP 结果只报告 MiniMLX drafter 实际记录的 acceptance。`verify_model_support.py` 也改为标记 MiniMLX serial exact verifier。全量 headless 测试 205 项通过，静态编译及 `git diff --check` 通过；Metal 上的 MTP 输出/性能仍待设备验证。

本轮补充：`tools/benchmark_context_matrix.py` 原先通过 `mlx_vlm.speculative.common` 读取 MTP 接受统计；现改为读取 drafter 自身的 `accept_lens`/`draft_lens`，移除了该基准工具对 VLM speculative helper 的直接依赖。全量 headless 测试 205 项通过，工具静态编译及 `git diff --check` 通过；这只验证统计接线，不代表设备上的 MTP 推理通过。

1. 不因为移除依赖而悄悄丢弃现有模型、视觉输入、SSD 分页或加速模式；若上游没有对应实现，先写清能力差异并完成替代实现或得到明确的产品范围决策。
2. 保持 `MTP` 与 `DFlash` 为独立 acceleration capability：各自解析、加载、错误提示和 runtime state 独立，不用模型名称硬编码选择其一。
3. 每阶段只做对应切片的验证；最终删除阶段必须检查源文件、打包清单、发布环境和 app bundle，不以 `rg` 没搜到某个 import 代替发布验证。
4. 最终验证包含标准内存加载、低内存 SSD 分页、视觉请求、MTP、DFlash、模型卸载/重新加载、干净 Python 环境和签名 DMG。未经用户设备实测的 Apple Silicon/低内存性能要明确标注。

### 本轮推进（2026-11-26）

- GDN decode conv+SiLU kernel 原先为了判断实现类型，主动按固定路径 import 两个 provider 的 Qwen3.5 模块。现改为检查已加载层的 `__call__` 源码契约，并从该层的定义模块取得它实际使用的 gated-delta 函数/缓存 helper；未知 forward 契约保持上游原实现。这样移除了 kernel hook 对 provider 包导入和固定模块路径的要求，保留 MLX-LM 与过渡层两种缓存语义。该优化仍是 opt-in；本环境没有 Metal，不能验证 kernel 实际安装/数值。
- 本轮 `PYTHONPATH=python .venv/bin/python -m unittest discover -s Tests -p 'test_*.py'`：205 项通过；修改文件 `py_compile` 与 `git diff --check` 通过。第一次未设置 `PYTHONPATH` 的发现命令不能导入项目模块，随后按仓库运行约定重跑并通过。
- 当前迁移仍未到可删除依赖的阶段：Qwen3.5 legacy 图像/视频 provider、Qwen4 图像/视频 provider、DeepSeek 4.1 legacy provider，以及 legacy VLM APC 仍有真实调用路径。Qwen4 VLM 分页上的 MiniMLX monkey-patch 已去除，VLM 自带 PLE row-store 仍用于当前视觉 provider。接下来先按程序 capability 完成 vision/input/generation 与分页路径迁移，再处理 APC/DeepSeek，最后移除 registry、依赖、打包和文档项。所有要求 Metal 的行为验收需在 M5 Pro 上执行；headless 通过不能替代它们。
- 2026-11-26 延续 Qwen4 candidate：修正 position-aware QSA mask 未传入 attention 的接线；position sidecar、pooled-block cache 的 nested commit/abort 回滚与 prompt-cache clone 新增 headless 用例。`py_compile`、相关 MRoPE/cache 测试通过，全量 headless suite 245/245 通过。全量测试不覆盖新 candidate 的 Metal 算子执行，本环境 `mlx.core` import 明确因无 Metal device 失败，因此仍未做模型级验收或接通 Qwen4 视觉路由。
- 2026-11-26 后续进展：视频文件解码与完整 MiniMLX 预处理接线已从单纯 processor helper 推进到 Qwen3.5 opt-in generation candidate；运行时明确拒绝当前未实现的 image+video 混合，不会把图片悄悄丢掉。DFlash 多模态仍 fail-closed，MTP greedy 使用同一 video embeddings。新增视频 MRoPE 和 MiniMLX prompt/grid 单测；全量 `unittest discover -s Tests -p 'test_*.py'` 为 220/220 通过，改动模块 `py_compile`、`git diff --check` 通过。全量 headless 结果只证明形状/路由契约；当前环境不能初始化 Metal，因此视觉 tower 加载、视频 embedding 替换、MTP cache 状态和输出正确性仍未通过设备验收。OpenCV 已列为 runtime 直接依赖，删除 `mlx-vlm` 后视频解码不再靠其传递安装。
- 随后的配置核对以 Transformers 实际 `BaseVideoProcessor.from_pretrained` 规则为准：视频设置优先来自 `processor_config.json` 的 `video_processor`，其次独立 `video_preprocessor_config.json`，最后才回退 `preprocessor_config.json`；MiniMLX 已按此顺序读取，避免 nested video config 被 image config 覆盖。也把可配置的 `cap_pixels_per_frame`/`max_video_tokens` 布局加入 patchify，并按 processor `min_frames`/`fps` 抽帧。新增配置优先级与像素上限测试；本轮全量 headless 测试 222 项通过，相关模块静态编译与 `git diff --check` 通过。Metal 视频视觉 forward 尚未验证。
- 核对本机 Qwen3.5-9B `config.json` 后确认 `vision_config.deepstack_visual_indexes=[]`，因此当前视觉 tower 对该模型的 fail-closed 检查不会阻止其配置；另以 safetensors header 检查真实 checkpoint：333 个视觉张量均匹配预期名称/shape，位于 `model-00001-of-00002.safetensors`，全部 BF16，总计 912,020,960 bytes。此项验证证明权重 schema 接线匹配，不证明 Metal 装载或 forward 数值正确。任意非空 deepstack 配置仍明确不支持，未来若要扩展需迁移中间视觉层输出/注入语义，而非忽略配置。
- 同日继续处理 GDN recurrence opt-in：安装器现在从已加载 Qwen3.5 linear-attention 层定位 `gated_delta_update` 所在模块及调用别名，并从函数签名判断是否接收 cache；Q/K norm fusion 也只 patch 当前模型中确实提供 `_normalize_qk` 的类。两个 adapter 调用点均传入已加载模型，删除了安装器对 VLM gated-delta 固定模块路径与包名判断。新增两个 provider-discovery/idempotency 用例；全量 headless 测试 207 项通过，相关文件编译和 `git diff --check` 通过。无 Metal device，实验 kernel 路由/数值仍待 M5 Pro 验证。
- DeepSeek 核对更正：锁定 MLX-LM 有 `deepseek_v41`，且 loader alias 是 `deepseek_v41_text`；但该实现拒绝配置 Engram 层并会过滤视觉/aligner/图片/Engram 权重。锁定 mlx-vlm 的 `deepseek_v4` 还包含 ViT、Aligner、image embedding merge、image-aware mask 与视觉专家路由，不能直接由该 MLX-LM text loader 替代。本机没有已下载的 DeepSeek checkpoint，因此先不改其 provider 路由；依赖审计已记录必须先核对实际 `config.json` 和权重键，再决定 text lane 与 MiniMLX 视觉/分页 glue 的拆分。
- 随后完成一个保守的 DeepSeek 文本路由切片：registry 根据 `deepseek_v41_text` 配置和 checkpoint 组件信息记录 Engram 状态；MLX-LM standard adapter 只接受明确无视觉、视频、Engram 配置/权重的模型，DeepSeek VLM adapter 对该 text model type 让出优先级。新增 3 项路由测试（纯文本可选、视觉/视频/Engram 拒绝、配置发现），均通过。全量 headless 测试 210 项通过，相关文件 `py_compile` 与 `git diff --check` 通过。当前没有真实 DeepSeek checkpoint 和 Metal device，因此没有宣称 DeepSeek 权重加载/推理已验证；VLM/Engram/SSD 路径仍未迁出。
- 修正 DeepSeek 能力发现：V4.1 专用 family 不再由 Hugging Face repository ID 触发；`dspark_mtp` 也只有检测到 draft 权重组件才加入能力集。新增负向测试，证明仓库名与 config 不一致时不会误判模型家族或 MTP 能力。DeepSeek/Qwen discovery 相关 8 项通过；全量 headless 测试 211 项通过，`py_compile` 与 `git diff --check` 通过。需用真实 DeepSeek checkpoint 继续确认其 config model type/architecture 和 draft 文件归类。
- 真实 MLX-community config 核对发现 DeepSeek 顶层是 `model_type=deepseek_v41`，文本类型位于 `text_config.model_type=deepseek_v41_text`。现已将顶层 family 加入 MLX-LM 标准目录，并由 registry 基于这两个字段及视觉/Engram 组件推导 `deepseek41_text_compatible`；MLX-LM standard adapter 只接管符合该条件的文本 checkpoint，VLM adapter 对兼容文本配置让路。补充嵌套配置和非法 `text_config` fail-closed 用例后，DeepSeek/Qwen 路由相关 10 项通过，全量 headless 测试 213 项通过，`py_compile` 与 `git diff --check` 通过。这个配置切片没有真实 checkpoint 权重或 Metal 推理验收；视觉、Engram 和 SSD 迁移仍未完成。
- 2026-11-26 DeepSeek SSD 执行器依赖复核：锁定 MLX-LM DeepSeek V4.1 text 的 `Experts.switch_mlp` 是标准 `SwitchGLU`，可尝试复用 MiniMLX 通用页执行器；但本机无 DeepSeek checkpoint，不能核实 checkpoint tensor 命名、量化 scale 与 loader 后模块是否匹配。发现通用页执行器在遍历 stock SwitchGLU 前无条件导入本仓库不存在的 GLM/DeepSeek 专用扩展，已改为缺少可选扩展时继续通用路径、扩展自身缺依赖时仍报错，并新增 3 项隔离单测。该修复仅解除执行器入口阻断，尚未完成 DeepSeek SSD 适配，更未迁移 VLM CLI repack、vision 或 Engram。
- 2026-11-26 DeepSeek 纯文本低内存候选：标准 MLX-LM adapter 已按内存预算决定普通加载或 lazy 加载后接 MiniMLX `SwitchGLU` SSD pager；目标/已选 DFlash draft 的权重计入准入峰值，分页不覆盖视觉/视频/Engram checkpoint。页执行器不能包装任何 routed expert 时会卸载并给出格式不支持错误。8 项 DeepSeek route/adapter tests 通过。真实 DeepSeek safetensors 与 Metal 推理尚未验证；多模态 provider 的 VLM repack 与 Engram 仍在迁移清单内。
- 2026-11-26 Qwen3.5 route 隔离核验：为 opt-in MiniMLX 图像/视频路由增加预处理 dispatch 测试，使用假的 `mlx.core` 验证图片 prompt、pixel values、grid 由 MiniMLX processor 产生，并验证视频请求进入 MiniMLX video preprocessor；测试路径未导入 `mlx-vlm`。这只证明媒体预处理分支隔离；tower/embedding/generation 仍需 Metal 数值验收，默认 legacy provider 仍保留。
- 2026-11-26 DeepSeek V4.1 media contract 源码对照：核对锁定 MLX-LM `deepseek_v41/{model.py,layers.py,checkpoint.py}` 与 mlx-vlm `deepseek_v4/{deepseek_v4.py,language.py,vision.py,processing_deepseek_v4.py}`。MLX-LM text forward 只收 token IDs，逐层调用使用因果 `window_idx`；VLM 图像路径另有 ViT/Aligner、图像 sentinel embedding scatter、图像区间双向局部 mask 和“图像须一次完整 prefill”的 cache 限制。两边的 attention/cache 调用契约不同，不能仅补 `inputs_embeds` 就迁移。审计与 DeepSeek 研究文档已更正并记录 adapter 边界；当前无 Metal device 和 DeepSeek checkpoint，未宣称权重或视觉行为已验证，也未切换 provider。
- 新增 `tools/compare_qwen35_vision_routes.py`：在两个隔离子进程中分别显式加载旧 VLM 与 MiniMLX/MLX-LM Qwen3.5 视觉 provider，复用固定 OCR/计数/多图/多轮用例，检查路由身份、正确性、重复稳定性、流式 OCR，并比较预填和解码耗时。已通过 `py_compile`、`--help` 和 `git diff --check`；本环境无 Metal device，未运行真实模型对照。设备命令：`PYTHONPATH=python .venv/bin/python tools/compare_qwen35_vision_routes.py <本地Qwen3.5模型目录>`。该工具是迁移验收入口，不是模型通过证明；通过后才可考虑默认路由切换。

### 当前执行顺序（只推进 MLX-LM 替换切片）

1. **Qwen4-Exp/SSD 独立路径**：只针对其专用 target/vision、分页专家读取和缓存/卸载状态做有针对性的回归；本机若现有 checkpoint/Metal 条件不适合，就记录受限项，不能拿其他架构冒充结果。
2. **代表性的加速与生命周期路径**：按实际不同实现覆盖 MTP、DFlash、普通加载和 SSD paging，不对相同实现路径上的每个模型重复全套验证。
3. **最终发布物审计**：在可构建环境中检查当前源码 app/DMG 内有 MLX 与 MLX-LM、没有 `mlx_vlm` module/distribution/requirements；Developer ID 签名/公证只在准备正式发布时要求。

### 后续视觉家族矩阵

Qwen2.5、Qwen3.5、Qwen4-Exp、Gemma4 与 Inkling/Muse 的生产路由已由 MLX-LM/MiniMLX 承接。迁移验收按独立 provider/processor/target/pager 实现选取代表样本；已有 Qwen3.5-9B 和 Qwen2.5-VL-7B 原生 MLX 设备样本，不要求同一路径下的每个模型都再跑完整矩阵。Qwen4-Exp 若需设备级结论，应使用匹配架构 checkpoint，不能拿其他模型替代；DeepSeek V4.1 的大 checkpoint 级支持单独保持未验证状态，不作为本机删除 `mlx-vlm` 依赖的门槛。缓存目标按真实请求路径的 MiniMLX session/media-key prefix cache 验收；不额外移植未被旧请求链调用的上游 APCManager/SSD tier。

### 当前切片：Gemma4 unified 对接 MLX-LM

- 实际 checkpoint 的 `config.json` 将 `image_token`、`boi_token`、`eoi_token` 设为 null；有效标记来自 `tokenizer_config.json`。MiniMLX 候选 `Gemma4UnifiedImageProcessor` 已修正为以 tokenizer 配置作为回退来源，并有两项 CPU 回归测试覆盖标记展开、patch/position 张量形状和占位符数量错误。
- 候选使用 MLX-LM Gemma4 text target，并由 MiniMLX 增加 unified image/video patch embedding。实现按本机锁定的 `mlx-vlm` Gemma4 unified processor/model 源码移植必要的图像与视频预处理约定；音频不属于当前 MiniMLX generation API 所声明的输入 modality。
- Gemma4 已有独立 MLX-LM task/family/backend/provider 和 component route，覆盖 TEXT/IMAGE/VIDEO；runtime 对同一模型实例使用该 adapter。未安装 Metal 设备的环境无法验证真实 model construction、strict weight loading 或 output equivalence，因此这个 provider 目前是代码候选，尚未达到设备验收。
- 候选 loader 采用 MLX-LM `load_model(get_model_classes=...)`、严格权重加载，并在分配前估算安全内存；Gemma4 暂无 MiniMLX SSD pager，预计不够内存时会明确拒绝加载。provider 没有宣称 MTP/DFlash 能力，避免把 draft selection 当成已实现的加速；accelerations 与该 family 的旧 provider 能力仍需逐项核对。
- 当前 CPU 覆盖包括图像标记与 patch 张量、视频逐帧 marker/positions、custom loader callback API 和 text/image/video provider routing。它们不证明 MLX 参数加载或生成数值等价。下一步应在 Metal 设备做真实 checkpoint strict-load、文本/图像/视频固定输入对照，并检查已配置 draft 的请求解析；通过后再决定何时删除 Gemma4 的旧 fallback。

### Qwen2.5-VL vertical slice 当前状态

Qwen2.5-VL 的 loader/processor/vision/MRoPE 已接线；当前默认 provider 已切到 MiniMLX/MLX-LM，即使安装 mlx-vlm 也不再选择 legacy route。processor、权重 header、MRoPE、窗口排列、target embedding contract 有 headless 用例；本轮另验证文本与图像请求在 mlx-vlm 同时安装时解析到同一 MLX-LM backend，防止单实例加载与后续请求选路不一致。Qwen2.5 route/MRoPE/video/runtime focused suite 共 31 项通过；更新 provider 预期后，全量 headless suite 325 项通过。mlx-vlm provider 暂留作兼容回退；现环境无 Metal，因此本轮新增默认路由尚未通过设备复验，视频、混合媒体、stream/cache 及 MTP/DFlash 组合也未完成全量设备验收，视觉 tower SSD paging 未实现。以上不是该 vertical slice 已完成的声明。

2026-11-26：MLX-LM target adapter 新增混合图像+视频流程：按原消息顺序渲染媒体 marker，分别处理图像/视频 patch 与 grid，执行 MiniMLX Qwen2.5 vision tower，并将两类特征按 token span 合并进 MLX-LM `input_embeddings`；MRoPE 同时接收 image/video grids。比较工具扩展到混合媒体生成与 streaming。26 项 Qwen2.5 route/MRoPE/video/runtime focused tests、324 项全量 headless suite、混合前向组装 mock contract、真实本机 tokenizer/chat-template/processor 与视频 patchifier 的混合输入核验通过：测试图像 grid `[[1,16,16]]` 对应 256 image patches，4 帧视频 grid `[[2,16,16]]` 对应 512 video patches；混合 prompt 展开为 64 个 image markers 和 128 个 video markers，MRoPE 生成三轴位置。`py_compile`、CLI `--help` 和 `git diff --check` 均通过。没有 Metal 环境，尚未验证视觉 tower 联合执行、mixed logits/generated tokens、stream/cache 及对 legacy 输出等价；此次后续改动已将 Qwen2.5 默认路由切到 MLX-LM，legacy provider 仅保留作兼容回退。

### 后续家族记录：DeepSeek V4.1 SSD 去 VLM 化

此切片只替换 DeepSeek SSD 专家存储入口，不代表 DeepSeek forward 已迁移。本轮对 `mlx_vlm.moe_offload` 与 MiniMLX `apply_moe_expert_offload()` 做了调用链对照，复用 MLX-LM 官方 sanitizer 构建 MiniMLX sidecar，并移除了旧 VLM repacker 子进程回退：

- VLM repacker 的 `plan()` 可直接识别若干规范名称；遇到 DeepSeek 源命名时，它会用 `get_model_and_args()` 构造模型并调用目标模型 `sanitize()`，再逐层把 routed experts 写成 VLM 自己的 `experts/layer_NNNN.safetensors` 格式。
- MiniMLX pager 的 `_resolve_store_view()` 目前只识别规范 stacked key，或 `<parent>.experts.<id>.{gate,up,down}_proj.{weight,scales,biases}`；DeepSeek V4 checkpoint sanitizer 则将 `w1/w2/w3` 映射为 projection 名，并做 `.scale` 到 `.scales` 及量化 weight view 转换。锁定 MLX-LM 已有 `mlx_lm.models.deepseek_v41.checkpoint.sanitize(model, weights)` 和 `_repack(weight, scale)`。静态核对其唯一使用的模型参数是 `args.n_routed_experts` 与 `args.o_groups`，VLM DeepSeek `ModelConfig`/`LanguageModel.args` 均有这两个同名字段，因此有望以轻量 args holder 直接复用官方 sanitizer，无须构造 VLM 模型类。仍需验证真实 config 与逐层 shard 输入的完整专家计数，并实现 MiniMLX 自己的 paged-store sidecar/reader；当前 `CheckpointExpertStore` 不理解 VLM repack 的独立 expert-index 语义。
- 模型结构方面，VLM `MoE.__call__` 在 `switch_mlp` 不是原生 `SwitchGLU` 子类时会采用 `(x, indices)` 取 routed outputs，再在调用方做 router weights/shared experts 合并；MiniMLX `OffloadSwitchGLU` 符合这个窄调用形状。但仍需以实际装载后的投影类型、量化参数和 DeepSeek 特有 activation 验证数值，不能只凭类名/属性判断。

实施次序：

1. 基于已确认的参数字段，编写 MiniMLX-owned DeepSeek SSD builder，按层读取源 safetensors 并复用 MLX-LM `checkpoint.sanitize()` 做权重转换；builder 只输出 MiniMLX paged store，不构造 VLM 模型类，也不运行 `mlx_vlm` 子进程。
2. sidecar 已改为 MLX-LM sanitizer 的 stacked SwitchGLU target layout；生产 MLX-LM pager 直接使用 target tree 路径。旧 VLM 模块树的窄路径 resolver 仅留在 `tools/legacy_deepseek_adapter.py`，供旧路由对照使用。存储不再写 VLM 专属 per-expert 路径。继续用真实 checkpoint 验证 dtype/shape 与 layer 覆盖。
3. 在 lazy MLX-LM target 上安装 MiniMLX `OffloadSwitchGLU`，保留高内存普通加载；低内存只有在 pager 覆盖所有目标 routed layers、预算可行时才启用。MTP/DFlash 选择与分页计划需保持正交，不因视觉 provider 切换而互斥。
4. headless contract 已覆盖 builder 和 adapter lifecycle；仍需在 M5 Pro 上用真实 DeepSeek checkpoint 做普通/分页同 prompt logits 与输出比对、cache/卸载重载检查。在这些设备验收通过前，不把 SSD 切片记为已验证或 DeepSeek forward 已脱离 VLM。
5. SSD 切片通过不代表 DeepSeek V4 vision、Engram 或 DFlash/MTP 已迁移；这些仍需各自完成完整输入/生成/状态生命周期验收。

当前状态：`deepseek41_paging.py` 通过 safetensors key/index 检查 routed expert 覆盖，并调用 MLX-LM 官方 sanitizer 构造 MiniMLX sidecar；sidecar 存储 MLX-LM stacked target keys，生产 pager 直接使用 MLX-LM target tree 路径。旧 VLM 模块树 alias 已从 Runtime 移到 `tools/legacy_deepseek_adapter.py`，仅供旧路由对照。sidecar 位于模型目录内，以源 checkpoint fingerprint 防止误复用，并校验各层 stacked shard/key/专家维度。高内存路径不构建 sidecar。真实 checkpoint 的 MLX 转换、Apple Silicon/Metal 运行、生成正确性与内存效果仍待验证；当前环境没有可用 DeepSeek checkpoint 或 Metal 设备，因此不能据此宣称 DeepSeek 已完成设备验收。

### 2026-11-27：从共享 VLM adapter 移除已迁移家族分支

`adapters/mlx_vlm.py` 不再携带 Qwen3.5/Flash Next 专用的 SSD 判断、PLE 视图、并行专家读取、Qwen4 embedded-MTP drafter 和 speculative generation 参数。这些家族已由各自的 MLX-LM/MiniMLX adapter 与 provider 接管；共享 legacy adapter 只保留仍由它服务的通用 fallback，以及 DeepSeek legacy loader 的兼容参数。此清理不移除 fallback、DeepSeek 多模态路径或 VLM 依赖，不代表 `mlx-vlm` 已可从 runtime 删除。该文件通过 `py_compile` 和 `git diff --check`；按要求未运行测试。

### 2026-11-27：DeepSeek V4.1 processor 转为 MiniMLX-owned

`deepseek41_processor.py` 接管 DeepSeek V4.1 的图像缩放、patch/grid、压缩对齐 sentinel、image token 扩展和 permutation；`DeepSeek41Adapter._prepare()` 对文本/图片请求直接调用该 processor，不再调用 VLM `prepare_inputs()`。视频请求暂沿用已有路径。视觉塔/Aligner、逐图编码、图像特征 scatter 和 `get_input_embeddings()` 现由 MiniMLX 实现；模型装载、DeepSeek language forward 与生成仍由 VLM 执行，因此尚不是 MLX-LM target 迁移完成。代码仅通过 `py_compile` 与 `git diff --check`，未运行测试；还需在 DeepSeek checkpoint 上对照 prompt IDs、processor 张量和图像生成结果。

### 2026-11-27：DeepSeek target 迁移接口核对

- 对照当前锁定环境中的 `mlx_lm.models.deepseek_v41` 与 `mlx_vlm.models.deepseek_v4` 源码后，确认不能把 VLM 的 embedding merge 接到官方 LM `Model` 后就完成替换。官方 LM 的 `TextModel.__call__` 接收 token IDs 与 `LayerCache`，并在内部创建 token embedding；其 `DecoderLayer`/`Attention` 接收按因果窗口生成的 `window_idx`，不接收视觉 mask 或 token IDs。官方 `Router.__call__` 也不接收 token IDs，无法按图像 sentinel 使用 VLM checkpoint 中的 `bias_vl` 做视觉专家路由。
- VLM DeepSeek forward 另外负责一次性图像 prefill 约束、图像局部双向可见性 mask、逐层 image-aware 专家路由，以及与视觉权重对应的 `ViT`、`Aligner` 和 embedding merge。MLX-LM 自带 DeepSeek checkpoint sanitizer 会丢弃这些视觉权重和 `bias_vl`；其 config 还会拒绝非空 `engram_layer_ids`。因此，本目标的下一段实现必须以 MLX-LM DeepSeek 文本 target/cache/checkpoint loader 为基础，在 MiniMLX 侧增加最小的 DeepSeek 视觉适配点（输入 embedding、窗口可见性和视觉路由），并只在模型配置确实含 Engram 时补其必要接口；不能继续继承 `MLXVLMAdapter`，也不能把视觉模型退化为文本-only。
- 此次为静态源码接口核对；无 Metal 设备、无 DeepSeek checkpoint，尚未改写或运行 DeepSeek forward。当前 DeepSeek adapter 仍由 VLM 创建 model 并执行生成，迁移未完成。接下来先核对 MLX-LM `DecoderLayer` 的各子模块可组合边界及 VLM 视觉行为所需的最小覆盖面，再实现 MiniMLX-owned adapter 对官方 target 的扩展；完成前保留现有运行路径。
- 随后将 DeepSeek V4 ViT、Aligner、逐图编码、图像特征 scatter 和 `get_input_embeddings()` 加入 `deepseek41_vision.py`，在现有模型加载后用 MiniMLX-owned 计算流程替换对应 VLM 方法，并直接复用已加载的基础 MLX 层参数数组。此切片仍借用 VLM loader 创建语言 target 及基础权重，因此不是 mlx-vlm 移除，也未实现 MLX-LM target 接管；目前只做了静态编译/差异检查，未在 checkpoint 或 Metal 上验证量化线性层兼容、图像 embedding 和输出。下一阶段仍须把 MLX-LM DeepSeek target 与图像可见性/视觉路由适配接通，再移除 VLM loader。

### 2026-11-27：DeepSeek MLX-LM target 能力边界复核

- 对照官方 DeepSeek V4.1 Flash 1017 inference config 与公开 MLX checkpoint model card，确认该 family 的完整配置不止视觉输入：配置含两层 Engram（`engram_layer_ids=[1,14]`）、Engram table 参数、3 层 next-token/DSpark predictor，以及 ViT/Aligner。MLX-LM 当前锁定 `deepseek_v41` 实现的 `ModelArgs` 在非空 `engram_layer_ids` 时明确拒绝初始化；其 sanitizer 会跳过 `vision.*`、`aligner.*`、`image_*`、`mtp.*`、`.engram.` 和 `bias_vl`。所以直接调用 `mlx_lm.load()` 会丢失该公开 checkpoint 的已配置能力，不能把它当作完成的 DeepSeek VLM 替代。
- 该证据调整 target 迁移顺序：先以实际待支持 checkpoint 的 config/权重索引为准，定义 MLX-LM 主干与 MiniMLX 扩展的权重装载边界；再实现目标 checkpoint 确实启用的 Engram、视觉路由和 DSpark/MTP 接口，并保留原内存/SSD专家加载决策。不能在未读入这些权重/配置的情况下把 DeepSeek provider 切到 MLX-LM，也不能因 VLM 代码路径缺少相应组件就声称原路径已支持它们。相关官方资料：`https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/blob/main/inference/config.json`、`https://huggingface.co/mlx-community/DeepSeek-V4.1-Flash-1017-oQ3e-mtp`；本机锁定实现证据位于 `.venv/lib/python3.13/site-packages/mlx_lm/models/deepseek_v41/{config.py,checkpoint.py}`。

### 2026-11-27：DeepSeek MLX-LM 接入点核对

- 锁定版 `mlx_lm.load()` 不公开模型类注入参数；其内部 `load_model()` 提供 `get_model_classes(config)`，而 tokenizer 可单独由 `load_tokenizer()` 创建。因此需要 MiniMLX DeepSeek loader 组合这两个 MLX-LM API，才能以 MLX-LM 的模型/权重加载流程为主干并覆盖默认 DeepSeek 类，而不是绕回 `mlx-vlm.utils.load()`。
- 仅实现 `model.embed_inputs()` 仍不够：MLX-LM `generate.stream_generate()` 会把视觉 embeddings 传入模型顶层 `__call__(..., input_embeddings=...)`，但当前 DeepSeek V4.1 `Model`/`TextModel` 均不接受该参数；其 `DecoderLayer` 和 routed `MoE` 也没有 token/image mask 参数。要让 MLX-LM 承接同一张图文请求，MiniMLX target 需要接合官方 DecoderLayer 主干，同时在 TextModel forward 入口接收 embeddings，并把 image span 信息送到 attention 可见性与 expert router。该结论限定了下一次代码切片：先实现/接通 MLX-LM DeepSeek custom-class loader 和 embedding-aware text forward，再处理 Engram 与 DSpark；仅有现成 ViT/Aligner 不构成可切换 target。
- 当前仍没有真实 DeepSeek V4.1 checkpoint 可用于加载/输出对照；上面的 API/调用签名检查是代码级证据，不等同于 Metal 推理验证。

### 2026-11-26 后续核验

本机 Qwen2.5-VL checkpoint 的图文 prompt 曾因漏读 `chat_template.json` 而走 tokenizer 纯文本模板并报错。已修正模板选择优先级，并使用真实 tokenizer/config、合成图片跑通 Torch-free 图像预处理；得到 `input_ids (1,89)`、`pixel_values (256,1176)`、grid `[[1,16,16]]`。新增模板回归测试后全量 headless suite 为 285/285。该结果不包含 Metal vision forward、图文生成/cache 对照或 SSD paging；Qwen2.5 candidate 仍不得作为已完成迁移或默认支持的证据。DeepSeek builder 当时仅 opt-in；其 sidecar module-tree key、`weight_scale_inv` alias 和缓存完整性现已修正，并于 2026-11-27 切为 MiniMLX 默认 SSD 整理路径。
随后修复 Qwen2.5 candidate 的共享媒体解析入口和 vision RoPE 标量类型错误，在本机 Metal 上用下载的 `mlx-community/Qwen2.5-VL-7B-Instruct-4bit` 比较 legacy 与 MiniMLX 路由：单图、双图（不同尺寸）请求的 prompt token ID、greedy generated token ID 和文本均完全一致，各自两次生成稳定。相关 adapter/processor 测试加入后全量 headless suite 为 287/287。此证据仅覆盖单/双图短 greedy generation；不包含视频、SSD paging、MTP/DFlash、多轮/cache、长上下文或广泛图像尺寸验收，因此候选仍 opt-in，不能据此删除通用 mlx-vlm provider。
复测命令已固化为 `tools/compare_qwen25_vision_routes.py`。在 M5 Pro/Metal 本机针对该 checkpoint 执行默认 2 repeats、24-token 上限：单图旧/新路由均输出相同“red square”答案，双图均按顺序识别红方块和蓝圆；四组的 prompt IDs、生成 IDs、文本全部相同。该短合成图结果只证明所覆盖请求路径的对照，不代表耗时优势或更广泛能力完成。

## Qwen3.5 视觉迁移：真实设备对照与 BF16 loader 修复（2026-11-26）

- 首次运行 `tools/compare_qwen35_vision_routes.py` 时发现验收脚本的 48-token 上限会让旧路线答案被截断，形成假阴性。检查真实 tokenizer template 后，确认支持 `enable_thinking=False`；比较器的普通和流式请求现显式关闭 thinking。修正后，旧 mlx-vlm 路线的 OCR、计数、是非判断、图像位置/顺序、多轮和流式用例均通过。
- 比较器随后在 MiniMLX 候选路线加载真实视觉 tower 时失败：旧 loader 把 BF16 tensor 交给 NumPy dtype 转换，得到 `TypeError: data type 'bfloat16' not understood`。模型 checkpoint header 确认视觉权重为 BF16。MiniMLX loader 现逐 tensor 读取 safetensors raw payload，BF16 先按 `uint16` 位模式构造 MLX 数组，再 view 为 `mx.bfloat16`；其他支持的 dtype 使用 NumPy buffer。读取器校验 dtype、shape 对应的字节数与 payload 边界，并在解析失败时关闭文件。
- 新增 BF16 raw payload、shape/byte-length 不匹配拒绝和无效 JSON header 时关闭文件的用例；Qwen3.5 checkpoint 聚焦测试 6 项通过，全量 headless suite 290 项通过，相关模块 `py_compile` 和 `git diff --check` 通过。
- BF16 修复后的 MLX array materialization、Metal vision forward 及 legacy/MiniMLX 端到端输出对照仍待设备验证。设备对照重跑请求未通过审批服务连接，命令没有执行；不将 headless 测试等同于设备验证。Qwen3.5 vision 保持 opt-in，mlx-vlm 依赖仍未移除。

## MLX-LM processor 路由去硬编码（2026-11-26）

- 修正一处注册层与运行时能力发现不一致：视觉 adapter 已从当前安装的 MLX-LM `PROCESSORS`、processor 模块文件和 remapping 动态推导可用 processor，但 registry 仍把 Inkling 2/Muse Spark family 写死。新增 `mlx_lm_processor_registry.py`，统一解析已安装 processor 及 model/architecture aliases；`mlx-lm-vision` task route 与 vision component route 现在均使用同一组动态身份 token。未安装的 remapping 目标不会被宣告为可用 provider，避免将别名误当成真实视觉实现。
- 当前锁定环境动态计算出的 identities 为 `inkling2`、`inkling2_loop`、`muse_spark`，与现有可用处理器相符；Qwen2.5 等未安装 processor 的映射仍不会进入 MLX-LM generic route。
- 新增 alias/module-filter、动态 registry 接线、直接 `processor_type` 匹配及缺少上游 processor 时不生成 unrestricted route 的测试；registry/adapter 聚焦测试 113 项通过，全量 headless suite 294 项通过，编译和 `git diff --check` 通过。该改动会让上游新增 processor 自动开放其真实声明的路由，不替代尚未迁移的 MiniMLX vision towers，也未移除任何 legacy provider。

## MLX-LM 替换边界核验（2026-11-26）

- 核对锁定 MLX-LM `utils.load_model(lazy=True)`：它仍遍历全部 `model*.safetensors` 并将权重传入模型；`lazy=True` 只跳过返回前的 `mx.eval(model.parameters())`，不提供按层从 SSD 换入/换出的语义。Qwen2-VL sanitizer 还会过滤 `model.visual.*`，所以不能把该加载选项当作 Qwen2.5-VL 的视觉替代实现。另检查 `mlx-vlm.utils.load_model()` 和 `moe_offload.patch_model()`：Qwen2.5-VL dense checkpoint 仍整套加载，旧 VLM SSD pager只抽取 routed MoE experts；因此 MLX-LM adapter 的低内存拒绝并未丢掉 Qwen2.5-VL 原有 SSD 能力。其默认 provider 仍整组保留，实际缺口是 video、streaming、cache 及 MTP/DFlash 请求组合还没有完整设备对照。
- 复核 Runtime 的单模型 adapter 生命周期后，确认 Qwen2.5-VL 不能按请求模态拆开默认 provider：加载时实例已绑定一个 backend，后续 image/video 请求不能仅靠 resolver 换到另一个 adapter。已撤回拆分路由尝试，保持整个 family 当前 provider 选择。扩展 `tools/compare_qwen25_vision_routes.py`，同一隔离进程对照现已覆盖时间戳视频生成和视频 streaming，以及既有单/双图和图像 streaming；脚本 `py_compile`、`--help`，Qwen2.5 route/runtime focused tests 13 项通过。实际视频/stream 对照需在有 Metal 的 Apple Silicon 机器运行；切换默认前还要覆盖同一个 adapter 下的纯文本、cache 生命周期以及 MTP/DFlash 配置行为。
- Qwen2.5 MLX-LM adapter 已接入 MiniMLX session/APC prefix cache：图像 cache semantic key 来自处理后的 pixel tensor 与 image grid，视频 key 来自 patch tensor 与 video grid；prefix hit 时 token、embedding 与 MRoPE position 一起截取对应后缀，再交给 MLX-LM `stream_generate(prompt_cache=..., prompt_progress_callback=...)`。复核上游 `mlx_lm.models.cache.make_prompt_cache()` 后，修正 MiniMLX cache snapshot helper，兼容没有模型自定义 `make_cache()` 的 Qwen2-VL text wrapper。Qwen2.5 adapter、PromptCache、MLX-LM vision stream focused tests 共 28 项通过，`py_compile` 与 `git diff --check` 通过；真实 Metal cache hit/miss 输出等价和卸载清理仍需设备验收，默认路由保持未切换。
- 继续核验单实例多请求语义时发现 Qwen2.5 MRoPE positions/cursor/delta 原来存放在共享可变字段，两个并发多模态请求会互相覆盖。现改为每个 execution context 独立的不可变 `ContextVar` state，并覆盖线程与 asyncio task 并发隔离。Qwen2.5 MRoPE/runtime、adapter、prefix cache 与通用 vision stream focused suite 共 34 项通过；编译与 diff check 通过。此处只处理 Qwen2.5 candidate 的 MRoPE 状态，不改其它 provider 或切换默认路由。
- Qwen4-Exp 的 MLX-LM + MiniMLX image/video adapter 已复用 MLX-LM stream generation 内核，并暴露 `stream_multimodal`。底层 metadata/done 事件过滤为 runtime delta 流；provider 开放 streaming。随后将该 provider 切为默认，移除实验 feature gate。19 项 Qwen4 route/MRoPE/MTP/无 mlx-vlm runtime focused tests、编译和 diff check 通过。当前会话没有 Metal device，未验证真实 Qwen4 vision/video 输出等价。
- `tools/compare_qwen4_vision_routes.py` 让旧 mlx-vlm 与 MLX-LM/MiniMLX 分进程加载，关闭 MTP/DFlash，对照单图、双图、时间戳视频生成以及图像/视频流式 token 和文本；要求 prompt token IDs 和生成 token IDs 一致，并重复运行。脚本已通过编译和 `--help`；真实 checkpoint 对照尚未执行。
- Qwen3.5 coordinator 已使用 MLX-LM 标准文本 adapter 和 MiniMLX vision backend，但多模态 dispatch 还留着 VLM baseline fallback，且存在未被使用的 VLM prompt-cache 状态。移除这些旧分支与状态，multimodal generation/streaming 现在只调用 MiniMLX backend；未加载该 backend 时明确报错。相关 Qwen3.5 vision、架构和 no-mlx-vlm runtime 测试 110 项通过；源码中已无 `mlx_vlm`/`mlx-vlm` import/name 命中。此切片清除了已迁移 family 的死 fallback，不替代 Qwen3.5 Metal 全场景验证，也不减少其它 family 的 legacy fallback。
- 在上述改动后运行整个 headless suite：`PYTHONPATH=python .venv/bin/python -m unittest discover -s Tests -p 'test_*.py'`，315 项通过。输出含 Transformers 无 PyTorch 的可选能力提示与既有 sqlite `ResourceWarning`，没有测试失败。该 suite 不含 Metal 模型执行，因此不作为视觉等价或 SSD 实机验收证据。
- Qwen3.5 MiniMLX vision backend 已直接使用 `minimlx_runtime.media.image_input`，不需要 `MLXVLMAdapter`。移除架构测试对旧 adapter 静态方法的身份绑定，改为验证媒体入口属于 MiniMLX；对应单测通过。该修正只清理迁移后的测试耦合，不代表通用 VLM fallback 已删除。
- 下一切片仍只围绕 loader 替换：为每个保留的旧 provider 找到 MLX-LM 中实际存在的模型/processor/forward 接口，并逐一记录 MiniMLX 的视觉、cache 与 SSD 接口缺口；不以通用 `lazy=True` 或新写一个未对照的模型抽象宣称迁移完成。

## 发布包依赖核验（2026-11-26，2026-11-27 更新）

- `requirements-runtime.txt` 没有直接或传递声明 `mlx-vlm`（DFlash 的 macOS runtime requirements 也不依赖它），但 `tools/package_macos.sh` 会把开发 `.venv/lib/python3.13/site-packages` 整目录复制进 app。当前开发 `.venv` 安装着 `mlx-vlm 0.7.2`，因此仅看 requirements 或 bootstrap 不能证明 DMG 不含 VLM。
- 打包脚本现只从临时 staging runtime 剔除 `mlx_vlm` 模块目录和 `mlx-vlm` distribution metadata，开发 `.venv` 本身不被修改；后续 Python 检查要求 `mlx`/`mlx_lm` 可导入且 `mlx_vlm` 模块与 distribution 均不可见。临时 fixture 验证了模块与 dist-info/egg-info 清除且 `mlx`/`mlx_lm` 文件保留，`bash -n` 和 `git diff --check` 通过。runtime registry 已不再选择 legacy provider，所以 staging 剔除不会让已注册请求静默落到 VLM。尚未在真实 Python framework 上执行完整签名/DMG 构建，也未检查最终签名 DMG 内容；发布侧验收仍未完成。

## 多模态 adapter 生命周期约束复核（2026-11-26）

- 曾尝试让 Qwen2.5-VL 的纯文本请求单独使用 MLX-LM `qwen2_vl` target；代码审查发现 `Runtime.load()` 以空文本请求确定并加载唯一 family/backend adapter，而后续 `infer()` 会按实际请求重新解析 plan，却要求解析结果仍指向已加载的同一实例。若只把 text route 改为 MLX-LM、将 image route 留给另一个 provider，模型加载后的图像请求会因实例/plan 不匹配失败。
- 已撤回该不完整的单模态路由改动，保留现行 Qwen2.5 provider 选择。后续迁移必须以整个已承诺的请求模态集为单位：同一 adapter 提供 text/image/video，或先实现并验证 Runtime 的安全 provider 切换及模型复用语义；单测只验证 resolver 选路不够。
- 回归测试复核：Qwen2.5/registry/DeepSeek text 路由聚焦 115 项通过，全量 headless suite 294 项通过，`git diff --check` 通过。该尝试未改变产品路由。


- 2026-11-26：将 Qwen3.5 IMAGE/VIDEO 默认 provider 切换到 `qwen35-minimlx-vision`；删除专用 `qwen35-vlm` registry route 与 `Qwen35Adapter._load_vlm_backend()` 中的 `MLXVLMAdapter` 加载链。TEXT provider 优先级高于视觉 provider，避免视觉路由抢占纯文本请求及其 DFlash；媒体 route 保持 MTP、拒绝 DFlash。相关路由、SSD loader、runtime dispatch 与架构回归 117 项通过；全量 headless suite 304 项通过。代码路径已切换，但此环境没有 Metal，必须在 Apple Silicon 对真实视觉 checkpoint 做生成/cache 对照后才能把该阶段记为验收完成。

- 2026-11-26：DMG 打包预检已与 `requirements-runtime.txt` 和 Runtime 的可选依赖语义对齐：不再强制检查 `mlx_vlm`，仍校验核心 `mlx`/`mlx_lm` 模块。`bash -n tools/package_macos.sh` 通过；本轮未执行签名 DMG 构建，也未验证剩余旧 provider 所需的包是否随构建环境提供，因此这只移除了打包前置条件中的错误硬依赖，不代表发布包能力矩阵已验收。
- 2026-11-26：Qwen3.5 的纯 MiniMLX/MLX-LM 视觉 backend 从误导性的 `adapters/qwen35_vlm.py` 改名为 `adapters/qwen35_vision_backend.py`，并更新 Qwen3.5/Qwen4 adapters、路由测试与支持矩阵。删除后的模块不再包含 `mlx_vlm` import 或旧 VLM preprocessing fallback。路由、视频 processor、Qwen4 vision 与 architecture focused tests 124 项通过；该重命名和 headless tests 不代替 Metal 输出/cache 对照。
- 2026-11-26：本机 `Qwen3.8-27B-4bit` 的配置声明 `qwen3_5 / Qwen3_5ForConditionalGeneration`；其 Qwen3.5 MiniMLX vision-tower schema 与本机 333 个 safetensors tensors 完全匹配，Torch-free Qwen3.5 image processor 使用真实 tokenizer/config 产出 `pixel_values=(256,1536)` 与 `image_grid_thw=[[1,16,16]]`。此前仅因 repo 名包含 `Qwen3.8` 被 registry 排除，导致 text 用 MLX-LM、image/video 落回通用 mlx-vlm。现移除 Qwen3.5 target/vision/component 与 DFlash draft registrations 上这项宽泛排除，使 27B text/image/video 统一走 MLX-LM + MiniMLX；Flash Next 的 `qwen4_exp` 不匹配这些 family registrations，仍走既有 Qwen4 MLX-LM route。新增 resolver 回归覆盖 27B 的三种模态及 MTP/DFlash 独立 text 路径；127 项聚焦测试通过。进一步修正 Qwen35 route comparator：此前它通过已失效的环境变量切换路线，实际两次都实例化 Qwen35 adapter；现在分别显式装载 `MLXVLMAdapter` 与 `Qwen35Adapter`，覆盖图像、时间戳视频和 streaming，并对比 prompt/generated token IDs。工具编译、`--help` 和相关聚焦测试通过。仍缺 27B Metal 视觉/视频/MTP 输出与 cache 对照，故当前切换尚待设备验收。
- 2026-11-26：继续处理此前审计中唯一确认会默认进入通用 mlx-vlm 的本地模型 `gemma-4-12B-it-4bit`。MLX-LM 的 Gemma4 target 没有接收媒体的 guard；MiniMLX Gemma4 candidate 现在允许同一 target 处理纯文本和视觉请求，并补上请求语义摘要所需的 `hashlib` 导入。增加纯文本 prepare 回归测试。新增 `tools/compare_gemma4_vision_routes.py`，在隔离子进程显式对比 legacy `MLXVLMAdapter` 与 MiniMLX/MLX-LM adapter，覆盖确定性图片集、图像流式、合成时间戳视频和视频流式，并记录正确性、稳定性与阶段耗时。Gemma4 candidate 仍保持 opt-in，未在没有 Metal 的环境中切换默认 provider；`Tests.test_gemma4_unified_processor` 7 项通过，脚本编译、`--help` 与 `git diff --check` 通过。需在已下载 checkpoint 的 Apple Silicon 机器运行脚本，完成真实模型对照后再决定是否切换。
- 使用本机真实 Gemma4 checkpoint 的 config/processor/tokenizer 配置做 CPU 输入合同检查：纯文本无媒体张量、单图展开 256 个视觉 token 且产生 `(1,280,6912)` patch 与 `(1,280,2)` position IDs；2 帧视频产生 `(2,70,6912)` patch 与 `(2,70,2)` position IDs，prompt 包含 128 个视频 patch marker。checkpoint index 也确认自定义模型预期的 `vision_embedder.*`（11 tensors）和 `embed_vision.*`（3 tensors）键存在。该项只验证实际配置、权重命名和预处理结构，不验证 MLX 模块装载、量化层替换、Metal forward 或输出等价；仍需运行新旧 provider 对照。
- 新旧 Gemma4 视频对照入口使用 timestamped file-URI frames；真实调用 MiniMLX media normalization 时发现文件 URI 返回路径，旧代码误将其当作 PIL image，且尺寸补齐误调用 `Image.new`。已修复两处，共享 `video_input` 现在打开文件 URI frame、转 RGB 并正确 letterbox。新增 `Tests.test_media` 文件 URI/不同宽度双帧回归，与 Gemma4 focused suite 共 8 项通过；相关文件编译、对照脚本 `--help` 与 diff check 通过。该基础合同修复让本机视频对照脚本不再在 processor 之前失败；实际推理仍需 Metal 验收。
- 再用本机 checkpoint 的 Transformers tokenizer 做离线真实模板检查：MLX-LM loader 所用 Gemma tokenizer 的 image/video content template 分别产出一个 `<|image|>` / `<|video|>` 占位符，ID 分别为 258880 / 258884；MiniMLX Gemma processor 再将这些占位符扩为 patch token span。真实 tokenizer 模板与输入 processor 的 placeholder contract 对齐。此检查不触发权重加载或模型 forward。
- 按本机所有已安装 checkpoint 的实际 `describe_model()` 与 `CapabilityResolver` 重新跑请求路由：发现 Qwen4-Exp provider 虽实现并默认用于图像/视频，但只声明 `IMAGE/VIDEO`，真实请求 `TEXT + IMAGE` 或首个 text-only load 会选择通用 VLM fallback。现将 Qwen4-Exp 的 MLX-LM provider 声明为同实例支持 `TEXT/IMAGE/VIDEO`，并用包含自然语言文本的图像、视频请求及 text-only load 三项 resolver 回归覆盖；Qwen4 focused suite 13 项通过。修正后，本机所有已安装视觉 checkpoint 的图文请求中，只剩 Gemma4 命中 `mlx-vlm-generation`；Qwen4 的 resolver/static 路由已归入 MLX-LM，但真实 Metal 推理验收仍未完成。同步移除 Qwen4 adapter 文档中与现行默认路由不符的“opt-in”说法。
- 将本机最后一个默认命中通用 fallback 的模型 Gemma4 unified 切到 MLX-LM/MiniMLX 默认 provider；移除 `MINIMLX_GEMMA4_MLX_LM_VISION` feature gate。测试断言有 MLX-LM 时默认选择新 provider，只有 MLX-LM 缺失时才使用 legacy fallback。仅修改本机 Gemma4 路由，不移除尚供其它支持家族使用的通用 fallback。设备级 Gemma4 对照仍待真实 Metal 执行。
- 2026-11-27：使用本机 Gemma4 checkpoint 的配置，将 MiniMLX Gemma4 Unified 图像/视频预处理与 mlx-vlm 0.7.2 对应参考 processor 做 CPU 张量对照。4 种输入尺寸/长宽比下，图片 `pixel_values`、`image_position_ids` 完全相同；3 帧视频的 `pixel_values_videos`、`video_position_ids` 完全相同。视频 reference 按实际默认 70 soft tokens/frame 初始化。Gemma4 processor 与 no-VLM runtime focused tests 共 8 项通过。当前沙箱没有 Metal device，故尚未验证 MLX-LM target strict load、真实 embedding/logits、图像/视频生成或流式输出；不把 processor parity 宣称为完整 provider parity。
- 2026-11-27：复核 Qwen3.8-27B 时间戳视频对照时发现两路 prompt 的视频 patch marker 数不同。MiniMLX 仅读取嵌套 `size.shortest_edge/longest_edge`，漏掉 `processor_config.video_processor` 使用的顶层 `min_pixels/max_pixels`；默认下限会把原本 128×128 的帧放大。已按嵌套 size → 顶层字段 → 通用默认值的顺序修正，并新增配置回归断言 4 帧输入保持 `video_grid_thw=[[2,8,8]]`、128 patch rows。随后取得 Metal 设备权限并重跑 `tools/compare_qwen35_vision_routes.py --repeat 2`：8 个图像/视频用例共 16 次对照均通过，两路 prompt IDs、generated IDs 和 normalized text 全部一致；两条 route 各自 16 次运行稳定且无失败。修复后的真实视频输出 parity 已确认。
- 2026-11-27：使用本机 `mlx-community/Qwen3.5-35B-A3B-4bit` 真实 checkpoint 运行同一 legacy VLM vs MLX-LM/MiniMLX comparator，`--repeat 2`。单图、双图、多轮图像、计数、否定判断、OCR、数据 URI 和时间戳视频 8 个用例共 16 次对照均通过；16/16 的 prompt IDs、generated IDs、normalized text 完全一致，两条 route 均无失败且重复稳定。此项覆盖 35B MoE checkpoint 的实际图像/视频 forward，不覆盖 MTP、cache、多轮会话 cache 或 SSD paging。

### 2026-11-27：通用多模态缓存管理器迁出

- 通用 legacy adapter 的会话 prompt-cache 状态不再依赖 `mlx_vlm.generate.PromptCacheState`，改用 MiniMLX-owned `SessionPromptCacheState`；普通和流式调用共享同一实现。
- 跨 session APC 不再调用 `mlx_vlm.apc.from_env()` 或传入 `apc_manager`，改为 MiniMLX `PrefixCache`，按模型和处理后媒体内容生成语义 key；无法安全摘要媒体 payload 时隔离该请求，避免错误复用 KV。旧环境变量保留兼容，新变量为 `MINIMLX_ENABLE_PREFIX_APC` 与 `MINIMLX_PREFIX_APC_MEMORY_GB`。
- `py_compile` 与 `git diff --check` 通过；按本轮工作约束未运行测试。此切片只迁出缓存管理和 cache-state helper；`mlx_vlm.utils.load()`、`mlx_vlm.generate`、processor、target forward 仍在使用，因此不构成 MLX-LM target/loader/generation 替换，也不能据此移除 `mlx-vlm`。下一步继续处理这些核心调用，并保持已有模型、SSD paging 与 MTP/DFlash 能力。

### 2026-11-27：Runtime 与 registry 移除旧 VLM provider 路由

- `Runtime` 不再探测 `mlx-vlm` distribution，也不再创建 `MLXVLMAdapter`/`DeepSeek41Adapter`，或注册其 backend、component loader、task executor、provider factory。Runtime 环境版本列表不再把 `mlx-vlm` 当作推理 backend。Registry 同时删除通用 VLM catch-all、DeepSeek VLM route、VLM component declarations 与按包安装状态筛选 provider 的逻辑。
- 依据 `Model_Support_Matrix.md`，当前记录的视觉家族均已有专用 MLX-LM/MiniMLX provider；没有匹配 processor/provider 的架构现在明确返回 unsupported，不再因开发机偶然装有 `mlx-vlm` 而改变正常模型选择。旧 adapter 和新旧对照脚本暂留作迁移参考，不属于 Runtime 或 registry 路由。
- DeepSeek V4.1 的视觉/Engram/DSpark 迁移仍未完成；移除它的 provider 路由不等于功能已迁移，也不构成对该家族的支持声明。需继续核实它是否属于当前承诺范围，并在完成 MLX-LM target/loader 与 MiniMLX 扩展后再恢复该能力。`mlx-vlm` 源码引用、旧对照 harness、依赖清理与签名包核验仍未完成。Runtime/registry 与相关既有路由用例仅作静态编译，`git diff --check` 通过；未运行测试。

### 2026-11-27：旧 VLM adapter 移出 runtime 包

- 将 `MLXVLMAdapter` 与尚未迁移完的 DeepSeek legacy adapter 移到 `tools/legacy_vlm_adapter.py`、`tools/legacy_deepseek_adapter.py`；对照工具和相关契约用例改从 `tools` 引用。`minimlx_runtime.adapters` 不再导出这两个 adapter，`python/minimlx_runtime/adapters/` 中也不再包含它们的模块。
- 这一步把仅用于 legacy 对照/迁移研究的 `mlx_vlm` loader、processor 和 generation imports 移出 MiniMLX runtime package；runtime/registry 没有这些模块的 import 路径。工具仍需要开发环境可选安装 `mlx-vlm` 才能执行新旧对照。
- 相关工具、adapter 与已有契约文件通过 `py_compile`，`git diff --check` 通过；没有运行测试或 Metal 推理。通用 VLM adapter 本身仍被保留在 `tools` 作为 baseline，因此还未完成去除整个仓库中的 mlx-vlm 使用；DeepSeek MLX-LM target、视觉/Engram/DSpark 与分页接入仍是未完成迁移项。

### 2026-11-27：MLX-LM 路由与 MTP/SSD 回归复核

- 按迁移目标复跑 `test_runtime_without_mlx_vlm`、MLX-LM processor/vision registry、Qwen4-VL、Qwen3.5 vision、Qwen2.5-VL、Gemma4 unified processor 和 provider architecture suites：158 项通过。Qwen3.8 discovery 单独进程复跑：5 项通过。测试验证无 `mlx-vlm` 时运行时仍可启动，已迁移模型路由继续命中 MLX-LM/MiniMLX provider。
- 随后单独复跑通用 MLX-LM text route（2 项）、MLX-LM vision streaming（8 项）、optional provider（3 项）与 no-VLM Runtime（2 项），均通过；合计 13 项补充用例确认 text/vision provider 和 runtime 无强制 VLM import。
- 锁定版 MLX-LM 的通用 `speculative_generate_step` 接受自回归 draft 模型，但 Qwen4 MTP draft 需要 target hidden handoff，不能直接作为该 API 的 `draft_model`。因此非贪心 MTP 暂不具备可复用的上游实现；`test_qwen4_mtp_runtime` 现有 7 项覆盖贪心接受逻辑、参数检查，以及普通/流式 API 不再静默降级。
- 为确认移除旧 VLM provider 没有把加速/分页选择串扰，分别进程运行 Qwen4 embedded MTP（2 项）、Qwen4 MTP runtime（3 项）、offload planning（12 项）、Qwen3.5 SSD（7 项）及 DeepSeek text route（9 项），均通过。它们覆盖 MTP drafter 选择以及普通加载/SSD 分页预算决策边界；不代表本沙箱完成了 Metal 端到端推理。
- `test_deepseek41_paging` 的纯 checkpoint discovery/builder 用例通过；其 high-memory adapter 用例进入已移出 runtime 的 `tools/legacy_deepseek_adapter.py`，随后导入 `mlx.core` 并因当前执行环境无 Metal device 报错。该错误属于旧 VLM 基线测试的硬件依赖，不是当前 MLX-LM 运行时测试通过的证据；需要在可用 Apple Silicon/Metal 环境复验 legacy 对照，且 DeepSeek 多模态迁移仍未完成。
- 对 `python/minimlx_runtime` 的导入扫描未发现可执行的 `mlx_vlm` 导入；剩余命中是迁移说明/来源注释。`requirements-runtime.txt` 不再声明 `mlx-vlm`，DMG 打包脚本保留拒绝把开发环境残留 VLM package 复制进产物的 guard。`compileall` 与 `git diff --check` 通过。
- 当前状态仍是“运行时路由已切至 MLX-LM/MiniMLX，旧实现已移入工具目录”，并非整个仓库和发布流程已彻底去除 `mlx-vlm`。下一步只继续检查已承诺模型中尚未获得 MLX-LM/MiniMLX 等价实现的调用链，并在可用 Metal 设备完成真实权重、文本/视觉输出、cache 与 MTP/DFlash 组合验收；不得以移除旧 provider 的方式掩盖能力缺口。

### 2026-11-27：真实 Metal 对照发现并修复 Gemma4 embedding 缩放

- 使用已下载的 Qwen3.5-9B 权重运行 legacy mlx-vlm 与 MLX-LM/MiniMLX 对照：8 个图像/视频 generation 用例的 prompt IDs、generated IDs 均逐例一致；图像 OCR 流式和视频流式用例通过。该轮只运行 1 次重复，不据此作性能结论。
- Gemma4 真实模型首轮暴露视觉输出退化。对同一图像输入逐项比对后，processor 输出、最终 prompt token IDs、300×3840 输入 embedding 完全一致；纯文本最后位置 logits 完全一致，48 层视觉 attention mask 也与旧实现完全一致。根因是 MLX-LM Gemma4TextModel 在 forward 内对 `input_embeddings` 乘 `embed_scale`，MiniMLX 的 Gemma4 `embed_inputs()` 又预先缩放了一次。现改为按 MLX-LM API 提供未缩放 embeddings，并将投影视觉特征除以该 scale，使 forward 只缩放一次。
- 修复后 Gemma4 对照扩展为 8 组生成：prompt IDs、generated IDs 与归一化输出逐例一致；包括双图、时间戳视频。视频和 OCR 的两组 streaming 文本也一致。颜色 gold probe 两条路径都回答 pink、共同未命中 gold needle；这属于共同结果，不算 route parity 失败，也不宣称该 gold probe 通过。
- 复跑对照期间另修复 legacy 视频夹具：Gemma4 processor 要求 TCHW；MiniMLX 媒体归一化给出 HWC，因此只在 legacy baseline 边界转置。两条视频路径统一传 `enable_thinking=False`，消除 tokenizer 默认插入而 legacy 模板未插入的 3 个 system/thinking token。完整结果日志：`/private/tmp/minimlx-gemma4-final-route-4.log`。
- Gemma4 视觉块需要在同一次 prefill 中构造双向 mask；MLX-LM `stream_generate` 会按 `prefill_step_size` 切分输入。Gemma4 adapter 现在将本次未缓存 prompt 的 prefill step 至少提升到该 prompt 长度，并新增测试防止视觉 token 块被拆分。
- 当时全量单元测试 357 项通过；相关 MLX-LM vision stream/Gemma4 processor 15 项通过，`git diff --check` 通过。后续增加 Qwen3.8 视频配置回归后，当前全量 suite 为 358 项；Gemma4 设备对照已完成，Qwen3.8-27B 与 Qwen3.5-35B route 对照也已完成两轮。

### 2026-11-27：修复 MLX-LM MoE 专家分页导入路径

- 低内存 SSD 分页 dry run 暴露 `moe_expert_offload.py` 仍从不存在的 `mlx_lm.models.switch_layers` 导入 `SwitchGLU` 和 route sorting helpers，导致 MLX-LM 0.32.3.dev28 环境无法导入专家分页实现。
- 已按锁定版 MLX-LM 的实际源码改为从 `mlx_lm.layers.moe` 导入；该模块定义的 `SwitchGLU` 与 `_gather_sort` / `_scatter_unsort` 正是当前分页实现所需的官方接口。没有改模型选择或分页策略。
- 验证：MLX-LM 专家分页模块在已安装 runtime 中成功导入；Qwen3.5 SSD 测试 7 项通过；本机 Qwen3.5-35B checkpoint 的 12 GB planner 返回 `use_offload=True`、resident fraction `0.6934`、预计峰值约 `18.50 GB`。随后在 Apple Silicon 上完成真实 12-token 推理，确认 40 个 MoE 层启用分页，统计到 3,013 次 cache hit、2,729 次 miss、约 4.83 GB expert fetch；输出为“ A compiler translates source code written by”。当前全量 headless suite 358 项通过，`git diff --check` 通过。此结果验证 Qwen3.5-35B 的普通 MLX-LM target + MiniMLX SSD 专家分页；不代表 MTP/DFlash 与分页同时启用的组合已验证。

### 2026-11-27：Flash Next MTP+SSD 实机验收暴露的后续接线问题

- 使用本机 `.minimlx-ssd` checkpoint 启动 Qwen4 Flash Next 的短 MTP+SSD 验收时，先后发现并修正：选择性加载 resident BF16 tensors 不能用 NumPy safetensors backend；PLE checkpoint 行数据比 MLX-LM 从 config 重建的 head 长度多 90 个尾部 padding rows；MLX-LM Qwen4 `ModelArgs` 将专家数放在 `text` 子配置；`swiglu` 位于 `mlx_lm.layers.common`；MTP drafter checkpoint 的 `block_inject_weight` 需按 MLX-LM 官方 sanitizer 合并进 `input_mix_weight_down`。
- 新增不依赖 Metal 的权重合并、PLE 尾部 padding 和 safetensors BF16 选择性读取合同用例。PLE paging 4 项、Qwen38 executor 2 项、Qwen4 embedded MTP 3 项、Qwen4 MTP runtime 10 项、Qwen3.5 SSD 7 项通过；全量 headless suite 363 项通过，编译与 `git diff --check` 通过。Production Runtime 的可执行 import/registry 扫描未发现 mlx-vlm 路径，`requirements-runtime.txt` 也无该依赖。
- 同一 Metal 实机命令尚未得到修复后的最终结果：自动审批服务在启动重跑前因连接中断拒绝执行，并明确要求不得绕过审批。故 Qwen4 Flash Next 的完整加载、MTP 输出一致性及 SSD 读写统计仍未验收；需审批服务恢复后复跑。这里不把代码层合同或之前加载到 drafter 前的进度记作实机通过。

### 2026-11-27：Flash Next MTP+SSD 实机复验

- 对照 MLX-LM 风格的 MiniMLX MTP drafter 接口，确认 `_forward_tokens()` 返回 `(logits_hidden, pre_hc_hidden)`；分块 prompt primer 错把 tuple 当作单张量，并且没有把 `pre_hc_hidden` 设为下一轮 seed。现按 drafter 原有 `prefill_from_target_hidden()` 合同拆分两者：LM head 使用 `logits_hidden`，后续 MTP step 使用 `pre_hc_hidden`；异步求值也分别 materialize 两张量。
- 新增 primer 回归用例；MTP prompt primer、Qwen4 MTP runtime、SSD offload、Qwen3.8 executor 与验证脚本相关用例共 31 项通过。
- 在本机 `.minimlx-ssd` Flash Next checkpoint 上完成 Metal 端到端运行：`--context 512 --tokens 16 --step 128 --mtp-first`。普通解码与 MTP 的 16 个 greedy token 完全一致，未发现首个差异；MTP/SSD 路径成功加载并完成生成，峰值 MLX 内存约 5.36 GiB。此短跑报告 drafted=15、accepted=0；随后对同 prompt 的 mlx-vlm 参考实现也观察到首枚候选不匹配、接受数为 0，因此没有证据表明迁移降低了该样本的接受率。该证据确认路径可执行及目标输出正确，不证明此 prompt 有加速收益。
- 对同一个 512-token prompt 做等价性诊断时，单次整段 `prefill_from_target_hidden()` 给出的 MiniMLX 候选为 `[8044, 3632, 43]`，而 mlx-vlm 参考为 `[8044, 3632, 24193]`。随后改用 MiniMLX 实际的 128-token 分块 `MTPPromptPrimer`（与生产运行路径一致）重测，候选变为 `[8044, 3632, 24193]`，与参考逐 token 一致。该差异来自诊断时误用了整段 prefill 路径；生产分块路径的候选等价性已确认。此 prompt 首个目标 token 仍不接受首枚 draft，故两条路径均为 0 接受；不据此声称有加速收益。
- 迁移边界复查：`python/minimlx_runtime` 未发现可执行 `mlx_vlm` import；`requirements-runtime.txt` 不含该依赖；macOS 打包脚本会从 staging 副本移除开发环境遗留模块与 distribution metadata，并断言 MLX/MLX-LM 存在、mlx-vlm 不可见。工具目录保留的 legacy adapter/route comparators 是对照基线，不进入 Runtime 或 DMG。当前工作区源代码可编译且 `git diff --check` 通过；新的签名 DMG 仍受系统 `hdiutil`“设备未配置”阻挡，不能以之前的 ad-hoc 测试镜像代替本轮源码的最终发布物验收。

### 2026-11-27：Inkling 2 Mini 无 VLM Runtime 实机 smoke

- 使用本机 `mlx-community/Inkling-2-Mini-4bit` checkpoint 经 `Runtime.load()` 加载，实际 adapter 为 `MLXLMVisionAdapter`，model type 为 `inkling2_loop`；短文本请求生成 12 个 token，解码结果为 `A. Good morning! How can I help you?`。
- 使用 `Benchmarks/fixtures/swift-t-banner.png` 经完整 `Runtime.infer()` 发起图像问答。MLX-LM processor 和 vision embeddings 成功执行；160-token 输出到达 Inkling 的 `<|content_text|>` 区段，MiniMLX 返回可见回答：`A gradient banner titled “Swift Transformers” with a laughing emoji sticker and an orange app icon featuring a white bird-like logo.`
- 48-token 的短上限会在 `<|content_thinking|>` 区段内截断，按 Inkling 的协议该区段不作为用户回答返回，因此 `payload.text` 为空；将本次诊断的上限提高到 160 后正常到达 `<|content_text|>`，无需修改模型适配或过滤逻辑。
- 文本与图像请求均在同一进程检查 `sys.modules`，没有 `mlx_vlm` 或其子模块。该实机 smoke 覆盖 Inkling 的 MLX-LM target、真实图像 processor/vision embeddings 与非空可见回答，不替代与旧 provider 的 token/cache 等价性对照，也不作性能结论。

### 2026-11-27：Qwen4-Exp 真实视觉路径的迁移缺陷

- 使用本机 Flash Next checkpoint 经 `Runtime.load()` 确认视觉请求实际选择 `Qwen4VLAdapter`，文本 target 走 MiniMLX SSD 专家分页，进程没有导入 `mlx_vlm`。首轮请求暴露共享 Qwen3.5 vision backend 所需的 `_mtp_enabled` 状态未在 Qwen4 adapter 暴露；补上基于已加载 MTP drafter 的属性。随后发现 MTP hook 在视觉位置 wrapper 安装前捕获旧 target；改为每次 forward 从 `model.model` 读取当前 MLX-LM target，使图像 `input_embeddings` 交给位置感知 forward。
- 真实 Flash Next config 的 QSA indexer head_dim 为 128，但锁定版 MLX-LM 按模型 head_dim 256 计算 rotary width；MiniMLX 原先误按 indexer head_dim 得到 32，和 `[11,11,10]` MRoPE sections 不匹配。已改为与 MLX-LM 一致的 rotary width 64。真实 prefill 随后暴露 `argpartition` 返回 uint32 indices、而 mask 用 `-1` sentinel 的溢出；现在先转成 int32。Qwen4 MRoPE、Qwen4 vision route 聚焦 18 项通过，另一次包含无 VLM Runtime/MLX-LM vision stream 的 29 项通过。
- 非 MTP SSD 图像路径使用原始大图到达生成，但 8-token 短截断结果为 `wwwPPPPP`，不能作为回答正确的证据。内嵌 MTP 路径使用同一图的 448×162 缩放图完成 48-token 生成，运行进程未导入 `mlx_vlm`，但输出重复 `vX`，也不能作为正确性通过。必须用相同 checkpoint、相同图像与相同提示对比普通解码和 MTP 的 token 序列，定位是否为 MTP embedding/cache handoff、Qwen4 视觉 target，或该低精度/SSD样本自身的输出；在完成对照前不宣称 Qwen4 视觉迁移通过。
- 非 MTP SSD 图像路径使用原始大图到达生成，但 8-token 短截断结果为 `wwwPPPPP`，不能作为回答正确的证据。此前另一次内嵌 MTP 请求使用同图的 448×162 缩放图完成 48-token 生成，输出重复 `vX`，尚未与普通解码比较。

### 2026-11-27：Qwen4-Exp 新旧视觉对照继续定位

- 发现 Flash Next 的 managed SSD 副本同时带有 `offload_index.json` 和旧 VLM 格式的 `experts/layer_*.safetensors`。旧 VLM 的 `model.safetensors.index.json` 仍指向原始分片名，因此不能直接加载副本；用临时索引把 3,389 个 resident tensors 映射到 8 个 resident 分片后，旧 `mlx-vlm` 成功完成单图、双图、视频及两种 streaming 请求。临时目录只包含符号链接和新索引，没有复制或改写模型权重。
- 同一 224×224 红方块图像、提示和 checkpoint 下，新 MLX-LM 路径起初比旧路由多出一段 Qwen chat-template 默认 `xhigh` system 提示。锁定版旧 `mlx-vlm.prompt_utils` 会在 template 支持时默认传 `enable_thinking=False`；MiniMLX 图像/视频模板现采用同一默认，同时保留显式请求覆盖。修复后新旧 prompt token IDs 对齐。
- prompt 对齐后，旧路由正确描述红色方块；MiniMLX/MLX-LM 仍生成重复 `_coordinates` 等无效视觉回答，普通解码与 embedded MTP 均复现，故问题不归因于 MTP。视觉 tower/processor 特征或位置注入仍有实质性 parity 缺口，Qwen4-Exp 视觉尚不能验收。
- MTP-enabled 视觉 streaming 另暴露 SSD pager 在后台线程将 router indices 转 NumPy 时缺少 `Stream(gpu, 0)`。已尝试在 adapter 和 pager 边界显式切换 stream，但设备复验仍同样失败，相关试验改动已撤回；不得据此声称已修复。普通解码 streaming 成功。下一步只针对这两个已证实的 MLX-LM 替换缺口：先比对旧/新 processor patch、image-grid 与 vision-tower 输出，再修复 MTP streaming 线程中的 pager 路由索引同步；之后重跑同一对照。

### 2026-11-27：Qwen4 SSD 前向差异根因定位与权重修复

- 按用户提醒，常规完整行为回归优先使用本机 Qwen3.5-9B；Qwen4 Flash Next 213 GB checkpoint 只用于必要的 SSD 阶段诊断。Qwen3.5-9B 旧/新视觉路由此前已重复运行两轮，单图、双图、视频用例均产生稳定、非空结果；视频语义目前只检查非空，不当作严格答案正确性证明。
- Qwen4 同图阶段对照先确认 prompt IDs、vision tower features、文本/图像 embeddings、MRoPE positions 与 deltas 一致，但 prefill logits 余弦仅 `0.042`。逐层/组件捕获将首个明显差异定位到第一层 hyper-connection norm：MLX-LM 的 checkpoint sanitizer 仅通过 PLE n-gram shard key 识别旧式 `language_model.*` checkpoint 的 centered norm；MiniMLX SSD loader 为避免加载巨大 PLE table，先过滤这些 shard，导致该识别信号消失，分页路径漏掉 Qwen4 norm 的 `1+w` 转换。内存足够的普通 `mlx_lm.load()` 保留完整权重字典，不走此分页过滤分支。
- 在 `qwen38_executor.py` 中增加窄范围补偿：只对 Qwen4、managed PLE paging、旧式 `language_model.*` key 且上游 sanitizer 确实不会 fold 的组合，在 sanitizer 后对官方列出的 norm 权重执行 `+1`。如果上游已经会 fold、普通加载或非 Qwen4 模型，则不补做，避免双重转换。新增测试覆盖这些条件及权重映射。
- 修复后重跑 Qwen4 临时 SSD 视图的同一单图阶段对照：norm 权重与旧路径的 `1+w` 语义差异最大约 `0.0156`（BF16 rounding）；前三层输出 cosine 为 `0.99993`、`0.99984`、`0.99979`，prefill logits cosine 从 `0.042` 提升到 `0.970`。这证明根因修复显著恢复前向接近度，但尚未证明 greedy token/输出完全一致。
- 213 GB checkpoint 的全场景多模态 generation 对照运行约 7 分钟未完成，已停止；不能把它记录为通过。`Tests.test_qwen38_executor` 与 `Tests.test_qwen35_vision_route` 共 18 项通过，覆盖分页 norm-fold gate/转换、已迁移 Qwen3.5 route contracts；仍需在可接受的资源预算下对 Qwen4 做短 token argmax/generation 复核。其他 mlx-vlm 移除阶段与正式签名 DMG 验收仍未完成。
- 再次尝试读取旧 VLM image processor 以比较原始 patch tensors 时，自动审批服务因 stream disconnect 拒绝执行；该检查未运行。保留后续验证项，不以当前 token 或输出差异推断具体视觉数学错误。
- 随后使用同一已加载 checkpoint、同一 448×162 图片、同一提示与 16-token 预算，先暂时关闭 drafter 运行普通 MLX-LM 解码，再恢复内嵌 drafter 运行 MTP。普通/MTP 两组 `generated_tokens` 均为 `[89648] * 16`，逐 token 一致；两者文本分别为 `vX vX ...` / ` vX vX ...`，显示差异仅为 detokenizer 首段空格。两个请求进程均未导入 `mlx_vlm`。这证明该输入上的 MLX-LM target 与 MiniMLX MTP 一致，不证明其视觉答案正确，也不替代与旧 VLM 路径比较。
- 自动审批 review 在上一轮对照启动时曾断开，未执行；本轮通过原审批流程完成了同 target 对照。两次真实推理的 SSD prefill/解码会占用较多统一内存；后续若需扩展对照，继续使用缩小图像和短生成预算，并在设备内存压力允许时进行。

### 2026-11-27：小模型视频回归复核

- 按用户反馈停止使用 213 GB Flash Next 做完整行为回归，改用本机 Qwen3.5-9B。单轮 8 个图像/视频场景中，7 个场景的 prompt IDs、generated IDs 和归一化文本一致；唯一差异为合成时间戳视频。随后给对照脚本增加 `--case`，只重跑该视频场景两次，避免每次排查都执行整套场景。
- 两次聚焦复测中，旧/新路径 prompt IDs 完全相同；每条路径自身输出稳定，但旧路由生成 “additional elements”，MLX-LM/MiniMLX 路由生成 “variations”，因此各有一个 generated token 不同。两边都把红蓝交替视频回答成静止红色，均未通过视频时序语义检查；现有视频用例仅检查非空文本，不足以证明视频理解正确。不得把这条场景记为 strict parity 或能力通过。
- 对同一 4 帧输入直接调用锁定 mlx-vlm 0.7.2 的 `Qwen3VLVideoProcessor` 与 MiniMLX `patchify_video_frames()` 做 CPU 张量对照，两边 grid 均为 `[[2,8,8]]`，patch shape 均为 `(128,1536)`，patch arrays 逐元素完全相同（max/mean abs diff 均为 0）。这排除了该样例的 resize、normalization、temporal grouping 和 patch flattening 差异；尚未比较 vision tower activations 或 decode logits，故不能把单 token 分歧归因于特定数值层。
- 当前证据确认 prompt IDs 与 video patch tensors 一致；尚未比较 vision tower features 或 prefill/decode logits，不能判断该 token 分歧是否来自 target logits 的近似平局。若该模型视觉 parity 仍需继续，下一项是单个 9B 小视频的 vision-stage/logit 对照；不重跑大 checkpoint，也不以非空回答作为正确性证据。
- 对照工具 `py_compile` 通过；小模型完整单轮对照与单场景双轮对照均由有 Metal 访问的进程完成。随后已补齐阶段诊断：两路 video patch tensors 完全相同，vision tower outputs 完全相同，MRoPE positions/delta 完全相同；同一 prompt embeddings 也相同。差异出现在 target prefill：末位 logits cosine 约 `0.999235`、argmax 相同，但少数位置 argmax 不同；逐层 trace 首个可见偏差出现在第 2 个 Gated DeltaNet 层，随后逐层累积。锁定源码显示旧 VLM 将 `1e-6` 直接作为 `mx.fast.rms_norm` 的 epsilon，而 MLX-LM 将参考 L2 epsilon 按 `head_dim^-1` 换算为 RMS epsilon（`eps * inv_scale**2`）。这能解释旧/新 target 在 GDN 之后出现轻微数值偏差，但目前没有证据表明它单独导致了生成 token 差异；两路都没有识别红蓝交替时序，因此该用例不构成严格视频能力验收。
- 后续确认 MiniMLX 的 opt-in 单 token 融合 Q/K norm 也沿用了旧 VLM 的未换算 epsilon，与 MLX-LM recurrent helper 不一致。已将融合 Metal kernel、其 fallback 及诊断 kernel 统一改为 `rms_eps = 1e-6 / head_dim`，并把 `tools/verify_gdn_qk_norm_fusion.py` 的基准改为锁定 MLX-LM 合同。Metal 合成输入下 BF16 与 FP16 各 4 个连续 state steps 均通过：融合输出、recurrent state、归一化 Q/K 对照误差均为 0。此项修复确保 MiniMLX 可选 decode fusion 不偏离 MLX-LM；不代表旧/新 prefill 的历史公式差异已被消除，也不宣称已解释视频用例的 token 差异。
- 上述验证不加载任何模型权重；后续如继续分析 token 分歧，仍优先只用本机 Qwen3.5-9B 的单个视频 case，不运行 35B 或 Flash Next 全量回归。当前视频 route 的严格 token parity 与视频时序语义验收仍未完成。

### 2026-11-27：Qwen4 MTP streaming 的 MLX 线程边界

- 错误栈最终定位到 Qwen4 MTP streaming 的额外后台线程：vision backend 在新 `Thread` 中调用 `generate_greedy()`，而该线程中的 SSD expert 路由需将 MLX indices 转为 NumPy。MLX 的 device arrays 不能跨线程求值；pager 的并行文件读取线程池不是执行模型算子的线程，不能据此把问题归到读盘并行。
- Qwen4 adapter 现提供原生 `stream_greedy()` 事件生成器入口；共享 vision backend 对 Qwen4 直接在请求线程消费事件，不再建立 callback 队列和推理 worker。Qwen3.5 仍走既有 callback bridge，不改其 MTP 行为。`Tests.test_qwen4_vl_route` 与 `Tests.test_qwen4_mtp_runtime` 共 26 项通过，目标文件编译与 `git diff --check` 通过。
- 当前执行环境无可用 Metal device，真实 MTP+SSD 图像 streaming 复验无法在此运行；此次改动基于错误栈确认线程归属，并未把设备端修复标记为最终通过。图像输出差异的 patch tensor 对照也因旧 VLM 初始化需要 Metal 而不能在 headless 环境完成。
- Qwen4 MRoPE marker/grid 算法、频率轴选择与旧 VLM 源码一致；静态核验仍不能替代相同 patch tensors、vision tower outputs 和最终 generated token IDs 的设备对照。迁移验收继续以实际 MLX-LM 替换结果为准。

### 2026-11-27：Qwen4 MRoPE 旋转精度对照

- 再次逐行比较锁定版 `mlx_vlm.models.rope_utils` 与 MiniMLX MRoPE 后，确认一个明确的数值语义差异：旧 fused MRoPE kernel 用 FP32 angle/cos/sin 和 FP32 乘加，最后才写回输入 dtype；MiniMLX 之前在乘法前先将 cos/sin 转为 Q/K dtype。现改为 FP32 旋转乘加并在输出处 cast 回 Q/K dtype，Qwen3.5 与 Qwen4 共用该实现。
- 该差异已由源码核验，改动直接消除不等价的精度降级；目前没有 Metal 设备，尚不能声称它单独解释了 Qwen4 视觉输出异常，也未完成 token 级新旧对照。
- `test_qwen35_mrope`、`test_qwen4_vl_route`、`test_qwen4_mtp_runtime` 共 33 项通过；相关模块编译及 `git diff --check` 通过。下一验收仍是本机同 checkpoint/图像/prompt 的普通与 MTP streaming，及新旧 processor/vision 输出对照。

### 2026-11-27：Qwen4 patch processor 与 fused vision SDPA 对照

- 绕过 `mlx_vlm` 包初始化（避免其导入 `mlx.core`）后，直接加载旧版 `Qwen3VLImageProcessor` 的 NumPy/PIL 实现，与 MiniMLX 当前 processor 对同一 224×224 红方块图做 CPU 对照。两边 grid 均为 `[[1,16,16]]`，patch shape 均为 `(256,1536)`，最大绝对差 `1.1920929e-7`、平均绝对差 `3.5773459e-10`；处理器输入不是主要差异来源。
- 对照旧版 `ensure_fused_sdpa` 后，MiniMLX vision tower 已对齐其 head dimension 选择：72 维补零到 MLX 支持的 80 维 fused SDPA，再裁回原 72 维输出；其余 head dimensions 按旧规则选择 64/80/128 或保持原值。该更改复现旧算子形状路径，不引入 mlx-vlm 运行时依赖。
- 当前 headless 对照覆盖 processor，不覆盖视觉塔 Metal 激活/SDPA 结果；因此 attention 对齐仍需设备端确认。Vision checkpoint、processor、Qwen4 route/MTP 共 33 项通过，目标模块编译与 `git diff --check` 通过。

### 2026-11-27：迁移 headless suite 无 Metal 可运行性

- 全量 suite 首次运行因 `test_mtp_prompt_prefill` 和 `test_qwen4_mrope` 在模块导入时初始化真实 `mlx.core`，当前执行环境无 Metal，导致套件无法完整收集。两项测试分别只覆盖 MTP primer 张量状态和 Qwen4 MRoPE 配置/shape 合同，现改为 NumPy-backed MLX 替身与轻量上游模块替身，不执行真实推理，也不模拟其数值内核。
- `PYTHONPATH=python .venv/bin/python -m unittest discover -s Tests -p 'test_*.py'` 现以当前工作树完整通过 374 项。该 headless 结果证明回归 suite 可完整运行，不替代需要 Metal 与本地 checkpoint 的视觉输出/cache 对照；Qwen4 新旧视觉 target parity 仍未验收。

### 2026-11-27：当前源码的无 mlx-vlm DMG 验证

- 使用 `tools/package_macos.sh` 从当前工作树构建临时 ad-hoc 包，输出到 `/private/tmp/minimlx-mlx-vlm-removal-verification/MiniMLX-0.1.2-test-arm64.dmg`，未覆盖正式 `dist/` 文件。
- 打包脚本 staged-runtime gate 通过；DMG 只读挂载后，`.app` 的 `codesign --verify --deep --strict` 通过。直接调用包内 Python 检查得到 `mlx=True`、`mlx_lm=True`、`mlx_vlm=None`，且 `mlx-vlm` distribution metadata 列表为空。DMG SHA-256：`1fafe5eacf72382ea51734fb2ba99651d3885d4cf6377da783fd2932490962a3`。镜像已卸载。
- 这是当前源码的 ad-hoc 测试包，不是 Developer ID 签名/公证发布包，也不表示 Qwen4/DeepSeek 等未完成的模型能力验收已经通过。

### 现存正式产物状态补充

- 对 `dist/MiniMLX-0.1.2-arm64.dmg` 做只读挂载检查，确认其嵌入 runtime 仍包含 `mlx_vlm/` 与 `mlx_vlm-0.7.2.dist-info/`。该镜像是迁移前构建的旧发布物，不能作为本次无 VLM 发布产物；保留原文件，不原地改写。完成剩余模型能力验收并确定下一版本后，必须重新构建、签名/公证并核验新发布 DMG。
- 在当前工作树上运行无模型权重的迁移回归：`test_runtime_without_mlx_vlm`、Qwen3.5/Qwen4 vision route、Qwen4 MTP runtime、offload planning、Qwen3.5 SSD 共 59 项通过。覆盖旧包缺席时 runtime 初始化、默认 MLX-LM 路由、媒体路由的 MTP 独立选择、Qwen4 MTP dispatch，以及足内存常规加载/低内存 SSD paging 的计划选择；不替代真实模型输出、cache 等价或视觉质量验收。

### 2026-11-28：0.8B Qwen3.5 低资源视觉 route 对照

- 为遵守小模型验证约束，下载 Hugging Face `mlx-community/Qwen3.5-0.8B-MLX-4bit` 至 `/private/tmp/minimlx-qwen35-0.8b`；本机 safetensors 为 596 MiB，config 为 `qwen3_5 / Qwen3_5ForConditionalGeneration`，包含 vision config 与 image/video processor configs。
- `tools/compare_qwen35_vision_routes.py --case two_line_ocr --repeat 2`：两次 legacy 与 MLX-LM/MiniMLX prompt token IDs、generated token IDs、normalized text 全部逐次一致；两路均通过 OCR needle 并输出 `ORCHID 2741\nNORTH GATE`，各自生成稳定，MLX-LM stream 文本也一致。
- `tools/compare_qwen35_vision_routes.py --case timestamped_video --repeat 2`：两次 prompt IDs、generated IDs、文本和 stream 文本均完全一致，各自生成稳定。两条 route 都把合成红蓝交替视频描述成静态图像；这证明新旧路径在该小 checkpoint/输入上对齐，但不证明视频时序理解正确。
- 两项都是窄范围回归，不据单次计时推断性能；不覆盖 MTP、SSD、长上下文、cache 复用或 Qwen4。该 checkpoint 保留在临时目录，不安装到用户模型库。
- MTP 实测继续限定在同等级小模型：当前找到的 0.8B checkpoint 没有匹配的 MTP drafter，因此不为补测试下载更大的模型。配套小模型出现前，MTP 只记录已有的实现/合同测试与此前已完成的设备验证，不把它说成由 0.8B 实测。
- 之后当前工作树完整 headless suite `unittest discover -s Tests -p 'test_*.py'` 通过 377 项。该 suite 不加载权重；真实设备证据仅限上述 0.8B 单图 OCR/视频 route 对照。
- 复查本机 `.venv` 的 `mlx-vlm 0.7.2` 安装源码，发现它实际定义 `Qwen4ExpBatchInvariantForward`，并由 Qwen4 `LanguageModel._speculative_verify()` 调用。此前记录“该类不存在”错误，已在本计划和 dependency audit 中更正。MiniMLX 当前不再导入这个 VLM 类，改由 MLX-LM target/cache + MiniMLX serial exact loop 执行 MTP；旧 batch verifier 的算法/性能没有迁入，需单独视为尚未完成的性能迁移项，不能把删掉 VLM import 当作等价证明。
- 当前执行环境再次确认没有 Metal device，Qwen4 batch/serial 性能或真实 cache 比对无法在本轮复验；遵守小模型限制，没有下载 4B/Flash Next 权重补测。完整 headless suite 377 项通过，`git diff --check` 通过。

### 2026-11-28：Qwen3.5 视觉前缀 APC 根因修复

- 按小模型约束，只用现有 `/private/tmp/minimlx-qwen35-0.8b`（约 633 MB）做 Metal 端到端验证。复查发现视觉 APC 原先把带 assistant generation header 的整段 prompt 当作快照键；多轮对话会在该 header 后追加回答，所以后续 prompt 不可能以之前的完整 prompt 为前缀。这是缓存未命中的根因，单纯增加延迟刷新不能解决。
- 现在由对应 processor 分别生成 `add_generation_prompt=False` 的前缀 token，缓存边界精确落在生成头之前；MLX-LM `prompt_progress_callback` 到达这个 token 边界时才快照 prompt cache。预填充 chunk 会调整到边界，避免快照超过可复用前缀；若 context 截断导致 token 位置变化则不保存，避免错误命中。视觉 APC 环境变量启用时使用共享有界缓存，关闭时保留原有 session cache 行为；MTP/DFlash 分支仍绕过这一路 prefix cache。
- 对同一 OCR 图片先生成一轮，再把这轮 assistant 输出与后续 user 消息加入历史进行跨请求复用。APC 记录 `(hits=1, misses=1, stores=2, bytes=57,950,208)`；命中缓存与清空缓存后的第二轮生成 prompt 长度均为 631，输出 token IDs 完全一致，文本均为 `ORCHID 2741`。
- Qwen3.5 vision route 聚焦测试 13 项通过（新增生成头之前的精确缓存边界回归）；加入该用例后完整 headless suite 为 379 项通过。包依赖检查仍确认 Runtime requirements 无 `mlx-vlm`；打包脚本在 staging 阶段剔除环境遗留的 `mlx_vlm` 模块/metadata，并验证 MLX 与 MLX-LM 存在。扫描中的 `mlx-vlm` 字符串仅用于打包拒绝条件、历史兼容注释/数学来源说明及 `tools/legacy_vlm_adapter.py` 对照工具，不是 Runtime 可执行导入。
- 这次只验收小型 Qwen3.5 图像 APC 命中与输出一致性，不代表 Qwen4 视觉 parity、DeepSeek 真实 checkpoint 或 MTP/DFlash 的全模型组合都已验收；发布迁移仍未完成。
- 随后以 APC 修复后的当前源码重新执行临时打包：staged Python 对 MLX/MLX-LM 存在且无 `mlx-vlm` 的断言通过，Rust release build、Info.plist 检查和 app ad-hoc 签名阶段均完成；`hdiutil create` 返回失败，脚本清理 staging 且没有生成新 DMG。一次升级权限重试被自动审批服务以 stream disconnect 拒绝，未绕过审批。此前已核验 DMG 仍证明当时的打包配置会排除 `mlx-vlm`，但不是本次 APC 修改后的新包；当前源码最终 DMG 内容验收仍待系统镜像创建恢复后完成。
- 按用户对 MTP 自动识别的要求复核 Qwen4：`embedded_mtp_source()` 同时检查 Qwen4-Exp config 中的 `mtp_num_hidden_layers` 和 safetensors index 中实际的 MTP tensor key，不看仓库名；选 DFlash 时返回无 MTP drafter，MTP/DFlash 同时选择时显式拒绝。对应 3 项 `test_qwen4_embedded_mtp` 合同测试通过。该验证不加载模型权重，也不代表真实 MTP 性能或模型级兼容性验收。
- 后续最小 `hdiutil` 探针未能启动：自动审批服务再次以 stream disconnect 拒绝该操作，执行前即被拒绝；没有尝试绕过审批。旧的已验收临时 DMG 仍存在，SHA-256 为 `fa55a966cf3c16b3ac6f42e60e6ff2f65ae7ecdf1fed9d85a7f05e621745a095`。

### 2026-11-28：保留 MTP/DFlash 的 SSD 分页内存准入

- 按小模型约束，本次未启动任何大模型推理；这里只修复 MLX-LM 迁移后仍需保留的低内存加载合同。Rust 内存门禁原先在配置 MTP 或 DFlash 时一律拒绝 SSD paging，即使 Draft 权重与分页工作集可以容纳；同时“当前可用内存”检查没有计入常驻 Draft 权重。
- 现在分页准入同时检查整机总量预算与即时工作集：即时工作集包括专家缓存、KV 增量及被选中的 MTP/DFlash Draft；替换已加载模型时扣除可释放的旧模型和 Draft 权重。不再将 MTP 与 DFlash 设为互斥条件，也不会改变内存足够时的常规加载路径。
- 新增 `ssd_paging_admits_a_resident_draft_when_its_working_set_fits`，覆盖工作集恰好可用、差 1 字节不足以及 paging 未启用三种门禁情形。`cargo test -p minimlx-gpui`：43 项通过；`git diff --check` 通过。`cargo fmt --check` 仍会报告该工作区原有的多个未格式化区域，本次没有对其余文件做批量重排。
- 这只验证内存准入计算及 Rust 单测；没有用真实 MTP/DFlash checkpoint 验证 SSD paging 下的生成/cache 正确性。真实模型回归继续限制为本机已有的 Qwen3.5-0.8B，不下载或加载更大的目标模型。

### 2026-11-28：Qwen4 sequence quantized projection parity

- 按用户对模型规模的要求，本轮没有加载或运行任何大模型。直接对照锁定的 MLX-LM `0.32.3.dev28+ge2b5bbd3b` 与旧 mlx-vlm `0.7.2` 源码：旧 Qwen4 对 GDN 的 `in_proj_b`、`in_proj_a` 和 MoE 的 `shared_expert_gate` 在多 token 输入时调用 `singleton_quantized_linear()`；MLX-LM 的对应 layer 直接调用 `QuantizedLinear(x)`。两边均使用同一套 Qwen4 target 权重/结构，但 sequence quantized reduction 路径不同。这为先前观察到的 prefill 分歧提供了具体实现差异，而非模型识别或 vision processor 的猜测。
- 新增 MiniMLX 自有 `qwen4_quantized_projection.py`，复现旧 helper 的格式白名单、输入维度检查、`gather_qmm` 批量 token-row 计算与 bias 加法。它只包装上述三个官方 MLX-LM module，单 token、非量化及不匹配输入仍调用原 linear；没有引入旧 VLM import。`StandardTextAdapter` 在 Qwen4 target 和可选 MTP drafter 校验/设置完成后安装该兼容层；MTP 与 DFlash 仍是两个可分别选择的模式，各自沿用原有加载和校验规则。
- 4 项新定向兼容合同测试与 Qwen4 MRope/route 测试共 23 项通过；完整 headless suite `PYTHONPATH=python .venv/bin/python -m unittest discover -s Tests -p 'test_*.py'` 为 383 项通过，`compileall` 与 `git diff --check` 通过。headless 测试不加载任何 checkpoint。
- 另尝试用 128×8 的合成量化矩阵直接比较 `gather_qmm` 与逐 token 投影，不加载 checkpoint；当前执行容器在导入 MLX 时因无 Metal device 而失败（`[metal::load_device] No Metal device available`），因此无法进入数组构造阶段，也无法切换 default device 到 CPU。实际 MLX kernel 数值等价仍待可访问 Metal 的设备进程验证。
- 新增可在用户 Metal Mac 上运行的 `PYTHONPATH=python .venv/bin/python tools/check_qwen4_quantized_projection.py`，使用 128×8 的随机线性层、4-bit affine 权重和 group size 32/64/128，对比 batched `gather_qmm` 与逐 token 参考输出；脚本不读取 checkpoint、不加载模型。脚本 `py_compile` 通过；当前无 Metal 的容器无法执行该检查。
- 该修复根据已核实的源码实现差异，当前仍是待设备验证的 parity 修复候选：本机没有同规模的 Qwen4 checkpoint 可用于遵守小模型上限的模型级回归。因此尚不能宣称它已经修复 Qwen4 logits/生成差异；如需设备级验证，只使用用户允许的小模型，不能以大模型替代这项证据。

### 2026-11-28：按小模型约束复验并核对当前源码 DMG

- 用户指出此前模型规模过大。本轮真实视觉回归只使用已存在的 Qwen3.5-0.8B checkpoint（约 633 MB，config 含 vision config 与 image/video processor 配置），没有下载或加载更大的模型。
- 在宿主 Metal 可用的执行上下文中运行 `tools/compare_qwen35_vision_routes.py --case two_line_ocr --repeat 2 /private/tmp/minimlx-qwen35-0.8b`。两轮旧 mlx-vlm 与 MLX-LM/MiniMLX 的 prompt token IDs、生成 token IDs、归一化 OCR 文本逐项相同；两路均正确读出 `ORCHID 2741 / NORTH GATE`，MLX-LM streaming 文本也通过。
- 同一 0.8B checkpoint 的 `timestamped_video --repeat 2` 两轮均得到相同 prompt/generated token IDs、归一化文本与 stream 文本。两路都把合成红蓝交替片段称作静态图像；这只证明该输入上的新旧行为一致，不证明视频时序理解正确。
- `PYTHONPATH=python .venv/bin/python -m unittest discover -s Tests -p 'test_*.py'`：377 项通过。该 headless suite 不加载模型权重；设备级证据限于上述 0.8B OCR 用例。
- 通过 `MINIMLX_PACKAGE_OUTPUT=/private/tmp/minimlx-mlx-vlm-final-audit bash tools/package_macos.sh` 构建当时源码的 `MiniMLX-0.1.2-test-arm64.dmg`。staging 检查、Rust release build、ad-hoc app 签名通过；`hdiutil verify` 显示 checksum VALID，挂载后的 app `codesign --verify --deep --strict` 通过。包内运行时检查：`mlx=True`、`mlx_lm=True`、`mlx_vlm=None`，`mlx-vlm` distribution metadata absent。SHA-256：`fa55a966cf3c16b3ac6f42e60e6ff2f65ae7ecdf1fed9d85a7f05e621745a095`。该镜像现仍保留，但早于后续源码变更；当前执行环境不能挂载它（`hdiutil attach` 报“设备未配置”，`diskutil` 无法使用 DiskManagement framework）。
- 该 DMG 是 ad-hoc 测试包，未 Developer ID 签名或公证，不能作为公开发布产物。Qwen4 视觉输出与旧路由仍有已记录的 parity 缺口；DeepSeek 尚缺真实权重验收。因此，包中无 `mlx-vlm` 的事实已核验，但不能据此宣称整个迁移已完成。

### 2026-11-28：发行包附带迁移代码许可文本

- 发布清单复核发现 `NOTICE` 声明包含 `licenses/MLX-VLM-MIT.txt`，但之前的 app 打包脚本没有把 `licenses/` 复制进 bundle。现已加入早期源文件预检、将许可目录复制到 `Contents/Resources/licenses/`，并在继续打包前验证目标文件存在。
- 新增的 Qwen4 quantized projection adapter 复用了旧 `singleton_quantized_linear` 算子合同；已在模块头及 `NOTICE` 明确标注源码来源和 MIT 许可，确保本次新迁移代码也落在发行归属清单内。
- 打包检查现还遍历 staged distribution metadata，拒绝任何仍声明依赖 `mlx-vlm` 的 Python package；当前 `.venv` 检出 0 个此类声明，regex 对连字符/下划线、extras、版本和环境 marker 形式的本地检查通过。
- `bash -n tools/package_macos.sh` 与 `git diff --check` 通过。未重跑完整 app/DMG 构建；当前环境此前的 `hdiutil create` 设备错误仍未解决，所以该打包变更尚无新镜像验收。

### 2026-11-28：当前源码无 VLM 临时发行包复核

- 当前工作树复跑完整 headless Python suite：389 项通过；`cargo test --workspace --locked`：GPUI 43 项、protocol 12 项通过。测试没有加载模型 checkpoint。检查已有 Qwen3.5-0.8B 路径时，当前执行环境的 `mlx.core` 报 `[metal::load_device] No Metal device available`，所以本轮未启动任何模型推理。
- 此前生成的临时 ad-hoc DMG `/private/tmp/minimlx-vlm-release-audit.LWxSOzYM/MiniMLX-0.1.2-test-arm64.dmg` SHA-256 为 `8e719720b2716b1bf3f17c8dc547518a909cc7f9d3464585169c5e11e7cf3044`，`hdiutil verify` 曾通过；它早于本次 source-only/禁写 bytecode 的打包修复，不能作为修复后 DMG 的证据。此轮用新脚本重建的 `.app` 内置 runtime 通过无 VLM依赖、无 bytecode、metadata 导入后签名仍有效的核验；新 DMG 在 `hdiutil create` 阶段失败。旧镜像也无法在当前执行环境通过 `hdiutil attach` 挂载检查，DiskManagement 报“设备未配置”。这些临时产物均为 ad-hoc 签名、未公证，不是公开发布包。
- 当时仍未闭环的是需 Metal 与可用 checkpoint 的模型行为验收（尤其 Qwen4 vision parity、DeepSeek 真实权重，以及迁移后各路径的 cache/生成等价）。该记录中的“小模型限制”已由用户后续修正；当前模型级验证按本计划开头的 7–9B 原生 MLX 标准执行。新源码 app/DMG 的依赖构建检查通过，但此次 DMG 内部直接挂载核验仍缺失。
- 随后在“未安装 mlx-vlm”的隔离进程里重跑全量 Python suite：386 项通过、1 项跳过。首次模拟失败是测试拦截器错误地阻止 `test_support_architecture_unittest` 注入的合成 `mlx_vlm` 模块；修正为只拦截真实安装导入、允许测试替身后通过，产品测试无需修改。当前全量 `cargo test --workspace --locked` 为 GPUI 43 项与 protocol 12 项通过。
- 再次申请扩展权限探测 Metal 时，自动审批服务同样在执行前断开；探测未执行，也未加载 checkpoint。需在可访问 Metal 的执行环境继续小模型模型级验收。
- 只读盘点 `/Users/jizhishi/.minimlx/models`：本地有 Qwen3-0.6B、Qwen2.5-0.5B 等小文本 checkpoint，也有已验收过的 Qwen3.5-0.8B；Qwen4-Exp 本地 checkpoint 是 Qwen3.8-Flash-Next（48 层），并未发现可用于 Qwen4-Exp parity 的小型同架构模型。没有将 27B/Flash Next 或其它大模型加载作验证。
- 为确保 DMG staging 中实际交付的 `.app` 也维持签名，`tools/package_macos.sh` 现用 `ditto` 复制已签名 bundle，并在创建镜像前对 staging 中的 `MiniMLX.app` 执行 `codesign --verify --deep --strict`。按当前工作树重新完成 ad-hoc 打包；staging app 签名验证、导出 app 签名验证、DMG `hdiutil verify`、包内运行时依赖检查均通过。包内有 `mlx`/`mlx_lm`，没有 `mlx_vlm` 模块、`mlx-vlm` distribution 或依赖声明。新临时 DMG `/private/tmp/minimlx-staging-signature-audit.I7xddieT/MiniMLX-0.1.2-test-arm64.dmg` SHA-256：`455b9d1ee9c6e1f9b0cc1d01e98d0321fd2b5059159ecf5cc51489d4f13d01fb`。它仍是未公证的临时测试包，不是公开发布物。
- 公开 checkpoint 检索发现 `rapid-mlx/DeepSeek-V4.1-Flash-DSpark-4d2e-MLX` 虽仅 4.62 GB，但模型卡明确说明它是 draft sidecar、不能独立生成；配套 target 是约 212.93 GB 的 REAP 2-bit 权重，官方记录的最低机器为 256 GiB。它不能作为小型 DeepSeek target 的替代测试模型，也没有下载。来源：[DSpark 模型卡](https://huggingface.co/rapid-mlx/DeepSeek-V4.1-Flash-DSpark-4d2e-MLX)。
- 收紧 MTP/DFlash 互斥失败路径：`StandardTextAdapter.load()` 现在在导入 `mlx-lm` 或加载 target/draft 前检查 acceleration plan，同时选择 MTP 与 DFlash 会立即报错，不再先物化 DFlash draft 再由 Qwen4 resolver 拒绝。新增回归用例确认 loader 未调用；MTP/Qwen4 定向测试 14 项通过，完整 Python suite 390 项通过；模拟未安装 `mlx-vlm` 的 suite 为 387 项通过、1 项跳过。没有加载模型或执行推理，`git diff --check` 通过。
- 继续检查独立 Qwen3.5 适配器后，发现其 MTP 专用分支在 `StandardTextAdapter` 之前进入；同时选 MTP 与 DFlash 时可能绕过标准入口校验。现将同一互斥校验前移至 `Qwen35Adapter.load()` 的第一步，并增加无需 checkpoint 的回归，确认冲突在模型目录检查及任一权重加载前失败。Qwen3.5 SSD 与 Qwen4 MTP 定向测试 22 项通过；完整 Python suite 391 项通过；未安装 `mlx-vlm` 隔离回归 3 项通过；`git diff --check` 通过。未加载模型或执行推理。
- 用户提供的本机 `Qwen3.5-0.8B` 实测日志补齐了小模型视觉回归：`two_line_ocr --repeat 2` 两轮 legacy 与 MLX-LM/MiniMLX 的 prompt IDs、generated IDs 和归一化结果一致，均识别为 `ORCHID 2741 / NORTH GATE`；MiniMLX streaming 同样通过。该证据适用于此 Qwen3.5-0.8B OCR case，不外推为 Qwen4 或 DeepSeek 模型级验收。
- 用包含本轮 Qwen3.5 入口校验的当前源码重跑发布 staging：导出的 `/private/tmp/minimlx-current-vlm-audit/MiniMLX.app` 签名验证通过；其内嵌 Python 可实际启动，metadata 探测得到 `mlx`/`mlx_lm` 存在、`mlx_vlm` module/distribution 均不存在、无包声明依赖。DMG 创建阶段再次被系统 `hdiutil create` 以“设备未配置”拒绝；未生成本轮 DMG，也未把 ad-hoc `.app` 当成可发布 DMG。该失败不影响已核验 app bundle 的 VLM 依赖结论，但 release image 验收仍未完成。

### 2026-11-28：原生 MLX Qwen3.5-9B target + MTP 设备验证

- 按用户指出，0.8B 虽能覆盖低资源视觉回归，但不适合作为约 8B 的 MTP/实际模型调试样本。本轮改用已有 `mlx-community/Qwen3.5-9B-4bit`：两个 safetensors shard 的 metadata 均为 `format=mlx`，完整模型权重约 5.6 GiB；配套使用 `mlx-community/Qwen3.5-9B-MTP-4bit`（约 131 MiB）作为独立 MTP draft。未下载或转换 PyTorch checkpoint。
- 首次真实 MTP 生成在 cache 初始化处失败：`Qwen35MLXMTPTarget.make_cache()` 调用了内层 `Qwen3_5TextModel.make_cache()`，而锁定 MLX-LM 的实际接口是在外层 `mlx_lm.models.qwen3_5.Model.make_cache()`。已修正为调用外层模型 cache factory，使混合 ArraysCache/KVCache 顺序由 MLX-LM 自身维护。
- 修正后，真实 MLX 9B target + 4-bit MTP draft 在 M5 Pro Metal 上完成 20-token greedy 生成，adapter 报告 `MTP=True`，无加载或推理异常。单次计时仅是 smoke test，不用于性能结论；输出在 token 上限处仍处于 thinking 区段，也不代表完整回答质量。
- 对同一 9B MLX checkpoint 执行 `tools/compare_qwen35_vision_routes.py --case two_line_ocr --repeat 1`：legacy mlx-vlm 与 MiniMLX/MLX-LM 的 OCR 均为 `ORCHID 2741\nNORTH GATE`；prompt token IDs、generated token IDs、归一化文本完全相同，两条 stream 都通过。单次样本不作性能判断。该对照验证的是真实模型上的单图 OCR route，不覆盖视频、APC、SSD、MTP+视觉同时启用或 Qwen4。
- 该轮发现并修复的是迁移中的实际接口错误，不是 checkpoint 格式或模型家族不支持。剩余模型级迁移门槛见本计划上文；不能据这组窄范围通过宣布整个 mlx-vlm 移除目标完成。

### 2026-11-28：Qwen3.5-9B 视频 route 复测与 MTP cache 回归

- 以同一原生 MLX Qwen3.5-9B checkpoint 对时间戳红/蓝交替视频执行 `tools/compare_qwen35_vision_routes.py --case timestamped_video --repeat 2`。两条 route 的 prompt token IDs 完全相同，各自两轮输出稳定；双方均把视频错误描述为静止红色，因此该样例不验证视频语义正确性。新旧文本在后半句不同，greedy generated token IDs 也不同；此前记录的一处分歧稳定复现，仍需比较 vision feature、position IDs 与 prefill logits 才能定位，不能归因于某个猜测的算子。
- 新增 `Tests/test_qwen35_mtp_target.py` 回归：内层 text model 没有 `make_cache()` 时，target 必须调用外层 MLX-LM model 的 cache factory。该项通过；Qwen3.5 SSD/MRoPE 相关 18 项仍通过，`git diff --check` 通过。
- 对这次视频分歧继续做 stage 和 teacher-forced decode 诊断：新旧 prompt token IDs、视频 patch values、video grid、vision tower features、合并后的输入 embeddings、MRoPE position IDs 与 rope delta 均逐元素相同；首步 prefill logits cosine 为 0.999235 且 top-1 相同。两路在前 11 个预测 token 上一致；第 12 个位置旧路由 top-1/top-2 logit margin 为 0，新路由为 0.125（模型输出量化精度下的近似并列），greedy token 因此分叉。将旧路由该位置 token teacher-force 给两边后，其余后续预测再次一致。该证据排除了 processor/vision/position 错位，说明这例是目标前向数值的 tie-break 差异，而非稳定的路径错误；由于该视频语义样本两路都答错，不将其计为视频理解质量通过。还需在更广输入上完成 route 验收。
- 随后用同一 Qwen3.5-9B-4bit 原生 MLX checkpoint 执行 comparator 全套 8 个 generation case（含单图/双图、两种 OCR 输入、计数、否定对象、空间关系、多轮图像 follow-up、时间戳视频）及 OCR/视频 streaming。8/8 两路各自满足用例 needle 并输出稳定；除时间戳视频的近似 tie-break wording/token 差异外，其余 7 个 case 的 prompt IDs、generated IDs 和归一化文本均完全一致；两条 stream 均识别 OCR 正确、视频输出稳定。该单轮覆盖不是跨输入分布/长上下文/MTP+视觉/SSD 的完整等价证明，视频样例也不验证真实时序理解。
- 对上述 Qwen3.5-9B MTP cache 修复延迟了 target module 对 `mlx.core` 的导入，使纯 cache-factory 合同测试可在没有 Metal 的 headless 测试环境收集；完整 Python headless suite 当前 392 项通过，`git diff --check` 通过。
- 用当前源码重建临时 app：`/private/tmp/minimlx-final-migration-audit/MiniMLX.app`。staging 依赖门禁、Rust release build、Info.plist lint、签名构建和独立 `codesign --verify --deep --strict` 均通过；从 bundle 内 Python 实测 `mlx`/`mlx_lm` 可导入，`mlx_vlm` module、distribution metadata 及所有 distribution dependency 均不存在。该临时 app 是 ad-hoc 签名产物，不是公证发布包。
- 当前系统 `hdiutil create` 再次以“设备未配置”失败，因此这次源码没有生成 DMG；失败发生在 app 已打包和签名核验之后。此前能生成的临时 DMG不是当前源码产物，不能替代本轮 app/DMG 最终审计。最终发行镜像的直接内容核验仍待系统镜像设备恢复。
- 同一当前源码包使用提升权限重新执行 `tools/package_macos.sh` 后成功生成 `/private/tmp/minimlx-final-migration-audit-elevated/MiniMLX-0.1.2-test-arm64.dmg`。`hdiutil verify` 校验和有效；只读挂载后，对镜像内实际 `MiniMLX.app` 执行 `codesign --verify --deep --strict` 通过，并从内嵌 Python 确认 `mlx`/`mlx_lm` 存在、`mlx_vlm` module/distribution/依赖声明均缺席；随后成功卸载镜像。该 DMG 是 ad-hoc 测试包，未 Developer ID 签名或公证，依然不是公开发布物。这证明当前源码可构建不含 VLM runtime 的可挂载镜像；Qwen4 视觉与 DeepSeek 真实模型验收未完成，所以整体迁移目标仍未关闭。

### 2026-11-28：约 8B 原生 MLX 调试模型选择

- 用户指出 0.8B 回归不能代表约 8B 规模。本机已有 `mlx-community/Qwen2.5-VL-7B-Instruct-4bit`，其 `config.json` 声明 `qwen2_5_vl` / `Qwen2_5_VLForConditionalGeneration`，safetensors metadata 为 `format=mlx`；它是本轮视觉迁移的首选约 8B 原生 MLX 调试 checkpoint。已有设备记录中，该模型对照覆盖单图、双图、时间戳视频及图像/视频 streaming，各两轮 prompt IDs、generated IDs 与文本一致稳定；这比 0.8B 更适合模型级调试，但仍不代表 Qwen4-Exp 专属路径。
- 本次尝试用当前进程重跑 `tools/compare_qwen25_vision_routes.py --repeat 2 --max-tokens 24`，在 legacy 路由导入 MLX 时即因 `[metal::load_device] No Metal device available` 退出，尚未加载 checkpoint。该失败是当前执行会话的 Metal 访问限制，不是模型或 MLX 格式失败；不以本次退出覆盖先前可访问 Metal 环境的两轮通过记录。
- Qwen3.5-9B 也是本机原生 MLX checkpoint，已承担该家族视觉与 MTP 的约 8B 实机调试。暂未检索到 Qwen4-Exp 同架构的约 8B MLX target，因此不能用 Qwen2.5-VL 或 Qwen3.5 结果替代 Qwen4-Exp parity。Qwen4-Exp 路径若要闭环，仍需可访问 Metal 的会话和对应 target 的真实验证，或明确记录为发布阻断。

### 2026-11-28：约 8B 原生 MLX 路径与 MTP 复验补充

- 本轮在可访问 Metal 的环境中继续使用约 8B 的原生 MLX 模型，而不是用小型 smoke model 推断：`Qwen3.5-9B-4bit` 用于 Qwen3.5 vision/MTP，`Qwen2.5-VL-7B-Instruct-4bit` 用于 Qwen2.5-VL。两个 checkpoint 的 safetensors 均标记 `format=mlx`。
- 以当前源码运行 Qwen3.5 OCR comparator 两轮：旧 mlx-vlm 与 MLX-LM/MiniMLX 的 prompt IDs、generated IDs、归一化答案均一致（`ORCHID 2741\nNORTH GATE`），MiniMLX streaming 也通过。Qwen2.5-VL comparator 两轮中，单图、双图、时间戳视频以及对应 streaming 输出均与旧路线一致。混合图像+视频下旧路线两轮均为空，而新路线稳定返回非空结果；这只能记录为消除了 legacy 空输出，不能算严格 parity。
- 对相同 Qwen3.5-9B target、代码提示词和 96-token greedy 预算，执行 3 组交错顺序的普通解码/MTP 配对。3 组 token IDs 均逐 token 一致；MTP 每轮接受 59/72（81.94%），36 轮、每轮最多 draft 2 tokens。普通解码平均 54.41 tok/s，MTP 平均 47.77 tok/s。本数据只描述这一模型、提示词和机器；它证明 MTP 当前正确运行，但在该样本上没有速度收益，且不能单独说明是迁移引入的回退。
- 已对照 MiniMLX 与锁定环境中的 mlx-vlm Qwen3.5 MTP drafter 源码。draft block / accepted-token cache 更新的主要算法结构相同；MiniMLX 侧明确使用 MLX-LM target 的 `speculative_verify_hidden()` 与 cache transaction。仅凭这段源码差异不能归因 12.2% 的速度差。尝试在同一机器运行 legacy mlx-vlm MTP 基准时，自动审批审核以“stream disconnected before completion”拒绝执行，该动作未运行；没有绕过审批。故迁移前后 MTP 吞吐归因仍待通过获准的对照测量。
- 随后用同一原生 MLX 9B target/draft、代码类 prompt 做 64-token MiniMLX MTP 内部 trace：draft 配置 `block_size=3`，即每轮最多提出 2 个候选；26 轮完成 64 tokens，接受 38/51 个 draft token（74.5%）。前 25 个完整轮的 draft 通常约 5.3–6.2 ms，target verify 约 47.6–50.5 ms，整轮均值 53.79 ms；末轮受 token 上限截短，为 37.03 ms。前 25 轮共输出 62 tokens，按 trace 时间折算约 46.1 tok/s，接近端到端 64-token decode 的 45.8 tok/s。该 trace 表明此样本的主要时间花在 target verify，而 draft 另增加约 5 ms/轮；当前接受率下每轮输出较少，尚未摊薄 verify 和 draft 成本。它解释了本次测得的慢速构成，但不是跨提示词结论，也不能证明迁移前后差异由 MiniMLX 引入。
- 为确认是否应增加 draft 长度，在同一 Qwen3.5-9B target、MTP draft、代码提示词、256-token context 与 96-token 输出下，各跑 3 次 MTP；只临时更改内存中 drafter 的 `config.block_size`，未修改模型设置或生产默认。`block_size=3/4/5` 的均值分别为 46.37/40.19/37.58 tok/s；三档 3 次生成的 greedy token IDs 完全一致。累计接受率随块长增加反而从 58/75（77.3%）降至 64/96（66.7%）和 68/110（61.8%），每轮虽产出更多但 verify 窗口扩大，端到端速度持续下降。这组数据支持保留 checkpoint 声明的 block size 3，不支持通过加大候选块解决当前速度问题；结论限定于该 9B 模型和这条代码提示词。
- 生产 vision adapters 中共享 prefix cache 的内部状态此前还沿用 `_vision_apc_cache` 命名，虽已由 MiniMLX 自己的 `PrefixCache` 实现，不再调用 VLM cache。现统一改名为 `_shared_prefix_cache`，并把锁命名为 `_prefix_cache_lock`；历史 `MINIMLX_ENABLE_VLM_APC` / `MINIMLX_VLM_APC_MEMORY_GB` 环境变量仍作为兼容别名，避免丢失已有用户设置。Qwen3.5 vision route 与 MLX-LM vision stream 22 项测试通过；运行时代码中不再有 VLM cache 类/字段依赖。
- 当前树针对无 mlx-vlm runtime 初始化、Qwen3.5 SSD 规划/MTP 接合、Qwen4 MTP draft 发现与加速模式分离、MoE 内存规划，重新运行 4 个 focused modules 共 30 项，通过。对 `python/minimlx_runtime` 与 `crates` 的检索只找到许可证/来源注释及“缺失依赖”错误码测试，没有可执行 `mlx_vlm` 导入；真实导入仅保留在 `tools/legacy_*` 与本地对照/研究脚本。该证据覆盖运行时隔离与代码合同，不替代缺失模型家族的设备验收或最终发布 DMG 内容审计。

### 2026-11-28：小型家族匹配 checkpoint 检索

- 核查 Hugging Face 的 MLX Community Qwen3.8 collection，当前列出的官方社区 target 是 27B；搜索到的第三方 `PocketAiHub/Qwen3.8-9B-MLX` 明确是基于 `Qwen3.5-9B` 的蒸馏模型、不是官方 Qwen3.8 架构，其模型卡使用 `mlx-vlm` loader。因此它不能替代 Qwen4-Exp/Flash Next 真实结构的验收，也不值得为本轮专门下载；本机已有原生 `Qwen3.5-9B-4bit` 更适合验证共享的 MLX-LM/MiniMLX 路径。
- DeepSeek V4.1-Flash-1017 的 MLX Community oQ2.5e checkpoint 包含约 552B backbone、Engram、vision 与 MTP，模型卡给出总文件约 343 GB；这是匹配目标而非 8B 调试模型。搜索结果没有发现可与其配对、能替代 target 的约 8B MLX 模型。不可将独立 DSpark/MTP draft 当作 target，也不可用 Qwen3.5/9B 的结果代替 DeepSeek 架构验收。
- 因此本机约 8B 的 Qwen3.5-9B 与 Qwen2.5-VL-7B 已用于验证共用迁移链路；Qwen4-Exp 与 DeepSeek 专属设备验收仍需要取得相应 target checkpoint，或继续明确保持为未验收，不应为了跑通而换成不同架构的模型。
- 用户再次明确确认调试权重必须是原生 MLX 格式，且应选 8B 左右模型。直接检查当前模型目录后确认 `Qwen3.5-9B-4bit` 与 `Qwen2.5-VL-7B-Instruct-4bit` 均存在，架构分别为 `qwen3_5` 与 `qwen2_5_vl`，两个 safetensors shard 的 metadata 都是 `format=mlx`；贴入的终端日志实际使用的是临时 `Qwen3.5-0.8B` OCR 样本，仅能算 smoke。
- 使用本机原生 MLX `Qwen3.5-9B-4bit` 重跑 `tools/compare_qwen35_vision_routes.py --case two_line_ocr --repeat 1`，旧路线在加载 legacy VLM 时因当前执行环境没有 Metal device 而退出，尚未读取模型权重或生成结果。因此这次没有验证失败的模型推理，也不能替代此前可访问 Metal 会话中的 9B 记录；设备级复跑仍待有 Metal 的执行会话。
- 在完整 unittest discovery 前拦截 `mlx_vlm` 导入，并将 `mlx-vlm` distribution 查询模拟为缺失：402 项通过、1 项跳过。跳过项属于依赖旧 processor reference 的比较；正常开发环境同一 suite 为 405 项通过。这个检查验证开发测试集在无旧包时仍可运行，不替代模型级 Metal 验收或干净 app 启动检查。
- headless 全量 suite 405 项通过；视觉/MTP focused suite 50 项通过；Python 编译、`git diff --check` 与打包脚本 shell 语法检查通过。上述结果不替代尚未闭环的 Qwen4、DeepSeek、SSD/MTP 组合以及最终发布 DMG 审计；mlx-vlm 移除目标仍未完成。
- DeepSeek Engram 源码/布局研究及其 CPU 原型属于独立能力调查。锁定版旧 mlx-vlm DeepSeek 请求路径没有 Engram forward，故这部分既不是替换旧 VLM 的能力，也不属于本迁移目标；已写的原型与测试保留为未接入研究材料，不再作为 `mlx-vlm` 移除的完成条件。DeepSeek 旧路径真正相关的图像、attention、processor、普通加载和 SSD 路径，仍按上面的实际 checkpoint 验收项处理。
- 2026-11-28 用户重申模型级调试应使用原生 MLX 且约 8B。检查本机模型目录与 safetensors metadata：Qwen3.5-9B 与 Qwen2.5-VL-7B 的权重均为 `format=mlx`；本机没有符合 Qwen4-Exp 架构的 7–9B MLX target。用 Qwen3.5-9B 重跑 `two_line_ocr` comparator 时，旧参考路线在导入 MLX 阶段因当前执行环境无 Metal device 退出，checkpoint 未加载。
- 在进程启动前拦截 `mlx_vlm` 导入并将其 distribution 查询模拟为缺失后，重跑完整 Python unittest suite：402 项通过、1 项跳过（依赖 legacy reference 的用例）。正常开发环境下的全量 suite 为 405 项通过。该检查覆盖开发测试集在无 mlx-vlm 时可运行，不等同于在干净打包 app 上完成模型推理；当前生产 Runtime/requirements 和已核验测试 DMG 仍分别无 VLM 可执行依赖。
- 本轮检索公开 Hugging Face Qwen4-Exp/Qwen3.8 MLX checkpoint，没有找到约 8B 的同架构 target；检索到的 Flash-Next MLX 变体仍约 180B 总参数，例如一个 4-bit 变体约 101 GB，另一个 6-bit MTP 变体约 140 GiB。[Qwen4-Exp 架构文档](https://huggingface.co/docs/transformers/v5.20.2/model_doc/qwen4_exp)列出其混合注意力、512-expert 配置；[4-bit MLX checkpoint](https://huggingface.co/nopmobiel/Qwen3.8-Flash-Next-MLX-4bit)明确标注该架构与量级。这是截至本次检索未发现合适小型 target，不宣称证明全网不存在。未下载这些大权重；Qwen3.5-9B/Qwen2.5-VL-7B 仍只用于各自匹配 family 与共享迁移路径，不替代 Qwen4-Exp 专项验收。
- 复核 Rust memory gate 与当前实现：分页候选只在 `offload_index.json` 存在时进入；整机预算仍按目标模型完整估值，当前可用内存预算则包含专家缓存、KV 增量和驻留 draft；代码没有因 MTP/DFlash 的类型而关闭 paging。Resolver/adapter 对 MTP 与 DFlash 分别选择对应 draft provider，只有同时配置两种 draft 才拒绝，因为设置入口是单一 draft 模式。`cargo test --workspace --locked` 本轮重跑通过：GPUI 43 项、protocol 12 项，共 55 项。

### 2026-11-28：当前源码的原生 MLX 7B/9B Metal 复核

- 再次直接读取本机两个主样本 safetensors 头部：`Qwen3.5-9B-4bit` 的 `config.json` 为 `qwen3_5 / Qwen3_5ForConditionalGeneration`，`Qwen2.5-VL-7B-Instruct-4bit` 为 `qwen2_5_vl / Qwen2_5_VLForConditionalGeneration`；两个 checkpoint 均明确标记 `format=mlx`。本轮设备比较只用这些原生 MLX 权重。
- 用获准的本机 Metal 执行环境运行当前源码 `tools/compare_qwen25_vision_routes.py --repeat 1 --max-tokens 24`：单图、双图、时间戳视频以及单图/视频 streaming 的 token IDs/文本与 legacy 路线相同。混合图像+视频及其 streaming 仍是已知差异：旧路线返回空，新路线给出非空文本；比较器按此已知 legacy 空输出规则通过，但不把它记成严格 parity，也不宣称该混合输入与旧模型等价。
- 用当前源码 `tools/compare_qwen35_vision_routes.py --repeat 1` 跑完 9B 全部 8 个生成 case 和 OCR/视频 streaming。8/8 新旧 route 各自通过用例要求；7/8 个 generation case 的 prompt IDs、generated IDs、归一化文本完全一致。唯一差异仍是红/蓝交替合成视频：prompt IDs 相同，双方重复生成稳定但一个 token 分叉；两边都错误描述成静止红色，因此既不是严格 parity，也不是时序语义通过。单独重复该 case 两轮，分歧可复现；此前 stage/teacher-forced 诊断已定位为两路 logits 近似并列导致的 tie-break，不支持把它归因于 processor/vision/position 错位。
- 完整 Python unittest suite 为 405 项通过；进程内屏蔽 `mlx_vlm` 导入和 `mlx-vlm` distribution 后 402 项通过、1 项 legacy reference 对照跳过。`cargo test --workspace --locked` 为 43 个 GPUI 和 12 个 protocol 测试通过。对临时 app bundle 直接执行 `codesign --verify --deep --strict`，再用其内嵌 Python 检查到 `mlx`/`mlx_lm` 存在、`mlx_vlm` module/distribution/依赖声明不存在，且 runtime 无 Python bytecode；当前 ad-hoc 镜像校验和有效，但未公证。
- 继续尝试覆盖 9B MTP + 图像同请求：对应 `Qwen3.5-9B-MTP-4bit` 权重确实在 Hugging Face cache（136,884,332 bytes），但 snapshot 内文件是指向 cache `blobs` 的 symlink，`describe_model()` 出于路径安全拒绝其越出模型目录。已在 `/private/tmp/minimlx-qwen35-9b-mtp-local-copy` 将其安全复制为普通文件，模型描述/权重完整性和 Runtime MTP 注册均通过；随后实际 Metal `Runtime.infer()` 检查在 automatic approval review 阶段因“stream disconnected before completion”被拒绝，命令未执行。不得将这项登记为通过；待执行审批可用时应使用此普通文件副本重新跑真实图像 MTP 请求。
- 收到用户指出先前贴出的命令实际使用 `Qwen3.5-0.8B`；该结果仅是 smoke，不能算 8B 级验收。随后在可访问 Metal 的执行环境，使用原生 MLX `Qwen3.5-9B-4bit` 重新运行 `tools/compare_qwen35_vision_routes.py --case two_line_ocr --repeat 2`：两轮 legacy 与 MLX-LM/MiniMLX 的 prompt IDs、generated IDs、归一化文本完全一致（`ORCHID 2741\nNORTH GATE`），两侧语义断言通过，MiniMLX OCR streaming 也通过。此结果确认约 8B 级模型上的该单图 OCR 切片；不替代全场景、MTP+视觉或 Qwen4 专属迁移验收。
- 在相同原生 MLX `Qwen3.5-9B-4bit` 与本地配套 `Qwen3.5-9B-MTP-4bit` draft 上，运行 64-token 代码生成并用同一 MLX-LM target 做 greedy AR 对照。修复 `tools/verify_model_support.py` 对模型对象层级的假设后，MTP 与 AR 的 64 个 token IDs 完全一致；MTP 共提议 46 个候选、接受 40 个（87.0%），AR decode 约 50.40 tok/s，MTP decode 约 50.6 tok/s，峰值内存约 9.64 GiB。此项是单提示词文本 MTP 正确性证据，不作普遍性能结论，也不替代视觉 MTP 与 SSD 组合验证。
- 随后在同一个 Qwen3.5-9B 原生 MLX target 上，以 `Runtime.infer()` 和同一合成 OCR 图像/提示分别运行 MTP 与普通解码（24-token 上限）。Runtime 确认第一条启用 MTP，第二条未启用；两条路径均读出 `ORCHID 2741\nNORTH GATE`，生成 token IDs 逐 token 相同，OCR 断言通过。因此 Qwen3.5-9B 的单图 MTP+视觉组合现已通过真实 Metal 切片验证；这不代表 Qwen4、SSD+MTP 或完整多模态场景矩阵已验收。
- 为这轮 Qwen3.5 原生 MLX 结构适配，`tools/verify_model_support.py` 改为从 MLX-LM 外层 `Model.model.language_model` 或 legacy wrapper 中定位 decoder layers；MTP target/边界注入统一指向 MiniMLX 的 target facade。Qwen3.5 vision/MTP/no-VLM focused tests 17 项、Qwen3.8 resolver/Qwen3.5 paging/MTP/Qwen4 MTP focused tests 35 项通过；当前完整 Python unittest suite 405 项通过，脚本 `py_compile` 与 `git diff --check` 通过。
- 内存分流审查发现 Qwen3.8 之前有高内存阈值函数覆盖、也有低内存 lazy+pager 加载器覆盖，但低内存加载器测试使用强制分页，没验证默认 `auto`。现将低内存加载用例改为模拟 auto 决策，并新增 `test_auto_mode_keeps_qwen38_in_regular_load_when_memory_is_sufficient`：高内存必须使用原始 checkpoint、`lazy=False`、不创建/打开 SSD pager；低内存则必须走 lazy loader 和 SSD pager。Qwen3.8 discovery、offload planning、Qwen3.5 paging 与 DeepSeek paging 聚焦 37 项通过；完整 Python unittest suite 406 项通过，`git diff --check` 通过。
- 将上述内存分流测试加入完整 no-mlx-vlm 隔离运行（MetaPath 阻止 `mlx_vlm` 导入，distribution 查询模拟缺失）：403 项通过、1 项 legacy processor reference 跳过。此结果确认新增 auto high/low-memory route 合同在没有 mlx-vlm 的环境下也通过。

### 2026-11-28：Qwen4 quantized hyper-connection prefill parity

- 对已保存的 Qwen4 旧/新路由 stage arrays 做离线逐阶段比较：vision features、注入后的 input embeddings、positions/deltas 完全一致；首层 `attn_hyper_connection.input_mix_weight_down` 的旧路由输出为 320 维，新 MLX-LM 合并投影为 324 维（后 4 维含 block injection）。比较对应的前 320 维，仍有 max abs diff 1.0、RMS diff 0.0492、约 83.4% 元素相同。其后 layer output 的差异逐层增加。故仅用“最终 logits 有近似 tie-break”解释不足；projection reduction 是更早且可定位的差异点。
- 源码确认其路径差异：旧 `Qwen4ExpBatchInvariantForward._hyper_connection()` 通过 `_linear()` 调用 `Qwen3_5BatchInvariantForward._linear()`；量化多 token prefill 会先尝试满足格式/形状条件的专用 `optimized_affine_linear` Metal kernel，再回退到 `singleton_quantized_linear`。锁定的 MLX-LM `GatedResidual.__call__()` 对合并后的 `input_mix_weight_down` 与 `input_mix_weight_up` 直接调用 `QuantizedLinear.__call__()`。已有 MiniMLX 兼容包装只覆盖 GDN `in_proj_a/b` 和 shared expert gate，漏掉 attention/MLP hyper-connection 的 down/up 投影。
- 曾把四个 hyper-connection 投影临时加入 `gather_qmm` 包装，但上面的 Metal 数值对照证明它没有复现旧 optimized affine kernel；已撤回该生产接线，恢复为此前仅包装 GDN `in_proj_a/b` 和 shared expert gate 的状态。撤回后 Qwen4 quantized-projection focused tests 5 项通过。此前完整 Python suite 406 项、无 VLM 隔离 suite 403 项通过的代码合同仍适用；这些 headless 结果不代表本次发现的 numeric parity。
- 随后用宿主 Metal 跑过 synthetic Qwen4 形状对照，但首轮误用了 group size 64。之后只读检查本机 Flash Next `config.json` 确认 hyper-connection 量化为 affine 4-bit、group size 32；因此 group64 的 max abs 4 数值不代表实际 checkpoint 配置，不能据此判定 group32 实际差值。诊断脚本现改用 group32，并将通用 `gather_qmm` 误差 tolerance 与 Qwen4 old-kernel tolerance 分离；Metal 上 group32 专项对照尚未重新执行。旧 optimized affine kernel 与 stock token-row MLX 在 group64 synthetic 上差异很大，说明必须把 legacy optimized kernel 单独当作 reference，不能用 stock per-token 输出替代。此前临时 hyper-connection `gather_qmm` 包装已撤回。下一步在可通过审批的 Metal 会话运行 group32 专项对照，再用原 checkpoint 做端到端验证；任何 synthetic 输出都不能替代完整模型验收。
- 随后尝试在同形状 synthetic 权重上比较 MiniMLX 已有 `row_exact_qmv.quantized_linear` 与旧 optimized affine kernel；自动审批审核因“stream disconnected before completion”拒绝该命令，动作未执行，也未绕过审核。该内核是否复现旧 verifier 仍未知。
- 本轮通过宿主 Metal 只运行了 synthetic projection kernel 检查；完整 Qwen4 checkpoint comparator 未运行。旧 kernel 和 MiniMLX 结果的 numeric discrepancy 仍未修复。下一实现必须先把旧 `optimized_affine_linear` 的实际计算移植成 MiniMLX-owned kernel（或证明等价的 MLX-LM primitive），再用同 shape synthetic check，最后以 Qwen4 checkpoint 端到端复核。Qwen4-Exp 暂无已确认的约 7–9B 同架构 MLX target，不能用 Qwen3.5/Qwen2.5 结果代替。

### 2026-11-28：Qwen4 group32 verifier kernel 复测

- 用宿主 Metal 运行 `tools/check_qwen4_quantized_projection.py --compare-legacy-kernel --tolerance 1e-4 --legacy-tolerance 1e-3`；此 checker 只创建 synthetic 量化权重，不加载 checkpoint。一般的 `gather_qmm` batch-vs-token-row 检查在 group32/64/128 下均通过，最大误差约 `8.1e-6` 至 `1.14e-5`。
- Qwen4 group32、形状 `320 x 10240`、128 token 的旧 `optimized_affine_linear` 对照失败：stock merged Linear vs old kernel 最大绝对误差 3、RMS 0.6992；`gather_qmm(324)[:320]` vs old kernel 最大绝对误差 3、RMS 0.6836；old kernel vs token-row MLX 也最大绝对误差 3、RMS 0.6836。故即使改用实际 group32，`gather_qmm` 仍不能作为旧 verifier 算法的等价替代。
- 单独把 synthetic 激活标准差从 1 缩至 0.1/0.01，最大差异按比例降为 0.28125/0.03125，逐位相同占比仍约 25%。这只能说明数值差异随输入幅度缩放；随机权重与激活不足以说明真实 Qwen4 forward 的影响。
- 随后尝试只从真实 Flash-Next checkpoint 读取第 0 层三组 quantized projection tensors，并使用已保存的激活做局部 kernel 对照；执行因自动审批服务“stream disconnected before completion”而未启动。不得绕过。下一步仍是取得可用审批的 Metal 执行，再决定是否将旧 optimized kernel 移植为 MiniMLX-owned 实现；此项未修复，且没有真实权重结论。

### 2026-11-28：当前工作树隔离与发布 bundle 复核

- 当前工作树完整 Python suite `unittest discover -s Tests -p 'test_*.py'`：406 项通过。Rust `cargo test --workspace --locked`：GPUI 43 项、protocol 12 项通过。
- 进程内阻断 `mlx_vlm` import 与 `mlx-vlm` distribution 后，完整 Python suite：403 项通过、1 项跳过（仅旧 processor reference 比较）；其余仍通过。
- 当前源码 app `/private/tmp/minimlx-vlm-migration-app-audit-20261128/MiniMLX.app` 通过 `codesign --verify --deep --strict`。其内嵌 Python 确认 `mlx`/`mlx_lm` 存在，`mlx_vlm` module、distribution、依赖声明均缺失，runtime 无 `.pyc/.pyo`。App 尚未启动。
- 尝试启动该临时 app 时，Launch Services 报 `kLSNoExecutableErr`，但 bundle 内 `Contents/MacOS/MiniMLX` 存在、为 arm64 Mach-O，Info.plist 的 `CFBundleExecutable` 也为 `MiniMLX`。直接运行进入 GPUI/AppKit 的 `NSApplication.sharedApplication()` 后触发 `EXC_CRASH/SIGABRT`；crash report 显示 `_RegisterApplication`/`GetCurrentProcess` 路径中止，且 `hiservices-xpcservice` 连接无效、`sysmond` 服务缺失。因此本执行会话无法完成 GUI 启动验收，不能把它误记为应用自身启动通过或失败。
- 从当前源码重新建 DMG 时，`hdiutil create` 失败并报“设备未配置”；`diskutil list` 也无法使用 DiskManagement framework，当前执行用户可见的 `/dev/disk*` 节点为只读，且未发现 `create-dmg`、`dmgbuild`、`xorriso` 等替代工具。因此当前源码 DMG 和正式签名/公证包的内容审计仍未完成；此前的旧测试 DMG 不能代替本次工作树构建。
- Qwen4 group32 synthetic old-kernel 数值差异已在上一节记录；真实权重比较审批服务连接失败，未执行。故 Qwen4 投影 parity 与完整视觉迁移仍是代码/运行行为阻断项，不因测试套件通过而关闭。

### 2026-11-28：确认贴入的 0.8B 日志与当前 Metal 可用性

- 用户贴入的终端日志运行路径是 `/private/tmp/minimlx-qwen35-0.8b`，所以该次只属于 smoke，不能算作约 8B 模型调试结果。
- 约 8B 的主调试 checkpoint 应使用本机原生 MLX `Qwen3.5-9B-4bit` 或 `Qwen2.5-VL-7B-Instruct-4bit`，两者均已核实 safetensors `format=mlx`；前者用于 Qwen3.5，后者用于 Qwen2.5-VL。相关既有设备回归已在上文按用例及限制记录。
- 本次会话重新探测 `.venv` 中的 `mlx.core`，导入时返回 `[metal::load_device] No Metal device available`。因此本次无法重新加载 7–9B checkpoint；不能把此前的设备日志描述为本次重跑，也不能以 0.8B 替代。应在可访问 Apple Metal 的执行会话继续 7–9B 模型级验证。

### 2026-11-28：定位 Qwen4 量化投影 parity 的实际 legacy dispatch

- 直接追踪锁定 mlx-vlm 的 `Qwen4ExpBatchInvariantForward._linear()`：它继承 Qwen3.5 verifier 的 `_target_verify_linear()`；对 3D 多 token affine 量化线性层，实际先尝试 `_target_verify_optimized_affine_linear()`，仅在设备/形状不满足时才退到 `singleton_quantized_linear()`。因此先前把问题仅归到“单 token qmm 与批量 qmm”并不完整；生产迁移适配器当前只实现 singleton `gather_qmm`，没有复制 legacy 优先使用的 Metal verifier kernel。
- legacy optimized kernel 的适用合同为 affine 4/5/8-bit、有 quantization biases、scales/biases dtype 与输入相同且为 bf16/fp16，`K % 512 == 0`、`N % 8 == 0`，并要求 Metal GPU。Qwen4 Flash-Next 首层 hyper-connection down projection 的 320×10240、4-bit group32、bf16 输入满足静态形状/dtype 条件；因此在目标设备上理应进入旧 optimized kernel。新旧对齐需移植该 MiniMLX-owned kernel，或在 MLX-LM 实现同一算术/舍入顺序的 primitive；单纯把 324 输出拆出前 320 行再调用 `gather_qmm` 已由此前 synthetic 检查证明不等价。
- 当前会话没有 Metal device，无法验证移植后的 GPU 数值。没有据此改动生产 dispatch；下一步先把 legacy kernel arithmetic 与调度合同收敛成独立 MiniMLX 实现和静态/CPU 可测合同，再在 Metal 上用约 8B 原生 MLX checkpoint校验共享的 Qwen vision 路径，并仅用真实 Qwen4 target 做该专属 parity 验收。

### 2026-11-28：MiniMLX-owned Qwen4 affine verifier 切片

- 新增 `qwen4_affine_verifier.py`，仅保留 Qwen4 使用的 affine 4-bit、group32/64/128 token-tiled Metal projection；tile arithmetic/indexing 对照锁定 mlx-vlm 0.7.2 源码逐行比对（去除源码缩进后 59/59 行一致），不导入 `mlx_vlm`。量化格式、group size、量化 scales/biases 形状、输入宽度、bf16/fp16、N/K 对齐及 Metal device 都有 fail-closed 检查。
- 扩展 MLX-LM Qwen4 投影适配器：包装 decoder 的 attention/MLP hyper-connection down/up 投影以及既有 gate；对 sanitizer 合并后的 324 行 down 投影，在条件满足时以前 320 行调用旧合同 verifier，4 行 injection 通过与 legacy fallback 相同的 `gather_qmm`，再拼回 MLX-LM 预期布局。其他形状/格式沿用原 MLX-LM 路径。
- 新增 Metal dispatch/shape guard 与 320+4 row split 合同测试；Qwen4 verifier/projection 聚焦测试 10 项通过，完整 Python headless suite 411 项通过，Python 编译、source body 对照与 `git diff --check` 通过。`tools/check_qwen4_quantized_projection.py` 已扩展为直接比较旧 optimized affine kernel、MiniMLX 新 fast path、320+4 split wrapper 与 legacy singleton injection，供有 Metal 的设备运行；本会话未运行该 kernel 检查。`NOTICE` 已补齐新 kernel 来源归属。
- 本会话无法访问 Metal；这些合同和源码对照不证明 Metal kernel 可编译、真实 Qwen4 projection parity 或性能正确。该适配暂为待设备验证的生产候选；需在可用 Metal 的本机，以真实 Qwen4-Exp checkpoint 先做三类 hyper-connection 投影数值对照和逐层 logits，再决定是否保留/调整此路由。约 7–9B MLX 模型只覆盖共享 processor/vision 路径，不能代替此 Qwen4 专项门槛。
- 仅解析本机 Flash-Next safetensors shard header（未读取/物化 tensor data）确认 target layer 0 实际 checkpoint 布局：`input_mix_weight_down` 的 weight/scales/biases 是 `[320,1280]` / `[320,320]` / `[320,320]`，`block_inject_weight` 是 `[4,1280]` / `[4,320]` / `[4,320]`，`input_mix_weight_up` 是 `[10240,40]` / `[10240,10]` / `[10240,10]`；config 为 `hc_count=4`、`hc_lowrank=320`、`hidden_size=2560`。因此 320+4 拆分精确对应实际 MLX-LM sanitizer 按输出行拼接 quantized weight/scales/biases 的布局；up 投影 K=320，不满足 legacy kernel 的 K%512 条件，自动保留 singleton fallback。
- 当前源码重新构建 ad-hoc `.app` 至 `/private/tmp/minimlx-qwen4-affine-audit/MiniMLX.app`。`codesign --verify --deep --strict` 通过；app 内 runtime 检出 `mlx_lm`，`mlx_vlm` 模块与 distribution 缺席，新的 `qwen4_affine_verifier.py` 源码随 app 一同打包，runtime 无 bytecode。app GUI 未启动（本会话无法访问 AppKit/Metal）；紧接的 DMG 阶段仍被 `hdiutil create` 以“设备未配置”拒绝，故没有当前源码 DMG，也不算最终发行包验收。

### 2026-11-28：约 8B 视觉对照强制检查原生 MLX 权重格式

- 用户指出此前 0.8B 运行不能代表约 8B 迁移调试。本轮确认主回归模型应为 `mlx-community/Qwen3.5-9B-4bit`，补充模型为 `mlx-community/Qwen2.5-VL-7B-Instruct-4bit`；逐一读取两个 checkpoint 的所有 safetensors header，全部明确标记 `format=mlx`。
- 更新两个模型对照入口，运行前检查每个本地 safetensors shard 的 header 与 `__metadata__.format == "mlx"`；遇到普通 HF/缺少格式标记/损坏 header 会在模型加载前拒绝，避免把权重格式错误当成后端迁移问题。两个现有 MLX checkpoint 均通过预检，合成 `format=pt` 文件均被拒绝；脚本 `py_compile` 与 `git diff --check` 通过。
- 当前执行环境仍无法初始化 `mlx.core`（`No Metal device available`），因此本轮没有声称完成 7–9B 推理复跑；上一条完整 headless suite 为 411 项通过。真实 Metal 对照仍是迁移验收门槛，使用约 9B 原生 MLX Qwen3.5 checkpoint 对比旧 VLM 与新 MLX-LM/MiniMLX 的图像、视频、streaming 与 token 一致性。

### 2026-11-28：接通 Qwen4-Exp 的 MLX-LM SSD 专家分页路由

- 源码审计发现 Rust 在内存不足时会选中 Qwen4 `.minimlx-ssd` 副本，但 `StandardTextAdapter` 的 SSD 自定义加载器只识别 Qwen3.8；Qwen4 副本此前会落回普通 MLX-LM loader，而该 loader 不读取 `resident-*.safetensors`。同时专家索引把副本里的 `switch_mlp` 权重错误映射为 `experts` 名称，无法对应 MLX-LM Qwen4 的实际模块。
- Qwen4 descriptor 指向 `.minimlx-ssd` 时现接入 MiniMLX 惰性专家执行器；索引按 `model_type=qwen4_exp` 映射到 `model.layers.N.mlp.switch_mlp.E.*`。普通源模型路径不触发此分支，继续使用标准 `mlx_lm.load()`，保持“内存够时普通加载、内存不足且已选择分页副本时 SSD 分页”的分流。分页 MoE 默认缓存从通用 `MINIMLX_EXPERT_CACHE_GB` 读取，未配置时为 12 GiB。
- Qwen4 repacker 过去会无条件从 resident 权重剔除 PLE shards；现在仅对已验证的 4-bit affine/NVFP4 PLE 布局生成分页副本，其他格式 fail closed，避免生成缺 PLE 权重但仍可被误加载的副本。新增 Qwen4 专家索引、分页副本、缓存路由与高内存普通加载合同测试；完整 Python suite 416 项通过，单独无 `mlx-vlm` 运行合同 3 项通过。
- 当前会话没有 Metal device，因此尚未在真实 Qwen4 checkpoint 上验证惰性专家 forward、PLE 数值或吞吐；该分页实现仍需设备级验收。该限制与约 7–9B Qwen3.5/Qwen2.5 共享视觉路由的检查点分开记录，不能互相替代。
- 继续核对 Qwen4 视觉与 SSD 组合时发现 repacker 原先丢弃了原始 safetensors index，而 Qwen4 视觉 backend 通过该标准 index 定位 vision tower 权重。现由 Qwen4 repacker 为 resident shards 生成标准 `model.safetensors.index.json`（只列 resident tensors，不把 SSD 专家或外置 PLE 错列为普通权重）；使用完整合成 Qwen3.5-compatible vision tensor schema 检查分页目录，所有权重 key/shape 和 shard 路径均通过 inspector。Qwen4 paging/runtime focused tests 19 项通过；随后完整 Python suite 417 项通过，独立无 VLM Runtime suite 3 项通过。基于最新源码重新构建 ad-hoc app 并核验签名、MLX-LM 存在、mlx-vlm 模块/distribution/requirement 缺席以及无 bytecode；DMG 仍在系统 `hdiutil create` 阶段报“设备未配置”。真实 Qwen4 checkpoint 的 vision tower + pageable target 整体生成仍待 Metal 验收。

### 2026-11-29：复核 8B 级 MLX 样本与无 VLM 回归

- 检查本机 Qwen3.5-9B 与 Qwen2.5-VL-7B 两个 checkpoint 的 `config.json` 和所有 safetensors headers：架构分别为 `qwen3_5`、`qwen2_5_vl`，所有权重 shard 均为原生 MLX `format=mlx`。用户贴入的 `compare_qwen35_vision_routes.py` 日志路径是 0.8B，因此只作为 smoke；不纳入 7–9B 迁移验收。当前会话探测 MLX 时仍报 `No Metal device available`，这轮未运行任何 7–9B Metal inference。
- 当前源码完整 headless suite 417 项通过。额外聚焦的无 VLM Runtime、Qwen3.5 vision route、Qwen2.5-VL adapter 共 37 项通过。`git diff --check` 通过。
- 再次使用 comparator 的原生格式预检和 MiniMLX registry 解析这两款本机模型：Qwen3.5-9B 为 `qwen3_5` / `Qwen3_5ForConditionalGeneration` / 5.54 GiB；Qwen2.5-VL-7B 为 `qwen2_5_vl` / `Qwen2_5_VLForConditionalGeneration` / 5.25 GiB。两者都由真实 safetensors header 确认 `format=mlx`。此项只证明验收样本选对且 registry 可识别，不代表本轮完成了模型推理。
- 用户贴入的最新终端日志实际仍使用临时 Qwen3.5-0.8B checkpoint；按用户要求不将其作为模型级调试依据。继续排查发现 Qwen3.5 MLX-LM 视觉路径未调用视觉优化 overlay 的安装入口，导致其视觉特征缓存保持未初始化。将旧 `install_vlm()` 改为 `install_vision()`，并在优化 overlay 启用时由 MiniMLX 视觉路径调用；未启用 overlay 时仍允许正常多模态路由。新增两条路由/缓存回归，全量 Python suite 420 项通过，`git diff --check` 通过。原生 MLX 7–9B checkpoint 已在本机，但当前会话无 Metal device，本轮仍无法做 7–9B 新推理；需在可访问 Metal 的会话用 Qwen3.5-9B 复跑视觉缓存命中与 legacy 对照。
- 进一步检查发现 MTP 加载分支会在普通 overlay 初始化之前提前返回，导致 MTP + 视觉组合仍漏掉视觉缓存。将 overlay 构建抽成共享初始化步骤，普通与 MTP 加载都复用；MTP 分支只启用视觉 overlay，不安装普通文本生成 hook。新增组合回归后，全量 Python suite 421 项通过；在运行时禁用 `mlx_vlm` import 和 distribution 查询后，418 项通过、1 项 legacy reference 测试按预期跳过。以当前源码重建 ad-hoc app `/private/tmp/minimlx-vlm-removal-final-20261129/MiniMLX.app`：签名严格验证通过，bundle 内嵌 Python 可发现 MLX/MLX-LM、找不到 VLM module/distribution/依赖，且 `Runtime()` 成功初始化；DMG 阶段仍因系统 `hdiutil` 报“设备未配置”失败，故无 DMG。当前会话无 Metal，约 9B 权重的视觉/MTP 实机验证仍未完成。
- 对上述同一源码 app 在隔离目录以提升权限重试 `hdiutil` 后成功创建临时 ad-hoc 镜像 `/private/tmp/minimlx-vlm-removal-final-20261129/MiniMLX-migration-test.dmg`。`hdiutil verify` 校验和有效；只读挂载后镜像内 app 的 `codesign --verify --deep --strict` 通过，内嵌 Python 再次确认 MLX/MLX-LM 存在、VLM module/distribution/requirement/provider/backend 不存在且 Runtime 初始化成功，之后已卸载镜像。该结果闭环了迁移版 DMG 内容审计，但不等同于 GUI 启动或 Developer ID 签名、公证与公开发行验收。
- 使用当前工作树重新运行 `tools/package_macos.sh`，将输出隔离到 `/private/tmp/minimlx-vlm-removal-20261129/`：staging 依赖断言和 Rust release build 通过，生成的 ad-hoc app 通过 `codesign --verify --deep --strict`。从新 app 的内嵌 Python 验证 `mlx`、`mlx_lm` 存在，`mlx_vlm` 模块与 `mlx-vlm` distribution 均缺席，runtime 无 Python bytecode。随后 `hdiutil create` 仍以系统错误“设备未配置”失败，未生成 DMG；因此这证明当前源码的 app bundle 不带 VLM 运行时，不证明 DMG 或正式签名/公证发布物已完成。
- 本轮再按当前工作树构建隔离 app `/private/tmp/minimlx-current-migration-audit/MiniMLX.app`：Python staging 的 VLM 依赖断言、Rust release build、Info.plist 检查及 app 签名均通过；独立核验 bundle 内 `mlx` 和 `mlx_lm` 可发现，`mlx_vlm` 模块、distribution、所有 distribution requirement 均不存在，runtime 文件树无 VLM 包/元数据命中。使用 app 内 Python 初始化 `Runtime` 也通过；发现的后端为 `dflash`、`mlx-audio`、`mlx-lm`，Qwen2.5/Qwen4/通用 MLX-LM 视觉 runtime 均注册，VLM runtime/provider 均未注册。`hdiutil create` 仍报“设备未配置”，所以未产出 DMG。
- 移除生产 MoE pager 中 Qwen3.5 VLM 专属的 `model.model.language_model.layers` 路径兼容；经核对锁定 MLX-LM 的 `qwen3_5/model.py`，当前模型树为 `model.language_model.layers`。纯 Python 的 checkpoint 路径映射移至 `qwen35_paging.py`，只映射 MLX-LM 树到原生 checkpoint key；新增回归确认新路径正确且旧 VLM 路径不再被改写。Qwen3.5 SSD 套件 12 项、全量 Python suite 418 项通过。
- 用该代码变更后的当前工作树再次构建 app：产物 `/private/tmp/minimlx-current-migration-audit-2/MiniMLX.app`，签名验证和内嵌 Python Runtime 初始化通过；确认 MLX/MLX-LM 存在，VLM 模块、distribution、依赖、Runtime backend/provider 均缺席。DMG 阶段仍因本执行环境 DiskManagement framework 不可用而失败（`hdiutil: create failed - 设备未配置`）。
- 在当前开发环境用 import/distribution blocker 模拟干净安装：允许测试显式注入的 fake modules，但对未注入的 `mlx_vlm` 和 `mlx-vlm` metadata 均 fail closed。完整 headless suite 415 项通过，1 项基于旧 VLM reference 的 processor 对照按设计 skip；该检查确认测试集与 Runtime 在没有 VLM 安装的环境下可以运行。
- 使用最新隔离 `.app` 的内嵌 Python 对本机 15 个 checkpoint descriptor 分别解析 TEXT/IMAGE/VIDEO 请求；所有可解析模型均未命中 VLM provider/backend，注册家族选择 MLX-LM 或 MiniMLX adapter，其他请求按能力报告缺失/不支持。该静态解析检查未加载任何权重，不替代 7–9B Metal 推理和逐家族 parity。
- 更正相关资料：Gemma4 性能表明确标为迁移前 legacy 路由；Qwen3.5 family 资料注明旧上游指导不代表 MiniMLX 当前 runtime；媒体模块说明 OpenCV 已由 MiniMLX 显式依赖。
- 使用原生 MLX `Qwen3.5-9B-4bit` 跑 `two_line_ocr --repeat 2` 时，未启用优化 overlay 的 MLX-LM/MiniMLX 与旧路线两轮 prompt IDs、generated IDs、OCR 文本一致，stream OCR 也通过。复核发现 comparator 手动计划漏选产品默认 overlay，因此这轮未覆盖视觉 feature cache。已修正 comparator 以包含默认 overlay，并要求重复 OCR 后确认 cache miss/store/hit；这暴露出 overlay 仍导入不存在的 `mlx_lm.models.gated_delta`。对照锁定 MLX-LM 0.32.3.dev28 源码后，将 GDN prefill hook 移至 Qwen3.5 layer module 导入的 `gated_delta_update`，并让 decode、mask、不匹配形状及其它 recurrence mode 回退给 MLX-LM。新增专项合同测试；完整 suite 423 项通过，无 VLM import/distribution 环境 420 项通过、1 项 legacy reference skip。当前源码 app `/private/tmp/minimlx-vlm-removal-final-20261129-gdn/MiniMLX.app` 签名和内嵌 Runtime 依赖检查通过；DMG 阶段仍报“设备未配置”。修正 overlay 后的 9B 实机重跑曾请求自动审批，但审批服务在完成前连接中断，命令未执行；overlay-on 的 9B parity 与 cache miss/store/hit 仍待实测。
- 随后在提升权限的本地打包环境重新执行当前源码 `tools/package_macos.sh`，成功生成临时 ad-hoc DMG `/private/tmp/minimlx-vlm-removal-current-20261129/MiniMLX-0.1.2-test-arm64.dmg`。打包 staging 断言、Rust release build 与 Info.plist 检查通过；`hdiutil verify` 校验和有效。只读挂载镜像后，镜像内 app 严格签名验证通过，内嵌 Python 可发现 `mlx`/`mlx_lm`、不能发现 `mlx_vlm` 模块或 `mlx-vlm` distribution，随后成功卸载。`cargo test --workspace --locked` 为 55 项通过；再次运行 Python 全量 unittest 为 423 项通过，在拦截 VLM import/distribution 的环境下为 420 项通过、1 项 legacy reference skip。该 DMG 未公证；9B overlay-on 实机验证及 Qwen4/DeepSeek 模型级等价仍未完成。
- 直接使用该 DMG 内的 Python 初始化 `Runtime()` 成功，发现的后端为 `dflash`、`mlx-audio`、`mlx-lm`；对本机原生 MLX Qwen3.5-9B 与 Qwen2.5-VL-7B 的 TEXT/IMAGE 请求均解析为 supported，分别落到各自的 MiniMLX/MLX-LM 视觉 route，没有 VLM provider/backend。此项是打包后的真实模型元数据发现与路由验证，不加载权重，也不代替 7–9B Metal generation/parity。
- 对本机真实 Qwen3.8-27B target（16.05 GB 权重）及其独立 MTP（0.239 GB）/DFlash（3.849 GB）checkpoint 使用 registry/resolver 做不加载权重的组合检查：默认计划允许两种加速能力，单独请求 MTP 或 DFlash 时均解析为 supported，且计划只选中请求的那一种。此证实实际 checkpoint metadata 路由没有把 MTP 和 DFlash 合并或互斥写死；未据此宣称 27B 推理通过。
- 将 safetensors checkpoint admission 估算从顶层导入 MLX/Metal 的 `moe_expert_offload` 执行模块移入纯 Python `moe_offload_planner`；分页 runtime 的旧入口保留为兼容包装，Qwen3.5 与通用 MLX-LM/DeepSeek 规划器改用纯估算器。这样内存足够/不足的 admission 可只读取配置与 safetensors header，不需初始化 GPU。新增回归覆盖不导入 MLX、专家最低常驻数、不完整专家层不虚报节省，以及 `mtp_resident` 时不把 MTP draft 专家算作可卸载空间；规划/分页定向测试 29 项通过。对本机真实 Qwen3.5-35B-A3B-4bit（20.39 GB 权重）按合成 64 GB 主机快照检查：可用 60 GiB 时普通常驻加载，18 GiB 时选择 SSD 分页、专家常驻比例 65.8%、估算峰值 16.49 GiB；该检查未加载模型权重，是预算策略模拟，不是 35B generation 验收。最新全量 Python unittest 426 项通过；屏蔽 VLM import/distribution 后 423 项通过、1 项 legacy reference 测试跳过。当前源码 app/DMG 重建请求因自动审批服务连接错误未执行；因此新估算器尚未进入已审计 DMG。

### 2026-11-29：核实 DeepSeek V4.1 的 MLX 验收 checkpoint

- Hugging Face 上存在原生 MLX、`deepseek_v41` 架构的 [`mlx-community/DeepSeek-V4.1-Flash-1017-oQ2e-mtp`](https://huggingface.co/mlx-community/DeepSeek-V4.1-Flash-1017-oQ2e-mtp)。其模型卡说明 checkpoint 包含 552B backbone、Engram、vision encoder、multimodal aligner 与 DSpark MTP；文件页显示仓库约 313 GB。模型卡示例目前建议经 `mlx-vlm` 加载，这说明它可用于验证 MiniMLX 对该 MLX 权重的接管，不代表它已能由本项目完成加载。
- 当前模型目录没有 DeepSeek checkpoint；此机模型盘剩余空间不足以下载该仓库。未启动下载，也未把 Qwen3.5/Qwen2.5 的 7–9B 结果冒充 DeepSeek 验收。DeepSeek MLX-LM target、视觉与 SSD 代码现阶段只有静态/合成合同证据；真实 checkpoint 权重映射、普通/分页行为、文本/图像生成、cache 和 MTP 等价仍是未完成验收项。需将该 checkpoint 放在有足够可用空间的外置卷后，才能进行模型级验证。

### 2026-11-29：复核原生 MLX 7–9B 调试入口

- 用户指出此前贴入的运行日志实际使用 `Qwen3.5-0.8B`，并要求改用原生 MLX、约 8B 的模型调试。本轮再次检查本机 checkpoint：`mlx-community--Qwen3.5-9B-4bit` (`qwen3_5`) 与 `mlx-community--Qwen2.5-VL-7B-Instruct-4bit` (`qwen2_5_vl`) 均各有 2 个 safetensors shard，全部 metadata 标记 `format=mlx`。Qwen3.5-9B 为 Qwen3.5 路由的模型级主样本，Qwen2.5-VL-7B 是补充家族样本。
- 重新查看 `tools/compare_qwen35_vision_routes.py --help`，确认参数顺序为 `--case two_line_ocr --repeat 2 <model_dir>`；因此本机正确的 9B 命令为 `PYTHONPATH=python .venv/bin/python tools/compare_qwen35_vision_routes.py --case two_line_ocr --repeat 2 "$HOME/.minimlx/models/mlx-community--Qwen3.5-9B-4bit"`。本会话导入 `mlx.core` 仍明确报 `No Metal device available`，所以没有执行/声称执行这次 9B 推理。
- 为避免再把 0.8B 或非 MLX checkpoint 误当模型级结果，新增 `tools/run_qwen35_9b_vision_migration_check.sh`：预检 Qwen3.5 架构、所有权重 shard 的 `format=mlx`、MLX/Metal 可用性及开发环境 legacy reference，然后执行上述双轮 OCR、cache miss/store/hit 与 streaming 对照，并保存完整日志。`bash -n`、`--help` 与 `git diff --check` 通过；未在无 Metal 会话执行推理。
- 实际运行该脚本到预检阶段，确认它在 `mlx.core` 返回 `No Metal device available` 时明确停止，未加载 checkpoint、未开始对照，也没有把环境错误归因为模型不支持。
- 当前源码测试复核：完整 Python suite 426 项通过；在进程内屏蔽 `mlx_vlm` import 以及 distribution/version 查询后，423 项通过、1 项旧 VLM reference 对照按预期 skip；针对纯估算器、Qwen3.5 SSD 与 offload planning 的 32 项聚焦测试通过，`git diff --check` 通过。这些 headless 测试不替代 Metal 上 9B 视觉路由、默认优化 overlay/cache、MTP 与真实生成的设备验证。
- 用户实际运行 9B overlay-on comparator 后，legacy 两轮 OCR 与 streaming 均通过且稳定；MiniMLX 在 GDN prefill overlay 安装时失败，错误为“no linear-attention layers”。本机 checkpoint 配置明确列出 32 层中的 24 层为 `linear_attention`，锁定 MLX-LM 的 Qwen3.5 target 将它们放在 `model.language_model.layers`（经 loader 对象则为 `model.model.language_model.layers`）；旧 hook 只检查 `model.language_model.model.layers`，错取 wrapper 层级，导致实际存在的 GDN 层被漏掉。现改为遍历有限的 `model`/`language_model`/`text_model` wrapper 边并按真实 `linear_attn` layer 结构定位；新增原生 MLX-LM 对象树合同用例。GDN overlay focused tests 3 项通过，当前完整 Python suite 427 项通过；无 VLM import/distribution 环境 424 项通过、1 项旧 reference 测试按预期 skip，`git diff --check` 通过。仍须在用户的 Metal 主机重跑同一 9B 脚本，验证真实对象路径、overlay 安装、OCR parity 与 cache miss/store/hit；本轮没有将层级回归用例等同于设备验收。
- 用户在 Metal 主机复跑后，legacy 与 MiniMLX 两轮 OCR、streaming 结果均正确；唯一失败项是视觉特征缓存 hit/miss/store 指标全为 0，但缓存 entries 为 1。追踪实际调用链发现根因：`Qwen35PerformanceOverlay.install_vision()` 创建的 `VisionFeatureCache` 只保存在 Overlay 上，而迁移后的 `Qwen35VisionBackend.prepare_mlx_image_embeddings()` 从 Adapter host 的 `_vision_feature_cache` 读取，因此统计端和真实视觉处理端没有共享同一缓存实例。现将 Overlay 创建的缓存显式挂到 host Adapter；缓存自身在 `get/put` 处计数，Overlay 指标直接读取这份缓存的计数，避免通过旧 VLM 形状的生成 helper 统计。新增测试覆盖共享实例、真实 get/put 计数及 clear 重置；Qwen3.5 vision route/GDN 与 cache 聚焦测试 21 项通过，完整 Python unittest 429 项通过，`git diff --check` 通过。需在 Metal 主机再运行 `tools/run_qwen35_9b_vision_migration_check.sh`；验收应看到 miss≥1、store≥1、重复图像 hit≥1，同时 OCR/stream parity 通过。尚未把该真实模型验收记为通过。
- 用户再次在 Metal 主机运行 `tools/run_qwen35_9b_vision_migration_check.sh`：原生 MLX Qwen3.5-9B 的 legacy 与 MiniMLX 两轮 OCR 全部为 `ORCHID 2741 / NORTH GATE`，prompt token IDs 与 generated token IDs 相同，repeat stability 均通过；MiniMLX feature cache 为 `hits=1, misses=1, stores=1, entries=1`，stream OCR 两边也都通过。故默认优化 overlay 下 Qwen3.5-9B 图像生成、重复缓存和 streaming 的模型级迁移验收现已通过。全量 Python suite 429 项通过；这条设备验证不替代 Qwen4、DeepSeek 及 MTP/SSD 组合的剩余验收。
- 最终范围内验收：Qwen4 route、paging、MRoPE、MTP 与无 VLM Runtime 聚焦测试 35 项通过；本次屏蔽 `mlx_vlm` import 和 `mlx-vlm` distribution 后完整 Python suite 426 项通过、1 项旧 processor reference 测试跳过；正常全量 suite 429 项通过。使用当前源码运行打包脚本后，staging 依赖断言、Rust release build、Info.plist 与 ad-hoc app 签名均通过；脚本内的 `hdiutil create` 在当前受限执行环境报“设备未配置”。经提升的本地磁盘镜像操作重试后，生成 `/private/tmp/minimlx-mlx-vlm-acceptance-20261129/MiniMLX-acceptance.dmg`；`hdiutil verify` 校验通过，只读挂载检查 DMG 内 app 的严格签名、MLX/MLX-LM 模块可发现、`mlx_vlm` module/distribution/requirements 缺席、Runtime 初始化及 legacy provider 缺席均通过，随后正常卸载。此为 ad-hoc 迁移验收包，不是 Developer ID 签名/公证发行包。当前普通执行会话没有 Metal，因此没有运行 Qwen4 大 checkpoint 推理；按本轮用户确认的范围不要求下载/加载 DeepSeek checkpoint，也不把这两项未做模型级验证列为依赖迁移阻塞。迁移目标限于生产依赖移除与上述代表性路径验收，已经闭环。
