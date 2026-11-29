# MiniMLX 的 mlx-vlm 依赖面审计

> 状态说明（2026-11-28）：本文主体包含迁移过程中的逐日源码核对与历史路由快照，
> 段内出现的“当前”指记录当日，不代表仓库现状。最新状态以
> [`MLX_VLM_Reduction_Plan.md`](MLX_VLM_Reduction_Plan.md) 为准：生产 Runtime/provider
> 已无可执行 mlx-vlm 导入或 fallback；MLX-LM target + MiniMLX vision components 是当前
> 路径。`tools/` 中保留 legacy 实现仅用于本地对照，不进入 app runtime。本轮完整 Python suite 406 项通过；拦截 `mlx_vlm` 导入和 distribution 查询后 403 项通过、1 项 legacy-reference 测试跳过；`cargo test --workspace --locked` 55 项通过。约 7–9B 且 safetensors `format=mlx` 的 Qwen3.5-9B 和 Qwen2.5-VL-7B 已在本机完成当前源码视觉对照；Qwen3.5 9B 单图 MTP 与普通解码的生成 token 完全一致，红蓝视频仍存在稳定的近似 tie-break token 差异，Qwen2.5 混合图像+视频仍有 legacy 空输出差异，后两者均未记作严格 parity。构建的 ad-hoc `.app` 内嵌 Python 已直接确认无 `mlx_vlm` module、distribution 或依赖声明；临时测试 DMG 校验和有效，但未公证且不是公开发布物。本轮 DMG 重挂载失败，app bundle 已单独检查。Qwen4 模型级 parity 与 DeepSeek 真实 checkpoint 仍未验收，详见迁移计划。
>
> 历史设备验收：较早的 Qwen3.5-9B/Qwen3.8-27B/Qwen3.5-35B 图像与视频对照记录见下文。2026-11-27 使用 Qwen3.5-9B 对合成红蓝交替视频做单场景两轮复核时，两路 prompt IDs 相同且各自稳定，但一个生成 token 不同；两边都误答成静止红色。该场景目前不算严格 parity，也不证明视频时序理解正确。Qwen2.5-VL 本地 7B checkpoint 重复两轮后，单/双图、时间戳视频 generation，以及单图/视频 streaming 均逐 token 稳定一致；混合图像+视频旧路径两轮均为空，新路径两轮均稳定输出，故该两项记录为 legacy 行为差异而非严格 parity。Gemma4 修复 MLX-LM target 内 `input_embeddings` 缩放后，8 组图像/双图/视频生成 prompt IDs、generated IDs 与归一化文本逐例一致；视频和 OCR streaming 文本也一致。颜色 gold probe 两条路径都回答 pink、共同未通过 gold needle，不计作迁移差异或 gold 通过。该阶段 headless suite 曾为 358 项；当前为 388 项。生产 Runtime/provider 不再导入或选择 mlx-vlm；requirements 不含依赖，ad-hoc DMG 实际挂载核验确认包与 metadata 均不存在。正式 Developer ID 公证发布物状态见迁移计划。

## 审计原则

目标是按程序子系统移除 `mlx-vlm` 影响：先列出 MiniMLX 运行时依赖它的工作，再核对锁定的 MLX-LM revision 是否已经通过不同接口提供同等能力。接口名字不同不等于功能缺失。只有检查 MLX-LM 的实现、调用方和数据/cache contract 后，才能决定复用、加薄适配层或自行实现。

仓库 `requirements-runtime.txt` 锁定 MLX-LM Git revision `e2b5bbd3bd9d186dea895e60802aa765e70b9d93`。当前工作区 `.venv` 的 distribution metadata 为 `mlx-lm 0.32.3.dev28+ge2b5bbd3b`，`direct_url.json` 确认安装 commit 正是上述锁定 SHA；MLX 为 `0.32.4`，mlx-vlm 为 `0.7.2`。以下源码发现对应此锁定 revision，不是此前误写的 0.31.3。

当前已确认 MLX-LM 不只是文本生成库：它包含 `mlx_lm.processors.load_processor`、processor registry、模型 `embed_inputs`、`stream_generate(input_embeddings=...)`、多模态 CLI/server 流程、通用 draft-model speculative decoding、prompt cache 类型，以及 Qwen、MoE、DeepSeek、Qwen4-Exp 模型目录。此前把若干能力写成“没有等价接口”过于武断，本审计已更正。

### 视觉模型目录与实际视觉能力（锁定 MLX-LM revision）

不能把“存在 VLM 命名的 MLX-LM model class”当作视觉推理已实现。直接检查本机锁定源码得到：`qwen2_vl.Model` 与 `qwen3_vl.Model` 只包装语言模型；两者 checkpoint sanitizer 都明确丢弃 `model.visual.*` 权重，Qwen2-VL sanitizer 注释说明视觉 encoder 尚未运行。Qwen4-Exp sanitizer 同样丢弃 `model.visual.*`、`visual.*`、`vision_tower.*`，且注明这是 text-only port。DeepSeek V4.1 text sanitizer 也丢弃视觉权重。它们可以复用 target/text/cache/生成底层，但不能单独替代原 provider 的图像能力。

MLX-LM 的多模态通用契约是 processor → `model.embed_inputs(...)` → `stream_generate(input_embeddings=...)`，但锁定 processor registry 只有 `inkling2`、`muse_spark`；某个 model family 有 vision config 或 text model class，并不自动意味着 processor、vision tower、权重加载和 embedding merge 都存在。迁移每个视觉家族时按这四段分别查证，再判断 MiniMLX 是否只需补 processor/tower glue，不能只看 `MODEL_REMAPPING` 或模型目录名。

当前通用 VLM fallback 的已验证支持矩阵包含 `mlx-community/gemma-4-12B-it-4bit` 文本生成。锁定 MLX-LM 的 `MODEL_REMAPPING` 将 `gemma4_unified` 映射到 `gemma4`，源码注释称其为 encoder-free 变体；`models/gemma4/checkpoint.py::sanitize()` 明确过滤 `vision_tower`、`multi_modal_projector`、`audio_tower`、`embed_audio`、`embed_vision`、`vision_embedder`。因此该加载路径可替代 Gemma4 text target，但不会保留统一 checkpoint 的图像/音频编码权重。另一方面，mlx-vlm 的 `gemma4_unified` 实现将视觉输入变成 patch/2D position IDs，再由轻量 `VisionEmbedder` 与 `embed_vision` 投影到语言空间；本机已下载的 Gemma4 checkpoint 的 safetensors index 确认这些权重存在。下一步若要替代通用 provider 且保留其图像请求能力，应让 MiniMLX 使用 MLX-LM Gemma4 text target，并在 MiniMLX 中装配这组视觉输入/embedding 模块和 processor；不能只将 Gemma4 整体路由到 `mlx-lm.load()`。由于 runtime 每个模型实例只绑定一个 family/backend，单独把 text 请求切到 MLX-LM 也会破坏后续 image 请求的同实例约束。

本机 Qwen2.5-VL-7B checkpoint 进一步验证了这个边界：index 有 1,125 个权重，其中 390 个 `vision_tower.*` 视觉权重。MLX-LM `qwen2_vl.Model` 只封装 `Qwen2Model`；checkpoint sanitizer 在 `upgrade_mlx_layout()` 中跳过 `vision_tower.*`，而 VisionModel、processor、MRoPE 和视觉特征合并都不存在于该上游目录。mlx-vlm 对应实现还包含 Qwen2.5 特有的局部窗口排列、每隔若干层全局注意力和 inverse window reorder，因此迁移不能直接复用 Qwen3.5 tower。当前 MiniMLX 已安装该 checkpoint；Qwen2.5-VL 的权重 schema、窗口索引/processor contract 与 MLX-LM Qwen2 text target 已接通，单/双图短 greedy generation 也有 Metal 输出对照。其余完整模态、cache/streaming 和加速组合验收后，才能整体切换该模型的 provider。

### MLX-LM loader 与 MiniMLX SSD 分页边界（锁定 revision）

检查 `mlx_lm.utils.load_model()` 的实现后确认，`lazy=True` 不是 SSD paging：loader 仍先对每个 `model*.safetensors` 调用 `mx.load()`，再把完整权重字典交给 `model.load_weights()`；`lazy` 只决定返回前是否调用 `mx.eval(model.parameters())`。它不能单独实现 MiniMLX 的低内存分页。

当前 MiniMLX 的 SSD executor 是架构专用实现：Qwen3.8 将 routed experts/PLE 留在磁盘，Qwen3.5 也只把 MoE experts 分出 resident checkpoint；两者都没有通用 dense transformer layer pager。Qwen2.5-VL 是 dense Qwen2 target 加独立视觉 tower，照搬 expert pager不成立。对照锁定 `mlx-vlm.utils.load_model()` 也发现它先对权重分片调用 `_load_safetensors()` 并加载完整权重；其 `moe_offload` 只识别 routed expert 权重。故 Qwen2.5-VL 旧 provider 本身也没有 SSD paging，候选 adapter 的低内存拒绝没有移除该模型既有分页能力。若要新增 dense paging，需另立有实际内存收益的 loader/forward 设计；它不是完成当前 VLM 替换的既有能力迁移门槛。Qwen2.5-VL provider 仍保持整组请求模态的旧默认，原因是视频、streaming、cache 与加速组合尚未完成 device parity，而不是模型原有 SSD 能力被候选删除。

Qwen2.5-VL prefix cache 已改为通过 MLX-LM 公共 `models.cache.make_prompt_cache(model)` 创建默认 KV cache，避免假定 Qwen2-VL text wrapper 实现 `model.make_cache()`。图像 key 绑定处理后的 pixel tensor/grid，视频 key 绑定处理后的 patch tensor/grid；prefix hit 时同步裁剪 prompt token、input embedding 和 MRoPE positions，并让 MLX-LM 的 prompt progress callback 只在完整后缀 prefill 后保存 snapshot。headless 用例覆盖 semantic-key 隔离、cached suffix 对齐及官方 cache factory fallback；真实设备 cache hit/miss、两模态输出等价和跨 session 生命周期仍未验收。Qwen2.5 的 resolver 默认现已切到 MiniMLX/MLX-LM，同一 adapter 支持 TEXT/IMAGE/VIDEO；仍待设备验收后移除旧 route。

本机 Qwen3.8 Flash Next（Qwen4-Exp）checkpoint 的视觉支路另行核对：`vision_config` 与 MLX-VLM `qwen4_exp.VisionConfig` 的 Qwen3-VL 基类字段一致，`deepstack_visual_indexes=[]`；MLX-VLM 的 `qwen4_exp.VisionModel` 是 Qwen3-VL `VisionModel` 的空子类。MiniMLX 现有 Qwen3.5 tower schema 对该真实 checkpoint 的 333 个 `vision_tower.*` safetensors header 全部匹配（BF16，897,862,112 bytes），其 merger 输出宽度为 2560。复用 Qwen3VL processor 也通过了本机 tokenizer/config 的合成图片预处理：448×448 输入产出 `pixel_values=(784,1536)`、`image_grid_thw=[[1,28,28]]`，image placeholder 数量 196，正好等于 merge size 2 下的预期特征数 196。position-aware QSA candidate 与本机 processor/tower schema 可复用性已分别确认，但仍缺 Metal 数值对照和真实视觉 embedding 路由验收；此前 processor 形状和 checkpoint header 检查不代表 vision forward 或生成已验收。

### Qwen3.8-27B 的通用 VLM fallback 清理（2026-11-26）

这里针对的是当前 fallback 的一个真实 caller，而不是扩展模型清单：本机 27B checkpoint 的 `model_type`/architecture 是 `qwen3_5 / Qwen3_5ForConditionalGeneration`，其 `vision_config` 的 333 个张量在 Qwen3.5 MiniMLX tower schema 下全部匹配（BF16，921,460,192 bytes）。本机真实 tokenizer/config 经 Torch-free Qwen3.5 processor 处理 224×224 图片，得到 `input_ids=(1,122)`、`pixel_values=(256,1536)`、`image_grid_thw=[[1,16,16]]`。这些证据支持复用同一 MLX-LM target、MiniMLX vision tower、MRoPE/视频 processor 路径。

此前 `AdapterRegistration.excluded_model_versions=("qwen3.8",)` 依据仓库名排除所有带此版本字符串的 checkpoint，误把 Qwen3.8-27B 与单独的 Qwen3.8 Flash Next 混为同一路由；结果是该 checkpoint 的文本走 MLX-LM，图像/视频请求却命中通用 `mlx-vlm-generation`。现已从 Qwen3.5 text/vision/component 与 DFlash draft registrations 移除此宽泛排除。Qwen3.8-27B 的 TEXT、IMAGE、VIDEO resolver 现在分别落到 `qwen35-mlx-lm`/`qwen35-minimlx-vision`，Qwen4-Exp Flash Next 不匹配这些 `qwen3_5` family registrations，继续使用已迁移的 Qwen4 MLX-LM route。独立 MTP 与 DFlash 的 27B text capability 都有 resolver contract 回归。

当前验证到真实 checkpoint schema、CPU 图像预处理与静态路由；没有 Metal，仍不能证明视觉 tower forward、视频生成、MRoPE logits、MTP token/cache 或输出与原 VLM 等价。`tools/compare_qwen35_vision_routes.py` 先前的“legacy”分支仍实例化 Qwen35 adapter，仅靠已不再读取的环境变量切换路线，不能提供可信对照；现已改为分别显式加载 `MLXVLMAdapter` 与 `Qwen35Adapter`，并覆盖单/双图、时间戳视频、image/video streaming，比较 prompt 和 generated token IDs。工具尚未在 Metal 上运行。此次路由接线需要在 Apple Silicon 上完成这些对照后，才算该 family 完成验收。

2026-11-27 在本机 checkpoint 上做旧/新视频 route 对照后，进一步定位到 processor budget schema 不一致：`processor_config.video_processor` 顶层的 `min_pixels=4096`、`max_pixels=25165824` 未被 MiniMLX 读取，导致错误采用通用默认最小像素数并放大帧。已修复优先级并新增 128×128、4 帧配置回归，预期网格为 `[[2,8,8]]`。该 regression 通过；本轮重新运行对照时执行环境的 MLX 报告无 Metal device，legacy baseline 无法装载，故实际视频 prompt/token parity 仍待可用设备复验。

随后在获准访问 Metal 的进程中重跑同一比较器（`--repeat 2`）：单/双图、多轮图像、计数、否定判断、OCR、数据 URI 和时间戳视频 8 个用例共 16 次，两条 route 均通过；prompt token IDs、generated token IDs 与 normalized text 每次完全一致。视频用例的配置修复已通过真实权重推理对照，不再是仅有 CPU 预处理证据。

同日用本机 `mlx-community/Qwen3.5-35B-A3B-4bit` 权重运行该 comparator 两次：8 个图像/视频用例的 16 次旧/新 route 比较全部通过，prompt IDs、generated IDs 与 normalized text 逐次一致。该证据验证 Qwen3.5-35B MoE 的视觉主路径；尚未覆盖 cache、MTP、低内存 SSD 分页或其它 checkpoint 变体。

2026-11-26 的 Qwen4 candidate 增加了 position-aware sparse QSA：复用 MLX-LM indexer 的投影、norm、budget/compression 配置，使用三轴位置对 query 与 pooled block keys 做 MRoPE，再按 upstream 的 ReLU head-sum scores、causal 可见块、top-k、tail 规则组装 sparse mask，并将该 mask 实际传入 attention；完整 block keys 增量池化并缓存，避免每个 decode step 重新计算全部历史块。Index raw keys、三轴位置与 pooled block keys 使用嵌套的 MLX-LM `CacheList(KVCache, ArraysCache...)` 保存；外层 `CacheList` state 序列化仍只引用 MLX-LM 内置 cache 类型，MiniMLX speculative transaction 会递归快照三类状态。candidate 在 install 时代理外层 `make_cache()`，以确保普通 generation 和 MTP verifier 获得相同 cache 结构；普通文本仍调用 MLX-LM 原生 QSA indexer。增加了 nested sidecar commit/abort 及 prompt-cache clone 的 headless tests；全量 headless suite 245/245 通过。没有 Metal 实例化、sparse mask/logits 对照或真实视觉生成验收，candidate 也尚未接入 provider/registry。还需在设备上核对 sparse selection、position/cache 对齐、prompt-cache roundtrip 和 MTP rollback，再接 vision tower/embedding/processor 与完整路由。MTP visual-prefill handoff 仍未实现。

## 子系统矩阵

### 过去的 mlx-vlm 运行时调用（迁移前快照）

以下段落记录迁移过程中的 caller 和切片，已不再描述当前生产 Runtime。当前
`python/minimlx_runtime` 无可执行 `mlx_vlm` 导入，provider registry 不注册 legacy
VLM backend；对应旧 adapter/对照入口位于 `tools/`。

2026-11-27 切片（历史记录，按当前调用链更正）：`mlx_vlm.generate.PromptCacheState` 的 token/cache state 已移至 MiniMLX `multimodal_session_cache.py`。最终 MLX-LM 请求路径再由 MiniMLX `PrefixCache` 管理 prompt cache 的前缀命中、clone/restore 与预算淘汰。锁定的 mlx-vlm 0.7.2 虽定义 `APCManager`/`DiskBlockStore`，MiniMLX 的 legacy request adapter 并不实例化它们，generation caller 也没有传入 APC manager；因此其分块/SSD APC 不是本产品调用链的既有行为，不作为移除 mlx-vlm 的迁移阻塞项。仍需验收真实请求实际使用的 session/media-key cache 生命周期。

2026-11-27 切片：通用 adapter 的显式 `MINIMLX_RAW_COMPLETION=1` 纯文本输入准备原先还经过 `mlx_vlm.utils.prepare_inputs()` 和 `should_add_special_tokens()`。该分支不含媒体处理；现改为直接调用已加载 tokenizer 的 `encode()`，并采用锁定 MLX-LM `stream_generate()` 的 BOS 规则（BOS 不存在或 prompt 尚未以 BOS 开头时添加 special tokens），构造单请求 `input_ids` 与全 1 attention mask。常规 chat 与图像/视频输入路径未变。3 项新的纯 tokenizer contract tests 与前述 3 项 cache tests 通过。该小切片移除的是纯文本预处理调用，不构成通用 generation/provider 迁移完成。

2026-11-27 路由切片：legacy family-neutral VLM provider 原本不限制已迁移的家族，因此只要专用 provider 缺少某项请求能力，仍可能重新匹配 VLM。现加入 `excluded_families` 匹配条件；通用 VLM fallback 按安装中的 MLX-LM processor/remapping facts 动态排除 MLX-LM 自带视觉 processor 家族，并排除已由 MiniMLX+MLX-LM 专用 provider 接管的 Qwen2.5-VL、Qwen3.5、Qwen4-Exp 与 Gemma4 Unified。DeepSeek 与其他未迁移家族仍可走现有 fallback。Qwen4 route regression 确认其不再匹配通用 VLM provider。该改动防止已迁移家族静默回退，但没有移除剩余家族对 mlx-vlm 的依赖。

补充路由验证：DeepSeek V4.1 明确无视觉/视频/Engram 的文本 checkpoint 在环境同时声明 `mlx-lm`、`mlx-vlm` 时仍选择 `mlx-lm-standard-runtime`。因此安装了 legacy VLM 不会抢占已迁移的 DeepSeek text lane；DeepSeek multimodal/Engram 路由仍由 legacy provider 承接，未视为迁移完成。9 项 DeepSeek text route tests 通过。

模板接口实测（本机 checkpoint、CPU tokenizer）：直接把原始 typed-media messages 交给 tokenizer/processor 的 `apply_chat_template()`，不能普遍替代 `mlx_vlm.prompt_utils.apply_chat_template()`。对照 Qwen3.5-9B 时，VLM helper 把图像 marker 放在文本前并显式关闭 thinking block；tokenizer 原生模板把文本放在 marker 前并输出 thinking header，token IDs 不同。Gemma4 也出现 marker 顺序不同。Qwen2.5-VL 的 Transformers `AutoProcessor` 因当前环境缺少 PyTorch 无法初始化其 VideoProcessor，不能从这次对照得出结论。该证据说明应该按 MLX-LM 已有 processor 或已迁移 family adapter 接管，不应把通用模板调用直接替换成一个同名 processor API；尚未变更这条 legacy 模板路径。

当前工作区模型目录路由复核：对全部 15 个含 `config.json` 的本地 checkpoint 分别解析 TEXT/IMAGE/VIDEO 请求（运行环境同时声明已安装的 mlx-lm 与 mlx-vlm），没有请求命中 `mlx-vlm-runtime` 或 `deepseek41-mlx-vlm-runtime`。这验证了本机现有模型都不再依赖 legacy route；它不能证明尚未下载的 DeepSeek V4.1 多模态 checkpoint 或其它外部视觉家族已迁移。

再将同一 15 个 checkpoint 放入不含 `mlx-vlm` 的 resolver 环境复核：所有被 resolver 判定为 supported 的本地 TEXT/IMAGE/VIDEO 组合，均选择 MLX-LM 或 MiniMLX family backend；没有任何 supported plan 引用 VLM backend。对 resolver 本来就拒绝的模态不计作通过或迁移结果。本测试仅证明本地已知路由在缺少 VLM distribution 时可解析，不证明模型权重加载、Metal 推理或 DeepSeek/外部 family 的行为。

打包边界切片：`tools/package_macos.sh` 将开发环境 `site-packages` 复制到 staging，再移除 mlx-vlm 模块与 distribution metadata，并在构建 app 前验证运行时可发现 MLX/MLX-LM 且不可发现 mlx-vlm。已生成并只读挂载检查过临时未签名测试 DMG：最终镜像中 MLX/MLX-LM 存在、mlx-vlm 模块及 metadata 不存在。正式签名/公证产物尚待发布时构建。

| 运行时职责 | 迁移前 VLM 调用快照 | MLX-LM 中已核实的接口 | 当时记录的迁移缺口（以本文顶部当前状态为准） |
|---|---|---|---|
| checkpoint/model 装载 | `mlx_vlm.utils.load()` 返回 model 与 processor；DeepSeek 子类复用此 loader | `mlx_lm.utils.load_model()`、`load_tokenizer()`；锁定 revision 提供 Qwen、Gemma4、DeepSeek、Qwen4-Exp 等 target | MLX-LM loader 的 sanitizer 会移除部分视觉权重，不能将返回模型直接当作 VLM 替身；必须由同一 MLX-LM target 配合现有/新增 MiniMLX vision adapter。DeepSeek V4.1 的文本 sanitizer 已确认丢弃 vision/aligner/image/MTP keys。 |
| prompt 模板 | `mlx_vlm.prompt_utils.apply_chat_template(processor, config, messages, num_images, ...)` | MLX-LM 多模态 processors 与 tokenizer 的 `apply_chat_template()`；`mlx_lm.utils` 自身也通过 tokenizer 模板构造 prompt | VLM helper 还包含按 `model_type` 选择的 media message 格式表和无模板回退。需对照 MLX-LM processor/tokenizer 的真实输入合同；不能简单改函数名后假设不同家族模板一致。 |
| 图片/视频输入与视觉特征 | `mlx_vlm.utils.prepare_inputs()` 产生 `input_ids`、`pixel_values`、mask 与家族专用额外字段；VLM model forward 消费这些字段 | `mlx_lm.processors.load_processor()`、Processor protocol、`model.embed_inputs()`；`mlx_lm.server` 已示范 processor → embeddings → target 的通路 | 当前锁定 MLX-LM registry 只内置 Inkling 2/Muse Spark。普通 MLX-LM generation 不接受 `pixel_values` 这类通用参数；未注册的架构仍需 MiniMLX processor/vision/embedding glue。 |
| 普通生成与流式生成 | `mlx_vlm.generate()`、`mlx_vlm.generate.stream_generate()`；传入 processor、图像、视觉 kwargs、`PromptCacheState`、MTP draft | `mlx_lm.generate.stream_generate()` 支持 token prompt 或 `input_embeddings`、sampler/logits processors、prefill step 和 `prompt_cache`；标准 draft 使用 `draft_model` | MLX-LM 生成器不会自动执行 VLM processor/vision merge；draft 模式拒绝 `input_embeddings`。必须由 adapter 在调用前生成正确 embeddings，并按各加速器实际契约 fail closed。MTP 与 DFlash 维持独立 capability。 |
| APC / cache | 实际请求传递 `PromptCacheState`；mlx-vlm 0.7.2 另定义、但该 adapter 未调用 `APCManager` | MLX-LM `make_prompt_cache()`/cache types；MiniMLX `SessionPromptCacheState`、有界 `PrefixCache` 和媒体语义 key | 真实接入的 session prefix cache 已迁出；保留 token/media identity、clone/restore、LRU byte budget、session/unload lifecycle。未调用的上游 `APCManager` 分块/SSD tier 不作为产品迁移要求；仅当产品明确增加该能力时另立范围。 |
| DeepSeek SSD / model hooks | `DeepSeek41Adapter` 继承通用 VLM adapter；模型 forward/load 仍在 VLM。SSD 使用 MLX-LM sanitizer 输出的 stacked target-layout sidecar，由 MiniMLX pager 读取；当前 VLM 模块路径在 adapter 中做窄 alias | MLX-LM 提供 DeepSeek V4.1 text target、官方 sanitizer 和 pager 可直接读取的 stacked SwitchGLU 权重布局 | sidecar 已不再使用 VLM 私有 key 命名，但运行时模型仍为 VLM。未用真实 checkpoint/Metal 验证低内存路径；视觉/Engram forward 仍未迁移。 |

因此，下一步代码工作应从这张运行时职责表选取可完整替代的一项，复用 MLX-LM 的真实入口；对于缺失的 processor/vision glue，只补模型执行所需的最小 MiniMLX 适配。禁止把遗留 `mlx_vlm` import 改名包装后当成移除，也不以通用 `lazy=True` 代替 SSD 分页。

### 通用 legacy provider 覆盖范围（锁定安装版本静态盘点）

对本机 `mlx-vlm 0.7.2` 的 `mlx_vlm/models` 安装目录作模块清点：87 个目录含 `vision.py` 或 `processing_*.py`（76 个含视觉模块名，70 个含 processor 文件，59 个两者都有）。在同一环境 `mlx-lm 0.32.3.dev28` 中，通用 `mlx_lm.processors.PROCESSORS` 只有 `inkling2` 与 `muse_spark`。仅有同名 MLX-LM model module 不能证明它实现了图像 processor、vision weights 或 multimodal embedding；已核实的 Qwen2-VL、Qwen3-VL、Qwen4-Exp、Gemma4 例子都显示 text model 与完整视觉路径是不同能力。

这说明通用 `mlx-vlm-generation` provider 不能以一个 family-neutral MLX-LM processor 替换。迁移边界必须以 MiniMLX 对外注册的完整任务/模态能力为准：Qwen2.5-VL、Qwen3.5、Qwen4-Exp、Gemma4 Unified、Inkling 2、Muse Spark 与 DeepSeek V4.1 的已登记路径均已切至 MLX-LM/MiniMLX；无匹配 provider 的 family 现在 fail closed，不再由通用 VLM fallback 兜底。此盘点来自安装目录和 registry 声明，不能证明每个视觉 family 的完整 Metal 行为都已验收，也不应将其误报为已验证支持。

下一步以**运行时仍实际选择的 provider**逐项替换，而不是按目录逐个试模型：先确保 registry 对未实现完整任务/模态合同的请求 fail closed；对已有 MiniMLX family adapter，检查同一模型实例是否仍有 VLM fallback/组件引用；最后针对 DeepSeek 专用 route 与剩余通用 fallback 中确实属于产品支持范围的 route，复用 MLX-LM target/processor 并补最小 family glue。通用 fallback 删除门槛是所有当前宣告 supported 的 provider 组合都有 MLX-LM/MiniMLX 路径并通过相应请求验证。

| MiniMLX 子系统 | 现在依赖 mlx-vlm 的工作 | MLX-LM 已有能力 / 证据 | 差异和下一步检查 |
|---|---|---|---|
| 通用视觉加载与输入（已移出 Runtime 的 `tools/legacy_vlm_adapter.py`） | 旧 loader、processor、媒体准备和 chat template 已由 family-specific MLX-LM/MiniMLX provider 替代；工具保留旧路径仅供对照 | `mlx_lm.load`、`mlx_lm.processors.load_processor(config)`、processor `__call__(text, images=...)`、tokenizer chat template；MLX-LM CLI/server 使用 processor → `model.embed_inputs`。 | MLX-LM 原生 processor 当前只有 `inkling2`、`muse_spark`。Qwen/Gemma/DeepSeek 等其它 family 的 processor、vision tower 与 checkpoint 权重接合由 MiniMLX 的 family adapter 提供；视频能力单独声明。Runtime 无通用 VLM fallback，未实现能力明确拒绝。 |

| 多模态生成（`adapters/mlx_vlm.py`） | VLM `generate`/`stream_generate`、采样与停止处理 | `mlx_lm.stream_generate` 接受 `input_embeddings`；支持 `prefill_step_size`、sampler、logits processors 并产出 token/timing。MLX-LM CLI/server 有多模态调用样例。 | 优先复用上游生成循环。核对 MiniMLX stop/EOS、stream result、视频和 context truncation 语义；差异由 API facade 适配。已确认一个限制：该版本在设置 `draft_model` 时拒绝 `input_embeddings`，不能把通用文本 speculative 路径误认为已支持多模态 speculative。 |
| Prompt/APC/vision cache（旧 VLM adapter 与 Qwen overlay） | 旧 `PromptCacheState` 已替换为 MiniMLX `SessionPromptCacheState`；跨请求复用改为 MiniMLX `PrefixCache` + MLX-LM prompt cache；视觉特征缓存由 MiniMLX 管理 | MLX-LM `models.cache` 提供 `make_prompt_cache`、`KVCache`、`ArraysCache`、`LRUPromptCache` 与 trim helpers；生成器接受单请求 `prompt_cache`。 | 已保留实际调用的 session 前缀复用、媒体语义 key、vision-feature LRU 和卸载生命周期；缓存 clone/预算/session 清理有 headless 覆盖。上游 APCManager 的块级/SSD tier 没有由该应用请求路径使用，不视为遗失的既有产品能力；Metal cache 输出等价仍待设备验收。 |
| Qwen3.5 视觉（`adapters/qwen35_vision_backend.py`） | 图像/视频 processor、视觉 encoder、feature cache 均由 MiniMLX 承接；目标、层、cache 与生成使用 MLX-LM | MLX-LM 提供 Qwen3.5 text target 和 `input_embeddings` generation contract；MiniMLX 提供 family processor、vision tower、MRoPE、feature injection 与 feature cache。 | Qwen3.5-9B、Qwen3.8-27B、Qwen3.5-35B 已完成覆盖用例的两轮新旧 Metal 输出对照；Qwen3.8 视频像素预算读取问题已修复。剩余的是 cache、MTP 与 SSD 组合路径实机验收；未知 deepstack 配置仍 fail closed，视频 context 截断和图像/视频混合保持显式拒绝。 |
| Qwen3.5 MTP（`adapters/qwen35_mtp.py`、`qwen35_mtp_drafter.py`、`kernels/mtp_*`） | MTP drafter load/rounds、hidden-state 验证、cache transaction | MLX-LM `utils.load_model(..., get_model_classes=...)` 可加载自定义 MTP model class 并复用官方权重/量化装配；Qwen3.5 `Qwen3_5TextModel` 返回最终 norm 后 hidden，`make_cache()` 给线性注意力用 `ArraysCache`、全注意力用 `KVCache`。 | MLX-LM 通用 speculative loop 不等价于内嵌 MTP。MiniMLX 已使用 MLX-LM target/layer/cache，并拥有 drafter、serial verify loop 和 GDN-array/KV transaction；Qwen3.5 MTP 的 registry 版本门已从 mlx-vlm 改为由 MLX-LM 的 adapter 依赖满足。只通过静态检查，需在 Apple Silicon 上核验 MTP 权重装载、拒绝后 cache 回滚、token 正确性和性能。MTP、DFlash 为独立 acceleration 路由。 |
| Qwen4 MTP（`qwen4_mtp.py`、`qwen4_mtp_drafter.py`、`qwen4_mtp_runtime.py`） | Qwen4-Exp drafter split、speculative cache transaction、serial exact verifier | 锁定 MLX-LM revision 有 Qwen4-Exp target、decoder layers、`make_cache()` 和标准 `KVCache`/`ArraysCache`/`CacheList`；其 checkpoint sanitizer 明确丢弃 MTP 权重。锁定的 mlx-vlm 0.7.2 源码**包含并使用** `Qwen4ExpBatchInvariantForward`，其 `_speculative_verify()` 接入 batch-invariant forward 和 speculative cache transaction。 | MiniMLX 按 MLX-LM layers/cache API 自行装载 embedded MTP 并实现 greedy/sampled serial verify loop，不导入 VLM verifier。Flash Next 真实 `.minimlx-ssd` checkpoint 已完成 Metal 加载与生成，16-token greedy 输出和普通解码逐 token 一致；生产用 128-token 分块 primer 在同一 prompt 上与旧参考候选逐 token 一致。该 prompt 两条路径首枚 draft 均未接受。MTP/DFlash resolver 保持独立选择。sampled MTP 有合同测试，但真实模型 sampled parity、广泛 cache 状态组合，以及相对旧 batch-invariant verifier 的性能影响尚未验收。 |
| DeepSeek V4.1 text / vision / SSD | Text target、image-aware decoder/router、vision/aligner、processor 与 SSD expert pager 已由 MLX-LM + MiniMLX 接管；普通/分页选择由内存规划决定 | 锁定 MLX-LM `deepseek_v41` 提供 decoder、cache、专家与官方 sanitizer。MiniMLX target 在此基础上补 `input_embeddings`、图像局部 attention indices、image-aware expert routing，并保留视觉权重。 | 代码与 synthetic contracts 已接线，但没有真实 DeepSeek checkpoint，尚未验证权重装载、图文输出、cache 与普通/SSD 分页。配置声明 Engram 会明确拒绝；MLX-LM 和旧 VLM 的 `mtp.*`/DSpark 支持均非当前已验证能力，不作为此次替换等价声明。 |

### Qwen4 sequence quantized projection 对照（2026-11-28）

锁定的 mlx-vlm 0.7.2 在 Qwen4-Exp 中对 `linear_attn.in_proj_b`、`linear_attn.in_proj_a` 与 `mlp.shared_expert_gate` 使用 `singleton_quantized_linear()`；该 helper 对多 token sequence 通过 `gather_qmm` 保留逐行 quantized reduction。锁定 MLX-LM `0.32.3.dev28+ge2b5bbd3b` 的相同 projections 直接调用其 `QuantizedLinear`，没有该行级兼容分支。MiniMLX 已添加 `qwen4_quantized_projection.py` 并在 Qwen4 target load 后只包装这三类 gate；权重、层、target 和其余 forward 仍由 MLX-LM 承载。Headless tests 核对了 legacy helper 参数合同与加载层级，但当前执行环境导入 MLX 时提示无 Metal device，因而尚未完成真实 `gather_qmm` 数值或 Qwen4 模型级 parity 核验；不能将源码合同测试说成设备修复已通过。

#### DeepSeek V4.1 多模态前向契约核对（2026-11-26）

本机锁定源码路径：MLX-LM `.venv/lib/python3.13/site-packages/mlx_lm/models/deepseek_v41/{model.py,layers.py,checkpoint.py}`；MLX-VLM `.venv/lib/python3.13/site-packages/mlx_vlm/models/deepseek_v4/{deepseek_v4.py,language.py,vision.py,processing_deepseek_v4.py}`。`mlx_lm` 导入会初始化 Metal，在当前无 Metal device 的执行环境里不能做运行导入；本次依据已安装源码静态核对。

- MLX-LM 的 `deepseek_v41.Model.__call__(inputs, cache=None)` 接收 token ID；`TextModel.__call__` 直接执行 `embed_tokens(inputs)`，没有 `inputs_embeds` / `input_embeddings` 参数。它为所有请求构造因果 `window_idx`，然后把索引传给每层的稀疏 attention。`LayerCache` 保存 local window、compressed KV、index keys 与候选块等状态。
- MLX-VLM DeepSeek V4 的 wrapper 接受外部 `inputs_embeds`，或根据图像 processor 元数据编码 ViT patch、经 Aligner 对齐，再把图像 features 和 start/pad/newline/end sentinel embeddings scatter 到 token embedding 序列。processor 还负责 `image_grid_hw`、patch permutation、prompt offsets 与 image type metadata；不能仅靠通用 processor registry 替代。
- VLM 语言层在图像 sentinel 出现时构造双向局部图像 mask，并将 `causal=False` 传入层；图像 prompt 必须一次完整 prefill，若对应 cache offset 已非零则明确拒绝。纯文本继续使用因果 mask。MLX-LM `deepseek_v41` 的逐层接口不接受 mask 或 causal 标志，因此只给其顶层模型增加 `inputs_embeds` 并不能保留该语义。
- 进一步比对具体可组合原语：MLX-LM `layers.py::Attention.__call__` 收到 `window_idx`，`_sparse_attention()` 只按这些索引从 local/compressed KV gather；model.py 的 `_window_indices()` 为每个 query 截断未来 key。VLM `language.py::LocalAttention` 则接收完整 mask 与 `causal`，`CompressedAttention` 通过 `_extend_mask()` 将 pooled KV 的可见性纳入同一 mask。若 MiniMLX 用 per-query key indices 适配 MLX-LM，必须证明该索引表示覆盖 VLM local + pooled KV 的 mask 语义，不能只把 `window_idx` 改成双向。
- Expert routing 也有模型输入依赖：MLX-LM `layers.py::Router.__call__(x)` 只接收 hidden states，并用 `e_score_correction_bias` 选专家；VLM `language.py::MoEGate.__call__(x, input_ids)` 在视觉 checkpoint 中保留 `bias_vl`，根据 `input_ids >= vocab_size` 对 image sentinels 改变专家选择，hash routing 分支也单独处理 image token。MLX-LM `DecoderLayer` 调用 MoE 时不会传入 token IDs。替换时需给 MLX-LM layer call 增加 token/image mask 上下文，并把 VLM 权重的 `bias_vl` 明确映射到 MiniMLX router；仅复用 `SwitchGLU` expert matmul 不够。
- 两套代码的类形状也不一一对应：VLM 的 `DeepseekV4Block`/`LocalAttention` 接收显式 mask、position offset 和 causal 参数；MLX-LM 的 `DecoderLayer`/`Attention` 使用共享 `LayerCache`、窗口/压缩索引与 sparse expert path。VLM checkpoint sanitizer 与 MLX-LM `deepseek_v41.checkpoint.sanitize` 的键映射/专家布局也分别服务各自模型结构。现阶段可以确认复用 MLX-LM 文本权重装配和 cache 格式是一个候选方向，但尚未证明 VLM checkpoint 全部目标权重与 MLX-LM target 逐张量一致。
- 这也校正了之前“用 MLX-LM DeepSeek text 加 MiniMLX embedding glue 即可迁视觉”的过度简化：**图像 attention 与 cache 前向必须有针对 MLX-LM DeepSeek layer 的 MiniMLX 适配，或由上游提供等价接口；当前没有可直接替换的现成接口。**在确认逐层数学、权重映射、token/cache 语义和真实 checkpoint 前，不切换视觉 provider，也不改默认加载或低内存分页路线。

建议下一片实现工作按这个顺序推进：先以同一套 MiniMLX-owned DeepSeek config/input contract 为基础，把 MLX-LM `TextModel` 拆成 token embedding、per-layer forward/cache 和 final projection 的明确入口；随后让 MLX-LM `Attention` 可消费 image-aware per-query key indices，并证明 local window 与 compressed/index KV mask 与 VLM 一致；让 MLX-LM `Router` 接收 image-token mask、恢复 `bias_vl` 选择后，再接入 DeepSeek V4 vision processor/tower/embedding merge。不要复制整套 VLM model，也不要只改顶层 `inputs_embeds` 参数。每一步先做 CPU/headless shape/mask/routing 合同；由于当前环境没有真实 DeepSeek checkpoint/Metal，数值等价和 SSD 行为仍须在 Apple Silicon 实机验收后才切换 resolver 默认。
| Qwen4 PLE / Ngram storage（`ple_offload.py`） | 原 lookup 与构造 hook 在 mlx-vlm；manifest builder 曾调用 VLM helper | MLX-LM Qwen4-Exp `NGramEmbedding` 构造 head vocab sizes/hash constants，forward 逐 head 调用 embedding；`checkpoint.sanitize` 负责把平铺 shards 拆分到 head tables。target PLE 算法在 MLX-LM 已有。 | manifest parser 与 row store 已在 MiniMLX。SSD executor 现在在 MLX-LM `NGramEmbedding` 构造时复用其上游 hash/词表尺寸，换为 row-backed callable；调用上游 `sanitize` 校验其它权重，并略过 resident shards。仍需保护对 MLX-LM 私有 prime/hash helper 的版本兼容、避免全局临时 constructor patch 的并发风险，并在 Metal 上验证 lookup 数值、cache 与卸载。 |
| Kernel hook | 针对 `mlx_vlm` 类/module path/cache wrapper 的 monkey patch | MLX-LM 中已有 Qwen3.5 GDN/MLP、FA 和 MoE 实现；部分 MiniMLX kernel 已同时支持两边。 | 对比 class signature 和数学契约。若仅 module path 不同，增加 MLX-LM installer 并复用 kernel；只有语义/状态确实不同才保留另一实现。最终删除基于 `mlx_vlm` module name 的探测。 |
| Registry/runtime/package gates | provider、backend alias、版本判断 | MLX-LM provider 与 multimodal processor 能力已经存在，Inkling 的 MLX-LM 路径已接入。 | provider capability 按上游实际接口声明；迁移完毕后移除 `mlx-vlm` provider 与依赖门控，不能在迁移中途误报支持范围。 |

### Qwen4-Exp MLX-LM provider 进展（2026-11-26）

MiniMLX 的 `qwen4-mlx-lm-vision` provider 使用 MLX-LM Qwen4 target，并复用 MiniMLX Qwen3-VL processor/vision tower；三轴 MRoPE 与 sparse QSA 由 Qwen4 position-aware target 适配。该 provider 现是默认 Qwen4-Exp 路由，包含 TEXT/IMAGE/VIDEO 和流式能力；本机 Flash Next 真实图像请求确认该 target、vision processor 和 SSD expert route 可进入生成且不导入 `mlx_vlm`。在同一个已加载 target、同一缩放图片与提示的 16-token 对照中，普通解码与内嵌 MTP token IDs 完全相同；两条路径都给出重复的 `vX`，故这是两者共享的 target 输出，不能视为 MTP 回归，也不能证明视觉回答正确或与旧 VLM 等价。真实请求发现并修正了 Q4 adapter 的 MTP state 暴露、MTP hook 对后装 position wrapper 的捕获、QSA rotary width 来源和 `argpartition` unsigned index sentinel 问题；Qwen4 route/MRoPE focused tests 18 项通过。与旧 VLM 的输出/cache 等价仍未验收。

Qwen4 MTP 的 target hidden hook 和 greedy prefill loop 现在接受 `input_embeddings`，并把对应分块交给 MTP prompt primer，使未来图像 MTP 使用同一视觉 embedding 时间线。未改 DFlash 配置和加载分支。上述均未经过 Metal 模型执行；视觉 tower admission 有纯逻辑测试，但缺少低内存设备实测；QSA dense/sparse mask/logits、视觉 token 与缓存位置、MTP token 等价及拒绝后的状态回滚仍待设备验收。通过前不能移除 Qwen4 旧 provider。

### Qwen3.5 MLX-LM 多模态路由进展（2026-11-26）

`qwen35-minimlx-vision` provider 现在默认接管 Qwen3.5 IMAGE/VIDEO，使用 Qwen35Adapter 上的 MiniMLX image/video preparation、vision tower、MRoPE 与 MLX-LM input-embedding generation。TEXT 仍由 `qwen35-mlx-lm` 提供，以保持 DFlash 文本路由独立；Runtime 在文本加载时为有视觉能力的 Qwen3.5 adapter 初始化惰性视觉 backend，并将后续视觉 backend alias 指向同一已加载 adapter。Metal 上的真实视觉输出/cache 对照尚未验收。

此媒体 provider 只声明 MTP 加速；不声明 DFlash，因为当前媒体生成 contract 不支持 DFlash 的 `input_embeddings`。这与文本 provider 中 MTP、DFlash 可独立选用的能力分开。headless tests 覆盖默认 provider、无 `mlx-vlm` dependency 的图片/视频 feature route、媒体 DFlash 拒绝，以及 feature route 的 Qwen3.5 图片 processor 和视频 preprocess dispatch（图片测试用 stub MLX；两条均未导入 VLM）。仍未在设备验证 Runtime alias 上的真实图像/视频请求、MTP token/cache 等价；候选保持 opt-in。

随后对运行时分发做静态追踪，发现 opt-in 路由的 `generate_multimodal`/`stream_multimodal` 仍要求 legacy `MLXVLMAdapter` 实例存在，与 opt-in 加载时不创建该实例矛盾；图片 MTP 路径也调用 coordinator 上不存在的 `generate_greedy(input_embeddings=...)`。已修正 coordinator：MiniMLX vision active 时不再要求 legacy adapter，MTP greedy 入口显式转发到 Qwen3.5 MTP backend 并保留输入 embeddings。`Tests.test_qwen35_vision_route` 8 项通过，新增用例覆盖无 legacy adapter 的图片/stream dispatch 和 MTP embedding 转发。

随后补上候选路由的实际请求缺口：纯文本请求在已启用 Qwen3.5 vision alias 时回到同一 MLX-LM text target；普通图像/视频解码按 `session_id` 使用 MiniMLX `PrefixCache`，前缀快照通过 MLX-LM `prompt_cache` 传递，并同时裁剪输入 embeddings 与 MRoPE positions。缓存语义键绑定模型及完整媒体身份；inline base64 内容按摘要识别，本地文件按内容摘要识别，无法稳定识别的远程 URL 禁止 KV 命中。Qwen3.5 MTP 仍使用自己的 target/draft cache transaction，不进入普通 prefix cache；媒体 DFlash 仍 fail closed。`PrefixCache` 新增可选语义键，避免相同占位符 token 因图像不同误命中。另外，Inkling 2/Muse Spark 的 MLX-LM vision adapter 增加了真实逐 token 的 `stream_multimodal` 入口，并处理 Inkling framing markers；Runtime done event 不再假定每个视觉 provider 都实现 feature-cache metrics。共 117 项 focused tests 通过。真实 Metal MRoPE/cache 数值等价仍未验证；VLM APC 的跨请求块缓存、容量策略和 SSD tier 也未由此替代。

#### Qwen3.5 image target 的关键 API 缺口（2026-11-25）

已直接对照锁定 MLX-LM 源码 `mlx_lm/models/qwen3_5/model.py`、`layers.py` 与当前 mlx-vlm `models/qwen3_5/language.py`：

- MLX-LM `Model.__call__` / `Qwen3_5TextModel.__call__` 接受 `input_embeddings`，但不接受 `position_ids`；其 `DecoderLayer` 和 Qwen3-Next `Attention` 也没有将三轴位置传入 rotary 的接口。
- mlx-vlm 的 Qwen3.5 attention 接收 `(3, batch, sequence)` 的位置张量，并通过 `MRoPERotaryEmbedding` 按 `rope_parameters.mrope_section` 和 `style="interleaved"` 旋转 Q/K。`get_rope_index` 会根据图像/视频 grid 为视觉 patch 展开时空坐标，并计算后续文本位置偏移。
- 因而 `input_embeddings` 只解决“把图像特征送进文本模型”的一半问题。若直接以 MLX-LM text target 替换当前 VLM target，图像生成会退化为普通一维 RoPE，语义不等价。不能据此标记图像路径已迁移。
- MLX-LM 当前也没有 Qwen3.5 vision tower、`embed_inputs` 或对应权重 sanitizer。可复用的仅是文本层权重/量化装配、标准缓存类型以及普通文本生成入口。

下一实现切片应先对齐 Qwen3.5 attention/MRoPE 的最小接口：复用 MLX-LM 的 Qwen3.5 GDN、MLP、norm 与 cache，仅替换 full-attention 层为能接收 `position_ids` 的 MiniMLX 层；再接 MiniMLX vision tower、权重前缀映射与 image-feature scatter。文本请求必须继续走原 MLX-LM target，图像请求在完整的多模态位置和生成语义通过对照前不得切路由。视频位置索引另行验收，不能从单图支持推断。

已先实现 `python/minimlx_runtime/qwen35_mrope.py::qwen35_mrope_positions()` 作为 token/grid 到三轴位置与 delta 的独立转换，并新增 3 项纯 Python 单测（图像 patch 坐标、padding 列映射、marker/grid mismatch）。它尚未接入模型调用，因此当前仍只是已验证的索引逻辑，不证明与 VLM 全量 position builder 在全部多图/视频输入上等价。

随后新增未接线路径 `qwen35_mrope_runtime.py`：包装 MLX-LM 已装载的 attention 投影，显式计算 Qwen interleaved MRoPE，并以 MLX-LM 原有 GDN/MLP/cache 组成 position-aware text forward。该候选模块仅通过 `py_compile`；当前 sandbox 导入 `mlx.core` 会因无 Metal device 报错，尚无权重级或数值验证，也未接到 adapter。接线前的最低验收是：用同权重对比 text-only next-token logits；图像 prompt 做完整 prefill 与分块 prefill 对照；decode 至少连续若干 token 对照位置/delta；随后再把 target hidden 与视觉 tower 输出接合。

#### Qwen3.5 vision tower/权重格式核对（2026-11-25）

- 两个本地 MLX checkpoint 的 index 都使用 `vision_tower.*` 键，正好对应可分离的 333 个 vision 参数；Conv3d patch 权重 shape 已是 MLX 布局 `(hidden, temporal, patch_h, patch_w, channels)`，不需再做 VLM key sanitizer/转置。
- `qwen35_vision_checkpoint.py` 提供不初始化 MLX/Metal 的配置 schema 和 safetensors header 检查。它对本地 Qwen3.5-9B-4bit 与 35B-A3B-4bit 分别验证了全部 333 个名称/shape，均为 BF16；常驻 vision 权重大小分别为 912,020,960 与 893,142,496 bytes（约 0.85/0.83 GiB）。
- 已新增 `qwen35_vision.py`：MiniMLX-owned patch embed、位置插值、vision RoPE、27-layer Qwen3-VL vision block、merge head；attention 使用 MLX 原生 SDPA，并按 grid cumulative sequence 边界隔离每幅图/视频帧。loader 按 index 仅从相关 safetensors shards 逐个取 `vision_tower.*` 张量，校验模块 key/shape 后装配，避免加载文本权重副本。
- 权重 header 结构校验通过，vision schema 单测通过；当前无 Metal 设备，尚未执行 vision tower tensor forward、与 VLM 图像特征数值对照、图片生成或内存峰值测量。此模块尚未接入 runtime/provider，因此不能宣称视觉链路已迁移。代码基于 mlx-vlm 的 Qwen3-VL vision 结构适配，MIT 归属已写入 NOTICE。

## 本地源码核对位置（MLX-LM `0.32.3.dev28+ge2b5bbd3b`，commit 与仓库锁定一致）

- `mlx_lm/processors/__init__.py`: `PROCESSORS`、`load_processor`、`Processor` protocol。
- `mlx_lm/generate.py`: `generate_step(input_embeddings=...)`、`stream_generate`、`speculative_generate_step`；`stream_generate` 在 draft 模式下拒绝 `input_embeddings`。
- `mlx_lm/server.py`: `load_processor`、`model.embed_inputs`、`stream_generate(input_embeddings=...)` 的 server 实际调用链。
- `mlx_lm/models/cache.py`: `make_prompt_cache`、KV/array/rotating cache、LRU prompt cache 和 trim helpers。
- `mlx_lm/utils.py`: loader/sanitize；注释说明最后的 MTP layers 会被 sanitize 丢弃。
- `mlx_lm/models/qwen3_5`, `qwen4_exp`, `layers/moe.py`, `deepseek_v41`: 上游模型层与权重格式。Qwen4-Exp layer 已有 PLE 分支。

## 执行清单（按程序子系统）

1. **多模态 processor 与生成**：把 Inkling 实现抽为可复用 MLX-LM processor → embeddings → stream generation 路径；用 upstream capability 注册信息路由，而不是逐模型堆 adapter。清楚报告 MLX-LM 尚未注册的家族仍暂由旧 provider 支持。
2. **cache**：复用 MLX-LM cache 原语/cache-list 工厂，由 MiniMLX `PrefixCache` 与 `SessionPromptCacheState` 承接实际请求的 session prefix、媒体语义 key、容量淘汰及生命周期。server `LRUPromptCache` 不是可直接传给 `stream_generate` 的 APC 参数；上游 `APCManager`/SSD tier 未接入 MiniMLX legacy request path，不属于本次保留范围。
3. **MTP**：复用 MLX-LM 的 target forward、模型/cache 状态对象；MiniMLX 已迁移 embedded MTP drafter/loop 和混合状态 cache transaction。当前默认 serial exact verifier 不依赖 mlx-vlm。旧 mlx-vlm 0.7.2 的 `Qwen4ExpBatchInvariantForward` 确实存在并用于 `_speculative_verify()`；如要保留旧 batch verifier 的吞吐，需要将所需算法迁成 MiniMLX-owned 实现，并在小规模、可复现的设备基准上证明逐 token/cache 等价后再启用。MTP 与 DFlash 独立选择。
4. **MoE/PLE 存储**：把 MiniMLX 已有 index、SSD page store、并行读适配到 MLX-LM routed layer/模型 forward；先复用 upstream 模型实现，不因存储 helper 在 VLM 包里就重写模型层。
5. **kernel hooks**：统一数学实现，按 MLX-LM model class 建 installer，最后清理 VLM module path 特例。
6. **移除过渡 provider**：所有被使用的子系统已切到 MLX-LM 或 MiniMLX 最小适配后，删除通用 mlx-vlm adapter、runtime aliases、registry gates 和打包依赖。

## 验收原则

- 每个结论附上锁定上游 revision 中的源文件/调用证据；未发现同名函数不能作为“功能不支持”的证据。
- 优先调用 MLX-LM 已有实现和底层原语，MiniMLX 只负责应用接口 glue 与上游确实缺少的产品能力。
- 静态源码核查和运行行为核查分别记录；没有真实 Metal 运行验证时不得声称功能已迁移完成。
- 迁移以子系统为单位；模型只作为 capability 验证样例。DFlash/MTP 不得因为迁移视觉 backend 而互相冲突。

## 本轮清理记录（2026-11-26）

- 删除了 `kernels/mtp_cache_commit.py`。全仓没有任何调用者；该模块尝试 patch `mlx_vlm.models.cache.ArraysCache.commit_speculation`，而锁定的 MLX-LM `ArraysCache` 没有 `commit_speculation`、`validate_speculation` 或 `_restore_speculative_metadata` 契约。它因此不是可用的 MTP 优化，不能通过把 import 路径替换成 MLX-LM 来迁移。MiniMLX 当前 MTP cache transaction 由 `speculative_cache.py` 实现，继续独立保留并按设备验证。
- 运行时仍有广泛的 VLM provider 路由，因此此次删除只清理了无调用者的遗留，不改变可用模型路径，也不代表可以移除运行时依赖。下一片仍应沿依赖图迁移有实际路由的视觉/模型能力，并以应用包检查作为最后门槛。

## 视觉会话缓存接线（2026-11-26）

- MLX-LM 原生 processor provider 的流式生成此前已用 MiniMLX `PrefixCache`，普通生成仍自行构造 embeddings 并绕过该缓存。本轮将两者改为共用同一 prefix-cache 查找、suffix slicing、prompt progress snapshot 与语义 key；默认 cache 与 API session 绑定并在 session 清除时释放。旧 VLM APC 原本是 opt-in，且 MiniMLX 显式将磁盘层关闭；迁移后用 `MINIMLX_ENABLE_PREFIX_APC=1` 开启模型实例级跨 session 内存 cache，并接受旧 `MINIMLX_ENABLE_VLM_APC` 配置作为兼容别名。PrefixCache 增加锁保护和 LRU-on-hit。MLX-LM 锁定版本 `stream_generate` 已有 `prompt_cache` 和 `prompt_progress_callback` 参数，可直接复用。
- Processor 发现改为从安装的 MLX-LM `PROCESSORS`、`MODEL_REMAPPING`、`MODEL_ARCHITECTURE_REMAPPING` 和实际 processor 模块文件建立能力集合，避免 MiniMLX 维护平行型号表。另确认 `mlx_lm.processors.Processor` protocol 不要求实例提供 `load_image`；Muse Spark processor 正是如此，因此图像载入改用上游 `mlx_lm.processors.load_image(processor, source)` 公共 helper。
- `Tests.test_mlx_lm_vision_stream`、`Tests.test_qwen35_vision_route`、`Tests.test_prompt_cache`、`Tests.test_support_architecture_unittest` 共 118 项通过；本轮只做 headless 测试，仍未证明 Metal 上视觉 embeddings/cache clone 与模型输出等价。上游 APCManager 的块索引与 SSD tier 未由实际 VLM request path 使用；迁移验收针对 MiniMLX 已接管的语义键、共享预算和 cache 生命周期。

## MLX-LM prompt cache 与 VLM APC 边界核对（2026-11-26）

- 锁定 MLX-LM 的 `models/cache.py::LRUPromptCache` 提供按 model identity 分组的 prompt-token trie、最长公共前缀查找、可 trim cache 回退和 LRU 的 sequence/byte 限制；`server.py` 将其用在请求调度器中。它不是独立 `stream_generate` 默认使用的全局 APC，也没有多模态 semantic hash、SSD tier、vision block pool 或 APC 的前缀块引用计数。
- 锁定 mlx-vlm 的 `apc.py::APCManager`/`APCCoordinator` 另有分块 K/V 与 hybrid cache checkpoint、image/media semantic hash、跨请求共享、SSD persistence、容量 admission/backpressure。MiniMLX generic vision 的 `PrefixCache` 默认是 session-local；显式 APC 模式提供模型实例级跨 session snapshot、媒体语义隔离、LRU 与 byte bound。它仍是完整前缀快照、线性查找和内存层，不能据此宣布 APC 完全等价迁移。MiniMLX 原先 APC 已关闭 SSD tier，因此磁盘 APC 不属于原默认行为；如需未来启用，需要单独实现并验证。
- 因而最后删除 APC provider 前需明确处理三块：把缓存生命周期/共享范围纳入 MiniMLX runtime；把图像/视频/MRoPE等语义键保持 fail-closed；明确是否迁移 SSD cache tier 及容量 admission。不能直接把 `LRUPromptCache` 宣称为 APC 替代，也不能删掉现有开关而不记录能力变化。
- 本轮完成 generic MLX-LM vision provider 的缓存生命周期切片：默认 session-local；显式 APC 开启后才跨 session 共享，带媒体语义键、LRU/byte bound、并发锁保护。API session 清理按默认隔离策略释放该 session cache；共享 APC 仅在模型卸载时释放。新增生命周期、预算和旧环境变量兼容测试；聚焦 13 项、全量 headless 276 项通过，模块编译及 `git diff --check` 通过。尚无 Metal cache clone/restore 输出等价验证；这仍未覆盖 APC 的分块索引、SSD tier、 admission/backpressure 或旧 VLM provider。

## DeepSeek V4.1 SSD 替代方案复核（2026-11-26）

### DeepSeek V4.1 的 MLX-LM 替换边界（复核）

- 对照锁定版本中的 `mlx_lm.models.deepseek_v41.model.TextModel` 与 `mlx_vlm.models.deepseek_v4.language.DeepseekV4Model` 后，确认不是“相同 target，只差视觉 tower”。MLX-LM 提供 DeepSeek V4.1 的文本 backbone、标准 decoder/cache 和 MoE 权重转换；VLM target 另外有显式图像可见性 mask、图像行非因果注意力、按 image token 改变 expert routing、外部 `inputs_embeds`、hidden capture 与 DSpark taps，视觉支路另有 ViT/Aligner。
- 官方 [DeepSeek V4.1-Flash inference config](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/inference/config.json) 中，文本主干参数包括 40 层、hidden dim 5120、384 routed experts、每 token 选 6 个专家、Q-LoRA rank 1280、head dim 512；同时明确配置了 Engram 层 `[1, 14]`、3 个 MTP 层及 32 层视觉塔。MLX-LM target 的主干尺寸与这些关键文本维度相符，说明 MLX-LM 是直接接替文本骨干的合适基础；但配置里同时存在的视觉、Engram、MTP/DSpark 路径不能因尺寸吻合而视作已实现。
- 逐项接口差异：MLX-LM `TextModel` 当前以 token IDs 建立因果 `window_idx`/`LayerCache`；VLM 的图像 sentinel 会参与每层的非因果可见性 mask。MLX-LM Router 只按 hidden states 路由；VLM `MoEGate` 还接收 `input_ids`，以视觉专用 bias 改变 image-token 的专家选择。MLX-LM sanitizer 也会丢弃视觉与 Aligner 权重。只在 MLX-LM decoder 前注入图像 embeddings 仍会漏掉旧 VLM 图文路径实际提供的行为。Engram/DSpark/MTP 权重是否可用属于各自模型能力范围，不从该 sanitizer 差异推导为此次 VLM 替换要求。
- 进一步核对两边的 layer 对象：MLX-LM `DecoderLayer` 由 `self_attn`、`mlp`、`input_layernorm`、`post_attention_layernorm` 组成，并通过 `LayerCache` 维护压缩 KV/index；VLM 的 `DeepseekV4Block` 使用 `attn`、`ffn`、`attn_norm`、`ffn_norm` 和 `CacheList`。所以复用 MLX-LM target 时，应让 MiniMLX 在 MLX-LM layer/weight layout 上增加 image mask 和 router 输入，而不能把 VLM layer 实例或权重路径原样接到 MLX-LM target。MLX-LM sanitizer 已负责其自身 DeepSeek 权重 remap/packing，MiniMLX 扩展需保留这些已转换参数并单独装载上游丢弃的必要权重。
- 可复用边界也已缩小：MLX-LM `Attention.__call__` 已接受逐 query 的 `window_idx`，MLX-LM `TextModel` 已按 `LayerCache` 管理本地与压缩 KV。因此 image-local visibility 的接入应先映射到这套索引/cache contract；不需要先复制或替换 MLX-LM 的 sparse-attention 实现。仍需在 image-bearing prefill 和压缩 KV 的联合场景，对照 VLM 的 `_extend_mask` 可见性语义；未经对照不能把索引方案当成等价实现。
- 因此替换方向应明确为：以 **MLX-LM 的 DeepSeek 模型、loader、通用层和 cache 为主干**，由 MiniMLX 补足旧 VLM 图文调用实际经过的图像权重装配、image-aware mask/router 输入和 processor；不另造一套完整 DeepSeek 文本模型，也不保留 VLM 作为长期平行实现。Engram/DSpark/MTP 等未由锁定旧 VLM DeepSeek 路径实现的额外能力不纳入 parity 清单。最后仍须对同一适用 checkpoint 做权重、输出和 cache 对照。当前开发环境没有 Metal device，且本机没有 DeepSeek checkpoint；该家族设备验收仍未完成。
- 2026-11-27 核验官方 MLX-LM 上游：PR [#1895](https://github.com/ml-explore/mlx-lm/pull/1895) 已合并，提交说明明确其实现范围是 DeepSeek-V4.1-Flash 的 text backbone；最初 parity 检查使用随机初始化的 172,720 参数 checkpoint。它补齐了 MLX-LM 的文本 target，但没有提供旧 VLM 图文路径中的 ViT/Aligner、image-aware attention/路由；这些才是本次替换要迁移的差异。该 PR 也没有实现 Engram，后者属于本次 parity 范围之外的额外模型能力。

### 本机模型的当前实际路由核对（2026-11-26）

- 重新枚举本机 15 个含 `config.json` 的模型目录，并分别用 TEXT/IMAGE/VIDEO 请求调用当前 `CapabilityResolver`。没有一个请求选中 `mlx-vlm-runtime` 或 `deepseek41-mlx-vlm-runtime`；有视觉实现的本机模型落入对应 MLX-LM/MiniMLX provider。纯文本 checkpoint 的图像/视频请求按其实际能力显示为 `missing_component`/`unsupported`，没有被算作 VLM 路由成功。
- 这说明本机已下载模型的默认路径没有依赖通用 VLM fallback；但它不证明该 fallback 冗余：该注册仍为未列入本机的兼容模型提供通用加载入口，DeepSeek V4.1 也有专用注册。删除 fallback 前，仍需完成已承诺模型范围的 MLX-LM 替换与验收，不能把“当前本机没有命中”当作可删的证据。

### 已移除的通用 VLM fallback：迁移边界历史记录（2026-11-27）

- 迁移前 registry 的 `mlx-vlm-generation` 是 family-neutral catch-all：只要模型声明视觉组件、请求模态满足 TEXT/IMAGE/VIDEO，且未被 MLX-LM/MiniMLX 专用 provider 排除，就会选择它。该 provider 已从生产 registry/runtime 移除；当前不再把未知视觉架构委托给 mlx-vlm。
- 锁定的 MLX-LM `PROCESSORS` 运行时注册只有 `inkling2` 与 `muse_spark`；MiniMLX 另有 Qwen2.5-VL、Qwen3.5、Qwen4-Exp、Gemma4 专用实现。MLX-LM model remapping 中出现某个 vision family 名称，并不等于它有 processor：必须同时确认 processor 模块实际存在、目标 `embed_inputs` 接受 processor 输出，并验证 IMAGE/VIDEO 的完整生成链路。
- 因而迁移时没有把 catch-all 名称简单改成 `MLX-LM vision`：已登记家族由 MLX-LM target 与最小 MiniMLX components 负责，无法解析的外部架构明确报告 unsupported/missing component。未注册架构不再由第三方 fallback 静默接管。DeepSeek 路径的当前设备验收状态见迁移计划。
- Gemma4 Unified 的 MiniMLX 输入预处理已与已安装 mlx-vlm 0.7.2 的对应参考处理器逐张量 CPU 对照：4 种尺寸/长宽比图片的 `pixel_values` 和 `image_position_ids` 完全相同；3 帧视频的 `pixel_values_videos` 和 `video_position_ids` 也完全相同。对照使用本机 Gemma4 checkpoint 的 `processor_config.json`，旧视频处理器按其真实默认 70 个 soft tokens/frame 初始化。`Tests.test_gemma4_unified_processor` 与无 mlx-vlm runtime 初始化用例共 8 项通过。当前执行环境无 Metal device，因此 MLX-LM target strict load、图像/视频 logits/生成与流式对照仍未验证；这条迁移仍不能作为删包的端到端验收。

- `mlx_vlm.moe_offload.repack()` 对原始 DeepSeek expert key 采用按层 sanitizer fallback，最终把每层 `experts.E.w1/w2/w3.{weight,scale}` 转为 VLM 私有 `experts/layer_*.safetensors` + `offload_index.json`；`mlx_vlm.utils.load_model()` 会据此 patch VLM routed experts。MiniMLX 不应继续调用这条 CLI/loader 专有格式。
- 锁定 MLX-LM 的 `mlx_lm.models.deepseek_v41.checkpoint.sanitize(model, weights)` 已实现 DeepSeek key remap、FP4/FP8 weight view 与 scale repack、专家堆叠和专家计数校验。该 helper 只读取 `model.args.n_routed_experts` 与 `model.args.o_groups`；VLM DeepSeek `ModelConfig`/`LanguageModel.args` 具备相同字段，故静态 API 结构允许通过轻量 args holder 复用官方转换，不必构造第二套模型类。真实模型 config 和实际 shard 仍未本地验证。
- MiniMLX `OffloadSwitchGLU` 的 `(x, indices)` routed-output 接口和 VLM `MoE.__call__` 的 fallback 分支形状相合；但实际模块的 activation、量化投影和官方 sanitizer 后的张量 shape 还需权重级/设备级校验。因此当前只确认了转换实现可复用的方向，未将 DeepSeek VLM runtime 切换到该分页器。
- 2026-11-26 的初版 sidecar 曾按 VLM 模块路径命名。后续迁移改为保存 MLX-LM sanitizer 生成的 stacked key `model.layers.N.mlp.experts.switch_mlp.{projection}.{weight|scales}`，并用 MiniMLX 的 `checkpoint_path_resolver` 将仍运行的 VLM 模块路径映射到该布局；sidecar fingerprint/完整性校验同步升级，旧 sidecar 不会被误复用。这样分页存储已与 VLM 树解耦，但模型 forward/load 仍为 VLM。该路径没有真实 checkpoint/Metal 验证。

## Qwen2.5-VL 实际 checkpoint 的处理器核验（2026-11-26）

- 在本机 `~/.minimlx/models/mlx-community--Qwen2.5-VL-7B-Instruct-4bit` 对照发现模型同时有 `chat_template.json` 与 tokenizer 的纯文本模板。此前 MiniMLX 只读 `processor_config.json`/tokenizer template，导致图文 `content` 列表交给纯文本模板时抛 `TypeError`。现在 template 优先级为 processor config、模型目录 `chat_template.json`、tokenizer template；增加优先级回归用例。
- 用真实本地 tokenizer/config 和合成 224×224 图片执行 Torch-free PIL 预处理成功：prompt 170 字符、`input_ids (1, 89)`、`pixel_values (256, 1176)`、`image_grid_thw=[[1,16,16]]`。视觉 checkpoint header 仍为 390 个 F16 张量、约 1.35 GB。此证据验证 processor 输入合同与权重 schema，不验证 MLX 视觉 tower、图文 logits、生成、cache 或低内存 SSD 行为；Qwen2.5 opt-in provider 保持设备验收门槛。
- 全量 headless 测试 285 项通过；上述测试没有 Metal 设备执行。
- 随后在 Metal 上使用本地 checkpoint 做了真实 adapter 对照。单图与两张不同分辨率图片请求中，MiniMLX/MLX-LM 与 legacy mlx-vlm 的 prompt token IDs、greedy generated token IDs、输出文本均完全一致；每条路径的两次生成也各自稳定。过程中修复了 MiniMLX 媒体入口错误调用不存在的 `_image_input` 方法，以及视觉 RoPE `mx.arange` 接收 MLX scalar 而非整数的问题。该对照只覆盖单/双图片和短 greedy 请求，不覆盖长上下文、MTP/DFlash、视频、低内存 SSD paging、并发/cache 行为或所有图像尺寸。Qwen2.5 candidate 仍 opt-in，待这些能力明确后再考虑默认路由。
- 上述 Apple Silicon 对照已整理为 `tools/compare_qwen25_vision_routes.py`，隔离进程运行两条 route，构造不同尺寸红方块/蓝圆图片，检查 prompt token IDs、greedy output token IDs、文本及重复稳定性。工具在当前本机 Qwen2.5-VL checkpoint 上以两次重复运行通过（4/4 case comparison 全等）；短样例 prefill/decode 时延接近，但不作为性能结论。该脚本是窄范围回归工具，不能代替全模型族、长上下文或 SSD/speculative 验收。
- 含以上 adapter/template 回归的全量 headless 测试现为 287 项通过；静态编译和 `git diff --check` 通过。

## Qwen3.5 BF16 selective-loader 核验（2026-11-26）

- Qwen3.5 comparison harness 的 legacy provider 曾因 thinking trace 在 48-token 上限处截断而产生假阴性；给普通与 stream 调用传 `chat_template_kwargs={"enable_thinking": False}` 后，legacy OCR、计数、是非判断、图像空间关系/顺序、多轮和流式用例通过。
- MiniMLX route 因 NumPy 不支持 safetensors BF16 conversion 而在视觉 tower 加载阶段失败。候选 loader 已改为逐 tensor raw byte read，BF16 以 uint16 位模式建立 MLX array 并 view 到 `mx.bfloat16`。Headless tests 覆盖原始 payload、shape/byte length 不一致拒绝和 JSON header 解析失败时关闭文件；六项 Qwen3.5 checkpoint tests、全量 290 项 headless tests、compile 与 diff whitespace check 通过。
- 以上不证明 Metal tensor materialization、vision forward 或生成等价；修复后的真实设备 comparison 尚未执行。Qwen3.5 image/video provider 继续 opt-in，legacy `mlx-vlm` runtime/registry/package dependency 尚不能删除。

## MLX-LM processor registry 与 MiniMLX 路由一致性（2026-11-26）

- 发现 MLX-LM vision adapter 已动态读取安装包 `PROCESSORS`/module files/remappings，但 MiniMLX task/component registrations 仍硬编码 `inkling2_loop` 与 `muse_spark`。这会导致上游以后新增 processor 时，adapter 能识别、resolver 却无法选路由。
- 新增无 MLX import 的 `mlx_lm_processor_registry.py`，从安装 distribution 的 processor declarations、实际 `models/*/processor.py` 文件和两个 remapping 表生成 matcher facts。Registry 的 generic vision task/provider component 改为使用相同 facts；映射到未安装 processor 的模型别名不会获注册。
- 现有锁定环境 facts 为 `inkling2`、`inkling2_loop`、`muse_spark`。`config.json` 的直接 `processor_type` 也参与 identity match；若该类型未安装则不匹配。若 mlx-lm 或其 processor 缺失，registry 使用不可匹配 sentinel，避免空 family 被解释成“任意模型”。alias/filter、动态 registry 和缺依赖 fail-closed tests，加相关 adapter/registry tests 共 113 项通过；全量 headless suite 294 项通过，模块编译和 diff check 通过。此项维护 processor route 自动发现，不表示增加了新视觉模型支持或移除了 legacy provider。

## Runtime provider 生命周期与模态路由约束（2026-11-26）

- Runtime 初始化时按初始请求解析并加载单一 family/backend adapter。后续 `infer()` 按实际模态重新解析 capability plan，并要求 plan 指向同一个已加载实例；当前没有跨 provider 动态切换。
- 因此不能只把 Qwen2.5-VL text-only 请求迁到 MLX-LM、却保留另一 image provider：用户先 load 文本模型再发图像请求时会遇到 provider 实例不匹配。该尝试已撤回，原路由未改变。
- 后续任何按模态迁移需先满足同一个已加载 adapter 的完整承诺模态，或先设计并验证 provider switch、模型复用、缓存/加速状态和卸载语义。只通过 resolver 计划测试不足以验收此类变更。

## Qwen2.5-VL 视频输入迁入 MLX-LM adapter（2026-11-26）

- 锁定 `mlx_vlm/models/qwen2_5_vl/processing_qwen2_5_vl.py::Qwen2_5_VLProcessor.__call__` 后确认：Qwen2.5 视频占位符按每段视频的 `prod(video_grid_thw) // merge_size²` 扩展成连续 `<|video_pad|>` token；不像 Qwen3-VL processor 那样在每个 temporal group 插 timestamp/vision block。视频特征由 Qwen2.5 vision tower 和 `video_grid_thw` 送入 target，MRoPE 用单个 `vision_start` 后的完整连续 token span。
- Qwen2.5 的 opt-in MLX-LM adapter 现在自行完成视频抽帧、Torch-free patchify、模板消息保序、placeholder/grid 校验、vision tower feature 注入和视频 MRoPE，再由 MLX-LM `stream_generate(input_embeddings=...)` 运行 target。混合图像+视频明确拒绝，不会误配视觉 span。抽帧 temporal factor、Qwen2.5 patch geometry 和 video marker mapping 有 headless tests。还发现 resolver 原来仍只给此 adapter 注册 TEXT/IMAGE，现已加入 VIDEO，并有 capability route 回归用例。
- 新增 CPU 对照测试，从已安装 mlx-vlm 的 `Qwen3VLVideoProcessor` 源文件中隔离执行原始 NumPy/PIL resize/patchify 方法，绕开包导入时要求 Metal 的模型 runtime。奇数/偶数帧、Qwen2.5 patch 配置下，两类样例的 `video_grid_thw` 和全部 `pixel_values_videos` 数值逐项相同（最大绝对误差 0）。这证明 processor 张量契约，不证明模型视觉输出。
- 这只是 `mlx-vlm` Qwen2.5 processor/generation route 的迁移候选；Qwen2.5 provider 仍 opt-in，尚未与旧 route 做视频 token/输出 Metal 对照。adapter 的总 checkpoint 低内存 admission 仍会拒绝需要 SSD 的场景，因此不能切默认 route或移除旧 provider。聚焦相关测试 26 项加 processor parity 2 项、全量 headless suite 302 项通过；`py_compile` 与 `git diff --check` 通过。
- 后续补齐了该 adapter 的多模态流式入口：普通和流式路径共享输入准备与 generation options，流式逐 token 调用 MLX-LM `stream_generate(input_embeddings=...)`，并在结束/异常时清理临时 MRoPE 状态。Resolver 对 `stream=True` 的显式能力声明也有回归测试。adapter + video processor contract focused suite 14 项通过，全量 headless suite 304 项通过。Metal 上的 image/video stream、cache/MRoPE 数值对照以及需要 SSD 的加载场景仍未验收，所以本候选仍 opt-in，不替代默认 mlx-vlm provider。
- `tools/compare_qwen25_vision_routes.py` 现覆盖 isolated legacy/MLX-LM 的单图、双图普通生成和单图 streaming，对比 prompt/generated token IDs 与最终文本；静态编译、CLI help 与 diff whitespace 检查通过。当前无 Metal device，尚无真实模型运行结果。这个工具只补齐可复现验收入口，不代表 route 已通过。


### 2026-11-28：DeepSeek V4.1 Engram 非阻断能力研究

> **迁移范围更正：** Engram/DSpark 是官方 checkpoint 的额外能力，不是本次 `mlx-vlm` 替换的 parity 门槛。锁定的旧 `mlx-vlm` DeepSeek V4 路径未实现 Engram 前向，`LanguageModel.sanitize()` 会跳过 `mtp.*`；`tools/legacy_deepseek_adapter.py` 也明确不把旧路由视为 Engram 支持。以下 Engram 研究记录仅作后续能力探索，不能阻塞或替代此次工作。此次仍要验证的 DeepSeek 项目，是旧 VLM 路径实际承载的图像生成、普通加载与 SSD 专家分页，并需使用可代表旧路径的真实 checkpoint。

- **非阻断的额外能力记录：**生产 provider 当前明确拒绝非空 `engram_layer_ids`，DeepSeek pager 也拒绝 Engram tables；因此不能声称 MiniMLX 支持包含该额外组件的官方 V4.1 checkpoint。这一事实用于避免错误支持声明，不是替换旧 VLM 实际能力的验收缺口，也不改变本次模型级验证选用 7–9B 原生 MLX checkpoint 的标准。
- 核对 DeepSeek 官方 `inference/engram.py` 与官方 checkpoint `config.json`：Engram 不只是 SSD 表读接口。配置含 Engram layers `[1, 14]`、两个约 384M embedding tables、最大 4-gram、8 heads、256 head dim、pad token 2 与 compressed vocab 99092。官方前向还要求 tokenizer decode/规范化后构造 compressed token map、按 layer seed 生成 hash multipliers、用不重叠 prime bucket ranges 计算 rolling XOR hashes，并跨 prefill/decode 保存 n-gram 状态；图片 sentinel 必须切断 n-gram window。实现因此需要同时接通 tokenization/hash state、decoder layer fusion、checkpoint table layout/row lookup 和 cache 生命周期，仅解除 `engram_layer_ids` 拒绝会静默丢失模型能力。
- `DeepSeek41EngramLookup` 与 `EngramPageStore` 的研究原型没有接入 MLX-LM target；这项独立研究不纳入本迁移的完成清单。保留 fail-closed 可防止把 Engram checkpoint 误当成已支持。来源：[官方 Engram 实现](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/inference/engram.py)、[官方模型配置](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/config.json)、[DeepSeek Engram 项目说明](https://github.com/deepseek-ai/Engram)。

### 2026-11-28：Engram address 第一阶段实现

新增 `python/minimlx_runtime/deepseek41_engram.py`，只实现可单独核验的 deterministic addressing：官方 prime bucket 分配规则、每层固定种子的 hash multipliers、tokenizer NFKC/NFD/accent-strip/lowercase/whitespace normalization token map、rolling XOR n-gram address，以及跨分块保存最近 n−1 个 compressed IDs 并对图片位置写 DEAD 的 reference state。`Tests/test_deepseek41_engram.py` 七项覆盖真实 V4.1 Engram config 参数、prime/offset 布局、逐地址 scalar 方程、分块一致、图像断窗和输入 fail-closed。七项全部通过，目标模块/test `py_compile` 与 `git diff --check` 通过。

该模块仍是 CPU address reference，不被 runtime adapter 调用；没有新增 MLX GPU 地址 kernel、tokenizer 初始化接线、table checkpoint key mapping、FP8 block dequant/SSD page fetch、Engram residual gate/fusion 或请求级 cache lifecycle。DeepSeek Engram checkpoint 依旧由现有 loader 明确拒绝；此切片不改变模型支持声明。官方实现位置：[DeepSeek V4.1 `inference/engram.py`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/inference/engram.py) 与 [`inference/model.py`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/inference/model.py)。

### 2026-11-28 Qwen4 prefill projection discrepancy follow-up

Offline comparison of the saved Qwen4 stage arrays narrowed an early numeric divergence to the first attention hyper-connection down projection: legacy has a 320-wide standalone low-rank projection, while MLX-LM folds the 4-wide block injection into a 324-wide quantized projection. The old Qwen4 batch-invariant verifier dispatches such dense projections through its target-verifier helper; MLX-LM `GatedResidual` calls them directly. A temporary MiniMLX `gather_qmm` wrapper for the four hyper-connection projections was tested on host Metal using a synthetic group-size-64 layer and failed to match the legacy optimized affine output. The local Flash Next config uses group size 32, so that metric is not representative; the wrapper was withdrawn and the focused installer tests restored to the original three gates (5 tests pass). A group-size-32 synthetic comparison and a Qwen4 checkpoint rerun remain open. Do not treat the temporary wrapper as a fix or the group-64 output as a model conclusion.
