# One RSI 核心设计

> 当前处于设计阶段

## 1. 设计目标

One RSI 的目标分两个阶段展开

### 1.1 第一阶段：提升训练与推理框架的效率

第一阶段全部围绕**训练与推理框架优化**展开：

- **训练框架**：提升训练效率（MFU、收敛速度、利用率）；
- **推理框架**：提升推理吞吐；降低 **TTFT**（time to first token，首 token 延迟）与 **TPOT**（time per output token，单 token 生成延迟）。

### 1.2 第二阶段：模型结构的定制方向

框架效率稳住之后，进入模型结构层面的定制。典型改动方式：

- 在 Transformer block 内增加或调整层，例如 input 层、LM 嵌入层；
- 同一个模型改动，要**同时落在训练框架与推理框架两侧**：训练结构与推理结构同步变更，而不是只改一侧、另一侧再补适配。

## 2. 三条基本要求

1. **产出可运行的制品。** One RSI 产出的不是建议、补丁说明或纸面方案，而是可以直接运行的源码制品。制品要能在 Unitin Platform 里直接运行、直接跑实验。
2. **成本核验。** 体系自身必须带成本核验：同等改动下，RSI 产出的整体投入成本不高于人工开发；做不到成本优先的改动，不进入交付。
3. **完整校验链路。** 每条产出都要走完整校验链路：pipeline 对比、基准与回归对比，统一过门禁；任一维度不达标即拒绝推进。

## 3. 约束

1. **基模规模有限。** 受笔者手中 GPU 算力限制，后续训练按现有可训机器的条件规划，基模与训练规模以本地可承载为上限。
2. **架构与训练链路高度绑定。** One RSI 在架构上分成两部分：`rsi-train`（RSI 模型训练）与 `rsi-runner`（运行时 runner），对应仓库中的 `unitin-rsi/train` 与 `unitin-rsi/runner`。

## 4. 实现路径

实现分三步：先做基模边界验证与 Runner 构建，再做 Trainer 数据采集与训练路径定制，最后打通 Trainer 与 Runner 协同并验证产物效果。

### 4.1 底层方案选型

| 层 | 选型 | 说明 |
|---|---|---|
| RSI Runner | **Harness** | 模型与环境的交互壳：上下文组装、工具调用、环境执行；runner 侧的交互能力统一由 Harness 承载。 |
| RSI Train | 两阶段：① **蒸馏（SFT 冷启动）**；② **Agentic RL 强化训练** | 训练目标与路径按第一阶段基模实测出的能力边界（失败模式）反推设计，不先验写死。组件侧：蒸馏走 Megatron-LM 训练；RL 阶段由 VeRL + UniAgent + Harness 编排，Megatron-LM 服务 training 侧，SGLang 服务 rollout 侧。 |

## 5. 具体实现

### 5.1 基模的边界能力验证与 Runner 构建

先完成 RSI Runner 的整体架构设计与源码实现（Harness 先行），再在基模上跑通 Runner，验证当前基模的能力边界。

**验证的核心问题**：基模能否独立完成训练 / 推理框架优化方向上的修改。拆成四层能力逐层验证：

1. **目标识别**：给定一个优化目标，模型能否正确识别这是哪一类诉求。例如输入指令"提升 TTFT"，模型要先识别出这是推理侧首 token 延迟优化，而不是吞吐或训练侧问题。
2. **优先级判断**：在改动过程中，模型能否判断各动作的先后顺序与取舍，而不是一次性罗列所有可能。
3. **修改路径生成**：能否为目标生成可落地的修改路径。以 TTFT 为例，优化方向本身是分叉的——KV cache 优化、continuous batching、其他方向，具体走哪条取决于各框架的实现；模型需要结合框架现状选出路径，而不是泛泛而谈。
4. **自评测**：模型能否自动评测生产代码的质量，并自动完成效果验证。

#### 5.1.1 模型选型

**选型标准**

1. 模型可私有化部署（权重可自托管，支撑后续蒸馏与 Agent / RL 迭代）；
2. 模型支持 API 调用（阶段一先以 API 接入做横向能力评测）。

**候选模型列表**（截至 2026-11 公开榜单聚合；型号、参数与许可以官方 model card 复核为准）

候选分两组：**闭源 API** 仅作能力上限对照与横评参照，不进入私有化部署与蒸馏权重链路；**开源权重** 才可作为蒸馏教师候选，且许可必须与仓库口径兼容。

*闭源 API（横评参照，不进蒸馏链路）*

| 模型 | 提供方 | 定位 |
|---|---|---|
| Claude Fable 5.2 / Opus 5.5 / Sonnet 5.5 / Haiku 5.5 | Anthropic | 长程 agentic 编码与推理，Claude Code 同家族；Fable 为旗舰、Sonnet 均衡、Haiku 轻量低价 |
| GPT-6.2 Astra / Sol；GPT-6.1 Terra | OpenAI | 前沿软件工程、agent 与 computer use；Astra 旗舰、Sol 均衡、Terra 低价快速档 |
| Gemini 4 Carbon / Neon / Hydrogen / Argon | Google | 编码、科学推理与多模态；Carbon 旗舰，Neon 介于旗舰与轻量档之间、AA Coding Agent Index 第一且单任务成本低于 Carbon，Argon 与 Hydrogen 为更快更便宜的档位 |
| Qwen4-Max | 阿里巴巴 | 中文任务第一梯队，作中文场景对照 |

*开源权重（蒸馏教师候选，可私有化部署）*

| 模型 | 提供方 | 参数（总 / 激活） | 许可 | 备注 |
|---|---|---|---|---|
| DeepSeek V4-Pro | DeepSeek | 1.6T / 49B | MIT | 性价比、世界知识与长上下文 |
| DeepSeek V4.1 Flash | DeepSeek | 552B / 8–16B | MIT | 低成本长上下文 agent，低调用成本 |
| GLM-5.3 | Z.ai | 744B / 40B | GLM-5.3 License（定制，MIT 型授予） | 编码与终端 agent，GLM-5.2 同基座的后训练升级版；商用、微调、再分发允许，仅年收入超 100 亿美元的 MaaS 服务商需过 Z.ai 安全审查；内嵌模型的终端产品与纯 API 转售明确豁免 |
| GLM-5.2 | Z.ai | 744B / 40B | MIT | 前代旗舰，许可最宽松、无地域限制，作宽松许可档候选 |
| GLM-5.3-Flash | Z.ai | 320B / 18B | MIT | 轻量多模态档，适合快速自托管迭代 |
| Kimi K3.1 Pro / K3 | Moonshot AI | 2.8T / 104B | 定制许可 | 长程工程与研究任务；权重体量超出单机自托管范围，许可需复核 |
| Qwen3.8-27B | 阿里巴巴 | 27B dense | Apache-2.0 | 自托管与二次微调友好，中档候选 |
| gpt-oss-120b | OpenAI | 117B / 5.1B | Apache-2.0 | 单张 80GB GPU 可服务，推理与工具调用能力强 |
| gpt-oss-20b | OpenAI | 21B / 3.6B | Apache-2.0 | 16GB 内存可跑，端侧 / 本地快速迭代档 |
| Hunyuan Hy4 Preview | 腾讯 | 770B / 49B | Apache-2.0 | 宽松许可的前沿档 |
| Step 5 Preview | StepFun | 600B / 27B | StepFun Model License | 编码 agent；自定义许可，商用条款需复核 |

*学生小模型候选（蒸馏后再做 Agent 与 RL 训练）*

- 基线：**Qwen2.5-3B-Instruct**，备选 1.5B 一档；
- 同档可替换备选：gpt-oss-20b、GLM-5.3-Flash、Qwen3.8-27B，按横评与自托管成本结果再定。

**口径与风险备注**

- 闭源模型只走 API 横评；其输出能否用于蒸馏受服务条款约束，默认不作为蒸馏教师；
- 定制许可条款与 MIT 不完全等同，需分档看待：GLM-5.3 为 MIT 型授予，仅超大 MaaS 服务商附安全审查条件；Kimi K3、Step 5、Qwen Max 档的商用与再分发条款需逐条核对官方许可证文本；Apache-2.0 / MIT 档与仓库根许可兼容度最高；
- 本表版本与参数来自 2026-11 公开榜单聚合，可能存在滞后或误差，最终选型以官方发布与复现评测为准。

#### 5.1.2 基于 Harness 的 Runner 构建

**定位**

Runner 是由 Harness 驱动的执行管线：模型只负责出决策与改动，Harness 负责上下文组装、工具调用、沙箱执行、构建打包与评测记录，对应仓库 `unitin-rsi/runner`。阶段一用 API 模型驱动横评，阶段二后切换为自研学生模型驱动；两类后端走同一套适配接口，模型后端与版本可替换，Harness 管线本身不变。

**对接 DeepSeek Harness（dsh）**

执行壳直接复用 **DeepSeek Harness（`dsh`）**，不自研 Agent 循环。以下口径截至 2026-11（dsh v0.1 developer preview，MIT；官方声明存在兼容性破坏变更，接入需锁定版本）：

- 仓库：<https://github.com/deepseek-ai/deepseek-harness>；文档站：<https://deepseek-harness.github.io/deepseek-harness/>。
- 架构：Cordis "everything-is-a-plugin" 运行时，插件覆盖 models / tools / skills / sessions / sandbox / storage / loops；会话为追加式 SessionEvent 日志，支持 resume / fork / replay。
- Python SDK：`pip install deepseek-harness-sdk`（Python ≥ 3.10）。SDK 启动内置 `dsh --profile sdk` 运行时，子进程经 stdio 上的换行分隔 JSON-RPC 通信；`DeepSeekHarness(...)` 作为上下文管理器复用运行时；`harness.run(prompt, session_id=...)` 返回 `RunResult(session_id, final_response, finish_reason, events, notifications)`。
- 职责分界：dsh 提供会话、循环、工具、沙箱与插件组合；本项目自管 RSI 请求结构、自主策略、指标门禁、版本注册与镜像打包。

| RSI 侧能力 | dsh 对应 |
|---|---|
| 会话 / 轨迹 | `ctx.sessions` 追加式事件日志（resume / fork / replay） |
| Agent 循环 | `ctx.agentLoop` / `ctx.agents` |
| 工具注册 | `ctx.tools` |
| 执行隔离 | sandbox 插件与权限策略（高危操作需审批） |
| 模型适配 | models provider 插件，可替换其他提供方 / OpenAI 兼容端点 |

适配层落在 `rsi_runner/dsh/` 子包：`adapter.py` 负责 SDK 生命周期与 `RunResult` → `DshRunResult` 映射，`skills.py` 负责请求 → prompt 拼装，`models.py` 负责 provider / model 绑定；副本制备由 `dsh/sandbox.py` 承接，镜像打包由 `core/image_builder.py` 承接，当前均为占位实现。可运行调用示例见 `examples/dsh_demo.py`。

**输入规范：OptimizationRequest（prompt 定义）**

Runner 接收的不是一句自然语言指令，而是一份结构化请求，字段如下：

| 字段 | 含义 | 示例 |
|---|---|---|
| `goal` | 优化目标（指标方向 + 对象，可带目标阈值） | 降低 SGLang 的 TTFT |
| `target` | 改动对象：框架、版本 / commit、子系统范围 | SGLang `vX.Y.Z`（commit 待定），推理调度路径 |
| `environment` | 运行环境：硬件、驱动 / 运行时版本、基线镜像、负载数据集 | GPU 型号、CUDA 版本、基准请求集 |
| `constraints` | 约束：允许改动的目录、兼容性要求、成本上限、禁止项 | 不得改动对外 API 契约 |
| `success_criteria` | 成功标准：效果指标、token 成本基线、对照基线、门禁阈值 | TTFT 相对基线下降 ≥ X%，吞吐不回退，单请求 token 成本不高于基线 |
| `context_refs` | 附加上下文：profiling 报告、相关文档、已知问题 | profiler 采样结果、框架 issue 链接 |

**请求枚举（代码定义）**

请求结构与受控词表落在 `unitin-rsi/runner/rsi_runner/core/request.py` 与 `enums.py`：

| 枚举 | 取值 |
|---|---|
| `framework` | `sglang` / `megatron_lm` / `verl` |
| `domain` | `inference` / `training` |
| 推理指标 | `ttft` / `tpot` / `throughput` |
| 训练指标 | `mfu` / `convergence` / `train_throughput` |
| `direction` | `minimize` / `maximize` |

领域与指标做一致性校验：训练领域不允许填推理指标，反之亦然。

**运行管线（Harness 主循环）**

```mermaid
flowchart TD
  A[OptimizationRequest<br/>目标 / 对象 / 环境 / 约束 / 标准] --> B[上下文装载<br/>框架快照 + 基线指标]
  B --> C[规划拆解<br/>输出优化步骤计划]
  C --> D[副本制备<br/>pinned commit 的代码 worktree]
  D --> E[改动生成<br/>工具调用：读写 / 搜索 / shell]
  E --> F[构建镜像<br/>模板 Dockerfile]
  F --> G[推送镜像仓库]
  G --> H[对照评测<br/>基线镜像 vs 改动镜像]
  H -->|过门禁| I[制品发布 + trajectory 回流 Trainer]
  H -->|未达标| E
```

各阶段职责：

1. **任务接入**：解析请求，校验字段完整性，申请隔离工作区。
2. **上下文装载**：拉取目标框架指定版本快照、基线指标与 profiling 数据；组装 system prompt、工具定义与会话历史。
3. **规划拆解**：模型输出优化步骤计划（动作顺序、预期影响、风险点）；Harness 做结构校验——步骤必须可执行、且落到目标子系统范围内。
4. **副本制备**：整库 fork 目标框架（pinned commit），在独立 worktree / branch 上工作；可写目录按白名单限制，不触碰上游仓库。
5. **改动生成**：模型在副本上生成源码改动，按"推理 → 工具执行 → 观察 → 反思"循环推进。
6. **构建打包**：按模板 Dockerfile 构建改动镜像，打上可追溯标签并推送镜像仓库。
7. **对照评测**：同一负载下分别跑基线镜像与改动镜像，采集效果指标与单请求 token 消耗 / 成本，产出对比报告并过门禁。
8. **记录与回流**：留存完整 trajectory（计划、patch、镜像、指标、成本、结论），可回流给 Trainer 作为蒸馏 / RL 数据。

**成本基线与 token 计量**

- **度量口径**：每个请求记录 input tokens、output tokens、cached tokens、循环步数与估算成本（token 数 × 后端单价）；成本基线取基线模型 / 基线镜像在同一负载下的单请求 token 消耗。
- **门禁顺序**：先过效果门禁（指标不回退、达到目标阈值），再比成本。效果达标的前提下，改动方案的单请求 token 消耗不优于基线的，不进入交付。
- **横评用途**：阶段一 API 横评时，token 成本本身就是对比维度；同档效果下，单请求 token 成本更低的模型优先。

**自主程度：两种模式对照**

自主程度不是单一开关，而是"校验链路是否固定"的区间。初版定义两种模式，在同一批任务上对照跑，再定默认模式与适用边界。

| 维度 | 模式一：固定链路 + 模型自主改动 | 模式二：端到端自主 |
|---|---|---|
| 问题拆解 | 系统先拆出问题与任务边界 | 模型自行定义问题与边界 |
| 改动方案 | 模型自主决定怎么改 | 模型自主决定怎么改 |
| 校验逻辑 | 走系统预设的固定校验链路（评测、门禁、对比） | 连校验 / 评估逻辑也由模型自行生成 |
| 结论可信度 | 高：独立门禁兜底，结论可复核 | 低：存在自评偏高风险，需独立 evaluator 兜底 |
| 可追溯性 | 强：链路固定，失败易归因 | 弱：链路随模型变化，归因困难 |
| 适用定位 | 初版默认；高风险改动 | 对照实验组；低风险、探索性任务 |

判断两种模式好坏的对照维度：**效果达标率、单请求 token 成本、校验结论与独立复测的一致率、可追溯性、失败归因成本**。两套模式跑同一任务集，用上述成本基线与固定评测集度量；模式二必须挂独立 evaluator，不能由改动模型自评自验收。

模式选择由 `runner.yaml` 的 `runner.autonomy_mode` 配置，管线据此路由到对应策略实现（`rsi_runner/core/autonomy.py`），不同模式走不同的规划与校验逻辑。

**后端适配与模型版本机制**

- **统一后端接口**：一套后端抽象同时接两类后端——`api`（阶段一闭源 / 开源 API 模型，固定模型）与 `weights`（阶段二自研学生模型，本地权重）；管线、工具集、评测链路不随后端类型改动。
- **模型版本句柄**：每个被 Runner 调用的模型用不可变版本句柄标识 = 模型名 + 版本号 + 权重快照（checkpoint / commit / 训练阶段标记）；版本只追加、不覆盖，迭代产生新版本。
- **同版本多状态**：同一模型在不同训练状态下的快照（蒸馏前、蒸馏后、若干轮 RL 后）分别登记为独立版本句柄；Runner 按句柄加载对应状态，不假设权重原地更新。
- **Runner ↔ Trainer 交互**：Trainer 产出新模型版本后注册进版本表，Runner 通过句柄引用；多个版本可并存挂在同一任务上做对照（例如基线学生模型 vs RL 后模型）。

**交付物设计**

- **代码副本**：整库 fork 目标框架仓库（pinned commit），不做子目录拷贝；目录权限按白名单控制——仅声明范围内的目录可写，其余目录只读，越权改动在校验阶段拒绝。
- **镜像**：镜像命名与标签规范在系统内固定（模板见 `runner.yaml` 的 `image` 分组）；目标仓库（本地 registry / 内网 Harbor / 其他）由 Runner 配置文件指定默认推送范围。
- **产物形态**：两种可配置——① 独立 branch（默认，不触碰上游）；② PR 式评审件（生成可评审的 PR / diff 工件，供人工或评审流程走查）。

**覆盖范围**

初版同一套 Harness 覆盖三个框架：**SGLang**（推理 rollout）、**Megatron-LM**（training 侧）、**VeRL**（RL 训练循环）；框架差异通过适配器接口接入，管线主体不变。

**Agent 角色与核心流程**

一条任务按角色串联（`AgentType`，定义见 `core/enums.py`）：

| 角色 | 职责 |
|---|---|
| OBSERVER | 上下文装载，基线 / 改动后指标采集 |
| PLANNER | 优化步骤拆解与计划 |
| GENERATOR | 在代码副本上生成改动 |
| EXECUTOR | 工具执行：副本制备、构建、镜像推送 |
| EVALUATOR | 对照评测与门禁判定（独立角色，不由 GENERATOR 自兼） |

流程：`OBSERVER → PLANNER → GENERATOR → EXECUTOR → EVALUATOR`；自主模式下角色边界可重排，但 EVALUATOR 必须保持独立。

**指标体系（三类分组）**

| 分组 | 来源 | 采集方式 / 状态 |
|---|---|---|
| `insight` | insight system / insight computer 体系内指标 | 口径待定，占位 |
| `framework` | 框架原生 metrics：SGLang、Megatron-LM、VeRL 各自暴露的指标 | 由框架 metrics 采集工具拉取，适配器待接入 |
| `business` | 业务自定义指标 | 接口预留，后续暴露给用户自定义注册 |

阈值按方向取边界：`minimize` 看 `max_value` 上限，`maximize` 看 `min_value` 下限；基线与改动后同口径采集，对照过门禁。

**Harness（dsh）子系统拆分**

下表左列能力以 dsh 既有包 / 插件为落点，右列标注本项目需要自管的部分；标注"占位"的为当前待落地接口。

| 子系统 | 职责 | 归属与落点 |
|---|---|---|
| Agent Loop | 推理 - 执行 - 观察主循环，控制步数与预算上限 | dsh `agent-loop`；预算上限由 Runner `BudgetTracker` 约束 |
| LLM Integration | 统一后端抽象（`api` / `weights`），模型版本句柄与多状态快照管理 | dsh models provider 插件接端点；后端适配层 + 版本注册表在本项目 |
| Tool & Action System | 文件读写、代码搜索、shell、git、构建、镜像操作、指标查询 | dsh `tools`；构建 / 镜像 / 指标查询工具集待接入（占位） |
| Memory & Context | 上下文装载、超长会话压缩、轨迹落盘 | dsh `sessions`；RSI trajectory 字段与回流口径在本项目 |
| Safety & Permissions | 沙箱隔离、目录白名单、命令白名单、人工确认节点（`auto` / `human-approval` 双模式） | dsh sandbox 插件与权限策略；目录白名单、卡点节点由 Runner 配置 |
| Orchestration | 规划 / 生成 / 评估角色分离，子任务调度 | 角色编排层（本项目），模式二下角色边界可重排 |
| Extensibility | 框架适配器（SGLang / Megatron-LM / VeRL）、新指标项、hooks 扩展点 | 适配器接口（本项目，待接入） |

**产物**

- 代码副本：整库 fork + 目录白名单；改动落在独立 branch，或产出 PR 式评审件；
- 可追溯标签的改动镜像（按配置推送到指定镜像仓库）；
- 基线 vs 改动的评测对比报告（含效果指标与 token 成本）；
- 完整 trajectory（供后续蒸馏与 Agentic RL 使用）。

**配置文件（单一 `runner.yaml`）**

所有配置收敛到一份 `unitin-rsi/runner/runner.yaml`，按分组字段组织；代码侧 dataclass 见 `config.py`，与 YAML 顶层分组一一对应：

| 分组 | 关键字段 |
|---|---|
| `runner` | 执行模式（`auto` / `human_approval`）、自主模式（`fixed_pipeline` / `full_autonomy`）、默认后端、产物形态 |
| `backend` | 后端类型（`api` / `weights`）、模型版本句柄、API 接入信息 / 权重路径、注册表存储 |
| `dsh` | dsh 运行时：隔离 home、profile（`sdk` / `sdk-minimal` / `web` / `headless`）、provider / model、reasoning_effort、max_tokens、cordis patch 文件、端点与密钥环境变量 |
| `workspace` | 上游仓库与 pinned commit、可写目录白名单、只读目录 |
| `image` | 镜像命名模板、目标 registry、推送开关 |
| `budget` | 最大步数、input / output / total token 上限、单任务成本上限 |
| `approval` | 规划 / 构建 / 推送 / 合并卡点开关 |
| `eval` | 基线来源、效果指标与阈值、成本门禁、对照任务集【待定稿】 |

**代码落点**

Python 骨架分两层：`rsi_runner/core/` 为 RSI 主管线与领域定义（不依赖 dsh SDK）；`rsi_runner/dsh/` 按 dsh 能力分层组织适配层。

`core/` 模块：

| 模块 | 职责 |
|---|---|
| `enums.py` | 框架、领域、指标、后端 / 执行 / 自主模式、产物形态、卡点节点、`AgentType`、`MetricGroup` 枚举 |
| `request.py` | `OptimizationRequest` 结构与领域 - 指标一致性校验 |
| `version.py` | 不可变模型版本句柄 `ModelVersion` |
| `config.py` | 单一配置文件的分组 dataclass 与加载 |
| `backend.py` | 后端抽象（`api` / `weights`）与模型版本注册表 |
| `autonomy.py` | 两种自主策略，按 `autonomy_mode` 路由 |
| `metrics.py` | 三类指标采集器、指标定义与阈值门禁 |
| `image_builder.py` | 镜像构建 / 推送抽象，Docker/Harbor 实现占位 |
| `harness.py` | 主管线编排：角色串联、预算跟踪、人工卡点、八阶段骨架 |

`dsh/` 适配层（对应 dsh 插件分层）：

| 子模块 | dsh 层 | 职责 |
|---|---|---|
| `adapter.py` | runtime / app | SDK 生命周期、会话创建 / 恢复、`RunResult` 字段映射 |
| `models.py` | models | provider / model 绑定与 SDK 模型参数 |
| `tools.py` | tools | 工具清单、权限分级、cordis patch 片段 |
| `skills.py` | system-prompt / skills | 系统提示词与任务指令组装 |
| `sessions.py` | sessions | 会话句柄、轮次记录、轨迹写入 |
| `storage.py` | storage | JSONL 轨迹与产物索引持久化 |
| `sandbox.py` | sandbox | 仓库副本规格、句柄与隔离接口 |
| `loops.py` | agent-loop | 角色间大循环：预算检查、用量记账、停止条件 |
| `examples/dsh_demo.py` | — | Agent 调用示例：构造请求 → 组装提示词 → 启动 dsh → 打印返回结构 |

**初版口径（待定稿）**

- 代码副本整库 fork，目录权限按白名单控制；模型权重不作为副本对象；
- 评测在镜像内运行，基线镜像与改动镜像使用同一负载对照；
- 后端走统一适配接口，模型以不可变版本句柄注册，支持多版本、多状态并存；
- 自主程度默认**模式一**（固定校验链路 + 模型自主改动）；模式二作为对照实验，不直接产出交付制品；
- 执行模式双轨：**全自动**与**人工确认**，卡点节点与预算上限全部配置化。

**待确认问题**

1. **评测基线**：基线指标来自固定 benchmark 集还是 profiler 采样？效果门禁与成本门禁阈值由谁定义？（下一轮补充）
2. **模式对照**：两种自主模式的对照任务集、样本量与判定阈值待定；模式二的独立 evaluator 由谁充当。
3. **回流字段**：trajectory 中哪些字段回流 Trainer（计划轨迹、patch、评测分、token 成本、失败原因等）？
4. **版本注册表**：模型版本表的存储位置与元数据字段（checkpoint 路径、训练轮次、评测摘要）落地时定。

### 5.2 RSI Trainer 的数据采集与训练路径定制

RSI Trainer 的训练路径分两个阶段：**蒸馏（SFT 冷启动）**与 **Agentic RL 训练**。下面先立前提，再论证顺序，最后给两阶段各自的数据、配置与验证。

#### 5.2.0 前提：训练目标由 Runner 诊断反推，不先验规定

One RSI 无法凭空定义"要训什么"。目标不是设计出来的，是 Runner 跑出来的。只有先用 Runner 把基模的能力边界逐层测出来——在**目标识别 / 优先级判断 / 修改路径生成 / 自评测**这四层上，分别以什么形态失败——才能确定训练该补哪一层、补到什么程度。因此：

- Runner 阶段的直接产物不只是模型选型，还有一份**失败模式清单**：每条任务的 trajectory 都按记录字段（计划、patch、是否过构建、是否过效果门禁、是否过成本门禁、失败环节）分层归档，统计出失败集中的层与形态。
- 训练目标 = 失败模式清单的 top-K，而非一份写死的通用 Agent 能力清单。诊断显示"目标识别层几乎不错、失败集中在修改路径生成与自评测"，训练目标就压在这两层；诊断显示相反形态，目标随之改变。

**当前状态**：Runner 阶段尚未跑出实测效果，训练路径的奖励项、蒸馏配比、门禁阈值均按"诊断驱动"留作占位口径（标【待定稿】），待失败模式清单形成后回填具体权重与阈值。在拿到 Runner 实测前，任何写死的训练目标都是未经诊断的开处方。

一句话：**Runner 负责"量出病在哪"，Trainer 才负责"开什么药"**。没有失败模式清单，训练目标不成立。

#### 5.2.1 顺序与分工：为什么先蒸馏、后 Agentic RL

结论是**先蒸馏、再 Agentic RL**。顺序不是习惯，是被本项目的三个硬约束逼出来的：

| 维度 | 蒸馏（SFT） | Agentic RL |
|---|---|---|
| 学到什么 | 模仿教师已经会、学生还不会的行为：这套任务的基本行为分布 | 教师没有、只有环境反馈才给得出的增量 |
| 拿到的东西 | 覆盖率 / 基本功：合理步数内产出结构合法、方向大致对、大概率能构建的制品 | 与本项目闭环对齐的能力：在特定框架、特定门禁、特定成本基线下稳定产出达标且低成本的制品 |
| 主攻四层里的 | 目标识别、修改路径生成的骨架、工具调用正确用法、patch 基本形态 | 优先级判断、路径取舍、自评测校准（对自己的 patch 能否过门禁的预测与真实门禁对齐） |
| 能力上限 | 封顶于教师（最多逼近教师示范过的分布） | 可超越教师（教师不认你的门禁阈值 / 框架版本 / 成本基线） |
| 算力 / token 成本 | 低：直接用现成高质轨迹做监督 | 高：大量 rollout，是 token 大户 |

**为什么不能先 RL**，三条理由（都落到本项目语境）：

1. **奖励稀疏，零样本平台上 RL 学不动。** RSI 的门禁很严（过构建 + 过效果门禁 + 过成本门禁），若学生起点弱到产不出能构建的 patch，奖励几乎恒为 0；探索空间又是"长程 agent + 整库 fork"这种高维空间，方差爆炸、采样效率极低。RL 需要一个有一定正样本密度、非零成功率的种子策略才有效，蒸馏就是来提供这个种子的——先模仿、后强化。
2. **成本门禁不允许用 RL 补基本功。** 体系要求成本核验，交付按单请求 token 消耗做成本门禁。蒸馏用教师现成的高质轨迹做监督，单位能力获取成本远低于 RL 从零探索。让学生先靠蒸馏把"会不会做"解决掉，再把昂贵的 RL 预算只花在"做得更好、更省"上，才符合成本优先。
3. **教师的价值要先榨干，再上环境反馈。** 教师（横评选出的强模型）本身就会在 Runner 任务上产出过门禁的 trajectory，这是免费的监督信号，用蒸馏直接吸收最划算；等学生逼近教师后，才轮到 RL 去够教师够不到的部分（你的门禁、你的框架、你的成本线）。

蒸馏与 RL 的衔接用版本句柄锁死：学生基线登记"蒸馏前"句柄，蒸馏产物登记"蒸馏后"句柄，RL 在蒸馏后版本上继续、产物登记"RL 后"句柄。三态并存、只追加不覆盖，协同验证阶段用同一冻结任务集做蒸馏前 / 后 / RL 后三向对照。

#### 5.2.2 蒸馏（SFT 冷启动）

**目标**：把横评教师在 Runner 任务上的成功行为分布，以最低成本灌进学生权重，得到一个"至少能稳定产出可构建、方向大致对的制品"的冷启动底座，作为 Agentic RL 的种子策略。

**数据来源（受许可条款约束，必须说清）**

蒸馏语料的正样本 = **自托管的开源权重教师**，重跑 Runner 任务集产出的过门禁 trajectory。注意：选型口径规定"闭源 API 输出默认不作蒸馏教师"，因此闭源强模型只用于横评对照与选型，不产蒸馏语料；横评选出教师档位后，须用许可兼容（MIT / Apache-2.0）的自托管权重重新跑任务、产轨迹，才作为蒸馏源。这一条是训练侧与选型侧许可口径的硬接缝，不能含糊。

- **正样本筛选**：只收"过构建 + 过效果门禁 + 过成本门禁"的成功轨迹做 SFT 监督；
- **负样本 / 对比对**：失败轨迹按失败环节（目标识别错、路径选错、构建失败、门禁不过、成本超标）分层归档，可用于构造对比对（偏好对）与难例加权，但初版以 SFT 为主，对比学习留作增强【待定稿】。

**训练可用性 schema**

蒸馏用的 trajectory 不是"给人读的那份 runtime 轨迹"，而是可直接监督的训练样本：每条样本 =（`OptimizationRequest` 结构化输入 → 教师的完整 assistant 轨迹，含规划文本、工具调用与返回、最终 patch 与镜像标签）。SFT 只在 assistant 侧 token 上算损失，工具返回作为观测拼进上下文但不计损失。这份 schema 由 Trainer 定义，不采用 Harness 默认导出格式——runtime 轨迹与训练样本之间要一层显式转换，不直接对接。

**训练配置**：SFT 阶段不走 RL 循环，用 Megatron-LM 做训练侧（教师与学生同 tokenizer 时可直接 KD；异 tokenizer 时退化为纯 SFT）；不涉及 rollout。基座为学生基线句柄（Qwen2.5-3B-Instruct 或横评确定的同档）。

**效果验证**：蒸馏后版本句柄在冻结任务集上对照蒸馏前基线，度量四层能力分项分、效果达标率、单请求 token 成本。验收口径：四层里失败集中的那几层显著抬升、且能稳定产出可构建制品，才作为种子策略进入 RL 阶段；否则回到数据来源回炉。

#### 5.2.3 Agentic RL 训练

**目标**：在蒸馏后的底座上，用 Runner 闭环的真实反馈（效果门禁 + 成本门禁 + 结构校验）作为奖励，把学生往"在本项目的特定框架、门禁阈值与成本基线下，稳定产出达标且低成本的制品"推，并补教师给不了的自评测校准——让模型对自己 patch 能否过门禁的预测与真实门禁结果对齐。

**rollout 与 Harness 的职责切分**：training-time rollout 由 **VeRL 的 rollout 引擎（SGLang）**编排，它负责产带 logprob、可重放、可对齐奖励的训练样本；**Harness 只作为 rollout 调用的环境后端**（执行工具、跑构建与对照评测、返回门禁结果），不在 rollout 内当主编排循环。生产可用、给人 / 门禁看的 runtime 轨迹仍走 Harness。两套循环不重叠：runtime 用 Harness 编排，training 用 VeRL 编排、Harness 退化为环境。

**数据定义与数据构建**

- **任务集**：复用 Runner 的 `OptimizationRequest` 任务集（可按失败模式加权采样，把训练预算压在诊断出的薄弱层上）；
- **样本**：VeRL / SGLang 在蒸馏后策略上 rollout 产生的轨迹，携带每步 logprob 与末态门禁结果；
- **不依赖教师**：RL 阶段的数据来自环境交互，这正是它"可超越教师"的来源。

**奖励信号**（连续化，不能只用过 / 不过的 0-1 门，否则奖励稀疏问题重现）

在 `success_criteria` 基础上连续化，组合成可优化的 reward【阈值待定稿】：

| 奖励项 | 来源 | 形态 |
|---|---|---|
| 效果项 | 效果门禁：指标相对基线的改进幅度（如 TTFT 降幅） | 连续，达标给主奖励，未达标给负或零 |
| 成本项 | 成本门禁：单请求 token 消耗相对成本基线 | 连续惩罚，越省越高，超基线给负 |
| 结构项 | patch 是否落在白名单、是否过构建、是否触碰禁止项 | 违规给强负（防"刷分越界"） |
| 校准项（可选） | 模型自评测预测 vs 真实门禁的一致度 | 一致给正，作自评测校准 |

硬门禁仍是**先效果后成本**的顺序：效果不达标的轨迹，成本再低也不给正向奖励，防止 RL 学会"省 token 但不过门禁"。

**训练配置**：VeRL + UniAgent + Harness；Megatron-LM 服务 training 侧，SGLang 服务 rollout 侧；起始权重 = 蒸馏后版本句柄；产出登记为"RL 后"版本句柄。RL 本身的 token 成本计入成本核验——若 RL 的增量收益覆盖不了其训练开销，按成本核验原则不予采纳（保留蒸馏后版本即可）。

**效果验证**：RL 后版本 vs 蒸馏后版本 vs 蒸馏前基线，同一冻结任务集三向对照，度量效果达标率、单请求 token 成本、与门禁的一致率（自评测校准核心指标），以及四层里 RL 主攻层的分项分。验证通过才进入协同验证阶段。

### 5.3 Trainer 与 Runner 协同，验证训练产物效果

- 打通 `rsi-train` 与 `rsi-runner` 的协同：Trainer 产出的模型进入 Runner 运行，Runner 侧信号回流给 Trainer；
- 对 Trainer 训出的模型做端到端效果验证，产出可复现的对比结论；
- 验证通过的产物才进入制品发布流程。
