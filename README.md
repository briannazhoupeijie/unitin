# Unitin


> **状态：设计阶段（Pre-alpha）**


<img src="assets/logo/unitin-logo.svg" alt="Unitin logo" width="180" />

> Unitin 取自 **Union Train And Inference**

核心主张：训练与推理不该是两套系统，而是同一平台上的两种状态；再往前一步，语言与物理两个生态也不该各自重建一遍基础设施。

三点定位：

**① One Platform. Two Ecosystems**
同一套基础设施同时覆盖语言生态（LLM、Agent、后训练）与物理生态（智驾、具身、世界模型）。计算范式与存储范式各只有一套，不为任何一侧单独再造调度、存储与评测。

**② Multi-Workloads. One Abstraction**
负载以语言模型与智驾 / 具身双线展开，细分为 Data Load、Train Load、Cloud Inference Load、Device Inference Load 四类负载，其中如 Sim-To-Real、Agentic RL等作为四类负载中的特定实例处理。

**③ One RSI — Optimizing Training and Inference Alike**
一个 RSI 演进系统，同时处理训练与推理框架的定制，同时优化训练与推理侧的负载，"Union Train And Inference"是自演化层面的核心设计目标。

---

## 1. 为什么做 Unitin

### 1.1 现状：两套生态，被拆成三套基础设施

今天做 LLM 的人有一整套栈：数据清洗 → 预训练 → SFT → RL 后训练（rollout + reward + 训练）→ 推理服务。
做智驾 / 具身的人也有自己的一整套：数据采集与标注 → 世界模型 / VLA 训练 → 闭环仿真 → 实车 / 真机回放 → 影子模式回流。

两边的底层结构是同构的：

| 环节 | LLM 生态 | 智驾 / 具身生态 |
|---|---|---|
| 策略 | decoder-only Transformer | VLA / World Model / Planner |
| 生成单元 | token | 动作、轨迹、latent 帧 |
| 环境 | Agent Harness、工具、沙箱 | 仿真器、实车回放、真实机器人 |
| 反馈信号 | verifier、reward model、人类偏好 | 碰撞率、舒适度、接管率、critic |
| 样本形态 | prompt–response、多轮 Agent 轨迹 | 多模态高频时序 episode |
| 迭代方式 | 增量预训练 + RL | 模仿学习 + RL + 世界模型自监督 |

Unitin 的判断：**这不是两种任务，而是同一种任务在不同环境里的实例化。**

### 1.2 割裂的代价

**（1）重复建设。** 调度、存储、评测、可观测在两侧各做一遍；同样的能力在两套代码里各自演化，版本无法对齐。

**（2）经验不可迁移。** kernel 优化、通信压缩、调度策略、数据管线调优，都是与"模型在算什么"弱相关的系统级经验，却被迫在两边各验证一次。A 侧踩过的坑，B 侧要从头踩。

**（3）系统与模型彼此不可见。** 训练框架不知道线上跑成什么样，线上的改动也回不到训练里。结果是"训练侧的指标"和"部署侧的表现"之间隔着一层人工对齐，而这层人工对齐，正是 RSI 想消掉的东西。

代价最终落在同一个地方：**每一次范式升级，都要在每一侧重新支付一次基础设施成本。**

### 1.3 为什么"可以"统一：四个角度的验证

#### 1.3.1 角度一：模型主干已经收敛，异构性落在插拔点上

从训练路径的演进来看：

| 负载 | 主干 | 模态编解码 | 输出头 | 代表 |
|---|---|---|---|---|
| 语言建模 | decoder-only Transformer | BPE 分词器 | next-token LM head | Llama、Qwen |
| 图像 / 视频生成 | Transformer 去噪骨干 | VAE / video VAE | noise 或 velocity head | DiT、SD3、Sora |
| 机器人策略（VLA） | VLM 主干（LLM + 视觉编码器） | ViT patchify + 动作分词或连续投影 | 离散 action token / 连续 action chunk | OpenVLA、π0 |
| 驾驶世界模型 | 自回归 Transformer 或 DiT | 视频 tokenizer / VAE | next-token / next-frame | GAIA-1、DrivingWorld |

而 Unitin 在训练侧的判断可以归成如下三点：

> 以下论断本身就带有明显的个人风格，因为项目或者文档本身是个人思维和论点的延伸，同样的技术，不同的人会看到不同的路——路径不只由事实决定，也由经验、赌注和业务卡点决定。 笔者相信的是一套模型结构加若干插拔点，就能支撑起一整套基础设施。但这类判断本没有标准验证空间，没有一组实验能把"插拔式统一"与"分场景分建"判死。真正需要检验的不是判断本身，而是后面的架构与实现：如果一套抽象能让两侧共用同一套训练与推理管线，这条路径就成立；如果每一步都在特化、每一步都要开例外，那它只是包装。 所以，欢迎不同的声音，也接受被推翻。

1. **主干已经收敛。** 超大规模训练的主干收敛在 Transformer 家族：语言侧是 decoder-only，生成侧是同族的去噪骨干（DiT）。各体系之间的差异基本落在"输入怎么编码、输出怎么解码"，而不在 backbone 本身。

2. **差异靠插拔点消化。** 同一套 backbone 与训练循环，换一套编解码器与输出头，就能进入另一个体系 —— 这是"一套训练范式覆盖多场景"的实际机制。DiT 划出了这套机制的边界：DiT 是**去噪骨干**（用 latent patch 上的 ViT 取代扩散的 U-Net），VAE 属于 latent diffusion 框架的编解码环节；两者是 pipeline 上的两段，不是同一个模型的两个部件。因此可统一的是 backbone，必须插件化的是编解码。

3. **物理侧走"大模型 + 端侧蒸馏"。** teacher 在云端做超大规模训练，student 经蒸馏、量化、剪枝后落到车端与机器人端。

边界:

- **动作头必须模态特化。** 离散动作 token（OpenVLA）与连续 flow matching（π0）是两套生成机制，精度与延迟表现不同，没有一个头能通吃。
- **实时预算与服务侧相反。** 服务端优化的是吞吐（tokens/s/GPU），车端与机器人端优化的是**确定性延迟**（几十毫秒级，且抖动要小）。同一套主干配两套推理配置，不能共用一个默认 profile。
- **纯 Transformer 缺 3D 归纳偏置。** 物理侧要靠 BEV、点云、时空 tokenizer 补几何先验，这部分工程无法省略。
- **端侧蒸馏的实际效果仍是待验证项。** Unitin 带有明确的探索属性：大模型端侧蒸馏在多数生产场景下仍有较大瓶颈。本文档把它写成方向，而不是已验证的结论。

#### 1.3.2 角度二：负载同构，优化方向同构

**（1）负载同构：瓶颈点与核心指标不随生态改变。**

不论负载来自 LLM 还是智驾 / 具身，落到指标上是同一组：

| 负载 | 瓶颈通常在哪                                         | 核心指标 |
|---|------------------------------------------------------|---|
| Data Load | I/O、去重、多模态解码、样本吞吐                      | 单位样本成本、管线吞吐 |
| Train Load | 通信、显存、调度气泡、算子与硬件           | 训练效率：MFU、有效 batch、收敛速度 |
| Cloud Inference Load | batch 组织、KV cache、排队、算子与硬件 | 推理吞吐、SLA、Goodput：吞吐、P99 |
| Device Inference Load | 实时预算、抖动、功耗                                 | 确定性延迟、功耗 |

**更换场景，并不更换指标。** 既然"慢在哪、贵在哪"的判断方式相同，同一套 RSI 管线（profile → propose → verify → gate）就可以复用 —— 不需要为智驾具身长一套、为 LLM 再长一套。

**（2）负载优化同构：被优化的对象是同一个。**

训练与推理确实有不同倾向 —— 训练偏训练效率，推理偏吞吐/GoodPut，但优化范式和对象相同，差别只在**优化范围与优化路径的优先级**

- **国产 GPU 与 CUDA 的双后端适配**：同一套算子语义，两套实现，适配逻辑与负载类型无关；
- **overlap**：通信与计算重叠、加载与计算重叠、prefill 与 decode 重叠，机制通用，参数不同；
- **通用基础设施优化**：GEMM、集合通信、内存分配、kernel 融合。


**（3）定位手段同构，所以共用一条管线。**

不管优化的是训练还是推理，还是不同的框架，定位都走三套路径：
由 `insight system` / `insight compute` 采集"在当前 GPU、当前上下游组合下慢在哪"；

由框架内部metrics暴露负载指标；

由运营侧评估模型效果；

因此生成提案、验证、过门禁的流程是可高度复用的。

同一套定位手段 + 同一套验证标准 = **负载优化同构**。这也是 RSI 只做一套、不做两套的直接依据。

**边界：** 同构不等于同一：指标口径必须按负载类型分化 —— 用训练侧的 MFU 去否掉一个端侧优化，会得出完全错误的结论。

#### 1.3.3 角度三：环境同谱系

工具调用、沙箱、仿真器、实车回放，统一为 `Environment Adapter`：给定 action，返回 observation、reward、done。但"统一接口"不等于"同一类东西"，它们在一张谱系上：

| 环境类型 | 保真度 | 可交互 | 单实例成本 | 并行度 | 能产出什么 |
|---|---|---|---|---|---|
| Agent 沙箱（容器 / 浏览器 / API） | 符号层真实（真代码、真报错） | 是（reset / step） | 极低 | 千级 | on-policy 反事实轨迹 |
| 物理仿真（车 / 机器人） | 近似物理，存在 sim2real gap | 是 | 高（渲染 + 物理步进） | 个位到数十 | on-policy 反事实轨迹，含传感器噪声 |
| 真实回放 / 影子模式 | 真实但**冻结** | **否** | 低 | 高 | off-policy 评估，**产不出反事实** |
| 实车 / 真机 | 真实 | 是 | 极高、不可复现 | 1 | 高价值但不可规模化的校准数据 |

这张表带来两个硬约束，写进 API 而不只是写进文档：

- **`fidelity` 与 `interactive` 必须是显式属性。** 只有可交互环境才能产生反事实分支，进而支撑 on-policy 训练；把回放当环境用，等于静默退化成 off-policy。
- **资源调度必须按"环境成本画像"分配，而不是按"任务类型"分配。** 符号沙箱可以千级并发共享一张卡，物理仿真一台机器只能跑几个实例 —— 两者在同一套资源池里，调度策略必须不同。

#### 1.3.4 角度四：反馈信号同编译

这是最容易被说错的一环。正确的链路是：

```
reward_fn(trajectory) → { per-step rewards[], final }
        ↓  advantage 估计（GAE / group-normalize）
return / advantage
        ↓  与 KL、entropy、clip 一起编译
loss
```

- **reward 是语义层的信号**（verifier 二值、仿真稠密打分、人类偏好对），**loss 是优化层的目标**（surrogate objective、KL 惩罚、熵正则、裁剪）。
- 中间隔着一层**编译参数**：GAE 的 λ、KL 系数 β、clip 范围 ε、group size。
- "反馈就是 loss"这个说法漏掉两件事：优势估计这一层，以及**内部正则项**（KL / entropy 并不是外部反馈）。
- 所以统一的正确表述是：**统一 reward 接口，loss 由 trainer 统一编译。** 各生态只负责提供信号，目标函数不下放到场景侧 —— 这是"一套计算范式"能守住的关键。

统一接口还必须同时支持两种打点方式：**逐 step 打点**（长链路信用分配）与**最终标量**（终局评估）。只支持后者的话，Agent 多轮任务和长时序驾驶都没法训。

#### 约束与设计边界

可迁移的是基础设施状态，不可迁移的是与目标函数绑定的优化状态，以下枚举了迁移对象：

| 状态 | 可迁移 | 原因 |
|---|---|---|
| checkpoint 权重格式与重分片逻辑 | 是 | 与任务无关，只与并行拓扑有关 |
| 轨迹缓存、reward 计算结果 | 是（需带 schema 与血缘） | 数据层产物，可复用 |
| 训练循环状态机（rollout → reward → update → sync） | 是 | 控制流抽象，与负载无关 |
| optimizer moments | **否** | 目标函数变化后，一阶 / 二阶矩失去意义 |
| 并行切分策略 | 部分 | 依赖模型形状与序列长度 |
| 超参（KL β、clip ε、学习率） | **否** | 与信号分布强绑定 |

**共享基础设施 + 独立优化配置**

### 1.4 明确不做什么

- **不自研训练 / 推理引擎。** Unitin 不做新的训练、推理框架开发，以 Megatron-LM、VeRL、FSDP、DeepSpeed、SGLang、vLLM 等已有训推框架为主进行二次定制和开发。
- **不追求"一个模型形态通吃所有负载"。** 主干可复用，但动作头、编解码、推理配置必须特化，数据算子、仿真不特化则无法使用，Unitin不代表同质和屏蔽实际业务复杂度。
- **不做"一个大框架吃掉所有场景"。** 场景能力一律以 Adapter 接入，内核保持薄。
- **短期不承诺生产级 SLA。** 先证明范式成立，再补工程强度，半年内不做生产环境的SLA保证。

---

## 2. 架构设计

### 2.1 系统提供什么

#### 2.1.1 负载抽象设计

Unitin抽象四个负载基类，BaseLoad，划分标准如下:

| 负载 | 典型形态 | 调度形态与底层基建要求 | 方法论 | 指标优先级 | 主要矛盾 |
|---|---|---|---|---|---|
| Data Load | 清洗、标注、合成、回放 | 高吞吐批式调度：可切分、可重跑、容忍延迟；要求高带宽存储与顺序 IO，不要求低延迟 | 以样本为单位做清洗、去重、标注与合成，追求单位样本成本最低 | 单位样本成本 > 吞吐 > 时效 | 去重、多模态解码、IO 与存储带宽 |
| Train Load | 预训练、SFT、RL 后训练 | 长时稳态调度：整步对齐、拓扑亲和、故障可续；要求高速互联与稳定资源预留 | 以迭代为单位推进参数更新，通信与显存决定并行策略 | MFU / 收敛速度 > 稳定性 > 利用率 | 通信、显存、调度气泡 |
| Cloud Inference Load | 服务端推理、批量评测 | 常驻服务型调度：长期在线、弹性扩缩、按队列与优先级分流；要求低延迟网络与常驻资源池 | 以请求为单位组织 batch 与缓存，在并发与尾延迟间取平衡 | P99 延迟 > 吞吐 / Goodput > 单位成本 | batch 组织、KV cache、排队与并发 |
| Device Inference Load | 车端、机器人端 | 端侧确定性调度：无排队、无弹性，算力与功耗固定；要求模型侧压缩与静态预算 | 以帧/控制周期为单位保证输出，靠量化、蒸馏与算子裁剪换取确定性 | 确定性延迟 > 功耗 > 精度 | 实时预算、抖动、功耗上限 |

Unitin默认所有负载均为这4类负载的特定组合或特意化，如Agentic-RL 既包含Train负载，又包含了Rollout负载，其中Rollout为特异化的 Cloud Inference Load，但如W4A16这类极端优化方式无法使用，但FP8则可以使用。

#### 2.1.2 对外提供什么

**一套开箱即用的训推一体基础设施 —— 语言侧与物理侧都覆盖**

从数据到上线，每一步在平台里都有现成入口，不需要自己拼装、也不需要外接另一套工具：

- **数据准备**：清洗、标注、合成、格式转换与血缘登记；
- **代码调试**：开发机里直接调环境、改代码、跑小规模验证；
- **训练与运行**：多种训练策略（预训练、后训练、蒸馏等）支持，支持任务提交、资源编排、训练执行、断点续训；
- **推理部署**：云端推理与 rollout、端侧优化与打包、在线运维；
- **仿真与仿真内强化**：仿真环境接入、回放、仿真中的策略强化与 Sim-To-Real 验证。

支持用户自插拔构建自己想要的LLM、智驾、具身基础设置

**平台作为 RSI 的底层基础设施**

RSI 在这里是平台的运行方式：平台每跑一次任务、用户的每一次行为，画像、材料、门禁、制品都沿同一条链路沉淀，用于RSI的训练与自演进工作流程。

- **模型结构支持**：新结构能快速验证。换 backbone、换输出头、换编解码走配置，验证一个新结构是一次 Task 发布，后续行为由平台侧自校验。
- **训练与推理框架的深度优化**：框架定制与优化是平台的日常产出，含双后端适配（CUDA 与国产 GPU）、算子与通信优化、overlap 与显存策略；产物直接进入平台Runtime选择池和线上生产管线。

平台保证"任何一类负载都能在同一条链路上跑到评测"，但不保证"任何一类负载一上手就是最优性能" —— 最优性能是 RSI 迭代出来的，不是一次性交付出来的。

### 2.2 系统分块

| 模块 | 定位 |
|---|---|
| **Unitin Platform** | 平台功能层（L3）+ 产品入口（L4）：入口、编排与调度、数据加工、模型训练、部署与推理 |
| **Unitin Core** | 自定义扩展层（L2）：存储、数据、训练、推理深度定制与业务侧必须的抽象实现 |
| **Unitin RSI** | 自演进横切轨：RSI 模型训练与 RSI 在线运行时定义 |
| **Unitin Third Party** | 外部接入与上游改写（左轨） |

#### 2.2.1 四个模块各干什么

**Unitin Platform —— 平台功能层。** 提供一套设施同时支撑两套生态的全链路：

1. **大语言模型全链路**：预训练、SFT 与 RL 后训练、评测、云端推理与 rollout；
2. **智驾与世界模型全链路**：数据与仿真环境接入、训练、仿真内强化、端侧部署。

以业务代码为主：Web 前端、服务端 API 与鉴权、任务与资源编排、调度逻辑、管线定义、评测执行与指标采集。

**Unitin Core —— Unitin 核心实现。**

1. **大语言模型与物理模型的统一语义抽象**：覆盖数据与仿真环境接入、训练、仿真内强化、端侧部署，系统顶层抽象。
2. **生产级功能实现**：Megatron-LM / DeepSpeed / SGLang 决定"能不能训、能不能推"，Core 决定生产环境下的万卡训练稳定性、集群利用率、跨云 IO 效率与全链路可回溯。
3. **业务级 / 定制级功能实现**：打通从框架到实际业务落地的最后一公里，框架提供通用计算逻辑与算子，Core 提供开箱可用的业务负载定制。

**Unitin RSI —— 自演化。** 框架自演化核心实现。

**Unitin Third Party —— 外部接入与改写。** 外部框架怎么接上、RSI 改完之后放在哪。

#### 2.2.2 运行的基础设施（L1 · AI 算力底座）

多云异构、双后端（CUDA / 国产 GPU）：

| 能力 | 组件 |
|---|---|
| 算力 Compute | NVIDIA GPU、国产 GPU（双后端适配）、MIG 切分、裸金属 / 虚机、Serverless 弹性实例 |
| 网络 Fabric | IB / RoCE / RDMA、拓扑亲和、集合通信、跨云数据加速 |
| 存储 Storage | 对象存储、并行文件系统、本地 NVMe 缓存、多云挂载 |
| 集群与调度 | Kubernetes 多集群、Karmada 多云、Ray 集群、Serverless、Volcano 队列、优先级队列、弹性配额、任务抢占、闲置检测 |
| 硬件可观测 | GPU 掉线检测、电力 / 机房 |
| 成本 Cost | GPU 成本精细化管控、闲置核算 |

#### 2.2.3 Unitin Platform 的目录结构

L4 产品入口（Front · Agent）+ L3 平台功能层（自身不跑计算，向下挂八个子系统）：

| 目录 | 负责什么 |
|---|---|
| `front/` | Platform Front：开发机界面、训练与仿真环境入口、推理环境入口、任务提交与状态、实验对比、评测与画像视图、RSI 训练 / 优化控制台 |
| `agent/` | Platform Agent：平台内置 Agent 能力，任务式 / 自然语言操作；RSI ↔ 平台唯一交互通道 |
| `back/development/` | 开发机与实验：开发机、实验参数与快照复现、数据 / 模型效果探索 |
| `back/data-pipeline/` | 训练与 Agent 数据管线：预训练 / SFT / RL 语料、清洗 · 标注 · 合成 · 回放、Dataset 与血缘、Agent 轨迹 · 环境回放、数据湖 |
| `back/workflow/` | 计算编排：JSON DAG 引擎、兼容 Kubeflow；训练管线（预训练 / SFT / RL）与数据加工管线（清洗 · 标注 · 合成 · 回放） |
| `back/train/` | 训练调度与运行：任务提交与运行、断点续训、弹性容错 |
| `back/serve/` | 推理部署：模型选型、云端私有化部署、在线运维、多引擎支持、端侧打包 |
| `back/eval/` | 评测：业务评测、评测集评测 |
| `back/management/` | 管理中心：资源 · 队列、镜像 · 模型库、模型服务中心、RSI 制品、多租户、存储、成本 |
| `back/rsi/` | 功能对接：承接提案、承接制品、承接调度执行、承接部署执行；RSI 不直接碰集群，变更统一从这里进入执行面 |

#### 2.2.4 Unitin Core 的目录结构

L2 自定义扩展层，无依赖、最底层；两套生态共用同一套计算与存储范式：

| 目录 | 负责什么 |
|---|---|
| `store/` | core-store 统一多云存储：多云寻址、一致性、内容寻址块、冷热分层、缓存加速 |
| `train/` | core-train 训练扩展功能 |
| `train/ops/` | Ops：模型转换、权重重分片、融合算子 |
| `train/sre-tools/` | sre-tools 万卡稳定性 |
| `inference/` | core-inference 推理扩展功能 |
| `inference/ops/` | 推理 Ops |
| `inference/inference-tools/` | 推理优化工具链、推理 SLA 优化工具链 |
| `data/` | core-data 数据扩展功能 |
| `data/entity/` | entity：ROS / Lance / Iceberg / Trajectory |
| `data/dataset/` | dataset：预训练 / 微调 / 强化 · train-eval-test；LLM-Ops、Embodied-Ops、Driving-Ops |
| `data/ops/` | 数据算子：清洗、标注、合成、回放 |
| `environment/` | core-environment 环境抽象：`fidelity` / `interactive` 显式属性 |
| `environment/soft-env/` | Agent 沙箱 · 仿真 · 在线推理 |
| `environment/hard-env/` | GPU 卡型 · 网络设施 |

#### 2.2.5 Unitin RSI 的目录结构

| 目录 | 负责什么 |
|---|---|
| `train/` | `rsi-train` 训练侧：蒸馏（SFT 冷启动）→ Agentic RL 两阶段 |
| `runner/` | `rsi-runner` 运行时：Harness 驱动的执行管线，完成规划、副本制备、改动生成、构建打包、对照评测与轨迹回流；覆盖训练 / 推理框架优化与定制 |

#### 2.2.6 Unitin Third Party 的目录结构

| 目录 | 负责什么 |
|---|---|
| `forks/` | RSI 产物仓库：上游可追溯、改动必标注 |
| `adapters/train/` | 训练框架：Megatron-LM ★、VeRL ★、FSDP、DeepSpeed |
| `adapters/rollout/` | 推理与采样：SGLang ★、vLLM、仿真器 / 回放 ★ |
| `adapters/eval/` | 评测：Promptfoo、OpenCompass、第三方基准 |
| `adapters/data/` | 数据处理：Spark、Ray、Flink、Data-Juicer |
| `adapters/data-format/` | 数据格式：Iceberg、Lance、ROS、ROS2 |
| `adapters/observability/` | 可观测：监控 / 追踪体系 |

#### 2.2.7 依赖方向

L2 `Core` 无依赖，是最底层；

L3 `Platform` 功能层依赖 L2；

`RSI` 依赖 L2 与 L3，接触执行面的入口是 Platform Agent 与 Platform Back；

`Third Party` 被各层装载。

### 2.3 仓库组成与目录规划

采用 monorepo，按**职责边界**而非按场景拆分 —— 按场景拆会重新长出几套设施，这正是要避免的：

```
unitin/
├── unitin-platform/           # 模块一：平台功能层（L3）+ 产品入口（L4）
│   ├── front/                 #   Platform Front：开发机、训练与仿真环境、推理环境、RSI 控制台页面
│   ├── agent/                 #   Platform Agent：任务式 / 自然语言操作平台，RSI 唯一交互通道
│   └── back/                  #   Platform Back：API、鉴权、编排；八个子系统长在这里
│       ├── development/       #     开发机与实验：参数与快照复现、数据 / 模型效果探索
│       ├── data-pipeline/     #     训练与 Agent 数据管线：语料、清洗 / 标注 / 合成 / 回放、Dataset 与血缘、轨迹回放
│       ├── workflow/          #     计算编排：JSON DAG 引擎、兼容 Kubeflow；训练 / 数据加工管线
│       ├── train/             #     训练调度与运行：任务提交、断点续训、弹性容错
│       ├── serve/             #     推理部署：模型选型、私有化部署、在线运维、多引擎、端侧打包
│       ├── eval/              #     评测：业务评测、评测集评测
│       ├── management/        #     管理中心：资源 / 队列、镜像 / 模型库、RSI 制品、多租户、存储、成本
│       └── rsi/               #     功能对接：承接提案 / 制品 / 调度执行 / 部署执行
├── unitin-core/               # 模块二：L2 自定义扩展层（无依赖，最底层）
│   ├── store/                 #   core-store：多云寻址、一致性、内容寻址块、冷热分层、缓存加速
│   ├── train/                 #   core-train：Ops（模型转换 / 权重重分片 / 融合算子）、sre-tools 万卡稳定性
│   │   ├── sre-tools/
│   │   └── ops/
│   ├── inference/             #   core-inference：推理 Ops、推理优化工具链、推理 SLA 优化工具链
│   │   ├── ops/
│   │   └── inference-tools/
│   ├── data/                  #   core-data：entity / dataset / 数据算子；LLM-Ops、Embodied-Ops、Driving-Ops
│   │   ├── entity/            #     ROS / Lance / Iceberg / Trajectory
│   │   ├── dataset/           #     预训练 / 微调 / 强化；train / eval / test
│   │   └── ops/               #     清洗 / 标注 / 合成 / 回放
│   └── environment/           #   core-environment：fidelity / interactive 显式属性
│       ├── soft-env/          #     Agent 沙箱 · 仿真 · 在线推理
│       └── hard-env/          #     GPU 卡型 · 网络设施
├── unitin-rsi/                # 模块三：自演进 RSI（横切轨）
│   ├── train/                 #   rsi-train 训练侧：蒸馏 SFT 冷启动 → Agentic RL
│   └── runner/                #   rsi-runner 运行时：Harness 驱动的执行管线
├── unitin-third-party/        # 模块四：外部接入与上游改写
│   ├── forks/                 #   RSI 产物仓库：上游可追溯、改动必标注
│   └── adapters/              #   适配器族：按负载面切
│       ├── train/             #     Megatron-LM ★ / VeRL ★ / FSDP / DeepSpeed
│       ├── rollout/           #     SGLang ★ / vLLM / 仿真器 · 回放 ★
│       ├── eval/              #     Promptfoo / OpenCompass / 第三方基准
│       ├── data/              #     Spark / Ray / Flink / Data-Juicer
│       ├── data-format/       #     数据格式：Iceberg / Lance / ROS / ROS2
│       └── observability/     #     监控 / 追踪体系
├── docs/                      #   设计文档与架构决策记录（ADR）
└── examples/                  #   最小可运行示例
```

---

## 3. 设计思路与Roadmap

### 3.1 设计思路

Unitin 不是企业级基础设施项目，不延续"先平台、再自动化，先跑通、再优化"的建设路径， Unitin 本质是对新模式的验证与开创，它需要先验证三件事：

**训练与推理能否用一套RSI做统一优化**——两者不该是两套系统，而是同一平台上的两种状态；

**语言与物理两个生态能否共用一套基础设施**——不为任何一侧单独再造调度、存储与评测；

**以 RSI 作为平台基础设施、促进平台自身演进是否可行**——画像、材料、门禁、制品沿同一链路沉淀并反哺平台。

### 3.2 Roadmap

基于上述设计思路：

**第一位：计算范式抽象** —— 选型一旦按单侧最优落下，后面所有模块都得为它让路。
**第二位：RSI 设计** 
    一是数据回流必须在工程侧埋点，埋点位置决定了平台该有哪些模块、源码从哪里切开；
    二是 RSI 的产物要发布到平台侧的训练与推理 runtime，这条发布路径就是平台接口的第一次真实定义；
    三是 `RSI.train` 的产物决定了平台底层依托的模型能力，平台做到什么程度、开放到什么程度，得先按这个模型能稳定支撑什么评估过，再动手建设

所以主线是：**计算范式抽象 + RSI 设计 → RSI 运行环境与效果校验 → Platform → 平台增量能力**。前后端工作量最大却排在后面，因为它们要长在前两阶段的抽象与埋点上，晚做少返工。

| 阶段 | 目标 | 主要内容                                                                                                                                                                                                                         | 验收标准 |
|---|---|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|---|
| **R0 · 计算范式抽象 + RSI 体系设计（当前）** | 把两侧共用的抽象先钉死，同时定清 RSI 的入口与埋点 | `Trajectory / Step` 协议；`Environment` 的 `fidelity` / `interactive`；`Reward` 的编译接口；两侧共用的并行 / 通信 / 显存抽象；RSI 两段闭环边界与 Harness 职责；四类埋点（画像 / 轨迹 / 门禁 / 血缘）；`WorkloadProfile` 字段草案 | ADR-001《Trajectory 协议》+ 同一套抽象在语言侧与物理侧各给出一个真实配置样例（同一切分范式、不同输出头）；埋点清单能逐条对应到 Platform 与 Core 的子模块，不存在"事后补埋" |
| **R1 · RSI 运行环境与效果校验** | 让 RSI 真能跑起来，并且能证明它有效 | 训练侧：镜像、依赖、引擎打通、任务提交到 K8s；推理与 rollout 侧：引擎接入、采样环境；Harness 最小闭环；先接一到两档环境；效果校验：基线快照、门禁口径、A 段的首个可复现提升                                                      | 一次离线 A 段可在单集群端到端跑通；同条件重跑结果可复现；至少一次改进能给出"有提升 / 无提升"的可判定结论，而不是只跑出日志 |
| **R2 · Platform** | 把入口补齐，让平台可用；功能实现方式与开放度按 R1 的模型能力评估结论确定 | `platform-front` / `platform-back` / `platform-agent` 三个模块成型；开发机、任务提交、数据加工、部署与评测、调度与资源管控这些功能串成闭环；`core-store` 的 MVP                                                                  | 从开发机提交任务到拿到评测结果全程有界面、无人工介入手工搬数据 |
| **R3 · 平台增量能力** | 平台之上生长的增量能力 | 当前明确的几项都围绕 data：`Data Fairview`（数据视图）【待定命名】、数据与血缘、配比分析、回流看板、画像与瓶颈视图；后续增量走同一入口纳入，不逐项开新阶段                                                                       | 增量功能只消费 R0 / R1 定义好的埋点，不允许新增一套采集体系 |

---

## 4. 附录

### 4.1 参与贡献

当前处于设计阶段，最有价值的贡献是**质疑架构**而不是提交代码：

- 对"一套计算范式能否同时覆盖多类负载"有反例，请直接给出反例场景；
- 架构决策以 ADR 形式沉淀，讨论结论回写到文档。

代码贡献流程将在 R0 完成后、进入 R1 时开放。

### 4.2 许可证

项目采用 **Apache License 2.0**，覆盖本仓库的默认范围；**四个目录保留闭源商业化权利**，它们在 Apache-2.0 之外单独声明。完整条款见 [`LICENSE`](LICENSE)，范围边界与执行规则见 [`LICENSE-SCOPE.md`](LICENSE-SCOPE.md)。

| 目录                     | 定位                       | 许可状态 |
|--------------------------|----------------------------|---|
| `unitin-rsi/train/`      | RSI 模型训练流程           | 闭源候选 |
| `unitin-core/data/`      | 通用数据建模、数据处理算子 | 闭源候选 |
| `unitin-core/train/`     | 训练子系统                 | 闭源候选 |
| `unitin-core/inference/` | 推理子系统                 | 闭源候选 |

以上四个目录各自携带 LICENSE，目录内以其自身声明为准，不叠加根目录许可；**同一目录内不得混入 Apache-2.0 代码**，确需引入第三方代码时先登记例外并保留原始许可头；`unitin-third-party/forks/` 的上游义务不受影响，闭源范围不含 forks。

"闭源候选"意味着保留权利而非已定稿：这四个目录当前继续闭源，最终形态可能部分转公开，变更以 `LICENSE-SCOPE.md` 为准，本仓库当前为**混合许可仓库**。

### 4.3 参考链接

- Peebles & Xie, *Scalable Diffusion Models with Transformers*（DiT）：<https://arxiv.org/abs/2212.09748>
- Kim et al., *OpenVLA: An Open-Source Vision-Language-Action Model*：<https://arxiv.org/abs/2406.09246>
- Physical Intelligence, *π₀ / π₀.₅*（VLM + action expert + flow matching）：<https://www.pi.website/download/pi05.pdf>
- Wayve, *GAIA-1: A Generative World Model for Autonomous Driving*：<https://arxiv.org/abs/2309.17080>