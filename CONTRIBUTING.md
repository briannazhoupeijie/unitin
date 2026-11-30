# 贡献指南

Unitin 目前处于 **设计阶段（Pre-alpha）**，仓库尚无可用代码。此时最有价值的贡献不是提交代码，而是**质疑架构**。

## 1. 当前阶段怎么参与

- 对"一套计算范式能否覆盖多类负载"有反例，直接在 Issue 里给出反例场景；
- 对三条抽象（`Step` / `Environment` / `Reward`）的边界有异议，请指出具体负载下的失效点；
- 对 `Trajectory` 协议、负载画像字段有修改意见，请附上字段级理由；
- 架构决策以 ADR 形式沉淀在 `docs/adr/`，讨论结论会回写到 README。

## 2. 提交代码前必须知道的三件事

### 2.1 每个提交都要 DCO 签署

```bash
git commit -s -m "feat: ..."
```

`-s` 会给提交信息追加一行：

```
Signed-off-by: Your Name <you@example.com>
```

这一行不是形式主义，它是 [Developer Certificate of Origin 1.1](https://developercertificate.org/) 的签署动作。

### 2.2 签署的含义：你有权授权

签署 DCO 表示你声明：

1. 该贡献全部或部分由你创作，你有权按本项目的许可提交它；
2. 该贡献基于兼容的许可（本项目为 Apache-2.0），且你知晓并同意以此许可记录；
3. 若贡献由你的雇主拥有（职务作品），你已获得雇主授权提交。

**如果上述任一条不成立，请不要签署提交。** 权利瑕疵带来的风险最终会落在所有使用者身上，而不只是你。

### 2.3 提交即默认授权（inbound = outbound）

依据 Apache License 2.0 第 5 条：除你明确标注"非贡献"（Not a Contribution）外，任何为加入本项目而提交的贡献，**自动按 Apache-2.0 授权**，无需额外协议。

这一条的含义是双向的：

- 你**保留**自己贡献的著作权，不需要转让；
- 但同时你已向所有人（包括商业使用者）授出永久、不可撤销、可再许可的权利，因此项目**无法把这份贡献单独改授成其他许可**。

上面这条“inbound = outbound”只适用于 Apache-2.0 覆盖的部分。[`LICENSE-SCOPE.md`](LICENSE-SCOPE.md) 列出的四个目录（`unitin-rsi/train/`、`unitin-core/data/`、`unitin-core/train/`、`unitin-core/inference/`）不在 Apache-2.0 范围内：向这些目录提交代码，意味着你同意该贡献按该目录自身的许可（当前为 `LicenseRef-Unitin-Proprietary`）记录，项目保留闭源商业化权利。若你不接受该条件，请不要向这四个目录提交代码，改为在 Issue 中描述思路。

## 3. 许可红线

以下内容**不接受合入**：

- GPL / AGPL / SSPL 等与本项目许可不兼容的代码；
- 来源不明的代码，包括无法说明授权依据的生成内容；
- 从其他仓库复制但未保留原始版权声明的代码；
- 会修改或删除现有版权、专利、商标、归属声明的改动。

引入任何第三方组件时，必须同时更新根目录 `NOTICE` 文件中的清单。

## 4. 代码规范

- 每个源文件头部标注 SPDX 标识：

```
// Copyright 2026 Zhou Peijie (Unitin)
// SPDX-License-Identifier: Apache-2.0
```

- 修改他人文件时，在该文件头部追加一行 `Modified by <你的名字>, <年份>`；
- 提交信息使用 Conventional Commits 前缀（`feat:` / `fix:` / `docs:` / `refactor:` / `test:` / `chore:`）；
- 新增抽象或修改公共接口，必须附带一个 ADR。

## 5. 商标

Apache-2.0 **不授予商标权**。fork 本项目时请改名，并在 README 首屏声明"非官方版本"。具体边界见 [`TRADEMARK.md`](TRADEMARK.md)。

## 6. 上游优先

核心能力的改动请先合入本仓库，不要在私有分支上长期维护分叉。理由很实际：分叉越久，越难回到上游，最终两边都要维护一套。

---

有任何不确定的地方，先在 Issue 里问，不要先写代码。
