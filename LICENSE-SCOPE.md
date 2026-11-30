# Unitin 许可范围声明

本文件界定 Apache-2.0 在本仓库的覆盖边界，以及保留闭源商业化权利的目录清单。与根目录 [`LICENSE`](LICENSE)、[`NOTICE`](NOTICE)、[`CONTRIBUTING.md`](CONTRIBUTING.md) 共同构成许可体系；如与正文 README 表述冲突，以本文件为准。

## 1. 默认范围

根目录 [`LICENSE`](LICENSE) 为 **Apache License 2.0**，适用于本仓库的全部内容，**第 2 节列出的四个目录除外**。

## 2. 保留闭源商业化权利的目录

| 目录 | 定位             | 许可状态 |
|---|------------------|---|
| `unitin-rsi/train/` | RSI 模型训练流程 | 闭源候选 |
| `unitin-core/data/` | 数据扩展         | 闭源候选 |
| `unitin-core/train/` | 训练扩展         | 闭源候选 |
| `unitin-core/inference/` | 推理扩展         | 闭源候选 |

"闭源候选"含义：Unitin 项目保留这四个目录的闭源商业化权利，不随根目录 Apache-2.0 一并授权；最终形态（继续保持闭源、部分转公开、或改为其他许可）待定，任何变更以本文件更新为准。

## 3. 执行规则

1. **目录内以其自身声明为准，子目录继承。** 上述四个目录各自携带一份 LICENSE 文件（当前标注 `LicenseRef-Unitin-Proprietary`），其内容与根目录 Apache-2.0 不叠加、不互相替代。进入该目录的代码一律适用该目录的许可；**其下所有子目录一并继承**，子目录内的代码不得适用 Apache-2.0。
2. **目录内不得混入 Apache-2.0 代码。** 同一目录内不允许出现适用 Apache-2.0 或其他外向许可的代码。确需引入第三方代码时，先在该目录的 LICENSE 中登记例外清单并保留其原始许可与版权头，或将该部分移出目录。
3. **文件头标注。** 四个目录的源码文件统一使用：

   ```
   SPDX-License-Identifier: LicenseRef-Unitin-Proprietary
   Copyright 2026 Zhou Peijie (Unitin)
   ```

   其余目录使用 `SPDX-License-Identifier: Apache-2.0`。
4. **上游义务优先。** `unitin-third-party/forks/` 中对上游框架的改动物仍受上游许可约束，本文件的闭源声明不覆盖、不放宽上游任何义务；闭源范围不含 forks 内容。

## 4. 对外表述

本仓库为**混合许可仓库**：主体 Apache-2.0，四个目录保留闭源商业化权利。因此对外不应把它描述为单一 OSI 开源仓库，也不应暗示这四个目录的源码可按 Apache-2.0 取用。Apache-2.0 §3 的专利授权仅覆盖适用 Apache-2.0 的部分。

商标不在许可范围内，见 [`TRADEMARK.md`](TRADEMARK.md)。
