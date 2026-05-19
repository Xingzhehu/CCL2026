# CCL2026-MGBIE Track B 冲榜训练计划

本文档面向 Track B（微调赛道），目标是在规则允许范围内最大化最终榜单分数，争取第一名。计划基于当前工作区 README、baseline 与 `dataset/train.json` 的本地统计结果制定。

## 1. 规则与目标

### 赛道规则

- Track B 允许在官方提供的数据集上微调模型参数。
- 模型规模限制为通常认知的 7B 级别，不要求绝对参数值严格小于 7B。
- 开发阶段采用的策略不能改变最终提交模型的单模型属性和参数规模。
- 提交文件必须是 `submit.zip`，内部结果遵循样例 JSON 格式，每条包含 `text`、`entities`、`relations`。

### 评分公式

- NER 与 RE 均使用 Precision、Recall、F1 综合评分：
  - `Score = 0.5 * F1 + 0.25 * Precision + 0.25 * Recall`
- 最终分数：
  - `Total = 0.4 * Score_NER + 0.6 * Score_RE`

结论：关系抽取权重更高，冲第一的主战场是 RE，尤其是关系召回，同时不能牺牲实体边界质量，因为关系必须依赖实体定位。

### 时间节点

以当前日期 2026-05-18 为起点：

- 2026-06-18：A 榜 Leaderboard 发布。
- 2026-06-24：B 榜测试集发布、Leaderboard 发布。
- 2026-06-30：评测任务结束。

因此，5 月下旬到 6 月中旬要完成模型、后处理和验证体系；6 月 24 日之后只做稳定推理、错误检查和提交迭代。

## 2. 数据诊断

当前 `dataset/train.json` 统计：

- 样本数：1000
- 文本长度：最短 81，平均 253，最长 639 字符
- 实体数：6228，平均每条 6.23 个，11 条无实体
- 关系数：2345，平均每条 2.35 个，327 条无关系
- 实体 span 校验错误：0
- 关系引用实体错误：0

实体分布：

| 标签 | 数量 |
|---|---:|
| TRT | 1797 |
| GENE | 940 |
| CROP | 775 |
| VAR | 703 |
| ABS | 532 |
| QTL | 433 |
| BM | 331 |
| CHR | 265 |
| MRK | 204 |
| BIS | 107 |
| GST | 83 |
| CROSS | 58 |

关系分布：

| 标签 | 数量 |
|---|---:|
| AFF | 692 |
| LOI | 664 |
| CON | 453 |
| HAS | 343 |
| USE | 125 |
| OCI | 68 |

高频关系模式：

| 模式 | 数量 |
|---|---:|
| QTL-LOI-TRT | 306 |
| VAR-HAS-TRT | 266 |
| GENE-AFF-TRT | 229 |
| ABS-AFF-TRT | 197 |
| CROP-CON-VAR | 157 |
| QTL-LOI-CHR | 132 |
| ABS-AFF-GENE | 92 |

风险点：

- `GST`、`CROSS`、`BIS`、`OCI`、`USE` 低频，模型容易漏召回。
- `LOI` 在定义上覆盖广，既可能是 QTL/CHR，也可能是 MRK/TRT、GENE/TRT，容易和 `AFF` 混淆。
- 327 条样本无关系，模型过度生成会明显伤害 Precision。
- 最终 RE 依赖实体 span，如果 NER 边界偏移，关系即使语义正确也会被判错。

## 3. 总体技术路线

采用单个 7B 级开源模型为最终提交模型，训练和推理围绕“结构化抽取 + 严格校验 + 关系优先优化”展开。

推荐主模型候选：

1. `Qwen2.5-7B-Instruct`：baseline 已使用，工具链兼容，先作为基线。
2. `Qwen2.5-7B` 非 Instruct：可尝试任务格式微调后是否更稳。
3. `Qwen3-8B` 不建议用于 Track B，参数规模可能引发规则争议。
4. 若本地资源允许，可试 `GLM-4-9B` 或类似模型只作分析参考，不作为最终 Track B 提交。

最终提交策略应保持单模型：可以训练多个候选 LoRA 做开发比较，但最终只选一个模型和一个 adapter 推理生成结果。

## 4. 数据构造方案

### 4.1 降低模型输出复杂度

模型不需要直接输出最终提交格式。最终提交里的 `start/end`、relation 的 `head_start/head_end/tail_start/tail_end/head_type/tail_type` 都可以由规则脚本从原文和实体列表中计算、回填和校验。

训练时让模型输出更轻的中间 JSON：

NER 阶段输出：

```json
{
  "entities": [
    {"text": "Tartary buckwheat", "label": "CROP"}
  ]
}
```

RE 阶段输出：

```json
{
  "relations": [
    {"head": "LN", "tail": "primary and lateral root growth", "label": "AFF"}
  ]
}
```

联合抽取阶段输出：

```json
{
  "entities": [
    {"text": "Tartary buckwheat", "label": "CROP"}
  ],
  "relations": [
    {"head": "Tartary buckwheat", "tail": "LN-sensitive genotype", "label": "CON"}
  ]
}
```

后处理脚本负责：

- 在原文中定位实体 mention，计算 `start/end`。
- 多次出现同一 mention 时，结合关系上下文和出现顺序选择最合理 span。
- 给 relation 的 head/tail 匹配实体列表中的实体，回填类型和 span。
- 删除无法匹配到实体的 relation。
- 补齐最终提交所需的完整 JSON 字段。

这样模型主要学习语义识别和关系判断，不把容量浪费在数字偏移生成上。

### 4.2 课程学习三阶段

训练采用 curriculum learning，而不是一开始混合所有任务。目标是先学会“看见实体”，再学会“在给定实体中判断关系”，最后学会端到端同时抽取。

#### 阶段一：实体识别课程

输入：原始 `text`。

输出：简化实体列表，只包含 `text` 和 `label`。

目标：

- 学会 12 类实体的 mention 边界和类别。
- 降低 JSON 格式错误。
- 提高 `TRT`、`GENE`、`QTL`、`MRK` 等专业术语识别能力。

训练建议：

- 使用全部训练样本。
- 对无实体样本保留空数组，避免模型强行抽取。
- 对低频实体样本增强后训练。
- 训练 1 到 2 个 epoch 即可，不追求过度拟合。

#### 阶段二：关系判别课程

输入：原始 `text` + gold entities 的简化列表。

输出：简化关系列表，只包含 `head`、`tail`、`label`。

目标：

- 在实体已知的条件下，专门学习 6 类关系。
- 强化“共现不等于关系”。
- 提升最终分数权重更高的 RE。

训练建议：

- 使用 gold entities，而不是模型预测 entities，先让关系学习不受 NER 错误干扰。
- 对无关系样本保留空数组，压制过度生成。
- 对 `USE`、`OCI`、`LOI` 的不同模式做低频增强。
- 训练 2 到 4 个 epoch，并重点看 RE precision/recall。

#### 阶段三：联合抽取课程

输入：原始 `text`。

输出：简化实体列表 + 简化关系列表。

目标：

- 让模型适应最终推理形态。
- 学会 relation 的 head/tail 必须来自自己输出的 entities。
- 在端到端设置下平衡 NER 和 RE。

训练建议：

- 使用阶段一和阶段二的 checkpoint 继续训练。
- 训练目标仍保持简化格式，不要求输出 span。
- 使用课程前两阶段增强后的样本，但控制重复比例，避免过拟合。
- 最后用本地 dev 的官方 Total Score 选 checkpoint。

### 4.3 低频类别增强

对低频实体和关系做采样增强，不引入外部数据，仍只基于官方训练集：

- 对包含 `CROSS`、`GST`、`BIS`、`MRK` 的样本重复 2 到 4 次。
- 对包含 `USE`、`OCI` 的样本重复 3 到 5 次。
- 对高频但关键的 `LOI` 样本按模式分桶采样，避免模型只学到 `QTL-LOI-TRT`。

注意不要简单无限复制；增强后训练集建议控制在 2500 到 5000 条对话样本，避免小数据过拟合。

## 5. 课程学习实验矩阵

第一阶段目标是快速超过 baseline Track B 0.375，建立稳定评估闭环；第二阶段目标是把 RE 做强；第三阶段目标是让端到端推理稳定输出可后处理的简化 JSON。

| 实验 | 阶段 | 初始化 | 数据 | LoRA | 学习率 | Epoch | 目标 |
|---|---|---|---|---|---:|---:|---|
| E0 | baseline | Qwen2.5-7B-Instruct | baseline 完整抽取 | r16/a32 | 2e-4 | 3 | 复现 baseline |
| C1 | NER 课程 | Qwen2.5-7B-Instruct | 简化 NER + 低频实体增强 | r32/a64 | 1e-4 | 1-2 | 学会实体 mention 与 label |
| C2 | RE 课程 | C1 checkpoint | gold entities + 简化 relations + 低频关系增强 | r32/a64 | 8e-5 | 2-4 | 学会关系判别 |
| C3 | 联合课程 | C2 checkpoint | 简化 entities + relations | r32/a64 | 5e-5 | 2-3 | 适配最终端到端推理 |
| C4 | 强化联合 | C2/C3 最优 checkpoint | 联合课程 + 低频增强 ablation | r64/a128 | 5e-5 | 2-4 | 提升低频召回 |
| C5 | 模型对照 | Qwen2.5-7B | 同 C1-C3 | r32/a64 | 5e-5-1e-4 | 按阶段 | 比较 base vs instruct |
| C6 | 最终全量 | 最优配置 | 全量 train.json 课程学习 | 最优 rank | 最优 lr | 按阶段 | 生成 A/B 榜提交模型 |

建议训练参数：

- `cutoff_len`: 2048 足够，文本最长 639 字符，输出也可覆盖。
- `bf16`: true。
- `lora_target`: all。
- `per_device_train_batch_size`: 2 起步。
- `gradient_accumulation_steps`: 4 到 8。
- `warmup_ratio`: 0.03 到 0.05。
- `lr_scheduler_type`: cosine。
- 开启 checkpoint 保存，每个 epoch 都评估。

不要只看 loss 选模型，必须以验证集 Total Score 为准。课程学习中每个阶段都要保存 checkpoint，但最终只选择一个 checkpoint 继续训练和推理，保持 Track B 的单模型属性。

## 6. 验证体系

### 6.1 本地验证集

当前仓库只有 `train.json` 和 `test_A.json`，baseline README 提到 `val.json`，但本地未见。建议从 `train.json` 内部做分层划分：

- 训练集：800 条
- 本地验证集：200 条

分层原则：

- 保持关系标签分布接近全量。
- 确保 `USE`、`OCI`、`GST`、`CROSS` 样本进入验证集。
- 固定随机种子，例如 42、3407 两套划分交叉验证。

A 榜 `test_A.json` 只有空标注，不能用于本地指标，只能用于线上提交反馈。

### 6.2 指标拆解

每次评估必须输出：

- NER precision、recall、F1、Score_NER。
- RE precision、recall、F1、Score_RE。
- Total Score。
- 每个实体标签的 P/R/F1。
- 每个关系标签的 P/R/F1。
- JSON 解析成功率。
- span 自动修复次数。
- 因关系引用不存在实体而被丢弃的数量。

冲榜判断优先级：

1. Total Score。
2. RE Score。
3. RE Recall，在 Precision 不崩的前提下优先提升。
4. NER span 精度。

## 7. 后处理与约束解码

后处理是 Track B 的关键，不改变模型属性，且能显著提升有效提交质量。

### 7.1 简化 JSON 到提交 JSON

必须保留并强化 baseline 中的逻辑：

- 提取第一个合法 JSON 对象。
- 接受简化实体格式：`{"text": "...", "label": "..."}`。
- 接受简化关系格式：`{"head": "...", "tail": "...", "label": "..."}`。
- 对实体用原文精确匹配计算 `start/end`。
- 删除 label 非法、mention 不在原文中的实体。
- 实体按 start/end 排序并去重。
- 推理后补齐外层 `text` 字段，形成最终提交样式。

多次出现同一 mention 时，优先级如下：

1. 如果 relation 引用了该 mention，选择与另一个 relation 端点距离更近的出现位置。
2. 如果同一句内只有一个候选，选择同句候选。
3. 否则选择第一次出现，并记录为需要人工抽样检查的 ambiguous case。

### 7.2 关系合法性过滤

关系必须满足：

- head/tail 都能映射到已输出 entities 中的实体。
- head 和 tail 不能是同一个实体。
- label 属于 6 类关系。
- 回填 `head_start/head_end/head_type/tail_start/tail_end/tail_type`。
- 去重。

这是硬约束：如果某条 relation 的 head 或 tail 不在实体列表中体现，则不进入最终提交。可选策略是在后处理里尝试“关系反补实体”，但只有当 head/tail mention 在原文中精确出现，且实体类型能由训练阶段输出或高精度规则确定时才允许，否则宁可删除。

建议加入软约束，不是一刀切删除所有非典型 pair，而是按验证集调阈值：

- 明确保留高频和规则定义允许的 pair。
- 对极罕见 pair，如果模型置信无法获取，则优先删除没有触发词的关系。
- 对 `CON` 的同位语、简称、学名/俗名关系要保留跨类型和同类型情况。

### 7.3 规则补召回

用高精度规则补充关系，必须在验证集上确认正收益：

- `QTL/GENE/MRK` 与 `CHR` 同句且出现 `mapped on/to`、`located on`、`chromosome`、`linkage group`，补 `LOI`。
- `QTL` 与 `TRT` 出现 `QTL for ...`、`associated with`、`controlling`，补 `LOI`。
- `ABS/BIS/GENE` 与 `TRT` 出现 `improved`、`reduced`、`regulated`、`responsive`、`tolerant`、`resistant`，补 `AFF`。
- `VAR/CROP` 与 `TRT` 出现 `higher/lower`、`showed`、`had`、`exhibited`，补 `HAS`。
- `TRT/ABS/BIS` 与 `GST` 出现 `at/during seedling stage`、`at maturity`，补 `OCI`。

规则补召回要分层开关：先验证每条规则对 Total Score 的贡献，只保留正收益规则。

## 8. 推理策略

### 8.1 单模型多 prompt 自一致

规则要求最终提交保持单模型属性，但通常不禁止同一模型多次推理。为稳妥起见，最终提交优先使用单 prompt、温度 0 的确定性推理。

开发阶段可以比较：

- Prompt A：完整定义版。
- Prompt B：关系模式强化版。
- Prompt C：保守抽取版。

如果多 prompt 投票在 A 榜有显著收益，最终报告中说明仍为同一模型同一参数，仅推理模板不同；若规则解释风险较高，则最终只用最优单 prompt。

### 8.2 生成参数

- `temperature`: 0
- `top_p`: 1
- `max_new_tokens`: 1024
- `batch_size`: 按显存稳定性设置
- 使用 vLLM LoRA 推理提高吞吐

推理产物必须保存三份：

- raw generation
- normalized prediction
- final submission JSON

## 9. 冲榜排期

### 第 1 周：2026-05-18 至 2026-05-24

- 修复 README 编码阅读问题只作为本地显示问题，不改原文件。
- 建立 `train/dev` 分层划分脚本。
- 增强评估脚本，补齐官方 Total Score。
- 复现 baseline，并记录本地 dev 指标。
- 完成 C1 实体识别课程和 C2 关系判别课程的首轮训练。

产出：

- 可重复训练命令。
- 本地 dev leaderboard 表。
- 错误分析样本集 50 条。

### 第 2 周：2026-05-25 至 2026-05-31

- 完成低频增强数据构造。
- 训练 C3 联合抽取课程，并做 C4 低频增强 ablation。
- 做实体边界错误分析，重点看 TRT、GENE、QTL、MRK。
- 做关系混淆分析，重点看 `AFF` vs `LOI`、`HAS` vs `AFF`。

产出：

- 最优数据配方。
- 最优 base model 候选。
- 后处理 v1。

### 第 3 周：2026-06-01 至 2026-06-07

- 训练 C5/C6 精修模型，确定最终课程学习配置。
- 开启 2 到 3 个随机种子的训练，用本地 dev 选最优单模型。
- 开发规则补召回，并逐条做 ablation。
- 准备 A 榜提交流水线。

产出：

- 候选模型 Top 3。
- 后处理 v2。
- A 榜提交脚本和 zip 检查脚本。

### 第 4 周：2026-06-08 至 2026-06-17

- 冻结主方案，减少大改。
- 用全量 1000 条训练最优配置。
- 对 `test_A.json` 跑推理，提交前做格式和 span 检查。
- 根据 A 榜反馈，只调整后处理阈值和小范围训练参数。

产出：

- A 榜正式提交包。
- 技术报告素材草稿。
- 最终 B 榜应急清单。

### B 榜阶段：2026-06-24 至 2026-06-30

- 2026-06-24 获取 B 榜测试集后立即推理。
- 先提交稳定版，确认 zip 与格式无误。
- 根据线上反馈迭代后处理，不做高风险重训。
- 保留每次提交的模型、adapter、prompt、后处理配置和输出文件。

产出：

- 最终 `submit.zip`。
- 可复现实验记录。
- 技术报告结果表。

## 10. 第一名导向的关键动作

### 必做

- 把 RE 作为主指标，不要被 NER 表面高分迷惑。
- 做 per-label 错误分析，尤其低频 `USE`、`OCI`。
- 建立严格提交校验，任何 span 不匹配都不能进入最终文件。
- 对关系做 ablation，后处理规则必须用验证集证明收益。
- 保存所有实验配置，防止 A 榜/B 榜阶段无法复现最优结果。

### 高收益尝试

- 课程学习训练：先 NER、再 gold entities 条件下做 RE、最后联合抽取。
- 低频关系过采样。
- 关系合法 pair 约束。
- 同一模型不同 prompt 的开发期比较。
- 对 `LOI` 和 `AFF` 设计专门 prompt 描述和训练样本增强。

### 不建议

- 使用超过 7B 级别的模型作为最终 Track B 提交。
- 使用外部标注数据训练 Track B 模型，规则只允许官方数据集微调。
- 盲目扩大 epoch，1000 条训练集很容易过拟合。
- 只提交模型原始输出，不做 JSON/span/关系引用校验。
- 在 B 榜阶段进行大规模策略切换。

## 11. 验收标准

在进入 B 榜前，至少达到以下内部标准：

- JSON 解析成功率接近 100%。
- 提交文件 span 校验错误为 0。
- 所有 relation 均引用已存在实体。
- 本地 dev Total Score 稳定超过 baseline。
- RE Score 相比 baseline 有明显提升。
- 低频关系 `USE`、`OCI` 不为 0 召回。
- A 榜提交流水线可一键复现。

## 12. 下一步实施清单

1. 新增数据划分与统计脚本。
2. 修改 ShareGPT 构造脚本，支持 NER/RE/联合抽取三类课程数据和低频增强。
3. 修改评估脚本，输出官方 Total Score 和 per-label 指标。
4. 增加预测后处理模块和提交 zip 校验模块。
5. 跑 E0 复现，确认本地 baseline。
6. 按 C1 到 C6 课程学习实验矩阵推进训练。
