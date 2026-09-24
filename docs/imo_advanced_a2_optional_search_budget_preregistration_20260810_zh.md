# Advanced A2 可选检索与预算解耦预注册（已作废）

> **状态：SUPERSEDED，禁止用于主分析。** 2026-08-10 在任何新 benchmark 记录产生前，用户澄清真实 `A2-current` 并不强制首轮检索。本文件错误地把 forced-first 当作 current。修订后的权威预注册为 `docs/imo_advanced_a2_optional_search_budget_preregistration_amendment_20260810_zh.md`。

预注册时间：2026-08-10T13:18:16-07:00。本文在新的阶段一 benchmark 记录产生前冻结。

## 研究问题与顺序

目标是判断 Search 是否干扰 Advanced 长证明轨迹，以及这种干扰能否通过可选首轮检索和查询/证明预算解耦降低。严格分两阶段：阶段一只改变首轮检索策略；阶段一完成并分析后，才冻结和运行阶段二。不得根据阶段一的逐题结果修改阶段一定义，也不得在阶段二同时更换模型、编译器、图、检索排序或 A2 记忆。

## 固定条件

- IMO-LeanProofBench Advanced 全部 30 题，顺序为 `PB-Advanced-001` 至 `PB-Advanced-030`。
- 数据 SHA-256：`6650004fac2fc246692508a27a0fd35d3bd22c74d3a24d369210d97b70a0dfa7`；上游 commit：`96fa6c4cc3a9bb7450ee7b6773b659d3a030dace`。
- Gemini 3.1 Pro custom-tools，thinking `HIGH`，`max_tokens=65536`，temperature 不显式设置，`top_p=1.0`，Web Search 关闭。
- A2 单轨迹 `free_failure_memory`：重复阈值 2，摘要最多 3 个状态，同状态查询去重，完全相同的稳定失败证明不重新编译。
- 当前 `compile_lean`；每题最多 32 次正式编译，单次 600 秒；全部成功必须由独立 Lean kernel 复检。
- Graph Search：模型每次看到 flat top-50；语义 seed 50；dependency-only graph expansion 200；内部 final top-k 100；`qwen_ppr_zscore`；不加入新图结构、Web Search、blueprint 或多路线。
- 每题相同 base seed `20260807`；并行度 3 只影响调度，不改变逐题 seed。

## 阶段一：仅改变首轮检索策略

### A2-current

- `initial_search_policy=forced_first_query`。
- 第一轮只向模型暴露 `search_mathlib` 并显式指定该工具；后续恢复普通 A2 自动工具选择。
- 每题最多 32 次总模型调用、32 次编译、8 次后端查询。
- 配置：`configs/imo_advanced_gemini31pro_graph_a2_current_forced_first_query32_noweb_20260810.yaml`。
- 配置文件 SHA-256：`7f88e72a7d636d6b43f1fcbdfb102f7f888e4d2928f7377b3d6d94a40001317d`。
- Protocol hash：`0246eddb371a1e879b6afeef16a411ee09995bbc6ef94181caa16e8b4dacd973`。

### A2-optional-search

- `initial_search_policy=optional_gap_only`。
- 第一轮不强制检索；若模型已有可行路线，提示其先提交实质证明；只在识别出具体 declaration、definition 或 bridge lemma 缺口后建议查询。
- 每题最多 32 次总模型调用、32 次编译、8 次后端查询。
- 配置：`configs/imo_advanced_gemini31pro_graph_a2_optional_search32_noweb_20260810.yaml`。
- 配置文件 SHA-256：`87338c03a4ae7d2c6ab01b9942b91d3288079aeeeba4acd56189942f22265f02`。
- Protocol hash：`75dc8218e88dc6468104306ed3b7ef00e17744de2677ec878ed4ff14134fbab7`。

两组允许的非语义配置差异仅为 arm、output directory 和 prompt-template 标识；唯一行为差异为 `initial_search_policy`。

## 指标的操作定义

- **模型轮次**：单题轨迹中 `type=model` 事件的 1-based 序号；一次模型完成即一轮，即使同一完成含多个工具调用。
- **首次查询轮次**：第一个含 `search_mathlib` 工具调用的模型轮次；从未查询记为 null。缓存命中的重复查询仍算模型选择了一次查询，但后端查询调用数不增加。
- **实质证明**：合法字符串以 `by` 开头，至少 4 个非空行，且长度至少 256 个字符。该阈值只用于轨迹诊断，不改变成功判定。
- **首次实质证明提交轮次**：第一个提交上述实质证明的 `compile_lean` 所在模型轮次；不存在则为 null。
- **solve@8/16/32**：第一条成功编译结果所在模型轮次不超过相应 K；最终成功仍须独立 kernel 复检。不得按编译调用号替代模型轮次。
- **查询前后路线变化**：对每次查询，取它之前最近的实质证明与它之后、下一次查询之前的首个实质证明；用冻结的 `classify_proof_edit` 分类。`substantial_revision` 或 `full_rewrite` 记为路线变化，`local_patch` 记为未变化；缺少任一候选记为不可判定。另报告逐题“是否至少一次可判定查询导致路线变化”及所有查询级计数。
- **调用与费用**：分别累计模型完成、正式编译、真实后端查询和 token。费用按配置中的 Gemini 参考单价计算；缓存读取输入按输入单价的 10% 计算。缓存复用的查询不计为新后端调用。
- **配对比较**：报告 solved、solve@8/16/32、两组独有成功题、逐题差值、exact McNemar 和以题为重采样单位的 10,000 次 paired bootstrap 95% CI。统计检验为描述性证据，不以显著性替代逐题机制审查。

## 历史运行的处理

`artifacts/imo_advanced_gemini31pro_graph_top50_free_failure_memory32_noweb_20260809` 不作为 A2-current。审计显示它的 30 题中仅 21 题首轮调用 Search，9 题首轮直接调用编译器；因此它不满足本实验“第一轮必须查询”的操作定义。

历史 compiler-only 与历史 Graph 的成功集合仅作为预先声明的机制参照：compiler-only 独有题为 `PB-Advanced-013`、`PB-Advanced-017`，Graph 独有题为 `PB-Advanced-001`。它们不参与阶段一超参数选择。

## 阶段二冻结边界

阶段二只有在阶段一 60 条轨迹完成、独立 kernel 复检并生成冻结比较后才开始。届时比较：

- `A2-optional-separate`：最多 32 次 proof/repair 模型调用、32 次正式编译、8 次查询、40 次总模型调用；纯查询轮次不消耗 proof/repair 调用额度，但仍消耗总调用、token 和费用。
- `A2-optional-40`：相同 optional 检索策略和 40 次总模型调用，但没有单独保留 proof/repair 额度。

阶段二两组同时采用同一套索引化检索上下文：当前查询完整 top-50；旧查询长期上下文只保留 query、后续证明实际采用的声明和失败诊断指出的声明；完整搜索响应保存在工具侧并可按结果编号重新查看。该上下文机制不会追溯性用于阶段一。

## 验收规则

满足以下任一项视为达到预注册的正确率门，同时仍必须完整报告准确率、调用数与费用：

1. 阶段一的 optional-search 保留历史 compiler-only 独有集合的严格多数；集合只有两题，故操作化为成功解决 `PB-Advanced-013` 与 `PB-Advanced-017` 两题；或
2. 阶段二 `optional-separate` 比相同 40 次总调用预算的 `optional-40` 至少多解 1 题。

无论验收门是否通过，都单独报告 `PB-Advanced-001` 是否仍由 Graph Search 成功解决，不将该单题改写成总体结论。

## 代码身份

- Git HEAD：`0a9c904aa23e648aa11e9747cfa2f67fb26e0838`（工作树含本实验未提交改动，故以下文件哈希为权威身份）。
- `schema.py`：`a9c4bfbe46e496155dc4fa592c08370e63e7c0cbae000c180ef095551c5e1985`。
- `trajectory.py`：`414b9c9c25718535bf8907c6c43825f161591201f4c83b7b72d17e1fee6ba0c7`。
- `failure_memory.py`：`d3f0b86ca4e349d9671bfd835245cfbc8442bcefca8e21b396f01ea259f5145c`。
- `compiler.py`：`24cda1218aeb2f5239ba0be647914f5354aace6fe14fd371cbc2bf3c1119ccc9`。
- `retrieval.py`：`07a69373eb429fb0305fa33d8187e904ec88dba4dbcf948950df7581fef618b7`。
- `reproduce_imo_sonnet_tool_eval.py`：`b99c4648f0f34f855c72ecc3cef319858bdc66c1bbc44a0e2e29d8b16cbfe8e1`。
