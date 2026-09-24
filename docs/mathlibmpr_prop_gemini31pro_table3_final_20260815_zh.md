# Gemini 3.1 Pro (high) 在 MathlibMPR-Prop 上的五系统报告

## 1. 实验口径

本实验沿用 LeanSearch v2 Table 3 的 MathlibMPR-Prop 数据集与原始 Lean
编译判分方式，但按约定把证明阶段预算替换为此前
Lean-IMO-Bench Advanced 的 A2-optional-40：每题最多 40 次模型动作，其中
最多 8 次查询动作、最多 32 次编译动作。查询动作每次生成 5 条查询，每条
查询取 top-50。

模型为 `gemini-3.1-pro-preview-customtools`，thinking level 为 `HIGH`，
`max_tokens=65536`，不启用 Google Search；temperature 未显式传入，使用
provider 默认值。

reasoning mode 在证明预算开始前独立运行两条 branch；每条 branch 使用
`big_loop=3`、`search_top_k=50`、`filter_max_docs=50`，最终向证明器提供
top-100。证明开始后并未固定初始检索结果，而是与 standard mode 一样根据
失败信息继续动态查询，最多使用 8 次查询动作。reasoning 预生成调用单独计费，
不占 40 次证明阶段动作。

Graph Search 使用 dep-only 图、Qwen reranker 与 PPR z-score rank fusion：
初始 top-50、图扩展 200、最终 top-100，PPR 融合权重为 0.005。

## 2. 主结果

| 系统 | 论文原始正确率 | 排除新增公理后 | API 请求 | 参考费用 |
|---|---:|---:|---:|---:|
| No retrieval | 23/50 = **46%** | 20/50 = **40%** | 1,127 | $298.94 |
| LeanSearch v2 standard | 37/50 = **74%** | 36/50 = **72%** | 932 | $224.38 |
| Graph Search standard | 39/50 = **78%** | 37/50 = **74%** | 822 | $182.82 |
| LeanSearch v2 reasoning | 37/50 = **74%** | 35/50 = **70%** | 2,916 | $305.65 |
| Graph Search reasoning | 37/50 = **74%** | 36/50 = **72%** | 3,121 | $330.67 |

论文原始口径以“完整文件可编译且无活动 `sorry`”为成功，因此会接受模型在
文件中新增 `axiom`。排除新增公理后的列不是原论文判分值，而是补充的
soundness 检查。被排除的成功项为：

- No retrieval：`006`、`011`、`018`；
- LeanSearch standard：`039`；
- Graph standard：`006`、`078`；
- LeanSearch reasoning：`006`、`018`；
- Graph reasoning：`018`。

## 3. 配对比较

在论文原始口径下，Graph standard 比 LeanSearch standard 多解 2 题；同题
配对中 Graph-only 为 5 题、LeanSearch-only 为 3 题，双侧 exact McNemar
`p=0.727`。排除新增公理后，Graph standard 多解 1 题，Graph-only/Lean-only
为 3/2，`p=1.0`。

两种 reasoning 在论文原始口径下均为 37/50，同题配对为 4/4，`p=1.0`。
排除新增公理后 Graph reasoning 多解 1 题，同题配对为 4/3，`p=1.0`。
因此，当前单次 50 题实验只支持“观察到小幅差异”，不支持声称 Graph 在统计
意义上优于 LeanSearch。

reasoning mode 没有在本次预算下提高最终准确率：LeanSearch reasoning 与
standard 同为 74%，Graph reasoning 比 Graph standard 低 4 个百分点。由于
模型使用默认高温、每组仅运行一次且样本量为 50，这一结果不能单独证明
reasoning 机制有负作用；需要多 seed 或重复运行才能分离检索差异与生成方差。

## 4. 成本与审计

五个被选入主表的运行总参考费用为 **$1,342.46**，共 8,918 次 API 请求。
LeanSearch reasoning 曾有一次动态查询格式不合格的作废运行，额外产生
$12.53；计入这笔实际支出后为 **$1,355.00**。这里未把更早期、不属于最终
五组的辅助 fixed-reasoning 实验计入主表成本。

五组均通过以下协议检查：恰好覆盖 50 个唯一 benchmark ID、预算上限正确且
未越界、汇总分数与逐题记录一致。reasoning 两组还验证了 branch=2、无 branch
错误、初始检索非空，以及每次动态动作恰好包含 5 条查询。所有论文原始成功
文件均已在独立 Lean REPL 中重新编译成功且无活动 `sorry`；上述新增公理项则
单独披露并从 soundness-adjusted 列中剔除。

机器可读的统一审计结果位于
`artifacts/mathlibmpr_prop_gemini31pro_high_a2_table3_final_20260815/final_report.json`。
