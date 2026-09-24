# Gemini 3.1 Pro A2：Advanced Set 三系统实验报告

日期：2026-08-09

## 结论摘要

在冻结的 IMO-LeanProofBench Advanced30、Gemini 3.1 Pro HIGH、单轨迹 A2 failure-memory 协议下，独立 Lean 内核复验后的结果为：

| 系统 | 内核验证正确率 | solve@8 | solve@16 | solve@32 | 模型调用 | 编译调用 | 检索调用 | 参考 API 费用 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Graph Search A2 | 6/30（20.00%） | 0/30 | **4/30** | 6/30 | 881 | 708 | 140 | **$36.453** |
| LeanSearch A2 | 5/30（16.67%） | 0/30 | 2/30 | 5/30 | 907 | 729 | 134 | $43.400 |
| Compiler-only A2 | **7/30（23.33%）** | **1/30** | 3/30 | **7/30** | 849 | 829 | 0 | $52.180 |

本次 Advanced 单轨运行中的排序是 compiler-only > Graph Search > LeanSearch。Graph 相对 LeanSearch 多解 1 题，但比 compiler-only 少解 1 题；LeanSearch 比 compiler-only 少解 2 题。n=30 且每系统仅一个随机轨迹，三组配对差异都不显著，不能把这次排序表述为稳定的总体优劣。

三系统合计参考 API 费用为 $132.033；这是按记录 token 和冻结单价计算的参考费用，不含本地 GPU 与 Lean 编译成本。

最重要的负结果是：Basic30 上观察到的检索收益没有迁移到 Advanced30。Advanced 中 compiler-only 的 formal accuracy 反而最高，因此“检索普遍改善 A2 的 Advanced 正确率”不受本次证据支持。

## 冻结协议

三个系统共同使用：

- 数据：IMO-LeanProofBench Advanced30，PB-Advanced-001 至 030；数据 SHA-256 为 `6650004fac2fc246692508a27a0fd35d3bd22c74d3a24d369210d97b70a0dfa7`；
- 模型：`gemini-3.1-pro-preview-customtools`，thinking level `HIGH`；
- `max_tokens=65536`，temperature 未显式设置，Google Search 关闭；
- 单轨迹 A2 `free_failure_memory`，每题最多 32 次模型调用和 32 次真实编译；
- 同一 prompt 模板、base seed `20260807`、并发 3、相同 Lean/Mathlib 环境；
- Graph 与 LeanSearch 每题最多 8 次检索，向模型返回 flat top-50；
- Graph 使用 `qwen_ppr_zscore` rank fusion，LeanSearch 使用 standard search；
- Compiler-only 不提供检索工具，查询预算为 0，其余公共协议字段相同。

运行前配置 SHA-256：

- Graph：`2f4c54546dfd4c05737f4a2466671cdbd6446522f9595a896c37a0fdf5069e99`；
- LeanSearch：`397f4d5379d835da16594a13676b33e1467df628999fb58fa6481fbf68834270`；
- Compiler-only：`68fb7b6e316546d5ec74ece0bcf996e69c54ab3606c3bb657adc1f485d9627ef`。

三系统在运行中均完成 30 个唯一 Advanced 题，记录的 `stage=imo_advanced`、`split=advanced`，基础设施错误均为 0；模型、编译和检索调用均未越过冻结预算。

## 配对差异与统计不确定性

| 比较（前者减后者） | 正确率差 | 前者独解 / 后者独解 | 10k 配对 bootstrap 95% CI | exact McNemar p |
|---|---:|---:|---:|---:|
| Graph − LeanSearch | +3.33 pp | 1 / 0 | [0.00, 10.00] pp | 1.000 |
| Graph − Compiler-only | −3.33 pp | 1 / 2 | [−16.67, 6.67] pp | 1.000 |
| LeanSearch − Compiler-only | −6.67 pp | 1 / 3 | [−20.00, 6.67] pp | 0.625 |

各系统独立 Wilson 95% 区间：Graph 9.51%–37.31%，LeanSearch 7.34%–33.56%，Compiler-only 11.79%–40.93%。区间很宽，且三组配对检验均未达到常用显著性阈值。

成功题集合：

- Graph：001、007、011、014、019、025；
- LeanSearch：001、007、014、019、025；
- Compiler-only：007、011、013、014、017、019、025。

因此：

- Graph 相对 LeanSearch 的唯一增量是 PB-Advanced-011；LeanSearch 的成功集合严格包含于 Graph；
- Graph 相对 compiler-only 独解 PB-Advanced-001，compiler-only 独解 013、017；
- LeanSearch 相对 compiler-only 独解 001，compiler-only 独解 011、013、017。

## Basic → Advanced 描述性对照

| 系统 | Basic solved | Advanced solved | 变化 | Basic cost | Advanced cost |
|---|---:|---:|---:|---:|---:|
| Graph Search | 16/30 | 6/30 | −10 题 | $47.385 | $36.453 |
| LeanSearch | 14/30 | 5/30 | −9 题 | $53.146 | $43.400 |
| Compiler-only | 12/30 | 7/30 | −5 题 | $44.291 | $52.180 |

Basic 与 Advanced 是不同题集，不是同题难度控制实验，因此这张表只能描述域间变化，不能把差值解释成因果交互。不过观察上，两个检索系统从 Basic 到 Advanced 的成功数下降幅度大于 compiler-only，足以否定“Basic 的检索排序可直接外推到 Advanced”的强表述。

## 成本与机制观察

1. Compiler-only 虽然模型调用最少（849），却进行了最多真实编译（829）并产生最多输出 token，因此参考费用最高。Graph/LeanSearch 将部分模型轮次用于查询，编译次数分别减少到 708/729。

2. 减少编译不等于提高最终正确率。Advanced 上 Graph 比 compiler-only 少 121 次编译、费用少 $15.727，但也少解 1 题。这更像准确率—成本折衷，而不是检索的准确率增益。

3. Graph 相对 LeanSearch 同时更便宜且多解 1 题，但增量仅来自一道题，exact McNemar p=1.0。现有样本不能证明 Graph rank fusion 在 Advanced 上具有稳定优势。

4. 失败编译中的重复错误比例为 Graph 25.07%、LeanSearch 30.11%、Compiler-only 36.01%。检索与较低重复失败相关，但这是轨迹层面的关联，不能单独证明检索结果具有因果价值。

5. 参考费用/成功题为 Graph $6.076、LeanSearch $8.680、Compiler-only $7.454。该指标受小样本成功数影响很大，只适合描述本次运行。

## 可支持的 claim 与研究决策

本实验支持的保守表述是：在冻结的单次 Advanced30 A2 运行中，Graph Search 以更少编译和更低参考费用取得 6/30，LeanSearch 为 5/30，而 compiler-only 以更高费用取得最高的 7/30；检索系统没有表现出相对 compiler-only 的 formal accuracy 增益。

本实验不支持以下强表述：Graph 在总体上优于 LeanSearch；compiler-only 在总体上优于检索；检索对 Advanced 有稳定负效应；或者 Basic 与 Advanced 的差异完全来自检索质量。每系统只有一个随机轨迹，模型生成随机性仍可解释单题差异。

研究决策为 **REFINE**：不继续主张“检索普遍提升 Advanced A2 正确率”。如果继续研究，应在不使用 Advanced test set 调参的前提下，转向预注册的多 seed 复验，或在独立开发集上研究何时查询、何时保持 compiler-only 的自适应检索门控；Advanced30 仅用于最终确认。

## 独立复核与可复现性

- 三系统共 18 条成功记录全部包含真实 Lean 成功事件；
- Graph+LeanSearch 的 11 条成功记录独立重编译全部 PASS；
- Graph+Compiler-only 的 13 条成功记录独立重编译全部 PASS；Graph 的 6 条在两组中各复验一次；
- 所有复验均完整、无 `sorry`、未被拒绝、`failure_kind=none`；
- 统一配置/记录审计状态为 PASS；
- 相关回归测试为 85 passed、18 subtests passed。

主要产物：

- `artifacts/imo_advanced_gemini31pro_graph_top50_free_failure_memory32_noweb_20260809/`
- `artifacts/imo_advanced_gemini31pro_leansearch_top50_free_failure_memory32_noweb_20260809/`
- `artifacts/imo_advanced_gemini31pro_compiler_only_free_failure_memory32_noweb_20260809/`
- `artifacts/imo_advanced_gemini31pro_a2_three_systems_20260809/comparison.json`
- `artifacts/imo_advanced_gemini31pro_a2_three_systems_20260809/comparison.md`
- `artifacts/imo_advanced_gemini31pro_a2_three_systems_20260809/kernel_recheck_graph_vs_leansearch.json`
- `artifacts/imo_advanced_gemini31pro_a2_three_systems_20260809/kernel_recheck_graph_vs_compiler_only.json`
- `docs/imo_advanced_a2_three_systems_preregistration_20260809_zh.md`
