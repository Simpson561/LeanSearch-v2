# Query-31 双基准五系统实验预注册

日期：2026-08-27

## 研究问题

在不改变 prover/compiler 轮数、模型、检索器或 Graph rank fusion 的前提下，
把动态检索从最多 8 次放宽为每个失败 reflection 后均可检索，是否改善
MathlibMPR-Prop 与 FATE-H 的长轮次证明成功率？

## 冻结顺序与系统

先完整运行 MathlibMPR-Prop 50 题的五个 cell，再运行 FATE-H 100 题的同五个
cell；两个 benchmark 之间不根据前者结果改配置。

1. No Retrieval
2. LeanSearch v2 Standard
3. Graph Search Standard
4. LeanSearch v2 Reasoning
5. Graph Search Reasoning

## 冻结预算

- round 0 为初始 prover/compiler attempt；rounds 1..31 为 reflection attempts；
  每题最多 32 次 compiler call。
- 动态检索系统在每个失败 attempt 后、下一次 prover 前执行一次 query action；
  最多 31 次 query action。
- 每次 query action 由 Gemini 生成 5 条 query，每条本地检索 top-50。
- proof-stage 最多 63 次模型调用：32 次 prover + 31 次 query generation。
- reasoning prefetch 独立于 proof-stage 预算，并完整计入 API cost；retrieval 与
  reasoning prefetch 均不消耗 pass@k 的 k。

## 其他冻结配置

- Gemini `gemini-3.1-pro-preview-customtools`，thinking level HIGH，max tokens
  65,536，不启用 web search，temperature 不显式覆盖。
- Reasoning：2 branches，search/filter 50/50，output top-100，big loop 3。
- Graph：dep-only；initial top-50、expand 200、final top-100；Qwen reranker +
  PPR z-score rank fusion，PPR weight 0.005。
- 并行题数 3；异常轨迹最多重试 8 次；仅正常、telemetry-valid 的最终选中轨迹
  进入主表。

## 预定指标

- 论文口径 pass@k，k = 8, 16, 32：Lean compiler success。
- 纠正口径 pass@k：在论文口径基础上保持原命题前缀且不含 proof escape hatch。
- Graph 与 LeanSearch 的同题配对表。
- 精确 response-reported API cost：逐调用、逐题逐轮、逐系统逐轮累计，并报告
  @8/@16/@32 与异常/重试成本。
- 所有论文口径成功证明在最终汇报前用新 Lean REPL 独立复编译；纠正口径候选
  若出现意外复编译失败则审计失败。

## 实现与产物

- 配置：`configs/dual_benchmark_gemini31pro_high_query31_20260827.yaml`
- 顺序运行：`scripts/run_dual_benchmark_query31_20260827.sh`
- 主 runner：`scripts/reproduce_mathlibmpr_prop_gemini31pro_a2_table3.py`
- 分析：`scripts/analyze_query31_five_cells.py`
- 独立审计：`scripts/audit_fate_h_gemini31pro_table3.py`
- 逐轮成本：`scripts/export_fate_h_round_costs.py`
- 最终报告：`scripts/render_query31_dual_report.py`
