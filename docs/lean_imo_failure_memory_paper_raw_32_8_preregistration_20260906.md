# Lean-IMO-Bench Failure Memory 32+8 五系统复现实验冻结记录

冻结日期：2026-09-06（任何本轮付费模型调用之前）

## 目标与顺序

- 依次运行 Lean-IMO-Bench Basic 30 和 Advanced 30；Basic 五组全部完成后才运行 Advanced。
- 每个 set 的五组为 No Retrieval、LeanSearch Standard、Graph Standard、LeanSearch Reasoning Adaptive、Graph Reasoning Adaptive。
- 两个 set 均启用此前冻结的单轨迹 `free_failure_memory`；不在本轮修改 prompt、compiler tool、Memory 参数或检索参数。
- 主结果同时报告论文 `paper_raw` 口径、事后纠正口径、pass@8/16/32 和 API cost@8/16/32。

## 与上一轮双基准完全对齐的协议

- Gemini 3.1 Pro custom-tools，thinking level `HIGH`，`max_tokens=65536`，temperature 不显式设置，无 Google Search。
- 每题最多 32 次实际 compiler attempt，另有最多 8 次 query action；proof-stage 模型调用上限 40。
- 每个 query action 生成 5 条查询、每条 top-50；query/retrieval 不占 pass@k。
- reasoning prefetch 独立于 proof budget：2 branches，search/filter 50/50，输出 top-100，big loop 3；随后 reflection 仍最多使用 8 次动态 query action。
- Graph 为 dep-only、`qwen_ppr_zscore`、PPR z-score weight 0.005。
- compiler 沿用 `paper_raw`：不向模型实时反馈 proof-integrity 违规；纠正口径事后重建 immutable prefix/suffix、排除逃逸，并独立重新编译所有 raw success。
- Failure Memory 参数：repeat threshold 2、最多 3 个摘要状态、按 proof state 去重 query、阻止完全相同的已知失败候选；被阻止候选不消耗 compiler budget。
- 外层并行度 8；两个等价本地 Qwen retriever replica 通过无重试 least-active proxy 提供服务。

## 旧 Lean-IMO 结果的可复用性审计

旧产物在各自的冻结协议内完整，相关 comparison/kernel recheck 的状态均为 `PASS`。但它们不能进入本轮主表：

1. 旧 Standard/Graph 的 query action 计入 `max_model_calls_per_attempt=32`，而本轮允许 32 个 compiler candidates 加最多 8 个独立 query actions，总模型预算为 40；
2. 旧实验使用 Lean-IMO 原生 tool-calling prompt，提交 proof body，并由 compiler 实时执行安全与公理 gate；
3. 本轮必须复用上一组双基准的 LeanSearch Table-3 prompt/full-source 输出与 `paper_raw` compiler 行为，再独立计算纠正口径。

因此以下旧结果仅作为历史参考，不选择性复用：Basic Graph Standard w/o Failure Memory；Basic 三个 standard/no-retrieval cell w/ Failure Memory；Advanced 三个 standard/no-retrieval cell w/ Failure Memory。本轮从零运行全部十个 cell。

## 冻结身份与输出

- 数据：`external/superhuman/imobench/lean_proof_bench.csv`，SHA-256 `6650004fac2fc246692508a27a0fd35d3bd22c74d3a24d369210d97b70a0dfa7`。
- 配置：`configs/dual_benchmark_gemini31pro_high_failure_memory_paper_raw_32_8_20260828.yaml`，SHA-256 `3f35e50f73601c2dcd4288d273e882575be2fe2c97aba2f2bc43b42970c7dd93`。
- runner（加入 Lean-IMO 数据路由后）：SHA-256 `5cdb01b5d1aa5f0ac3bcc7f0d25cb6754190301b6b11922605cdff8186caa642`。
- prove runner：SHA-256 `665e0e51eda74051da6c3399af5a02523c058c37f332c269d72b9c074b1813ff`。
- prompt：SHA-256 `d0205f026527d40e3125bba7e140dc045adaa51c653003aba9358a28f0146b8b`。
- Basic 输出：`artifacts/lean_imo_basic_gemini31pro_high_failure_memory_paper_raw_32_8_20260906/`。
- Advanced 输出：`artifacts/lean_imo_advanced_gemini31pro_high_failure_memory_paper_raw_32_8_20260906/`。

## 完成门槛

- 每个 cell 恰有对应 set 的 30 个唯一题目，全部为正常且 telemetry-valid 的选中轨迹。
- 每题预算、query 数量、reasoning branches、事件 ID、usage/cost 重建和 Failure Memory 事件计数通过机器审计。
- 所有 raw success 均在新鲜 Lean REPL 中独立复编译；完整性合格但复编译失败数必须为 0。
- 异常/重试调用保留在全局成本账本，不计分但计入参考实际费用。
