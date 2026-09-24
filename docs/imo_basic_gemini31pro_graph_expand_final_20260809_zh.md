# Gemini 3.1 Pro A2 局部 graph_expand 实验最终报告

日期：2026-08-09

## 结论摘要

本轮预注册假设未通过验收。在 IMO-LeanProofBench Basic30、Gemini 3.1 Pro HIGH、A2 单轨迹 failure-memory 协议下，Graph Search A2 解出 16/30；固定 prerequisites 的 G1 和模型选择离散 intent 的 G2 均只解出 14/30。G2 没有增加成功题，也没有任何成功证明实际使用 graph-expand-only 声明。

这不是基础设施失败或证明完整性问题：三组均完成 30 题且基础设施错误为 0；G1/G2 的 28 条成功记录全部通过独立 Lean 内核复检。当前证据支持 KILL 这一版“模型可选、自由时机调用局部 graph_expand”的实现，不支持继续在同一 Basic30 test set 上调权重。

## 完整主表

| 系统 | 内核验证正确率 | solve@8 | solve@16 | solve@32 | 模型调用 | 编译调用 | 普通检索 | graph_expand | 参考 API 费用 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Graph Search A2 | **16/30（53.33%）** | 5 | 10 | 16 | 670 | 507 | 140 | 0 | $47.385 |
| LeanSearch A2 | 14/30（46.67%） | 3 | 10 | 14 | 707 | 549 | 138 | 0 | $53.146 |
| Compiler-only A2 | 12/30（40.00%） | **7** | 8 | 12 | 715 | 688 | 0 | 0 | $44.291 |
| G1：固定 prerequisites | 14/30（46.67%） | 4 | 9 | 14 | 714 | 553 | 137 | 6 | $48.958 |
| G2：模型选择 intent | 14/30（46.67%） | 4 | **11** | 14 | 674 | 493 | 157 | 5 | **$34.438** |

所有 solve@k 均以模型调用次数为横轴。费用是按记录 token usage 和实验冻结单价计算的参考费用，不是科学结论本身。

Compiler-only 并非本轮之后重新生成的重复随机轨迹，而是运行前已冻结、与 A2 除检索工具/检索预算外逐字段相同的现成完整对照。它有 30 个唯一 Basic 题、0 次查询，并已通过独立复检，因此直接复用比机械重跑相同 seed 更严谨。

## 配对题目

相对 Graph Search A2：

- G1 独解：PB-Basic-019；A2 独解：PB-Basic-010、016、023；净差 −2。
- G2 独解：PB-Basic-019；A2 独解：PB-Basic-016、021、023；净差 −2。

PB-Basic-019 的 G1/G2 轨迹都没有调用 graph_expand。因此它不能归因为 graph_expand，而应视为单轨迹随机差异。反过来，所有调用 graph_expand 的题在对应 arm 中最终都失败。

此前冻结对照中的配对差异：

- Graph 相对 LeanSearch 独解 PB-Basic-010、016、023；LeanSearch 独解 PB-Basic-019。
- Graph 相对 compiler-only 独解 PB-Basic-013、015、016、020、023；compiler-only 独解 PB-Basic-019。
- LeanSearch 相对 compiler-only 独解 PB-Basic-013、015、020；compiler-only 独解 PB-Basic-010。

## graph_expand 调用与机制

### G1

- 6 次调用，分布于 4 个失败题：PB-Basic-005、006、025、029。
- intent 全为 prerequisites。
- seed：`Polynomial.monic_X_pow`、`Polynomial.eval`、`Real.geom_mean_le_arith_mean`（2 次）、`Affine.Simplex.incenter`、`minRed`。
- hops：1 hop 4 次，2 hops 2 次；top-k：10 一次、20 两次、50 三次。
- 1 次输入验证错误。
- 扩展后两次真实编译内出现形式进展 3/6（50%）。
- 有 graph_expand 调用的成功题 0；使用 graph-expand-only 声明的成功题 0。

### G2

- 5 次调用，分布于 4 个失败题：PB-Basic-006、025、028、030。
- intent：concept 1、generalization 2、prerequisites 2；没有选择 bridge。
- seed：`Polynomial.coeff_eq_esymm_roots_of_card`、`Multiset.esymm`、`InnerProductGeometry.angle_eq_zero_iff`、`Affine.Simplex.incenter`、`IsTrapezoid`、`Real.Angle`。
- 5 次均为 1 hop；top-k：10 两次、20 三次；从未选择 2 hops 或 top-50。
- 1 次输入验证错误。
- 扩展后两次真实编译内出现形式进展 4/5（80%）。
- 有 graph_expand 调用的成功题 0；使用 graph-expand-only 声明的成功题 0。

形式进展按预注册口径计算：以 expand 前最近一次真实编译的 formal snapshot 为基准，检查随后两次真实编译是否内核成功，或在未解决目标数、错误位置、已 elaborated 前缀、辅助步骤数、错误数/阶段上出现保守的严格改善。它是局部诊断指标，不等价于解题。

G2 的 4/5 局部形式进展与 0/4 最终成功并不矛盾。扩展常返回声明依赖中的基础结构、类型类或一般定义；这些信息可能帮助模型把错误向后移动，却没有提供完成关键数学论证所需的专门 lemma。局部编译改进因此没有转化为新增证明。

## 验收审计

预注册验收要求：

1. G2 比 A2 至少多解 1 题；或保持 16/30 且模型调用、编译调用或费用至少降低 15%；
2. 至少一个新增成功题实际使用 graph-expand-only 声明。

实际结果：

- 正确率门：失败，G2 为 14/30，对 A2 净差 −2。
- 效率门：失败。G2 费用低 27.3%、编译少 2.8%，但没有保持 16/30；模型调用反而多 0.6%。
- 独有声明使用门：失败，成功证明中为 0。
- 总验收：**FAIL**。

G2 费用明显较低是一次轨迹级观测；在最终正确率下降且只有一个 seed 的情况下，不能解释为 graph_expand 带来的稳定效率提升。

## 对 LeanSearch 与 compiler-only 的解释

本次同 seed 单轨迹排序为 Graph A2（16）> LeanSearch/G1/G2（14）> compiler-only（12）。但 Basic30 很小，Graph 与 LeanSearch 的既有配对 bootstrap 95% CI 为 −6.67 到 +20.00 个百分点，exact McNemar p=0.625；不能宣称 Graph 总体显著优于 LeanSearch。

Compiler-only 的 solve@8 最高而 solve@32 最低，主要因为每个模型轮次都可立即编译：它完成 688 次编译，显著多于检索组。检索会占用模型调用、将长 top-50 结果带入上下文，早期不一定更快；但 Graph 在本轨迹中把检索信息转化成了更高的最终覆盖。Compiler-only 仍解出 12 题，说明大部分成功来自模型自身数学能力和编译反馈，检索的可归因净增益应以配对独解题而不是总成功题来衡量。

## 完整性与可复现性

- 数据：IMO-LeanProofBench Basic30；数据哈希 `6650004fac2fc246692508a27a0fd35d3bd22c74d3a24d369210d97b70a0dfa7`。
- 模型：`gemini-3.1-pro-preview-customtools`，thinking `HIGH`，`max_tokens=65536`，temperature 未显式设置，Google Search 关闭。
- A2/G1/G2：单轨迹 failure memory；每题最多 32 模型、32 编译、8 普通查询；G1/G2 另有最多 32 expand 调用额度。
- 所有 arm 均只加载 Basic 30，基础设施错误为 0。
- G1/G2 28 条成功记录全部重新提交独立 Lean compiler/kernel：28/28 成功、完整、无 `sorry`、未拒绝、failure kind 均为 none。
- Graph、LeanSearch、compiler-only 的全部成功记录此前已通过同等级复检。
- Graph A2 冻结记录未改变：per-problem SHA-256 `f7555509...35fe3`，summary `f1614673...4fab5`。
- 最终相关回归测试：82 tests + 18 subtests 全部通过。
- GPU 2、3 已释放，检索服务已关闭。

主要产物：

- `artifacts/imo_basic_gemini31pro_graph_top50_free_failure_memory32_noweb_20260808/`
- `artifacts/imo_basic_gemini31pro_leansearch_top50_free_failure_memory32_noweb_20260808/`
- `artifacts/imo_basic_gemini31pro_compiler_only_free_failure_memory32_noweb_20260808/`
- `artifacts/imo_basic_gemini31pro_graph_top50_a2_g1_expand32_noweb_20260809/`
- `artifacts/imo_basic_gemini31pro_graph_top50_a2_g2_expand32_noweb_20260809/`
- `artifacts/imo_basic_gemini31pro_graph_expand_ab_20260809/comparison.json`
- `artifacts/imo_basic_gemini31pro_graph_expand_ab_20260809/kernel_recheck.json`

## 科研决策

**KILL 当前实现，PIVOT 研究问题。** 当前可选工具几乎未被调用（G1 6 次、G2 5 次，共 960 次模型调用以上），且调用时机集中在已经困难的失败题；返回的依赖邻居多为过于基础的声明。继续在 Basic30 上调整 intent 权重会构成 test-set 调参。

若继续研究，应在独立开发集上先做低成本机制实验：固定触发时机或对首次失败强制一次扩展，评估专门 lemma 的命中率和最终证明中的实际引用率；只有在 held-out 题上观察到 graph-only 声明引用与新增成功，再恢复全量评测。该建议是后续假设，不是本轮已验证结论。
