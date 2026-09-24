# A2 graph_expand G1/G2 预注册（2026-08-09）

本文件在 G1/G2 Basic30 写入首条轨迹前冻结判定口径。

## 固定对照与预算

- A2 对照：`imo_basic_gemini31pro_graph_top50_free_failure_memory32_noweb_20260808`，16/30。
- A2 原始轨迹 SHA256：`f7555509bc6fed872c37041c7aaa981ee6fb675a0f0eb1f57ae31ebc90535fe3`。
- A2 summary SHA256：`f1614673d570dcb5a39ebfbebeae05a928299d547891223adc37f484a3484fab`。
- A2 config SHA256：`d0a9db841e64e7b22bfd1e867a50f973301510677ca0a9c2438740dce30811fe`。
- G1/G2 均使用 Gemini 3.1 Pro、HIGH thinking、无 Google Search、单轨 A2 failure memory、模型 32 次、编译 32 次、普通查询 8 次、另计 graph_expand 32 次。
- 普通查询仍是当前 dep-only Graph Search、top-50 模型可见结果；A2 不重跑。

## graph_expand 固定机制

- 输入：1–3 个不同且存在于图中的声明 seed；`max_hops` 只能为 1/2；`top_k` 只能为 10/20/50。
- 图：只使用当前 artifact 已存的 `dep`。所谓 dependent 是同一 dep 的逆向读取视图，不写入新边。
- prerequisites：只沿 dependency；concept：只沿 dependency，并固定将 definition/class/structure/inductive 乘 1.5；generalization：只沿 dependent，并固定将 theorem/lemma 乘 1.25；bridge：双向，theorem/lemma 乘 1.25，多 seed 每增加一个覆盖 seed 再乘 1.5 的线性因子。
- hop 2 的传播质量固定乘 0.5；每一步按当前邻居数均分。按分数降序、hop 升序、声明名排序。
- G1 只向模型暴露 prerequisites；G2 暴露四个 intent。不得在 Basic30 结果上修改权重、排序或 schema。

## 指标与归因

- `solve@8/16/32` 按累计模型调用次数统计，与既有 A2 口径一致。
- unique success：该 arm 成功而另一个比较 arm 不成功的问题。
- graph-expand-only declaration：该题所有有效 graph_expand 返回过、但该题普通 search_mathlib 从未返回过的声明。
- “最终证明实际使用”要求该完整声明名作为 Lean 标识符出现在最终 proof 文本中，且最终 proof 通过独立 kernel/axiom audit；仅在解释文字出现不计。
- graph_expand 后两次编译内 formal progress：以调用前最近一次编译的 formal snapshot 为基线；后续最多两次真实 compiler event 中，任一次成功，或 `compare_formal_progress` 判定严格改善，即计 progress。调用前没有 compiler 基线则单列 `no_baseline`，不算 progress。
- 所有 malformed/validation graph_expand 调用也消耗独立 quota；基础设施失败不伪装为未解题。

## 接受标准

G2 满足以下之一：

1. solved 至少达到 17/30；或
2. 保持至少 16/30，同时模型调用、编译调用或 API cost 至少一项相对 A2 降低 15%，其余预算完整披露。

并且至少一个相对 A2 的新成功，其 kernel 复核证明实际使用至少一个 graph-expand-only declaration。否则中心机制 claim 不成立，即使出现辅助性正指标也不宣布成功。
