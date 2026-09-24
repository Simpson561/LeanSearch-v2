# Gemini 3.1 Pro A2：可选查询与预算解耦实验报告

日期：2026-08-10

## 研究问题

本实验检验两个假设：

1. 允许模型在首轮直接证明，仅在明确识别出 declaration、definition 或 bridge lemma 缺口时查询，是否能降低 Search 对 Advanced 长证明轨迹的干扰；
2. 将查询调用与 proof/repair 调用预算解耦，是否能在相同总模型调用上限下提高证明正确率。

所有系统均使用 Gemini 3.1 Pro HIGH、A2 单轨迹 failure memory、当前 `compile_lean`、Graph Search top-50、graph expansion 200 和 `qwen_ppr_zscore`。未使用 Web Search、blueprint、多路线或新图结构。所有成功候选均经过独立 Lean kernel 复检。

## Stage 1：可选首轮查询

| 系统 | solved | accuracy | solve@8 | solve@16 | solve@32 | 模型调用 | 编译调用 | 正式查询 | 参考费用 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A2-current | 7/30 | 23.3% | 0 | 2 | 7 | 880 | 710 | 142 | $38.237 |
| A2-optional-search | 6/30 | 20.0% | 0 | 2 | 6 | 893 | 713 | 154 | $46.833 |

Optional-search 相对 current 为 -1/30（-3.33 个百分点）；配对 bootstrap 95% CI 为 [-13.33, +6.67] 个百分点，双侧 exact McNemar p=1。该差异没有统计显著性，但点估计不支持提升。

- 共同成功：PB001、PB013、PB014、PB017、PB025；
- current 独有：PB007、PB019；
- optional-search 独有：PB011。

轨迹诊断：

| 系统 | 首次查询：观测数/中位轮次 | 首次实质证明：观测数/中位轮次 | 可判定的查询后路线变化 |
|---|---:|---:|---:|
| A2-current | 30/30；1.0 | 20/30；6.5 | 13/18 |
| A2-optional-search | 29/30；1.0 | 18/30；6.0 | 14/23 |

Optional prompt 并未让查询普遍后移：两组首次查询中位数仍为第 1 轮。因此它没有实现预期的“先尝试证明、确认缺口后再查”的群体行为变化。

## Stage 2：查询与 proof/repair 预算解耦

| 系统 | solved | accuracy | 总调用 solve@8/16/32/40 | proof 调用 solve@8/16/32 | 模型调用 | proof 调用 | 编译调用 | 正式查询 | 查看旧结果 | 参考费用 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A2-optional-search（32-call 参照） | 6/30 | 20.0% | 0/2/6/6 | — | 893 | — | 713 | 154 | — | $46.833 |
| A2-optional-separate | 6/30 | 20.0% | 1/1/5/6 | 1/2/6 | 1023 | 871 | 848 | 142 | 5 | $56.865 |
| A2-optional-40 | 8/30 | 26.7% | 2/4/8/8 | 4/6/8 | 960 | 803 | 763 | 137 | 11 | $44.665 |

Separate 相对 optional-search 为 0/30；配对 bootstrap 95% CI 为 [-10.0, +10.0] 个百分点，McNemar p=1：增加总预算但预留 proof/repair 调用没有提高最终 solved。

Separate 相对相同总调用上限的 optional-40 为 -2/30（-6.67 个百分点）；配对 bootstrap 95% CI 为 [-16.67, 0.0] 个百分点，McNemar p=0.5。样本不足以证明显著差异，但方向和成本均反对预算解耦方案。

- separate 与 optional-40 共同成功：PB001、PB007、PB011、PB014、PB017、PB025；
- separate 独有：无；
- optional-40 独有：PB019、PB029。

相对 Stage 1 optional-search，separate 用 PB007 替代了 PB013，最终仍为 6/30。也就是说，它恢复了一条路线，同时丢失了另一条路线，并没有净提升。

Stage 2 轨迹诊断：

| 系统 | 首次查询：观测数/中位轮次 | 首次实质证明：观测数/中位轮次 | 可判定的查询后路线变化 |
|---|---:|---:|---:|
| A2-optional-separate | 30/30；1.0 | 17/30；6.0 | 12/21 |
| A2-optional-40 | 30/30；1.0 | 17/30；7.0 | 5/8 |

两组首次查询中位数仍为第 1 轮。预算解耦增加了 separate 的 proof/repair 和编译消耗，但没有减少早期 Search 倾向，也没有转化为更多成功。

## PB001 与主要判断

PB001 在 A2-current、A2-optional-search、A2-optional-separate 和 A2-optional-40 中均成功，并全部通过独立 Lean kernel 复检。因此 Graph Search 保留了该类独有成功路线。

四个主要判断的结果如下：

1. Optional-search 没有提高总体正确率，且相对 current 少解 1 题；它恢复 PB011，但丢失 PB007、PB019。
2. Optional-separate 没有优于 optional-search：两者均为 6/30。
3. Optional-separate 没有优于等总调用上限的 optional-40：反而少解 2 题。
4. PB001 在全部系统中保留。

## 协议与有效性审计

Stage 2 两组各包含 30 个唯一 Advanced 问题，均完整结束且 infrastructure error 为 0。自动审计确认：

- 所有总模型、proof/repair、编译和正式查询预算均受约束；
- 两组除 separate 的保留 proof/repair 预算外配置匹配；
- Gemini HIGH、默认温度、无 Web Search；
- 每次成功正式查询返回完整 top-50；
- 工具侧保存的结果为带编号的完整 top-50；
- 历史上下文仅保留 query、采用声明、失败声明和结果 ID；
- `view_search_results` 只查看已保存结果，不产生新的正式查询；
- 未使用 legacy 上下文压缩路径、独立 graph-expand 工具或多轨迹；
- 检索配置保持冻结。

Stage 1 最终复检覆盖 13 条成功记录，Stage 2 最终复检覆盖 14 条成功记录；全部证明完整、无 `sorry`、未被 kernel 拒绝。

## 结论

本实验不支持两个正向假设。Gap-only 引导没有把首次查询系统性地推迟到明确缺口之后；预算解耦则增加了调用、编译和费用，却没有提高 solved，在等总调用上限比较中反而由 8/30 降至 6/30。

按预注册验收口径，Stage 1 的 optional-search 保留了 current 7 个成功中的 5 个（多数），并保留 PB001，因此满足“不过度丢失原路线”的最低保留条件；但这不应表述为性能改进。Stage 2 的“至少比 optional-40 多解 1 题”标准明确未达到。

四个实验臂的参考 API 总费用为 $186.599。费用只作参考，不构成运行停止条件。

## 可复现证据

- Stage 1 分析：`artifacts/imo_advanced_gemini31pro_a2_optional_search_budget_20260810/stage1_analysis/comparison.{json,md}`
- Stage 2 分析：`artifacts/imo_advanced_gemini31pro_a2_optional_search_budget_20260810/stage2_analysis/comparison.{json,md}`
- Stage 1 kernel 复检：`artifacts/imo_advanced_gemini31pro_a2_optional_search_budget_20260810/kernel_recheck_stage1_final.json`
- Stage 2 kernel 复检：`artifacts/imo_advanced_gemini31pro_a2_optional_search_budget_20260810/kernel_recheck_stage2_final.json`
- Stage 2 预注册：`artifacts/imo_advanced_gemini31pro_a2_optional_search_budget_20260810/preregistration_stage2.json`
- Stage 2 冻结说明：`docs/imo_advanced_a2_optional_budget_stage2_freeze_20260810_zh.md`
