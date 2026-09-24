# LeanSearch v2 图增强检索实验阶段报告

**报告日期：** 2026-08-07  
**覆盖范围：** MathlibQR、MathlibMPR、IMO-LeanProofBench/basic 相关实验  
**论文参考：** [LeanSearch v2: Global Premise Retrieval for Lean 4 Theorem Proving](https://arxiv.org/abs/2605.13137)

## 1. 执行摘要

截至目前，最可靠的结论不是“Graph 已全面击败 LeanSearch v2”，而是以下四点：

1. **MathlibQR 的 standard retrieval 明确受益于 dep-only 图扩展。**在 fair810 上，本地 paper-style Graph 相对同源本地 LeanSearch 在 nDCG@10 上提高 `+0.01236`，Recall@50 提高 `+0.07778`，Recall@100 提高 `+0.11975`；对应的 95% bootstrap 区间均为正。候选预算匹配后，Graph 仍优于单纯增加向量候选数，说明收益并非只来自“看了更多候选”。
2. **MathlibMPR reasoning mode 尚未出现统计上明确的 Graph 胜出。**Sonnet 5 和 Gemini 3.1 Pro 两轮 69 题、双 branch 实验都表现为局部增益：Graph 有时改善头部 Recall/Covered，有时改善较深的 strict Covered，但所有 Graph−LeanSearch 的配对 95% 区间都跨过 0。
3. **当前新增边类型没有解决 MathlibMPR 的瓶颈。**reverse dependency 只有极小的深层增益；co-premise 和当前 proof-dependency 设计总体降低分数。276 条固定查询的机制审计中，当前 proof-dependency 变体只产生了 1 条“新增 graph-only gold”查询，说明问题主要是图扩展没有带来足够多的新 gold premise，而不只是融合权重不理想。
4. **首版结构化编译修复没有提高端到端准确率。**在冻结的 Gemini 3.1 Pro High、无 Web、Graph flat top-50、每题最多 32 次模型与编译调用的 Basic30 公平 A/B 中，自由策略解出 `12/30`，结构化策略解出 `9/30`。结构化策略平均每题少用 `6.87` 次模型调用和 `7.93` 次编译调用，但没有独有救回题，并丢失了 3 道自由策略成功题；同时全局重复错误率从 `32.13%` 上升到 `39.25%`。因此它在效率上有机制信号，但未通过预注册验收标准。

因此，当前项目状态应判断为：

- **dep-only candidate expansion：CONTINUE。**MathlibQR 上已有强证据，真实服务部署也复现正增益。
- **PPR rank fusion：REFINE。**`zscore × 0.005` 是合理候选，但需要在独立 held-out 数据上锁定后重测；目前不应替代 Qwen-only 生产默认。
- **全局 reverse/co-premise/proof-dependency：KILL 当前实现。**保留失败产物，不继续靠调权重掩盖机制不足。
- **Graph reasoning 全面优于 LeanSearch 的主张：NOT ESTABLISHED。**需要多 seed、固定查询和更强的 graph-only gold 生成机制。
- **首版结构化编译修复：KILL AS DEFAULT / REFINE MECHANISM。**保留错误分类与轨迹审计基础设施，但不启用当前的强制切路线和上下文重置策略。

## 2. 口径与证据等级

### 2.1 数据集

| 数据集 | 规模 | 任务 | 主指标 |
|---|---:|---|---|
| MathlibQR fair810 | 171 个共享声明展开为 810 条非空查询 | 单一目标声明检索 | nDCG@1/5/10/50，Recall@10/50/100 |
| MathlibMPR | 69 个定理 | 多组可替代 gold premise 检索 | Recall@k(group)，Covered@k，k=5/10/20/30/50/100 |
| IMO-LeanProofBench/basic | 30 题 | 带 Lean 编译器和检索工具的端到端证明 | strict Lean-verified pass@1 |

MathlibMPR 中：

- `Recall@k(group)` 衡量各 gold premise group 的平均召回比例。
- `Covered@k` 要求至少一个完整 gold group 被 top-k 覆盖，更接近“是否已具备一条官方证明路线所需前提”。
- `review-adjusted` 允许经人工二审批准的概念路线，但不是论文官方指标，必须单独报告。

### 2.2 证据等级

| 等级 | 含义 | 本报告中的例子 |
|---|---|---|
| 主结果 | 全量、协议冻结、可审计 | MathlibQR fair810；MathlibMPR Gemini 69 题正式运行 |
| 强支持 | 全量但与论文实现不完全相同 | MathlibQR 本地 paper-style、真实双服务 A/B |
| 次级结果 | 带人工判断或模型随机性较强 | MathlibMPR review-adjusted、Sonnet 5 reasoning |
| 探索性诊断 | 固定查询、测试集权重扫描、单查询 pilot | reverse/co-premise/proof-dependency、lambda sweep |

## 3. MathlibQR：standard retrieval

### 3.1 本地 paper-style fair810 主表

以下数值为 0–1 比例。Paper 行是论文 Table 1 的报告值，不是本地重跑；`nDCG@50` 不是论文报告指标。L 与 LG 使用同一个本地 Qwen3 embedding/reranker 管线，LG 在 L 的候选池上加入 dep-only Jixia 图扩展并重排。

| 系统 | nDCG@1 | nDCG@5 | nDCG@10 | nDCG@50 | Recall@10 | Recall@50 | Recall@100 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Paper reference | 0.4700 | 0.6010 | 0.6230 | N/A | 0.7800 | 0.8470 | 0.8580 |
| L：local standard | 0.4716 | 0.5964 | 0.6165 | 0.6297 | 0.7654 | 0.8210 | 0.8272 |
| LG：local dep-only Graph | **0.4728** | **0.6044** | **0.6288** | **0.6526** | **0.7938** | **0.8988** | **0.9469** |
| LG − L | +0.0012 | +0.0080 | +0.0124 | +0.0229 | +0.0284 | +0.0778 | +0.1198 |

配对 bootstrap 使用 810 条查询、10,000 次重采样：

| 指标 | LG − L | 95% CI |
|---|---:|---:|
| nDCG@5 | +0.00800 | [0.00361, 0.01322] |
| nDCG@10 | +0.01236 | [0.00727, 0.01794] |
| nDCG@50 | +0.02285 | [0.01698, 0.02927] |
| Recall@10 | +0.02840 | [0.01728, 0.04074] |
| Recall@50 | +0.07778 | [0.05926, 0.09630] |
| Recall@100 | +0.11975 | [0.09753, 0.14198] |

**允许的结论：**在这一本地候选池和 reranker 实现下，dep-only 图扩展的增益稳定且统计区间为正。  
**不允许的结论：**LG 不是论文原系统的精确复现，因此不能仅凭 LG 高于 paper reference 就声称击败论文系统。

### 3.2 候选预算公平性

最关键的公平比较是 `LG50_g200` 与 `L200`：前者从 cuVS top-50 出发，加入图候选后平均重排 197.3 个候选；后者直接重排 200 个向量候选。

| 系统 | 平均候选数 | nDCG@10 | nDCG@50 | Recall@10 | Recall@50 | Recall@100 |
|---|---:|---:|---:|---:|---:|---:|
| L200：cuVS top-200 | 200.0 | 0.6226 | 0.6386 | 0.7790 | 0.8469 | 0.8580 |
| LG50_g200：top-50 + dep graph | 197.3 | **0.6304** | **0.6588** | **0.7963** | **0.9247** | **0.9519** |
| Graph − L200 | −2.7 candidates | +0.0077 | +0.0203 | +0.0173 | +0.0778 | +0.0938 |

这排除了一个简单解释：**Graph 的主要收益不是因为候选总数更大，而是图邻域改变了候选组成。**

### 3.3 真实双服务 A/B

本地 baseline 和 Graph FastAPI 服务分别完成 fair810 全量调用，双方都返回真实 top-100。

| 系统 | nDCG@1 | nDCG@5 | nDCG@10 | nDCG@50 | Recall@10 | Recall@50 | Recall@100 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline server | 0.4679 | 0.5958 | 0.6154 | 0.6287 | 0.7654 | 0.8210 | 0.8272 |
| Graph server | **0.4753** | **0.6027** | **0.6252** | **0.6482** | **0.7815** | **0.8827** | **0.9185** |
| Graph − Baseline | +0.0074 | +0.0069 | +0.0098 | +0.0195 | +0.0160 | +0.0617 | +0.0914 |

Graph 服务中位延迟为 `5.64 s/query`，baseline 为 `2.82 s/query`，约增加一倍。Graph 在 Recall@10/50/100 分别救回 13/50/75 条查询，同时损失 0/0/1 条。

### 3.4 图预算、边类型与融合

- `graph_expand_m=200` 是当前默认：nDCG@10 `0.6304`、nDCG@50 `0.6588`、Recall@50 `0.9247`、Recall@100 `0.9519`。
- `graph_expand_m=500` 只将 Recall@100 提高到 `0.9543`，同时轻微降低 nDCG；适合作为 high-recall 配置，不适合作为默认。
- semantic-kNN、dep+semantic 没有超过 dep-only，因此 semantic 边不进入默认。
- dependency edge refinement 的最佳 `type_references_only` 只带来约 `+0.0010 nDCG@10`、`+0.0012 nDCG@50`、`+0.0037 Recall@50`，低于替换阈值。
- 较早的 `Qwen + PPR 0.03` 在 fair810 上提高 nDCG@10 `+0.0076`，但其 nDCG 区间仍跨 0。
- 固定预算扩展扫描选出的 `Qwen + PPR zscore 0.005` 达到 nDCG@10 `0.6389`、nDCG@50 `0.6671`、Recall@50 `0.9284`；相对 Qwen-only 的增量分别为 `+0.0086`、`+0.0082`、`+0.0037`。其中 nDCG@10 的 95% CI 为 `[-0.0023, 0.0196]`，nDCG@50 为 `[-0.0026, 0.0193]`。

因此当前生产建议仍是：

```text
candidate_top_k_before_rerank = 50
graph = dep_only Jixia
graph_expand_m = 200
final_top_k = 100
rank_fusion = QwenOnly
optional_candidate = Qwen_plus_PPR_zscore_0.005
semantic_knn = disabled
```

`0.005` 应视为待独立重验证的 scorer 候选，而不是已经确认的新默认。

## 4. MathlibMPR：reasoning premise retrieval

### 4.1 与论文的关系

下述实验遵循论文的 `Recall@k(group)` / `Covered@k` 指标形状，但不是论文 Table 2 的精确模型复现。仓库 README 记载论文使用 Sonnet 负责 sketch/judge、Kimi 负责 filter；我们的正式实验分别让 Sonnet 5 或 Gemini 3.1 Pro 承担全部 reasoning 角色。

共同设置包括：69 题、每题 2 branches、`big_loop=3`、`filter=30`、最终最多 100 条、Graph 使用 dep-only 候选扩展和 `qwen_ppr_zscore` 融合。

### 4.2 Claude Sonnet 5，128k thinking，filter=30

单位为百分比。

| 系统 / 指标 | @5 | @10 | @20 | @30 | @50 | @100 |
|---|---:|---:|---:|---:|---:|---:|
| LeanSearch Recall | **39.44** | **50.18** | 59.09 | 62.94 | 63.30 | 63.30 |
| Graph Recall | 37.54 | 47.08 | **61.28** | **63.22** | **63.94** | **65.15** |
| Graph − LeanSearch | −1.90 | −3.11 | +2.20 | +0.28 | +0.64 | +1.85 |
| LeanSearch Covered | **24.64** | 30.43 | 42.03 | 46.38 | 46.38 | 46.38 |
| Graph Covered | 23.19 | **31.88** | **47.83** | **49.28** | **50.72** | **52.17** |
| Graph − LeanSearch | −1.45 | +1.45 | +5.80 | +2.90 | +4.35 | +5.80 |

20,000 次问题级配对 bootstrap 的所有 95% CI 均跨过 0。观察上 Graph 把部分完整官方路线推入较深位置，但没有建立统计上明确的胜者。

参考 API 成本：LeanSearch `$183.41`，Graph `$171.08`，合计 `$354.49`。

### 4.3 Sonnet 5 人工二审结果

人工二审使用双方共享的 77 条 approved-route universe，只要求概念上存在可行 premise 路线，不要求写出完整 Lean 证明。这是 benchmark completeness 的敏感性分析，不是官方分数。

| 系统 / review-adjusted 指标 | @5 | @10 | @20 | @30 | @50 | @100 |
|---|---:|---:|---:|---:|---:|---:|---:|
| LeanSearch route recall | **56.07** | **70.08** | **88.72** | **93.94** | **95.46** | **95.78** |
| Graph route recall | 55.15 | 67.59 | 88.28 | 92.04 | 94.01 | 95.63 |
| LeanSearch reviewed Covered | 26.09 | 34.78 | 57.97 | **81.16** | **88.41** | **89.86** |
| Graph reviewed Covered | **27.54** | **37.68** | **62.32** | 73.91 | 84.06 | 86.96 |

所有配对 95% CI 仍跨过 0。严格指标与人工指标出现方向反转：Graph 在较深 strict Covered 上更高，但在 review-adjusted @30–100 上更低。这与“Graph 扩大官方 premise 覆盖，但将同一概念路线的完整 premise 集分散到更深位置”一致；这仍是解释性假设，不是已验证因果机制。

### 4.4 Gemini 3.1 Pro High，无 Web，filter=30

正式协议：`gemini-3.1-pro-preview-customtools`、thinking=`HIGH`、`max_output_tokens=65536`、temperature 不传入（provider 默认 1）、无 Web、每题双 branch、并行度 3。仅计算 frozen official 指标，不进行人工 review。

| 系统 / 指标 | @5 | @10 | @20 | @30 | @50 | @100 |
|---|---:|---:|---:|---:|---:|---:|
| LeanSearch Recall | 33.46 | 46.14 | 51.86 | 52.59 | **53.13** | **53.13** |
| Graph Recall | **38.31** | **46.83** | **52.26** | **52.68** | 52.68 | 52.68 |
| Graph − LeanSearch | +4.86 | +0.69 | +0.40 | +0.09 | −0.45 | −0.45 |
| LeanSearch Covered | 20.29 | 28.99 | 36.23 | 36.23 | 36.23 | 36.23 |
| Graph Covered | **24.64** | **31.88** | **37.68** | **37.68** | **37.68** | **37.68** |
| Graph − LeanSearch | +4.35 | +2.90 | +1.45 | +1.45 | +1.45 | +1.45 |

关键配对区间：

- Recall@5：`+4.86 pp`，95% CI `[-1.35, 11.64]`。
- Recall@50：`−0.45 pp`，95% CI `[-5.25, 4.26]`。
- Covered@5：`+4.35 pp`，95% CI `[-1.45, 10.14]`。
- Covered@20–100：`+1.45 pp`，95% CI `[-7.25, 10.14]`。

所有区间跨 0。Graph 的观察增益集中在头部，尤其是 @5；@50/@100 Recall 略低。最终列表最长为 LeanSearch 43、Graph 35，因此 @50 与 @100 基本饱和。

参考 API 成本：LeanSearch `$95.90`，Graph `$101.46`，合计 `$197.36`。LeanSearch 的 `mathlibmpr_050` 有一个 branch 返回非 JSON，另一 branch 为 good；失败按冻结协议保留，未选择性重跑。

### 4.5 固定查询机制实验

这些实验用于隔离“LLM 查询质量”和“检索/融合质量”，不是新的端到端主分数。

| 实验 | 规模 | 主要观察 | 决策 |
|---|---:|---|---|
| cutoff replay | 35/69 题 | `c=30/50/100` 并非越大越好；该运行未完成全量 | 不用于主结论 |
| lambda sweep | 25 题，917 unique queries | `0.005` 可精确重建；更大 lambda 常伤害头部。候选仅限原 top-100 | 不在 test set 选主配置 |
| reverse 0.3 + hub/theorem penalty | 69 queries | @5–30 完全无变化；Recall@50 `+0.48 pp`、@100 `+0.36 pp`，Covered@50 `+1.45 pp`，只有 1 题改善 | KILL 全局默认；可做条件触发研究 |
| co-premise 0.005 | 69 queries | 相对 dep-only，Recall@50 `−2.14 pp`、@100 `−1.84 pp`；Covered@50/100 各 `−1.45 pp` | KILL 当前实现 |
| proof-dependency | 69×4=276 queries | `gamma=0.005` 的 Recall@100 `−1.00 pp`，95% cluster CI `[-2.12, -0.06]`；`gamma=0` 仍无稳定收益 | KILL 当前实现 |

proof-dependency 的候选池 oracle 是最直接的机制证据：276 条查询中，`gamma=0.005` 只有 1 条查询出现新增 graph-only gold，`gamma=0` 为 0。即使完美调整最终排序，也没有足够的新 gold 候选可供利用。

## 5. IMO-LeanProofBench/basic 辅助实验

这部分不是 MathlibQR/MPR 的论文指标，但可用于判断 Graph 信息是否被证明模型实际消费。

### 5.1 无 Web 的 Gemini 3.1 Pro 三臂实验

| 系统 | solved / 30 | pass@1 |
|---|---:|---:|
| Compiler only | 4 | 13.33% |
| Compiler + LeanSearch query | 7 | 23.33% |
| Compiler + Graph query | 8 | 26.67% |

Graph 比 LeanSearch 多解 1 题，但样本很小，且这一轮包含少量 conditioned replacement 诊断，不能视为稳定优势。

### 5.2 启用 Google Search

| 系统 | solved / 30 | pass@1 |
|---|---:|---:|
| LeanSearch top-10 | 7 | 23.33% |
| Graph top-10 | 6 | 20.00% |

标准−Graph 为 `+3.33 pp`，配对 bootstrap 95% CI `[-6.67, 13.33]`，McNemar `p=1.0`。所有实际触发 Web Search 的题在双方都失败；而且模型曾搜索 benchmark ID 或接近原题的文本，因此 web-enabled 分数存在 leakage 风险，不应作为干净 benchmark 主结果。

### 5.3 Graph top-10、top-50 与可见 graph evidence

- 固定 109 条 Graph 查询的诊断中，只有 `7/109` 在 top-10 暴露 graph-only 候选，top-30 为 `34/109`，top-50 为 `102/109`；首个 graph-only 候选的中位 rank 是 36。**因此 top-10 确实经常把 Graph 特有信息截掉。**
- 实际 LLM 运行中，Graph top-50 解出 `8/30`，top-10 解出 `6/30`，观察增益 `+2/30`；95% CI `[-6.67, 20.00]`，不显著。机制审计没有发现 top-50-only 成功明确依赖 rank 11–50 的 graph-only 声明。
- flat top-50、8 semantic + 4 graph、8+4 加 graph evidence 三臂分别解出 `8/30`、`7/30`、`8/30`。C 与 A 打平，但没有可信的 C-only 成功能归因于展示的 dep edge。

因此，“展示更多图信息”目前只证明可以压缩上下文而不明显掉分，尚未证明路径或边证据能提高证明成功率。

### 5.4 自由 `compile_lean` 轨迹审计

为准备下一轮“自由修复 vs 结构化修复”的公平实验，已审计 Graph top-50 的 30 题自由工具调用轨迹。该来源运行启用了 Web Search，因此这里只将它用于**行为诊断**，不作为后续无 Web A/B 的基线分数。

| 审计项 | 结果 |
|---|---:|
| 题目数 | 30 |
| kernel-valid 成功 | 8 |
| 至少一次编译失败后修复成功 | 8 / 8 successes |
| 模型调用 / 编译调用 / 查询调用 | 306 / 199 / 104 |
| 失败编译 | 191 |
| 重复错误 | 66（占失败编译 34.55%） |
| 局部修改 / 大幅修改 / 完整重写 | 102 / 14 / 53 |

最常见错误为未解决目标 `101` 次、类型不匹配 `47` 次、rewrite/tactic 失败 `32` 次；语法/解析和未知声明各 `5` 次，类型类推导失败 `1` 次。相邻证明修改中，局部修改占 `60.36%`，完整重写仍占 `31.36%`。

这项审计确认了一个真实优化空间：Gemini 可以利用编译反馈修复证明，但会重复同一错误，也会频繁重写整条证明。它只用于设计后续策略，因为来源运行启用了 Web Search，不能作为无 Web A/B 的准确率基线。

### 5.5 Gemini 3.1 Pro 结构化编译修复公平 A/B

正式 A/B 使用相同 Basic30 题集、相同随机种子、相同 Gemini 3.1 Pro preview custom-tools 模型、thinking=`HIGH`、`max_output_tokens=65536`、temperature 不传入、无 Web、相同 Graph flat top-50 检索，以及每题最多 32 次模型调用、32 次编译调用和 8 次查询调用。唯一有意变化是修复控制策略：A 允许模型自由调用工具，B 对编译错误分类、要求局部修改、检测重复错误并切换路线，最多保留 4 条路线。

| 策略 | solved / 30 | solve@8 | solve@16 | solve@32 | 模型调用 | 编译调用 | 查询调用 | 参考成本 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A：自由修复 | **12** | 4 | 6 | **12** | 760 | 619 | **144** | **$28.00** |
| B：结构化修复 | 9 | **5** | **9** | 9 | **554** | **381** | 174 | $31.29 |
| B − A | −3 | +1 | +3 | −3 | −206 | −238 | +30 | +$3.29 |

B 在小预算下收敛更快：solve@8 和 solve@16 分别多解 1 题和 3 题；但在完整 32-call 预算下停在 9 题，而 A 继续增长到 12 题。B 的全部 9 个成功都是 A、B 共享成功；B 独有成功为 0，A 独有成功为 `PB-Basic-014`、`PB-Basic-020`、`PB-Basic-021`。

成功题首次成功所需的模型/编译调用如下：

| 题目 | A：模型/编译 | B：模型/编译 |
|---|---:|---:|
| PB-Basic-001 | 11 / 7 | **6 / 5** |
| PB-Basic-002 | 3 / 3 | **2 / 1** |
| PB-Basic-003 | 7 / 6 | **2 / 2** |
| PB-Basic-004 | 31 / 25 | **11 / 5** |
| PB-Basic-008 | 8 / 5 | **4 / 3** |
| PB-Basic-014 | **19 / 11** | 未解出 |
| PB-Basic-015 | 23 / 19 | **14 / 6** |
| PB-Basic-017 | 17 / 12 | **10 / 6** |
| PB-Basic-018 | **3 / 2** | 8 / 1 |
| PB-Basic-020 | **21 / 20** | 未解出 |
| PB-Basic-021 | **16 / 13** | 未解出 |
| PB-Basic-024 | 25 / 19 | **12 / 7** |

调用效率上的差异不是抽样噪声的明显表现：按 30 道题配对 bootstrap，B−A 的平均终止模型调用数为 `−6.87`，95% CI `[-9.80, -4.00]`；平均终止编译调用数为 `−7.93`，95% CI `[-10.60, -5.37]`。但预注册效率门槛要求解题数相同，因此不能用调用减少抵消准确率下降。

| 修复行为 | A：自由修复 | B：结构化修复 |
|---|---:|---:|
| 失败编译 | 607 | 372 |
| 全局重复错误 | 195（32.13%） | 146（39.25%） |
| B 的同一路线内重复错误 | N/A | 55（14.78%） |
| 局部修改 / 大幅修改 / 完整重写 | 290 / 72 / 227 | 147 / 28 / 176 |
| 路线切换 | N/A | 62 |
| 路线耗尽后失败的题目 | N/A | 15 |

这里需要区分两个观察：B 的 host controller 确实把**同一路线内**重复错误压到 `14.78%`，但跨路线重置后的新提交仍常回到相同错误家族，使全局重复率反而高于 A。62 次路线切换和 15 道路线耗尽题支持“当前停止规则过于激进”这一解释；B 虽少 206 次模型调用，参考成本仍从 `$28.00` 上升到 `$31.29`。B 的输出 token 为 `1.93M`，高于 A 的 `1.33M`，cache-read token 只有 `2.87M`，远低于 A 的 `10.89M`，这与上下文重置削弱缓存复用的机制一致，但不是单独识别出的因果效应。

B 中有 7 道成功题的最后一步被审计为局部修复。典型例子包括：

- `PB-Basic-001`：rewrite/tactic 失败后只改 2 行，在第 6 次模型、第 5 次编译成功。
- `PB-Basic-004`：只改动约 16 行而保留 94.3% 原证明，在第 11/5 次调用成功；A 需要 31/25 次。
- `PB-Basic-015`：切换一次路线后，以 6 行局部修改完成，在第 14/6 次调用成功；A 需要 23/19 次。
- `PB-Basic-024`：切换一次路线后修复 type mismatch，在第 12/7 次调用成功；A 需要 25/19 次。

所有 21 条 arm-level 成功记录均由独立脚本重新编译，`21/21` 成功，且未发现 `sorry`、`admit`、被拒绝证明或 Advanced 数据加载。配置一致性和预算审计全部通过。

**决策：KILL 当前 B 作为默认策略，REFINE 其机制。**错误分类和局部修复提示本身有价值，但下一版应保留成功前缀和上下文缓存，只在语义等价的错误状态连续出现时切路线；还应给路线分配弹性预算，避免把仍有进展的路线固定截断在 8 次失败。由于 Basic30 已用于开发，任何下一版调优后的准确率主张都必须在未接触的数据或独立 seed 上确认。

## 6. 跨数据集解释

### 6.1 为什么 MathlibQR 提升明显，而 MathlibMPR 不稳定

直接观察：

- MathlibQR 是单次、固定文本查询到单个目标声明的检索；图扩展只要把目标加入候选池，就容易在 Recall@50/100 上体现。
- MathlibMPR reasoning 是“LLM 生成多个查询 → 多轮检索 → LLM filter → branch 融合 → premise-group 评分”的长链路。Graph 候选必须同时满足：被扩展出来、排进可见范围、被 filter 保留、与同一完整 proof route 的其他 premises 同时出现。
- 固定查询 oracle 显示当前新增边很少产生新的 graph-only gold；因此 MathlibMPR 的主要瓶颈发生在候选生成，而不是只发生在最后几位的 rank fusion。
- Graph 查询文本可能在人工上更“像证明路线”，但如果图结构不能把这类 query 映射到正确 premise group，查询质量提升不会自动转化为 Covered 提升。

当前最合理的机制假设是：**dep-only 图对“从一个正确 seed 扩展到相关声明”有效，但 MathlibMPR 更需要“把同一证明路线的多个 premises 成组召回”；现有边和全局 PPR 尚未编码这种组结构。**这是待验证假设，不是既定事实。

### 6.2 Recall 与 Covered 的使用建议

- 检索组件诊断优先看 Recall：它更平滑，能看出候选池是否包含更多 gold。
- 面向证明可用性优先看 Covered：完整覆盖一个 premise group 才更接近可执行路线。
- 不能只优化 Covered：69 题下每题约 `1.45 pp`，方差大；应同时报告 Recall、Covered、paired CI 和逐题增减。

## 7. 下一阶段建议

按预期信息增益排序：

1. **先做 graph-only gold 生成率的 held-out kill experiment。**在独立开发集上，测每种图策略能为固定查询新增多少 gold premise，以及这些 gold 是否属于同一 premise group。若新增率仍接近 `1/276`，直接停止该图策略。
2. **将图扩展改为 route-aware、path-aware。**从高语义 seed 出发，展示到候选 theorem/lemma 的最短依赖路径，并让多条候选共享路线证据；避免只增加全局 reverse/co-premise 边。
3. **固定 queries 后再优化排序。**先冻结标准和 Graph 两套 query，分别报告 candidate-pool oracle、reranker-only 和 filter 后的损失，定位 gold 是在哪一层丢失。
4. **PPR 权重只在 held-out MathlibQR/独立开发集选择。**锁定权重后一次性评测 MathlibMPR；不要继续在 69 题 test set 上扫 lambda。
5. **对 MathlibMPR 做多 seed 重复。**至少 3 个独立 seed，并保持模型、分支数、filter、检索预算和成本匹配；当前单次 69 题区间过宽，无法支持小于约 5 pp 的稳定主张。
6. **Web Search 不进入正式 benchmark。**它没有带来成功轨迹，还引入泄漏风险。
7. **编译修复改为软控制器。**保留错误分类和局部 patch 指令，但取消固定 8 次失败即切换；以 proof-state 进展、错误位置变化和已通过 elaboration 的前缀为状态，按路线动态分配剩余调用预算。下一版先做小规模 kill experiment，再在独立数据上评测。

## 8. 成本与工程状态

| 实验 | 参考 API 成本 | 备注 |
|---|---:|---|
| MathlibMPR Sonnet 5 filter=30，LeanSearch + Graph | $354.49 | 69×2 systems，每题 2 branches |
| MathlibMPR Gemini 3.1 Pro High，LeanSearch + Graph | $197.36 | 无 Web，temperature 使用 provider 默认 1 |
| IMO basic Gemini Web，LeanSearch + Graph top-10 | $60.25 | 含未扣免费额度的参考 Search 费用 |
| IMO basic Graph top-50 | $38.67 | 单臂 |
| IMO basic flat50 / 8+4 / 8+4+evidence | $113.83 | 三臂合计 |
| IMO basic Graph top-50 自由/结构化修复 A/B | $59.29 | 无 Web，32-call 上限；A $28.00，B $31.29 |

MathlibQR 主要使用本地 GPU embedding/reranking，没有外部 LLM API 成本；真实服务 A/B 的主要代价是 Graph 延迟约翻倍。

当前代码/产物状态：

- Gemini MathlibMPR 正式结果审计 PASS；69 题顺序、两 branch、配置哈希和题级错误检查均通过。
- 相关 Gemini reasoning 回归测试 `22/22` 通过。
- MathlibQR 本地与 live endpoint 产物均保留逐查询记录，可进行进一步 paired 分析。
- GPU 2、3 上本轮 MathlibMPR 服务已停止并释放。
- Graph top-50 自由 `compile_lean` 轨迹审计和无 Web 32-call 公平 A/B 均已完成；A/B 有效性审计 PASS。
- A/B 的 21 条 arm-level 成功证明全部独立 kernel 重检通过，未包含 `sorry`、`admit` 或被拒绝证明。
- 实现阶段记录的相关回归测试为 `102 passed, 41 subtests passed`；当前交互 shell 未暴露 pytest，环境也未安装 ruff，因此文档更新后只重新检查了产物链接与脚本语法，未重复整套测试。
- 结构化策略未通过准确率或预注册效率验收门槛，不得将其调用减少表述为整体改进。

## 9. 关键产物索引

### MathlibQR

- [MathlibQR canonical score document](codex/mathlibqr_benchmark_scores.md)
- [Local paper-style comparison](../artifacts/mathlibqr_local_paper_style/comparison_to_endpoint_and_paper.json)
- [Local Graph bootstrap](../artifacts/mathlibqr_local_paper_style_graph/bootstrap_ci.json)
- [Candidate-budget fairness](../artifacts/mathlibqr_ndcg50_budget/candidate_budget_summary.json)
- [Fixed-budget optimization](../artifacts/mathlibqr_fixed_budget_dep_optimization/summary.json)
- [Fixed-budget PPR bootstrap](../artifacts/mathlibqr_fixed_budget_dep_optimization/bootstrap_best_variant.json)
- [Live dual-server fair810](../artifacts/local_dual_server_ab/fair810_summary.json)

### MathlibMPR

- [Sonnet 5 strict + common review comparison](../artifacts/mathlibmpr_sonnet5_reasoning_standard_filter30_budget2_thinking128k_parallel2_full69_20260804_retry1/final_common_route_comparison.json)
- [Gemini 3.1 Pro official comparison](../artifacts/mathlibmpr_gemini31pro_high_filter30_full69_20260806/final_official_comparison.json)
- [Gemini preregistered protocol](../artifacts/mathlibmpr_gemini31pro_high_filter30_full69_20260806/preregistered_protocol.json)
- [Reverse-dependency pilot](../artifacts/mathlibmpr_fixed_query_reverse03_loghub_theorem025_20260805/pilot_summary.json)
- [Co-premise pilot](../artifacts/mathlibmpr_fixed_query_dep_only_copremise005_20260805/pilot_summary.json)
- [Proof-dependency 276-query ablation](../artifacts/mathlibmpr_fixed_query_proof_dep_276_20260805/summary.json)
- [Restricted top-100 weight sensitivity](../artifacts/mathlibmpr_fixed_query_fusion_weight_sensitivity_top100_20260803/summary.json)

### IMO-LeanProofBench/basic

- [No-Web Gemini A/B/C](../artifacts/imo_basic_gemini31pro_abc_all30_20260729/comparison_summary.json)
- [Web-enabled LeanSearch vs Graph](../artifacts/imo_basic_gemini31pro_websearch_high_comparison_all30_20260804/comparison_summary.json)
- [Graph top-10 vs top-50](../artifacts/imo_basic_gemini31pro_websearch_high_graph_topk_comparison_20260804/comparison_summary.json)
- [Flat50 vs 8+4 vs 8+4+evidence](../artifacts/imo_basic_gemini31pro_websearch_high_graph_abcde_20260804/abc_final_summary.json)
- [Graph top-50 自由编译修复轨迹审计](../artifacts/imo_basic_gemini31pro_graph_top50_free_trajectory_audit_20260807/audit.md)
- [结构化编译修复 A/B 主比较](../artifacts/imo_basic_gemini31pro_graph_top50_repair_ab_20260807/comparison.md)
- [结构化编译修复 A/B 完整指标](../artifacts/imo_basic_gemini31pro_graph_top50_repair_ab_20260807/comparison.json)
- [21 条成功证明独立 kernel 重检](../artifacts/imo_basic_gemini31pro_graph_top50_repair_ab_20260807/kernel_recheck.json)
- [局部修复案例](../artifacts/imo_basic_gemini31pro_graph_top50_repair_ab_20260807/local_repair_cases.json)

## 10. 最终判断

当前最强、最可复现的项目贡献是：**dep-only Lean dependency graph 可以在 MathlibQR standard retrieval 中，以与更大向量候选池相当的 rerank 预算，显著提高深层 Recall，并带来较小但稳定的 nDCG 增益。**

MathlibMPR 尚不足以支持同等级别的结论。Graph reasoning 的点估计在不同模型和 k 上有局部优势，但不稳定且不显著；新增边消融表明，当前图仍缺少把完整证明路线成组召回的结构。下一阶段应优先提高 fixed-query 下的 graph-only gold 和同-route premise 命中，而不是继续扩大 LLM、Web Search 或全局边权重扫描。

端到端证明侧的首版结构化编译修复同样没有达到验收标准：它让模型更早解出一部分共享成功题并显著减少总调用，但最终从 `12/30` 降到 `9/30`，且参考成本反而上升。路线耗尽记录支持“切换过早”是主要失败机制之一，但单次 A/B 尚不能确认唯一因果解释。当前最合适的科研判断不是继续堆规则，而是保留局部修复机制、移除刚性截断，并在独立评测上重新验证。
