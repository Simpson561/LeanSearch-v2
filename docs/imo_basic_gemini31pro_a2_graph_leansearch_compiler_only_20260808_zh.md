# Gemini 3.1 Pro A2：Graph Search、LeanSearch 与 Compiler-only 对照

日期：2026-08-08

## 结论摘要

在 IMO-LeanProofBench Basic30、Gemini 3.1 Pro HIGH、单样本、32 次模型调用预算的冻结 A2 failure-memory 协议下：

| 系统 | 内核验证正确率 | solve@8 | solve@16 | solve@32 | 模型调用 | 编译调用 | 检索调用 | 参考 API 费用 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Graph Search A2 | **16/30（53.33%）** | 5/30 | 10/30 | 16/30 | 670 | 507 | 140 | $47.385 |
| LeanSearch A2 | 14/30（46.67%） | 3/30 | 10/30 | 14/30 | 707 | 549 | 138 | $53.146 |
| Compiler-only A2 | 12/30（40.00%） | **7/30** | 8/30 | 12/30 | 715 | 688 | 0 | $44.291 |

本次单次运行中的排序是 Graph Search > LeanSearch > Compiler-only。Graph 相对 compiler-only 净增 4 题（+13.33 个百分点），LeanSearch 相对 compiler-only 净增 2 题（+6.67 个百分点）。但是样本只有 30 题且每个系统仅运行一个随机轨迹，配对检验均未达到常用显著性阈值，因此不能把该排序表述为稳定、已证实的总体优势。

## 冻结协议

三个系统共同使用：

- 数据：IMO-LeanProofBench Basic30，数据哈希 `6650004...0dfa7`；
- 模型：`gemini-3.1-pro-preview-customtools`，thinking level `HIGH`；
- `max_tokens=65536`，temperature 未显式设置，Google Search 关闭；
- A2 `free_failure_memory`，最多 32 次模型调用、32 次编译；
- 同一 prompt 模板、seed `20260807`、并发 3、Lean/Mathlib 环境；
- Graph 与 LeanSearch 最多 8 次检索，每次向模型返回 flat top-50；
- Compiler-only 只移除检索工具，检索预算为 0，其余字段保持相同。

Graph→LeanSearch 的配置在运行前冻结；compiler-only 也在产生任何该组 benchmark 记录前独立冻结。配置哈希分别为：

- Graph：`d0a9db84...0811fe`
- LeanSearch：`065bc053...27937`
- Compiler-only：`9c78b539...049c8f`

## 配对差异与不确定性

| 比较（前者减后者） | 正确率差 | 前者独解 / 后者独解 | 10k 配对 bootstrap 95% CI | exact McNemar p |
|---|---:|---:|---:|---:|
| Graph − LeanSearch | +6.67 pp | 3 / 1 | [−6.67, 20.00] pp | 0.6250 |
| Graph − Compiler-only | +13.33 pp | 5 / 1 | [0.00, 30.00] pp | 0.21875 |
| LeanSearch − Compiler-only | +6.67 pp | 3 / 1 | [−6.67, 20.00] pp | 0.6250 |

各系统独立 Wilson 95% 区间：Graph 36.14%–69.77%，LeanSearch 30.23%–63.86%，Compiler-only 24.59%–57.68%。区间较宽，反映 Basic30 对小幅差异的统计分辨率有限。

配对题目：

- Graph 独解于 LeanSearch：PB-Basic-010、016、023；LeanSearch 独解 PB-Basic-019。
- Graph 独解于 compiler-only：PB-Basic-013、015、016、020、023；compiler-only 独解 PB-Basic-019。
- LeanSearch 独解于 compiler-only：PB-Basic-013、015、020；compiler-only 独解 PB-Basic-010。

## 机制观察

1. 检索提高了最终覆盖，但不是所有成功题的必要条件。Compiler-only 仍解出 12 题，并且解出了 LeanSearch 失败的 PB-Basic-010。相反，013、015、020 是 LeanSearch 相对 compiler-only 的明确新增成功。

2. Compiler-only 的早期 solve@8 最高，但最终 solve@32 最低。一个直接机制是：无检索时模型的工具调用几乎都可用于编译；它进行了 688 次真实编译，而 Graph 和 LeanSearch 分别为 507、549 次。检索组会用部分模型轮次获取前提信息，早期编译机会更少，但 Graph 最终将信息转化为更高覆盖。

3. 检索既可能缩短也可能扰动证明轨迹。例如 PB-Basic-017 中 LeanSearch 用 10 次编译成功，而 compiler-only 用 29 次；PB-Basic-024 则相反，compiler-only 仅用 7 次编译，LeanSearch 用 14 次。不能把检索调用次数本身视为单调收益。

4. Compiler-only 更便宜主要因为没有 top-50 检索结果进入上下文，而不是因为模型调用更少。它的模型调用反而最多（715），但参考费用最低（$44.291）。

5. failure-memory 仍未完全消除重复失败。失败编译中的重复错误比例为 Graph 25.66%、LeanSearch 23.55%、Compiler-only 32.99%；无检索组的重复失败最高。

## 可支持的 claim

本实验支持的保守表述是：在该冻结的单次 Basic30 A2 运行中，加入检索与更高的最终正确率相关；Graph Search 的观测净收益大于标准 LeanSearch，同时 compiler-only 在小模型调用预算下更快地产生一部分成功。

本实验不支持以下强表述：Graph 在总体上显著优于 LeanSearch；任一检索系统稳定优于 compiler-only；或差异完全由检索质量而非随机轨迹造成。要形成论文级结论，需要在相同冻结协议下增加独立 seed/重复运行，并报告分层的配对汇总。

## 完整性与复核

- 三组均为 30 个唯一 Basic 题，0 个 infrastructure error，未加载 Advanced 题；
- Compiler-only 的记录中查询调用为 0，模型工具调用仅包含 `compile_lean`；
- Graph 16、LeanSearch 14、Compiler-only 12 条成功记录全部重新提交 Lean 内核；
- 所有复核均成功、完整、无 `sorry`、未被拒绝；
- Graph 原始 baseline 文件哈希在实验前后保持不变。

主要产物：

- `artifacts/imo_basic_gemini31pro_graph_top50_free_failure_memory32_noweb_20260808/`
- `artifacts/imo_basic_gemini31pro_leansearch_top50_free_failure_memory32_noweb_20260808/`
- `artifacts/imo_basic_gemini31pro_compiler_only_free_failure_memory32_noweb_20260808/`
- `artifacts/imo_basic_gemini31pro_failure_memory_graph_vs_leansearch_20260808/kernel_recheck_graph_vs_leansearch.json`
- `artifacts/imo_basic_gemini31pro_failure_memory_graph_vs_leansearch_20260808/kernel_recheck_graph_vs_compiler_only.json`
- `artifacts/imo_basic_gemini31pro_failure_memory_graph_vs_leansearch_20260808/preregistered_protocol.json`
- `artifacts/imo_basic_gemini31pro_failure_memory_graph_vs_leansearch_20260808/preregistered_compiler_only_protocol.json`
