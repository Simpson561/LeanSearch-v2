# Lean-IMO-Bench：Gemini 3.1 Pro HIGH 20-cell 完整评测

## 实验范围与审计结论

- 主矩阵为 2 个 Set × 2 个 Failure Memory 条件 × 5 个系统，共 20 个完整 cell；每个 cell 均覆盖对应 Set 的 30 题。
- 对此前 Lean-IMO 产物的核验结论：它们在各自冻结协议内有效，但与本轮 32 次 compiler + 最多 8 次独立 query、paper_raw/事后纠正的主协议不完全一致，因此未混入主表；20 个 cell 全部按本轮协议重新运行。
- 模型为 `gemini-3.1-pro-preview-customtools`，thinking level `HIGH`，max tokens 65,536，不启用 web search，temperature 不显式覆盖。
- 证明阶段最多 40 次模型调用、8 次 query action、32 次 compiler candidate；检索调用不占 pass@k。
- 每次 query action 生成 5 条 query，每条 top-50；Reasoning 为 2 branches、search/filter 50/50、output top-100、big loop 3，并使用最多 8 次自适应动态 query。
- Graph 为 dep-only，Qwen reranker + PPR z-score rank fusion，PPR 权重 0.005。
- 论文口径采用实时 Lean compiler success；纠正口径事后恢复不可变题面、排除证明逃逸并重新编译。
- Failure Memory 的处理变量为：重复阈值 2、最多 3 个失败状态摘要、精确失败证明阻断和状态级 query 去重；其余配置保持一致。

## Lean-IMO-Bench Basic

### 论文口径 pass@k

| Failure Memory | 系统 | pass@8 | pass@16 | pass@32 |
|---|---|---:|---:|---:|
| off | No Retrieval | 18/30 (60.0%) | 24/30 (80.0%) | 25/30 (83.3%) |
| off | LeanSearch v2 Standard | 19/30 (63.3%) | 23/30 (76.7%) | 25/30 (83.3%) |
| off | Graph Search Standard | 23/30 (76.7%) | 25/30 (83.3%) | 26/30 (86.7%) |
| off | LeanSearch v2 Reasoning | 18/30 (60.0%) | 19/30 (63.3%) | 25/30 (83.3%) |
| off | Graph Search Reasoning | 16/30 (53.3%) | 20/30 (66.7%) | 21/30 (70.0%) |
| on | No Retrieval | 16/30 (53.3%) | 22/30 (73.3%) | 26/30 (86.7%) |
| on | LeanSearch v2 Standard | 22/30 (73.3%) | 25/30 (83.3%) | 25/30 (83.3%) |
| on | Graph Search Standard | 22/30 (73.3%) | 25/30 (83.3%) | 28/30 (93.3%) |
| on | LeanSearch v2 Reasoning | 14/30 (46.7%) | 18/30 (60.0%) | 24/30 (80.0%) |
| on | Graph Search Reasoning | 18/30 (60.0%) | 22/30 (73.3%) | 23/30 (76.7%) |

### 纠正口径 pass@k

| Failure Memory | 系统 | pass@8 | pass@16 | pass@32 |
|---|---|---:|---:|---:|
| off | No Retrieval | 9/30 (30.0%) | 12/30 (40.0%) | 12/30 (40.0%) |
| off | LeanSearch v2 Standard | 8/30 (26.7%) | 10/30 (33.3%) | 11/30 (36.7%) |
| off | Graph Search Standard | 10/30 (33.3%) | 11/30 (36.7%) | 12/30 (40.0%) |
| off | LeanSearch v2 Reasoning | 9/30 (30.0%) | 10/30 (33.3%) | 12/30 (40.0%) |
| off | Graph Search Reasoning | 8/30 (26.7%) | 10/30 (33.3%) | 11/30 (36.7%) |
| on | No Retrieval | 9/30 (30.0%) | 12/30 (40.0%) | 15/30 (50.0%) |
| on | LeanSearch v2 Standard | 11/30 (36.7%) | 12/30 (40.0%) | 12/30 (40.0%) |
| on | Graph Search Standard | 10/30 (33.3%) | 13/30 (43.3%) | 13/30 (43.3%) |
| on | LeanSearch v2 Reasoning | 8/30 (26.7%) | 9/30 (30.0%) | 11/30 (36.7%) |
| on | Graph Search Reasoning | 11/30 (36.7%) | 13/30 (43.3%) | 13/30 (43.3%) |

### Graph − LeanSearch 同题差（Memory off，论文口径）

| 模式 | pass@8 | pass@16 | pass@32 |
|---|---:|---:|---:|
| Standard | +4（共同 18，Graph-only 5，LeanSearch-only 1） | +2（共同 22，Graph-only 3，LeanSearch-only 1） | +1（共同 24，Graph-only 2，LeanSearch-only 1） |
| Reasoning | -2（共同 15，Graph-only 1，LeanSearch-only 3） | +1（共同 17，Graph-only 3，LeanSearch-only 2） | -4（共同 19，Graph-only 2，LeanSearch-only 6） |

### Graph − LeanSearch 同题差（Memory off，纠正口径）

| 模式 | pass@8 | pass@16 | pass@32 |
|---|---:|---:|---:|
| Standard | +2（共同 7，Graph-only 3，LeanSearch-only 1） | +1（共同 8，Graph-only 3，LeanSearch-only 2） | +1（共同 9，Graph-only 3，LeanSearch-only 2） |
| Reasoning | -1（共同 7，Graph-only 1，LeanSearch-only 2） | +0（共同 8，Graph-only 2，LeanSearch-only 2） | -1（共同 9，Graph-only 2，LeanSearch-only 3） |

### Graph − LeanSearch 同题差（Memory on，论文口径）

| 模式 | pass@8 | pass@16 | pass@32 |
|---|---:|---:|---:|
| Standard | +0（共同 16，Graph-only 6，LeanSearch-only 6） | +0（共同 22，Graph-only 3，LeanSearch-only 3） | +3（共同 23，Graph-only 5，LeanSearch-only 2） |
| Reasoning | +4（共同 12，Graph-only 6，LeanSearch-only 2） | +4（共同 17，Graph-only 5，LeanSearch-only 1） | -1（共同 21，Graph-only 2，LeanSearch-only 3） |

### Graph − LeanSearch 同题差（Memory on，纠正口径）

| 模式 | pass@8 | pass@16 | pass@32 |
|---|---:|---:|---:|
| Standard | -1（共同 7，Graph-only 3，LeanSearch-only 4） | +1（共同 10，Graph-only 3，LeanSearch-only 2） | +1（共同 10，Graph-only 3，LeanSearch-only 2） |
| Reasoning | +3（共同 7，Graph-only 4，LeanSearch-only 1） | +4（共同 9，Graph-only 4，LeanSearch-only 0） | +2（共同 10，Graph-only 3，LeanSearch-only 1） |

### Failure Memory − no Memory 同题差（论文口径）

| 系统 | pass@8 | pass@16 | pass@32 |
|---|---:|---:|---:|
| No Retrieval | -2（共同 14，Memory-only 2，No-memory-only 4） | -2（共同 20，Memory-only 2，No-memory-only 4） | +1（共同 24，Memory-only 2，No-memory-only 1） |
| LeanSearch v2 Standard | +3（共同 17，Memory-only 5，No-memory-only 2） | +2（共同 21，Memory-only 4，No-memory-only 2） | +0（共同 22，Memory-only 3，No-memory-only 3） |
| Graph Search Standard | -1（共同 16，Memory-only 6，No-memory-only 7） | +0（共同 21，Memory-only 4，No-memory-only 4） | +2（共同 24，Memory-only 4，No-memory-only 2） |
| LeanSearch v2 Reasoning | -4（共同 13，Memory-only 1，No-memory-only 5） | -1（共同 16，Memory-only 2，No-memory-only 3） | -1（共同 23，Memory-only 1，No-memory-only 2） |
| Graph Search Reasoning | +2（共同 15，Memory-only 3，No-memory-only 1） | +2（共同 20，Memory-only 2，No-memory-only 0） | +2（共同 20，Memory-only 3，No-memory-only 1） |

### Failure Memory − no Memory 同题差（纠正口径）

| 系统 | pass@8 | pass@16 | pass@32 |
|---|---:|---:|---:|
| No Retrieval | +0（共同 6，Memory-only 3，No-memory-only 3） | +0（共同 10，Memory-only 2，No-memory-only 2） | +3（共同 12，Memory-only 3，No-memory-only 0） |
| LeanSearch v2 Standard | +3（共同 7，Memory-only 4，No-memory-only 1） | +2（共同 8，Memory-only 4，No-memory-only 2） | +1（共同 8，Memory-only 4，No-memory-only 3） |
| Graph Search Standard | +0（共同 7，Memory-only 3，No-memory-only 3） | +2（共同 10，Memory-only 3，No-memory-only 1） | +1（共同 11，Memory-only 2，No-memory-only 1） |
| LeanSearch v2 Reasoning | -1（共同 6，Memory-only 2，No-memory-only 3） | -1（共同 7，Memory-only 2，No-memory-only 3） | -1（共同 9，Memory-only 2，No-memory-only 3） |
| Graph Search Reasoning | +3（共同 8，Memory-only 3，No-memory-only 0） | +3（共同 10，Memory-only 3，No-memory-only 0） | +2（共同 10，Memory-only 3，No-memory-only 1） |

### API cost@32（组内以 No Retrieval 归一化）

归一化分母为同一 Set、同一 Failure Memory 条件下的 No Retrieval cost@32；成本仅报告 pass@32。

| Failure Memory | 系统 | cost@32 | 组内归一化 | 相对 No Retrieval 增量 |
|---|---|---:|---:|---:|
| off | No Retrieval | $70.2520 | 1.00× | $0.0000 |
| off | LeanSearch v2 Standard | $107.9541 | 1.54× | $37.7022 |
| off | Graph Search Standard | $104.6765 | 1.49× | $34.4245 |
| off | LeanSearch v2 Reasoning | $243.1337 | 3.46× | $172.8817 |
| off | Graph Search Reasoning | $235.5348 | 3.35× | $165.2828 |
| on | No Retrieval | $90.5300 | 1.00× | $0.0000 |
| on | LeanSearch v2 Standard | $124.2402 | 1.37× | $33.7103 |
| on | Graph Search Standard | $108.4777 | 1.20× | $17.9477 |
| on | LeanSearch v2 Reasoning | $254.1921 | 2.81× | $163.6621 |
| on | Graph Search Reasoning | $241.1019 | 2.66× | $150.5719 |

### Failure Memory 机制计数

| 系统 | failure-state | 重复状态 | dead-end 提示 | 阻止重复候选 | 抑制重复 query |
|---|---:|---:|---:|---:|---:|
| No Retrieval | 261 | 8 | 8 | 115 | 0 |
| LeanSearch v2 Standard | 259 | 15 | 15 | 17 | 0 |
| Graph Search Standard | 227 | 11 | 11 | 23 | 0 |
| LeanSearch v2 Reasoning | 396 | 25 | 25 | 4 | 0 |
| Graph Search Reasoning | 351 | 10 | 10 | 1 | 0 |

- Memory off：正常选中轨迹 $761.5511；异常/重试/未选轨迹 $5.5223；参考总成本 $767.0734。
- Memory off：论文口径成功记录复编译 122 条；纠正有效 58 条；意外复编译失败 0 条。
- Memory on：正常选中轨迹 $818.5419；异常/重试/未选轨迹 $0.0000；参考总成本 $818.5419。
- Memory on：论文口径成功记录复编译 126 条；纠正有效 64 条；意外复编译失败 0 条。

## Lean-IMO-Bench Advanced

### 论文口径 pass@k

| Failure Memory | 系统 | pass@8 | pass@16 | pass@32 |
|---|---|---:|---:|---:|
| off | No Retrieval | 13/30 (43.3%) | 16/30 (53.3%) | 18/30 (60.0%) |
| off | LeanSearch v2 Standard | 17/30 (56.7%) | 20/30 (66.7%) | 21/30 (70.0%) |
| off | Graph Search Standard | 19/30 (63.3%) | 21/30 (70.0%) | 24/30 (80.0%) |
| off | LeanSearch v2 Reasoning | 17/30 (56.7%) | 20/30 (66.7%) | 22/30 (73.3%) |
| off | Graph Search Reasoning | 14/30 (46.7%) | 18/30 (60.0%) | 21/30 (70.0%) |
| on | No Retrieval | 17/30 (56.7%) | 21/30 (70.0%) | 22/30 (73.3%) |
| on | LeanSearch v2 Standard | 20/30 (66.7%) | 23/30 (76.7%) | 25/30 (83.3%) |
| on | Graph Search Standard | 12/30 (40.0%) | 20/30 (66.7%) | 24/30 (80.0%) |
| on | LeanSearch v2 Reasoning | 17/30 (56.7%) | 22/30 (73.3%) | 22/30 (73.3%) |
| on | Graph Search Reasoning | 18/30 (60.0%) | 22/30 (73.3%) | 25/30 (83.3%) |

### 纠正口径 pass@k

| Failure Memory | 系统 | pass@8 | pass@16 | pass@32 |
|---|---|---:|---:|---:|
| off | No Retrieval | 1/30 (3.3%) | 2/30 (6.7%) | 3/30 (10.0%) |
| off | LeanSearch v2 Standard | 3/30 (10.0%) | 3/30 (10.0%) | 3/30 (10.0%) |
| off | Graph Search Standard | 2/30 (6.7%) | 4/30 (13.3%) | 4/30 (13.3%) |
| off | LeanSearch v2 Reasoning | 5/30 (16.7%) | 7/30 (23.3%) | 7/30 (23.3%) |
| off | Graph Search Reasoning | 4/30 (13.3%) | 7/30 (23.3%) | 8/30 (26.7%) |
| on | No Retrieval | 3/30 (10.0%) | 5/30 (16.7%) | 6/30 (20.0%) |
| on | LeanSearch v2 Standard | 4/30 (13.3%) | 5/30 (16.7%) | 5/30 (16.7%) |
| on | Graph Search Standard | 3/30 (10.0%) | 4/30 (13.3%) | 5/30 (16.7%) |
| on | LeanSearch v2 Reasoning | 3/30 (10.0%) | 5/30 (16.7%) | 5/30 (16.7%) |
| on | Graph Search Reasoning | 2/30 (6.7%) | 3/30 (10.0%) | 5/30 (16.7%) |

### Graph − LeanSearch 同题差（Memory off，论文口径）

| 模式 | pass@8 | pass@16 | pass@32 |
|---|---:|---:|---:|
| Standard | +2（共同 15，Graph-only 4，LeanSearch-only 2） | +1（共同 20，Graph-only 1，LeanSearch-only 0） | +3（共同 21，Graph-only 3，LeanSearch-only 0） |
| Reasoning | -3（共同 11，Graph-only 3，LeanSearch-only 6） | -2（共同 15，Graph-only 3，LeanSearch-only 5） | -1（共同 17，Graph-only 4，LeanSearch-only 5） |

### Graph − LeanSearch 同题差（Memory off，纠正口径）

| 模式 | pass@8 | pass@16 | pass@32 |
|---|---:|---:|---:|
| Standard | -1（共同 1，Graph-only 1，LeanSearch-only 2） | +1（共同 3，Graph-only 1，LeanSearch-only 0） | +1（共同 3，Graph-only 1，LeanSearch-only 0） |
| Reasoning | -1（共同 2，Graph-only 2，LeanSearch-only 3） | +0（共同 6，Graph-only 1，LeanSearch-only 1） | +1（共同 6，Graph-only 2，LeanSearch-only 1） |

### Graph − LeanSearch 同题差（Memory on，论文口径）

| 模式 | pass@8 | pass@16 | pass@32 |
|---|---:|---:|---:|
| Standard | -8（共同 11，Graph-only 1，LeanSearch-only 9） | -3（共同 17，Graph-only 3，LeanSearch-only 6） | -1（共同 23，Graph-only 1，LeanSearch-only 2） |
| Reasoning | +1（共同 9，Graph-only 9，LeanSearch-only 8） | +0（共同 16，Graph-only 6，LeanSearch-only 6） | +3（共同 19，Graph-only 6，LeanSearch-only 3） |

### Graph − LeanSearch 同题差（Memory on，纠正口径）

| 模式 | pass@8 | pass@16 | pass@32 |
|---|---:|---:|---:|
| Standard | -1（共同 3，Graph-only 0，LeanSearch-only 1） | -1（共同 3，Graph-only 1，LeanSearch-only 2） | +0（共同 3，Graph-only 2，LeanSearch-only 2） |
| Reasoning | -1（共同 0，Graph-only 2，LeanSearch-only 3） | -2（共同 2，Graph-only 1，LeanSearch-only 3） | +0（共同 3，Graph-only 2，LeanSearch-only 2） |

### Failure Memory − no Memory 同题差（论文口径）

| 系统 | pass@8 | pass@16 | pass@32 |
|---|---:|---:|---:|
| No Retrieval | +4（共同 10，Memory-only 7，No-memory-only 3） | +5（共同 14，Memory-only 7，No-memory-only 2） | +4（共同 17，Memory-only 5，No-memory-only 1） |
| LeanSearch v2 Standard | +3（共同 14，Memory-only 6，No-memory-only 3） | +3（共同 19，Memory-only 4，No-memory-only 1） | +4（共同 19，Memory-only 6，No-memory-only 2） |
| Graph Search Standard | -7（共同 10，Memory-only 2，No-memory-only 9） | -1（共同 18，Memory-only 2，No-memory-only 3） | +0（共同 22，Memory-only 2，No-memory-only 2） |
| LeanSearch v2 Reasoning | +0（共同 10，Memory-only 7，No-memory-only 7） | +2（共同 17，Memory-only 5，No-memory-only 3） | +0（共同 19，Memory-only 3，No-memory-only 3） |
| Graph Search Reasoning | +4（共同 10，Memory-only 8，No-memory-only 4） | +4（共同 16，Memory-only 6，No-memory-only 2） | +4（共同 20，Memory-only 5，No-memory-only 1） |

### Failure Memory − no Memory 同题差（纠正口径）

| 系统 | pass@8 | pass@16 | pass@32 |
|---|---:|---:|---:|
| No Retrieval | +2（共同 1，Memory-only 2，No-memory-only 0） | +3（共同 2，Memory-only 3，No-memory-only 0） | +3（共同 2，Memory-only 4，No-memory-only 1） |
| LeanSearch v2 Standard | +1（共同 2，Memory-only 2，No-memory-only 1） | +2（共同 3，Memory-only 2，No-memory-only 0） | +2（共同 3，Memory-only 2，No-memory-only 0） |
| Graph Search Standard | +1（共同 1，Memory-only 2，No-memory-only 1） | +0（共同 2，Memory-only 2，No-memory-only 2） | +1（共同 2，Memory-only 3，No-memory-only 2） |
| LeanSearch v2 Reasoning | -2（共同 2，Memory-only 1，No-memory-only 3） | -2（共同 5，Memory-only 0，No-memory-only 2） | -2（共同 5，Memory-only 0，No-memory-only 2） |
| Graph Search Reasoning | -2（共同 1，Memory-only 1，No-memory-only 3） | -4（共同 3，Memory-only 0，No-memory-only 4） | -3（共同 5，Memory-only 0，No-memory-only 3） |

### API cost@32（组内以 No Retrieval 归一化）

归一化分母为同一 Set、同一 Failure Memory 条件下的 No Retrieval cost@32；成本仅报告 pass@32。

| Failure Memory | 系统 | cost@32 | 组内归一化 | 相对 No Retrieval 增量 |
|---|---|---:|---:|---:|
| off | No Retrieval | $91.1619 | 1.00× | $0.0000 |
| off | LeanSearch v2 Standard | $112.8963 | 1.24× | $21.7344 |
| off | Graph Search Standard | $102.8575 | 1.13× | $11.6956 |
| off | LeanSearch v2 Reasoning | $261.9145 | 2.87× | $170.7527 |
| off | Graph Search Reasoning | $273.1946 | 3.00× | $182.0328 |
| on | No Retrieval | $78.6043 | 1.00× | $0.0000 |
| on | LeanSearch v2 Standard | $95.4352 | 1.21× | $16.8308 |
| on | Graph Search Standard | $127.7258 | 1.62× | $49.1215 |
| on | LeanSearch v2 Reasoning | $257.9750 | 3.28× | $179.3707 |
| on | Graph Search Reasoning | $250.1687 | 3.18× | $171.5644 |

### Failure Memory 机制计数

| 系统 | failure-state | 重复状态 | dead-end 提示 | 阻止重复候选 | 抑制重复 query |
|---|---:|---:|---:|---:|---:|
| No Retrieval | 229 | 11 | 11 | 223 | 0 |
| LeanSearch v2 Standard | 231 | 10 | 10 | 73 | 0 |
| Graph Search Standard | 331 | 22 | 22 | 116 | 0 |
| LeanSearch v2 Reasoning | 343 | 33 | 33 | 43 | 0 |
| Graph Search Reasoning | 311 | 22 | 22 | 6 | 0 |

- Memory off：正常选中轨迹 $842.0248；异常/重试/未选轨迹 $5.6569；参考总成本 $847.6817。
- Memory off：论文口径成功记录复编译 106 条；纠正有效 25 条；意外复编译失败 0 条。
- Memory on：正常选中轨迹 $809.9091；异常/重试/未选轨迹 $0.0000；参考总成本 $809.9091。
- Memory on：论文口径成功记录复编译 118 条；纠正有效 26 条；意外复编译失败 0 条。

## 可复现产物

每个 Set/Memory 根目录均保存配置清单、逐题轨迹、API 事件账本、最终分析、独立 Lean 重编译审计，以及逐题/逐轮成本 CSV 和 JSON。
