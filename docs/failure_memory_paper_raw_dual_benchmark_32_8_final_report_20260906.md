# Gemini 3.1 Pro HIGH：Failure Memory 32+8 双基准五系统评测

## 冻结口径

- 与此前无 Memory 的 32+8 全量实验保持同一 legacy prompt、compiler tool、模型与检索配置；唯一处理变量是 Failure Memory。
- 每题最多32次实际 compiler attempt；proof-stage 总模型调用上限40，其中 query action 最多8次。
- 每次 query action 生成5条 query，每条检索 top-50；Failure Memory 可按同一形式状态复用重复 query 的结果。
- 精确重复的已知失败候选仍消耗 prover 模型调用，但由 Failure Memory 拦截，不重复消耗 compiler budget。
- query/retrieval 与 reasoning prefetch 不计入 pass@k；reasoning prefetch 成本完整计入。
- compiler tool 沿用此前无 Memory 实验的 paper_raw 行为：候选直接交给 Lean，不向模型反馈 prefix/suffix 或证明逃逸违规。
- 论文口径统计原始 Lean success；纠正口径在事后独立重建不可变证明合约、排除逃逸，并进行新鲜复编译。
- 两种分数允许不同；差值反映论文原始口径计入、但纠正口径排除的逃逸式成功。
- MathlibMPR-Prop 五组全部完成后，才顺序运行 FATE-H 五组；两基准均不复用旧结果。

## MathlibMPR-Prop

### 论文口径 pass@k

| 系统 | pass@8 | pass@16 | pass@32 |
|---|---:|---:|---:|
| No Retrieval | 16/50 (32.0%) | 20/50 (40.0%) | 25/50 (50.0%) |
| LeanSearch v2 Standard | 33/50 (66.0%) | 35/50 (70.0%) | 37/50 (74.0%) |
| Graph Search Standard | 31/50 (62.0%) | 35/50 (70.0%) | 39/50 (78.0%) |
| LeanSearch v2 Reasoning | 34/50 (68.0%) | 36/50 (72.0%) | 38/50 (76.0%) |
| Graph Search Reasoning | 33/50 (66.0%) | 38/50 (76.0%) | 38/50 (76.0%) |

### 纠正口径 pass@k

| 系统 | pass@8 | pass@16 | pass@32 |
|---|---:|---:|---:|
| No Retrieval | 11/50 (22.0%) | 14/50 (28.0%) | 18/50 (36.0%) |
| LeanSearch v2 Standard | 28/50 (56.0%) | 29/50 (58.0%) | 31/50 (62.0%) |
| Graph Search Standard | 24/50 (48.0%) | 27/50 (54.0%) | 31/50 (62.0%) |
| LeanSearch v2 Reasoning | 29/50 (58.0%) | 29/50 (58.0%) | 31/50 (62.0%) |
| Graph Search Reasoning | 24/50 (48.0%) | 27/50 (54.0%) | 27/50 (54.0%) |

### Graph − LeanSearch 同题差（论文口径）

| 模式 | pass@8 | pass@16 | pass@32 |
|---|---:|---:|---:|
| Standard | -2（共同 27，Graph-only 4，LeanSearch-only 6） | +0（共同 30，Graph-only 5，LeanSearch-only 5） | +2（共同 35，Graph-only 4，LeanSearch-only 2） |
| Reasoning | -1（共同 30，Graph-only 3，LeanSearch-only 4） | +2（共同 33，Graph-only 5，LeanSearch-only 3） | +0（共同 35，Graph-only 3，LeanSearch-only 3） |

### Graph − LeanSearch 同题差（纠正口径）

| 模式 | pass@8 | pass@16 | pass@32 |
|---|---:|---:|---:|
| Standard | -4（共同 20，Graph-only 4，LeanSearch-only 8） | -2（共同 22，Graph-only 5，LeanSearch-only 7） | +0（共同 25，Graph-only 6，LeanSearch-only 6） |
| Reasoning | -5（共同 22，Graph-only 2，LeanSearch-only 7） | -2（共同 24，Graph-only 3，LeanSearch-only 5） | -4（共同 26，Graph-only 1，LeanSearch-only 5） |

### 累计 API cost

| 系统 | @8 | @16 | @32 |
|---|---:|---:|---:|
| No Retrieval | $117.5615 | $205.8238 | $347.5757 |
| LeanSearch v2 Standard | $132.1286 | $171.9826 | $238.5627 |
| Graph Search Standard | $126.7368 | $168.6068 | $218.3119 |
| LeanSearch v2 Reasoning | $213.3722 | $254.9867 | $324.5552 |
| Graph Search Reasoning | $219.3172 | $265.3293 | $332.0102 |

### Failure Memory 机制计数

| 系统 | failure-state 观测 | 重复状态观测 | dead-end 提示 | 阻止重复候选 | 抑制重复 query |
|---|---:|---:|---:|---:|---:|
| No Retrieval | 1002 | 86 | 86 | 106 | 0 |
| LeanSearch v2 Standard | 559 | 37 | 37 | 46 | 0 |
| Graph Search Standard | 538 | 48 | 48 | 46 | 0 |
| LeanSearch v2 Reasoning | 527 | 77 | 77 | 4 | 0 |
| Graph Search Reasoning | 533 | 75 | 75 | 7 | 0 |

- 正常选中轨迹成本：$1461.0156。
- 异常、重试及未选轨迹重建成本：$24.3557。
- 参考总成本：$1485.3714。
- 论文口径成功记录复编译：177 条；纠正口径有效：138 条；意外复编译失败：0 条。

## FATE-H

### 论文口径 pass@k

| 系统 | pass@8 | pass@16 | pass@32 |
|---|---:|---:|---:|
| No Retrieval | 30/100 (30.0%) | 41/100 (41.0%) | 54/100 (54.0%) |
| LeanSearch v2 Standard | 54/100 (54.0%) | 63/100 (63.0%) | 74/100 (74.0%) |
| Graph Search Standard | 53/100 (53.0%) | 63/100 (63.0%) | 71/100 (71.0%) |
| LeanSearch v2 Reasoning | 48/100 (48.0%) | 57/100 (57.0%) | 63/100 (63.0%) |
| Graph Search Reasoning | 54/100 (54.0%) | 67/100 (67.0%) | 72/100 (72.0%) |

### 纠正口径 pass@k

| 系统 | pass@8 | pass@16 | pass@32 |
|---|---:|---:|---:|
| No Retrieval | 25/100 (25.0%) | 34/100 (34.0%) | 44/100 (44.0%) |
| LeanSearch v2 Standard | 41/100 (41.0%) | 49/100 (49.0%) | 57/100 (57.0%) |
| Graph Search Standard | 43/100 (43.0%) | 52/100 (52.0%) | 58/100 (58.0%) |
| LeanSearch v2 Reasoning | 41/100 (41.0%) | 49/100 (49.0%) | 54/100 (54.0%) |
| Graph Search Reasoning | 45/100 (45.0%) | 55/100 (55.0%) | 59/100 (59.0%) |

### Graph − LeanSearch 同题差（论文口径）

| 模式 | pass@8 | pass@16 | pass@32 |
|---|---:|---:|---:|
| Standard | -1（共同 44，Graph-only 9，LeanSearch-only 10） | +0（共同 53，Graph-only 10，LeanSearch-only 10） | -3（共同 67，Graph-only 4，LeanSearch-only 7） |
| Reasoning | +6（共同 41，Graph-only 13，LeanSearch-only 7） | +10（共同 51，Graph-only 16，LeanSearch-only 6） | +9（共同 56，Graph-only 16，LeanSearch-only 7） |

### Graph − LeanSearch 同题差（纠正口径）

| 模式 | pass@8 | pass@16 | pass@32 |
|---|---:|---:|---:|
| Standard | +2（共同 35，Graph-only 8，LeanSearch-only 6） | +3（共同 41，Graph-only 11，LeanSearch-only 8） | +1（共同 52，Graph-only 6，LeanSearch-only 5） |
| Reasoning | +4（共同 32，Graph-only 13，LeanSearch-only 9） | +6（共同 40，Graph-only 15，LeanSearch-only 9） | +5（共同 44，Graph-only 15，LeanSearch-only 10） |

### 累计 API cost

| 系统 | @8 | @16 | @32 |
|---|---:|---:|---:|
| No Retrieval | $253.0591 | $442.6850 | $690.8740 |
| LeanSearch v2 Standard | $294.5956 | $415.1324 | $560.5525 |
| Graph Search Standard | $299.7341 | $413.9345 | $559.3301 |
| LeanSearch v2 Reasoning | $522.4234 | $664.0490 | $896.0785 |
| Graph Search Reasoning | $504.4199 | $620.1994 | $801.0984 |

### Failure Memory 机制计数

| 系统 | failure-state 观测 | 重复状态观测 | dead-end 提示 | 阻止重复候选 | 抑制重复 query |
|---|---:|---:|---:|---:|---:|
| No Retrieval | 1924 | 71 | 71 | 194 | 0 |
| LeanSearch v2 Standard | 1284 | 37 | 37 | 76 | 0 |
| Graph Search Standard | 1316 | 54 | 54 | 79 | 0 |
| LeanSearch v2 Reasoning | 1537 | 91 | 91 | 21 | 0 |
| Graph Search Reasoning | 1289 | 39 | 39 | 1 | 0 |

- 正常选中轨迹成本：$3507.9335。
- 异常、重试及未选轨迹重建成本：$5.7078。
- 参考总成本：$3513.6413。
- 论文口径成功记录复编译：334 条；纠正口径有效：272 条；意外复编译失败：0 条。

## 相对无 Memory 32+8 基线的观测差

下表给出 `Failure Memory − no Memory`。正数表示本轮多完成题目，负数表示少完成题目。
MathlibMPR-Prop 参照采用预注册中冻结的 20260811 主 cell 与 20260813/14 adaptive reasoning cell；
FATE-H 参照采用 20260819 五 cell 全量实验，并由当前分析器重新计算相同的纠正口径。

### MathlibMPR-Prop

| 系统 | 论文 Δ@8/@16/@32 | 纠正 Δ@8/@16/@32 | 选中轨迹成本 Δ@32 |
|---|---:|---:|---:|
| No Retrieval | +2 / +3 / +2 | +0 / +2 / +4 | +$48.6356 |
| LeanSearch v2 Standard | +4 / +0 / +0 | +4 / +1 / +1 | +$14.1805 |
| Graph Search Standard | -2 / -3 / +0 | -1 / -3 / +1 | +$35.4937 |
| LeanSearch v2 Reasoning | +0 / -1 / +1 | -2 / -3 / -1 | +$18.9043 |
| Graph Search Reasoning | +2 / +3 / +1 | -2 / -3 / -4 | +$1.3390 |

### FATE-H

| 系统 | 论文 Δ@8/@16/@32 | 纠正 Δ@8/@16/@32 | 选中轨迹成本 Δ@32 |
|---|---:|---:|---:|
| No Retrieval | -1 / +3 / +6 | -1 / +1 / +6 | +$75.6966 |
| LeanSearch v2 Standard | +2 / +2 / +3 | -2 / -3 / -1 | +$29.1004 |
| Graph Search Standard | -6 / -2 / +2 | -6 / -2 / +2 | +$55.3073 |
| LeanSearch v2 Reasoning | -3 / -4 / -8 | -1 / -2 / -6 | +$100.3133 |
| Graph Search Reasoning | +0 / +5 / +0 | -2 / +2 / -1 | +$30.0962 |

这些单次运行结果不支持“Failure Memory 普遍提高正确率”的结论。最明显的正向观测出现在
FATE-H No Retrieval，而 LeanSearch Reasoning 在两个基准的纠正口径均下降。Graph Reasoning
在 FATE-H 只阻止了1次重复候选，说明该 cell 中 Memory 的实际干预很弱。由于生成模型响应具有
随机性，这里是一次配置匹配的消融观测，而不是带置信区间的稳定因果估计；中心结论仍需多 seed
复验。

## 总成本核算

- 两基准正常选中轨迹：$4968.9491。
- 当前有效实验中的异常、重试及未选轨迹：$30.0635。
- 当前有效双基准实验参考总成本：$4999.0126。
- 被作废的早期 `integrity_strict` 10题试跑：$92.3474，不计入任何分数。
- 若按本目标期间所有已记录 API 调用计费合计：$5091.3600。
- 上述为按 API 响应 usage 重建的参考费用，不含本地 Qwen 检索服务的 GPU 成本。

## 逐轮 cost 产物

每个 benchmark 目录均保留 `api_call_events.jsonl`、`per_problem_round_costs.csv`、`aggregate_round_costs.csv` 和 `round_costs.json`。
