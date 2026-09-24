# Advanced A2 查询/证明预算解耦 Stage 2 冻结

状态：在两组 Stage 2 均为 0 条 benchmark 记录时冻结。Stage 1 已完成、独立
kernel 复检与有效性审计均为 PASS。

## 进入 Stage 2 的依据

Stage 1 的 `A2-optional-search` 为 6/30，`A2-current` 为 7/30。gap-only
prompt 没有降低总查询或提高正确率，但保留了 `PB-Advanced-001`，并同时解决
预注册关注的 `PB-Advanced-013`、`PB-Advanced-017`。因此按权威预注册继续
测试预算解耦；Stage 1 结果不因进入 Stage 2 而作废。

## 两组与唯一变量

### A2-optional-separate

- 40 次总模型调用；
- 最多 32 次 proof/repair 模型调用；
- 最多 32 次正式编译；
- 最多 8 次真实后端查询；
- 有效的纯检索或历史结果回看模型调用不消耗 proof/repair 额度，但消耗总模型
  调用、token 和费用。

配置：
`configs/imo_advanced_gemini31pro_graph_a2_optional_separate40_noweb_20260810.yaml`。

### A2-optional-40

- 同样 40 次总模型调用、32 次编译、8 次真实后端查询；
- 不设置独立 proof/repair 调用上限；
- 其余实现与 `optional-separate` 完全相同。

配置：
`configs/imo_advanced_gemini31pro_graph_a2_optional_40_noweb_20260810.yaml`。

去除 arm、output directory、prompt-template 记录标签及
`max_proof_model_calls_per_attempt` 后，两份配置逐结构相同。唯一行为变量是
32 次 proof/repair 保留额度。

## proof/repair 调用的冻结定义

每次 provider completion 都消耗总模型调用。仅当一次 completion：

1. 至少包含一个工具调用；
2. 所有工具调用都是 `search_mathlib` 或 `view_search_results`；
3. 所有参数均合法；对于回看，`result_id` 已存在且编号在该结果范围内；

才分类为 `retrieval_only`，不消耗 proof/repair 额度。包含 `compile_lean`、混合
调用、未知工具、无工具响应、非法 JSON、空查询、未知 result ID 或非法编号的
completion 均分类为 `proof_repair`。每个模型 completion 至多计一次
proof/repair；编译工具调用仍另受 32 次正式编译预算约束。

## 索引化历史检索上下文

- 每次 `search_mathlib` 的当前响应仍完整显示 flat top-50；每条声明标号
  `1..50`，响应获得顺序 ID `R1`, `R2`, ...。
- 完整、编号后的模型可见卡片保存在 trajectory 的
  `indexed_search_result_stored` 事件中；后端 query 事件仍保留原始完整结果。
- 最新一次 Search 保持完整；更旧的 Search 工具消息只保留：原 query、
  `result_id`、实际在已提交 proof 中精确出现的声明，以及在失败 proof/诊断中
  精确出现的声明。旧消息不再保留完整结果或全部 50 个声明名。
- `view_search_results(result_id, numbers)` 可重新显示所选旧卡片；它不发起后端
  检索、不消耗 8 次查询额度，但该 provider completion 仍消耗总模型调用与费用。
- 声明匹配使用 Lean 标识符边界，避免短名称的子串误判。

## 保持不变

Gemini 3.1 Pro custom-tools、thinking `HIGH`、64k 输出上限、temperature 不显式
设置、Web Search 关闭；A2 单轨迹 failure memory；当前 `compile_lean`；Graph
Search flat top-50、semantic seed 50、dependency-only expansion 200、internal
top-100、`qwen_ppr_zscore`；Advanced 30；base seed `20260807`；并行度 3；
无 blueprint、多路线、graph_expand 调用或新图结构。

## 指标与验收

报告每组 solved、准确率、按总模型轮次的 solve@8/16/32/40、Stage 2 按
proof/repair 轮次的 solve@8/16/32、独有成功、首次查询、首次实质证明、查询前后
路线变化、总模型/proof模型/编译/后端查询/回看调用、token 和参考费用。比较
`optional-separate` 与 Stage 1 `optional-search`，并以
`optional-separate` 对相同总预算 `optional-40` 作为主要因果对照。始终单列
`PB-Advanced-001`，所有成功必须通过独立 Lean kernel 复检。

Stage 2 验收为：`optional-separate` 至少比 `optional-40` 多解 1 题。

## 冻结标识

- separate 配置 SHA-256：
  `72ef87fac3884737290d3d889e0a05a808dbc9a10b70e1e3ae75744b64dffa6b`
- separate protocol hash：
  `60a409252ce7786fc6b12ff968d98e3506e66ee999ad1174e66fbb164d5c37dc`
- equal-total 配置 SHA-256：
  `0fc53332f752614d071d366153bec226c2bda9a99be2a4ff9647e24a0ee9e428`
- equal-total protocol hash：
  `ce8fbf624ac747600b5747ea5a9c0718495456868456f47a777f2fd673e377ac`
- trajectory source SHA-256：
  `4b2905f486ede30da2bcc0d14e08ce2a76d5a729780f82e76cc810733f5b9e0d`
- schema source SHA-256：
  `d28b3c5720b5b50df6bcd4a1d1456af219f45105b59bb40fadb1f9c492988281`
- retrieval source SHA-256：
  `684fb5467575173dd4c4dc940445fd7da103a5d6e068881447c35bc512ba3af0`
- runner source SHA-256：
  `f3a0863e3131bb01a200ac7bdbe26eda63efb7fdbab5ccb7f556293a4ca13d24`
- analyzer source SHA-256：
  `7d171698eecf8240c0edf5b11fc5233babc0507fbd1949a085d7c0ed31241510`

冻结前定向测试：62 passed、10 subtests passed；两组输出目录均不存在，记录数为 0。
完整仓库测试为 479 passed、17 skipped、137 subtests passed、2 failed。两项失败均为
既有且不属于本实验改动：外部 Lean-IMO 测试集某条 informal text 含 `solution`
字样，以及旧 runtime 单测仍断言 `rank_fusion=none`，而本实验按目标冻结为
`qwen_ppr_zscore`。
