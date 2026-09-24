# Advanced A2 可选检索与预算解耦预注册修订

状态：权威预注册。修订发生在两组新 benchmark 均为 0 条记录时。

## 修订原因

原预注册把 `A2-current` 误写为首轮强制 Search。对历史 Advanced Graph A2 的事件审计表明：30 题中 21 题首轮检索，9 题首轮直接编译。原 A2 system prompt 只要求在声明名或签名不确定时使用 Search，`tool_choice=required` 只要求调用某个工具，并不强制 Search。因此 forced-first 是人为干预，不是 current 协议，已从主比较中移除。

## 阶段一权威比较

### A2-current

- 原始 A2 prompt 与单轨迹 failure memory；首轮由 Gemini 在 `compile_lean` 和 `search_mathlib` 之间自由选择。
- `initial_search_policy=legacy`，不追加首轮策略提示，不限制首轮工具。
- 32 次总模型调用、32 次正式编译、8 次真实后端查询。
- 配置：`configs/imo_advanced_gemini31pro_graph_a2_current_legacy32_noweb_20260810.yaml`。
- 配置文件 SHA-256：`c560d05b34432f9aa4f5bc0da7eb9d54b0377efe2b8375a795aa84dd9366d556`；Protocol hash：`9ef7356a38c7ab69bc6d260d5a8dea4ebe1e9af180245ffe2dbf8d9aae8a553e`。

### A2-optional-search

- 与 current 完全相同，但追加 gap-only 引导：已有合理路线时优先提交并编译实质证明；只在明确识别出 declaration、definition 或 bridge lemma 缺口时调用 Search。
- `initial_search_policy=optional_gap_only`；不限制首轮工具。
- 32 次总模型调用、32 次正式编译、8 次真实后端查询。
- 配置：`configs/imo_advanced_gemini31pro_graph_a2_optional_search32_noweb_20260810.yaml`。
- 配置文件 SHA-256：`87338c03a4ae7d2c6ab01b9942b91d3288079aeeeba4acd56189942f22265f02`；Protocol hash：`75dc8218e88dc6468104306ed3b7ef00e17744de2677ec878ed4ff14134fbab7`。

两组将同期完整重跑，历史 current 轨迹只作机制参照，不替代同期对照。唯一行为变量是 gap-only prompt；arm、output directory 和 prompt-template 名称只是记录标签。

## 保持不变

- IMO-LeanProofBench Advanced 30，数据 SHA-256 `6650004fac2fc246692508a27a0fd35d3bd22c74d3a24d369210d97b70a0dfa7`。
- Gemini 3.1 Pro custom-tools，thinking `HIGH`，`max_tokens=65536`，temperature 不显式设置，`top_p=1.0`，Web Search 关闭。
- 当前 `compile_lean`；Graph Search flat top-50、semantic seed 50、dependency-only expansion 200、internal top-100、`qwen_ppr_zscore`。
- A2 `free_failure_memory`：单轨迹、重复状态阈值 2、最多 3 个状态摘要、同状态查询去重、相同稳定失败证明阻断。
- base seed `20260807`，并行度 3；无 blueprint、多路线、Web Search、新边或新图结构。
- 成功候选全部进行独立 Lean kernel 复检。

## 指标定义

沿用被作废预注册中已经在看结果前冻结的定义：模型轮次是 `type=model` 的 1-based 序号；实质证明为以 `by` 开头、至少 4 个非空行且至少 256 字符；solve@8/16/32 按首个成功编译所在模型轮次；查询前后路线变化用最近的查询前实质证明和下一查询前首个查询后实质证明，经冻结的 `classify_proof_edit` 分类，`substantial_revision/full_rewrite` 为变化，`local_patch` 为未变化。报告所有不可判定案例。

报告 solved、solve@8/16/32、独有成功、首次查询轮次、首次实质证明轮次、查询前后路线变化、模型/编译/真实后端查询调用、token 与参考费用，并给出 exact McNemar 和 10,000 次题级 paired bootstrap 95% CI。

## 阶段二与验收

阶段二仍严格等待阶段一完成与复检后才实现和冻结：`optional-separate` 为 32 次 proof/repair 模型调用、32 次编译、8 次查询、40 次总模型调用；`optional-40` 为相同 40 次总调用但无独立 proof/repair 保留额度。两组同时采用索引化检索上下文，当前 top-50 全量、历史只保留 query/采用声明/失败声明，完整结果可按编号重看。

验收规则不变：阶段一 optional-search 保留历史 compiler-only 独有题 `PB-Advanced-013`、`PB-Advanced-017` 的严格多数（即两题均解决），或阶段二 optional-separate 比 optional-40 至少多解 1 题。始终单列 `PB-Advanced-001`。
