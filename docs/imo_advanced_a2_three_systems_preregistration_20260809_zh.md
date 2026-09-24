# IMO-LeanProofBench Advanced30：A2 三系统预注册

日期：2026-08-09

## 研究问题

在不根据 Advanced test set 调参的条件下，比较冻结 A2 failure-memory 协议中的 Graph Search、LeanSearch 和 compiler-only。

## 冻结协议

- 数据仅为 Advanced30：PB-Advanced-001 至 PB-Advanced-030。
- Gemini 3.1 Pro custom tools，thinking HIGH，`max_tokens=65536`，temperature 不显式设置，Google Search 关闭。
- 单轨迹 A2 failure memory；每题最多 32 模型调用和 32 次真实编译。
- Graph/LeanSearch 每题最多 8 次检索，向模型返回 flat top-50；compiler-only 不提供检索工具且查询预算为 0。
- Graph 使用当前 `qwen_ppr_zscore` rank fusion；LeanSearch 使用同一服务的 standard 模式。
- 并行度 3，base seed `20260807`，相同 Lean/Mathlib 环境。
- 不修改 prompt、模型、图、reranker、检索深度、失败记忆或工具预算。
- 不因中途结果提前停止或更改配置。

运行前配置文件 SHA-256：

- Graph：`2f4c54546dfd4c05737f4a2466671cdbd6446522f9595a896c37a0fdf5069e99`
- LeanSearch：`397f4d5379d835da16594a13676b33e1467df628999fb58fa6481fbf68834270`
- Compiler-only：`68fb7b6e316546d5ec74ece0bcf996e69c54ab3606c3bb657adc1f485d9627ef`

三份 Advanced 配置分别与对应 Basic A2 配置逐字段审计；移除 subset、arm 和输出目录后完全相同。Compiler-only 另按定义保持查询预算 0、系统为 `compiler_only`。

## 指标

- 内核验证 solved/30；
- solve@8、solve@16、solve@32（按模型调用）；
- 模型、编译、查询调用量与参考 API 费用；
- 三系统配对独解题和共享成功题；
- Basic→Advanced 的系统内变化仅作描述性观察；
- 所有成功证明独立 Lean kernel 复检，拒绝 `sorry`、`admit` 和未授权公理。

由于每个系统只有一个随机轨迹且 n=30，系统排序必须同时报告配对 bootstrap 区间和 exact McNemar；不把非显著差异写成总体优势。
