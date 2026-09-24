# Lean-IMO-Bench 20-cell 范围修正记录

记录日期：2026-09-06；在任何本轮 no-Failure-Memory 付费调用之前冻结。

## 用户澄清

完整实验应为：2 个 set × 2 个 Failure Memory 条件 × 5 个系统，共 20 个 cell，而不是只测试启用 Failure Memory 的 10 个 cell。

五个系统为 No Retrieval、LeanSearch Standard、Graph Standard、LeanSearch Reasoning Adaptive、Graph Reasoning Adaptive。两个 Memory 条件除 Failure Memory treatment bit 外，模型、prompt、compiler、检索、reasoning、32+8 预算与评分均相同。

## 修正时的状态

- w/ Failure Memory 已按原冻结协议运行；用户澄清时位于 Basic / No Retrieval，恰有 15 条正常完整轨迹，其他 w/ Memory cell 尚未开始。
- 不取消、不重启这些在途轨迹。
- w/o Failure Memory 在本记录后从 Basic / No Retrieval 开始，完成 Basic 五组后顺序进入 Advanced 五组。
- 两个 treatment 可同时运行，以缩短实验时间并减少云模型的时间漂移；两者外层并行度均为 8。检索由同一对经字节一致性验证的本地副本和无重试代理提供。

## 历史 w/o Memory 结果

旧 Basic Graph Standard w/o Memory 在其历史协议内通过原有 kernel 审计，但不符合本轮主表：其最多 32 次模型调用包含 query action，使用 Lean-IMO native-tool prompt 和实时严格 compiler gate。本轮因此不复用它，并重新运行全部 10 个 no-Memory cell。

## 冻结不变量

- 配置、数据、runner、prove prompt 与检索图身份沿用主冻结记录：`docs/lean_imo_failure_memory_paper_raw_32_8_preregistration_20260906.md`。
- no-Memory runner 唯一机制差异是省略 `--failure-memory`；manifest 必须记录 `failure_memory.enabled=false`。
- 两个条件均报告论文口径与事后独立复编译的纠正口径、pass@8/16/32、API cost@8/16/32；异常或重试调用不计分但进入实际费用账本。
