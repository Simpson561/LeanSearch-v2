# 当前 Qwen–LeanSearch 搜索与评测流程

本文按当前仓库代码与正在使用的 frozen artifact 还原完整流程，重点解释 Qwen 原生工具循环、三种对比系统、标准检索、图扩展、两阶段 rerank、rank fusion、Lean 编译反馈、截止时间、并发、恢复与迁移语义。本文不是对早期实验计划的概述；若叙述与旧日志冲突，以本文列出的代码路径、`protocol.json`、`frozen_test_config.json` 和运行脚本为准。

当前实验的权威根目录为：

```text
artifacts/lean_imo_basic10_qwen_tool_eval_pass32_fusionz005_bt32768_none_compact_timeout9112p5_mc7_modelretrydeadline_20260727/
```

关键身份：

| 项目 | 当前值 |
|---|---|
| stage | `basic10_pass32` |
| 问题 | `PBBasic001`–`PBBasic010`，共 10 题 |
| 系统 | 3 个 |
| 每题每系统最大样本数 | 32 |
| 逻辑设计规模 | `10 × 3 × 32 = 960` 个前缀样本；某题某系统首次成功后允许提前停止，所以实际落盘行数可能少于 960 |
| frozen config hash | `def674a708f753d8a33ddbe98e119a028701b40a792d0eca1190dd83bef2df51` |
| protocol hash | `4b0b0f8423112b22d8f5adc0edb10332e8e1739376ae02d79870d43176859027` |
| 基础随机种子 | `20260723` |
| 数据集 | pinned、proof-free 的 LEAN-IMO-Bench Basic 子集；frozen manifest 记录上游 commit `96fa6c4cc3a9bb7450ee7b6773b659d3a030dace` |

## 1. 总体架构

```mermaid
flowchart TD
    D["LEAN-IMO Basic 题目<br/>header + theorem := sorry + informal statement"] --> R["run_stage<br/>按 problem/system 建立串行 sample 链"]
    R --> A["AttemptRunner<br/>每条轨迹一个绝对 deadline"]
    A --> Q["Qwen3.6-27B<br/>OpenAI-compatible native tool call"]
    Q -->|"compile_lean"| C["精确 Lean 4 编译器<br/>Mathlib v4.28.0-rc1"]
    C -->|"压缩诊断反馈"| Q
    Q -->|"search_mathlib；仅 query 系统"| H{"隐藏后端"}
    H -->|"standard"| S["Embedding → cuVS → Qwen reranker"]
    H -->|"graph"| G["standard seeds → PPR 扩展<br/>→ union rerank → rank fusion"]
    S -->|"同构、去分数的模型可见结果"| Q
    G -->|"同构、去分数的模型可见结果"| Q
    C -->|"编译成功"| T["durable trajectory JSONL"]
    A -->|"失败/停滞/超时"| T
    T --> M["deterministic-prefix pass@k<br/>配对 rescue/loss + bootstrap"]
    T --> V["成功证明最终重编译验证"]
```

调度层把每个 `(problem_id, system)` 看作一条样本链。链内 `sample_index=0,1,…` 串行运行；不同链最多 7 条并发。每个样本内部则是多轮 Qwen ↔ 工具交互，而不是“一次生成一个 proof”。一旦某链出现 compiler-verified success，成功记录先 `fsync` 落盘，之后不再调度该链更大的 sample index。

实现入口：

- [`scripts/reproduce_lean_imo_basic_qwen_tool_eval.py`](../scripts/reproduce_lean_imo_basic_qwen_tool_eval.py) 定义 `basic10_pass32`，安装 LEAN-IMO dataset adapter，并调用通用 runner。
- [`src/leansearchv2/minif2f_eval/runner.py`](../src/leansearchv2/minif2f_eval/runner.py) 实现 stage 调度、严格 resume、early stop、汇总与 pass@k。
- [`scripts/reproduce_minif2f_qwen_tool_eval.py`](../scripts/reproduce_minif2f_qwen_tool_eval.py) 中 `_LocalAttemptAdapter` 组装模型、编译器和 standard/graph query tool。
- [`src/leansearchv2/minif2f_eval/trajectory.py`](../src/leansearchv2/minif2f_eval/trajectory.py) 是单条轨迹的核心状态机。

## 2. 三种系统究竟差在哪里

| 系统 | 暴露给模型的工具 | `search_mathlib` 隐藏后端 | 其余机制 |
|---|---|---|---|
| `compiler_only` | 只有 `compile_lean` | 无 | 与另两组使用同一模型、prompt、seed、Lean 编译器和 timeout |
| `compiler_plus_standard_query` | `compile_lean` + `search_mathlib` | `graph_augment=false` 的标准检索 | 同上 |
| `compiler_plus_graph_query` | `compile_lean` + `search_mathlib` | `graph_augment=true` 的图扩展检索 | 同上 |

两种 query 系统的工具名、JSON schema 和模型可见返回 schema 完全相同。模型不会看到 `graph_score`、`seed_source`、检索延迟或“这是 graph 系统”等标签；它只看到声明的 name/module/kind/signature/type/informal fields。因此这项消融的直接处理变量是“返回了哪些声明以及它们的顺序”，而不是向 graph 组额外提示图信息。trajectory 的 query-tool payload 会保留 embedding distance、`graph_score`、`seed_source` 和 `graph_evidence`；但 `_result_payload` 当前没有继续透传检索服务返回的 `combined_score`、第二阶段 `graph_rerank_score`、`ppr_score_zscore_within_query` 或最终 `fusion_score`。这些最终分数的公式可由服务代码和 frozen 配置证明，但不能从当前 trajectory 行逐项还原。

还有一个重要的配对设计：

```text
attempt_seed = low31bits(SHA256(base_seed \0 problem_id \0 sample_index)[:8])
turn_seed    = low31bits(SHA256(attempt_seed \0 turn \0 turn_index)[:8])
```

`system` 不进入 sample seed，因此同一题、同一 sample index 在三个系统中使用同一 attempt seed；每一轮再由 attempt seed 和 turn index 确定 turn seed。这支持按 `(problem_id, sample_index)` 的 paired comparison。相关实现见 `trajectory.py` 的 `sample_seed`、`model_turn_seed`。

## 3. Qwen 原生工具循环

### 3.1 初始上下文与工具调用

初始 messages 包含：

1. system prompt：要求只用工具调用、每个 proof 都提交 `compile_lean`、根据真实 Lean diagnostic 修复；若有搜索，只为缺失 lemma/definition 做简洁查询。
2. user message：题目的 Lean header、不可修改的 theorem statement 和 informal statement。

当前采样配置：

| 参数 | 值 |
|---|---:|
| temperature | 0.6 |
| top_p | 0.95 |
| top_k | 20 |
| `enable_thinking` | false |
| tool choice | `required` |
| `max_tokens` | `null` |

`max_tokens=null` 的准确含义是：`QwenToolClient` 不向 `/v1/chat/completions` 请求体写入 `max_tokens` 字段，由 vLLM 以剩余 model context 作为生成上限；它不表示无限上下文。当前 vLLM `max_model_len=262144`，prompt、历史工具输出和新生成共享这个窗口。

模型响应中的原生 `tool_calls` 会保留 call id、function name 和原始 arguments。若一轮输出多个工具调用，状态机会按返回顺序逐个执行。若 arguments 是截断或非法 JSON：

- 原始非法字符串保留在 model event，作为审计证据；
- 放回后续 chat history 的 assistant tool call 会把 arguments 清洗为 `{}`，避免 vLLM 在重放历史时再次解析失败；
- 配套 tool response 告诉模型 JSON 解析错误；
- 非法 `compile_lean` 调用仍计一次 compiler call，防止借“JSON 修复轮”隐藏额外 resampling。

### 3.2 状态机伪代码

```text
run_attempt(problem, system, sample_index):
    seed = deterministic_seed(problem, sample_index)
    deadline = monotonic_now + 9112.5s
    messages = initial_messages(problem)
    compiler_cache = {}

    while true:                         # 当前 call budgets 均为 None
        enforce_absolute_deadline()
        available_tools = compile_lean [+ search_mathlib]
        completion = qwen.complete(
            messages, available_tools,
            deterministic_turn_seed,
            deadline=deadline)
        enforce_absolute_deadline()
        durable_event += full_model_response

        if no tool_calls:
            fail("model stopped without successful compile")

        for call in tool_calls:
            if call == compile_lean:
                validate arguments
                result = cached stable result or exact_lean_compile(proof)
                durable_event += full_compiler_result
                messages += compact_compiler_feedback(result)
                if success: return success
                if same deterministic failure repeated 3 times: return failure
                if configuration/infrastructure failure: return infrastructure_error

            elif call == search_mathlib and query enabled:
                result = standard_or_graph_search(query)
                durable_event += full_query_result
                retrieved_results += full_results
                messages += model_visible_result_without_scores(result)
                compact_all_but_latest_full_search_message()
                if retrieval infrastructure failure: return infrastructure_error

            else:
                messages += tool_error
```

当前 `max_compiler_calls_per_attempt=null`、`max_query_calls_per_attempt=null`，所以没有调用次数上限；循环的硬上限来自绝对 attempt deadline、模型上下文、成功、停滞或错误终止。`stagnation_repeat_limit=3`：只有“proof 字符串 + 稳定 proof/rejected 编译结果”连续完全相同三次才停止；timeout/resource/infrastructure 等非确定性失败不构成这一签名。

## 4. Standard retrieval

`compiler_plus_standard_query` 的一次查询实际执行：

1. 将 query 包装成 embedding instruction。
2. Qwen3-Embedding-8B 编码并 L2 normalize。
3. cuVS CAGRA 从 `cuvs_index.bin` 取 50 个候选。
4. 为每个 `(query, document)` 构造 Qwen3-Reranker-8B 输入。
5. 从最后 token 的 vocab logits 直接读取 `yes` 与 `no` 两列，计算

   $$q_i = \frac{e^{\ell_{yes,i}}}{e^{\ell_{yes,i}} + e^{\ell_{no,i}}}.$$

6. 按 $q_i$ 降序，返回前 50。

这里的 `distance` 是 embedding/cuVS distance；最终排序则由 cross-encoder 的 $q_i$ 决定。评测配置要求 reranker 必须可用，不能静默退化为向量检索顺序。

权威实现为 [`src/leansearchv2/pipeline.py`](../src/leansearchv2/pipeline.py) 的 `RetrievalPipeline.search`、`_compute_scores`；HTTP 请求由 [`src/leansearchv2/standard_client.py`](../src/leansearchv2/standard_client.py) 发往 `/search`。

## 5. Graph retrieval：PPR 扩展、候选筛选与第二次 rerank

Graph 路径不是用 PPR 直接替代标准检索，而是在 standard 候选之上增加一个候选生成层，再对 union 做第二次 Qwen rerank。

### 5.1 当前图是什么

当前 artifact：

```text
artifacts/graph_standard_real/jixia_merged_graph_dep_only/
```

其 `edge_stats.json` 记录：310,579 个节点、4,528,330 条有向 dependency edge；其中 4,202,635 条来自 `typeReferences`，325,695 条来自 `valueReferences`。当前只启用 `dep=1.0`，`rev_dep`、`same_module`、`semantic_knn`、`co_premise` 权重全为 0。方向是“声明 source → 它引用的声明 target”。没有文本推断边，也没有 semantic-kNN 边。

这意味着当前 graph 实验测的是纯结构化依赖图扩展，而不是混合语义图。

### 5.2 初始 seeds

Graph 请求先走与 standard 相同的 embedding、cuVS top-50 和第一阶段 Qwen rerank，得到 50 个标准候选及其 $q_i$。这 50 个候选作为 PPR seeds。代码优先使用正的 Qwen reranker score；seed vector 随后归一化为概率分布：

$$s_i = \frac{q_i}{\sum_{j \in Seeds} q_j}.$$

只有所有 standard score 都不为正时才回退到 reciprocal-rank seed $1/rank$；正常的 sigmoid-like $q_i$ 为正，因此实际通常走前一公式。

### 5.3 Personalized PageRank

图的出边权重先按 source 行归一化为转移矩阵 $P$。当前 restart probability $r=0.15$，迭代为：

$$p^{(t+1)} = r s + (1-r)p^{(t)}P + (1-r)m_{dangling}s,$$

其中 $m_{dangling}$ 是当前落在无出边节点上的概率质量。每轮再归一化；当 L1 差不超过 $10^{-6}$ 或达到 50 轮时停止。实现见 [`src/leansearchv2/graph/ppr.py`](../src/leansearchv2/graph/ppr.py)。

### 5.4 union 的第一次图分数（不是最终 rank fusion）

取 PPR top-200，与全部标准候选去重合并。对 union 内的 standard score 与 PPR score 分别做 query 内 min-max normalization：

$$\hat q_i = \frac{q_i-q_{min}}{q_{max}-q_{min}}, \qquad
  \hat p_i = \frac{p_i-p_{min}}{p_{max}-p_{min}}.$$

若某一列常数，则正值统一映射为 1，否则为 0。然后计算候选筛选分数：

$$c_i = \alpha \hat q_i + \beta \hat p_i - \gamma \log(1+d_i),$$

当前默认 $\alpha=1$、$\beta=1$、$\gamma=0.05$，$d_i$ 是 in-degree + out-degree。按 $c_i$ 排序截到 `graph_final_top_k=100`。当前 `preserve_standard_top_k=0`、`graph_only_slots_after_preserved=0`，所以没有额外硬保留槽位。

这里的 $c_i$ 只用于把 graph union 缩到 100 个候选；它不是最终交给模型的排序分数。

### 5.5 第二次 Qwen rerank

对这 100 个候选重新构造 `(query, doc)` 并运行同一个 Qwen3-Reranker-8B，得到第二阶段分数 $q_i^{(2)}$。因此 graph 的额外开销包括 PPR、union 构建以及对最多 100 个候选的第二次 rerank。

## 6. Rank fusion 的准确公式

当前 `rank_fusion=qwen_ppr_zscore`，权重 `ppr_zscore_weight=0.005`。对第二次 rerank 的 100 个 union 候选，先对原始 PPR score 做 query 内 population z-score：

$$z_i = \begin{cases}
0, & \sigma_p = 0,\\
\frac{p_i-\mu_p}{\sigma_p}, & \sigma_p > 0.
\end{cases}$$

最终 fusion 分数是：

$$f_i = q_i^{(2)} + 0.005 z_i.$$

按 $f_i$ 降序；相同分数按 fusion 前的 `_position` 保持稳定顺序。评测 query tool 最终只取前 `query_top_k=50` 返回给模型。

需要区分三个概念：

| 名称 | 公式/来源 | 用途 |
|---|---|---|
| `graph_score` | PPR $p_i$ | 图相关性与最终 z-score 的输入 |
| `combined_score` | $\hat q_i + \hat p_i - 0.05\log(1+d_i)$ | 把 union 筛至 100 个；不是最后排序 |
| `fusion_score` | $q_i^{(2)} + 0.005z_i$ | 100 个候选的最终排序 |

公式的直接实现见 [`src/leansearchv2/pipeline.py`](../src/leansearchv2/pipeline.py) 的 `_zscore`、`apply_qwen_ppr_zscore_fusion`，图候选层见 [`src/leansearchv2/graph/augment.py`](../src/leansearchv2/graph/augment.py)。

## 7. 模型上下文压缩与完整审计证据

压缩只改变下一轮模型看到的 conversation，不删除 trajectory 证据。

### 7.1 检索历史

当前 `retrieval_history_full_results=1`。每次 query 后：

- 最新 1 条 `search_mathlib` tool message 保留完整可见字段；
- 更早的 query tool messages 只保留每个结果的 `name`、`module_name`、`kind`，以及 query/error；
- 每次压缩写入 `context_compaction` event，记录原/新字符数和 SHA-256；
- `events[].result` 与顶层 `retrieved_results` 始终保留完整的、经 `_result_payload` 规范化后的 query-tool payload，包括隐藏于模型的 distance、`graph_score`、`seed_source` 和 `graph_evidence`。它不是检索服务原始 `SearchResult` 的无损镜像；上一节提到的若干最终排序分数不会被透传进 trajectory。

### 7.2 Lean diagnostic

完整 compiler result（stdout、stderr、error、source hash、failure kind 等）写入 event。返回模型的 compact JSON 只含关键状态和 error；error 最多 4,000 字符，超长时保留前 1/4 与修复更有价值的尾部 3/4，中间插入 truncation marker。

这两种压缩的目的都是降低后续 prompt/KV 压力，同时保持结果可审计。它们不会回写或篡改已落盘的完整工具证据。

## 8. Lean compiler feedback 与成功判定

当前使用 `SubprocessLeanCompiler` 的 exact direct Lean 路径，Mathlib project 固定到 `external/Mathlib4`、Lean `v4.28.0-rc1`。每次调用：

1. proof 必须以 token `by` 开始。
2. 只替换 formal statement 末尾精确的 `:= sorry`；题目 statement 本身不可改。
3. 词法扫描拒绝 comment/string 外的 `sorry`、`admit`、`axiom`、`unsafe`，也拒绝嵌入额外 theorem/definition/import/set_option 等命令。
4. 拼接 pinned header 与替换后的 theorem，在临时 `Main.lean` 中编译。
5. `use_os_sandbox=false` 时解析并缓存 Lake 的静态路径，然后直接调用精确 toolchain 的 `lean -j1 Main.lean`，避免每次 `lake env` 扫描依赖。
6. 单次 compiler timeout 为 480 秒，输出总上限 1 MiB；取消/超时时清理整个 process group。
7. 追加 `#print axioms theorem_name` 做语义审计。除 `Classical.choice`、`Quot.sound`、`propext` 外的额外 axiom 会导致失败。

成功要求同时满足：Lean exit code 0、没有 error diagnostic、没有 sorry diagnostic、axiom audit 成功且无非允许 axiom。

同一条轨迹中，相同 proof 的稳定结果（success、proof failure、rejected）会缓存；重复失败时反馈模型“提交 materially different proof”。timeout/resource/infrastructure 不缓存，以便瞬时故障恢复。compiler operation retry 当前为 1，但只对 `failure_kind=infrastructure` 重试。

注意：prompt 和 tool description 要求 proof 小于 2,500 字符、80 行；当前 compiler 代码并未对这两个数值做独立硬校验，它们是模型指令而非 verifier invariant。真正硬校验的是 `by`、禁止 bypass/命令、Lean 编译和 axiom audit。

## 9. 停止、超时与 absolute deadline

### 9.1 正常终止条件

单条 attempt 在以下任一条件结束：

- `compile_lean` 成功；
- 模型没有返回 tool call；
- 连续 3 次完全相同的稳定 proof/compiler failure；
- 工具参数或工具选择错误后无法恢复并最终触发其他停止条件；
- compiler/retrieval 出现 configuration/infrastructure failure；
- 若 call budget 非空则预算耗尽（当前两个 budget 均为 `null`，实际不触发）；
- 9112.5 秒 absolute attempt deadline。

### 9.2 三层 deadline 防护

当前实现同时使用三层：

1. `asyncio.wait_for(_run_inner, timeout=9112.5)` 包住整个 attempt。
2. 每次 model/tool 操作前后调用 `enforce_deadline()`；即使某个 transport 抑制 cancellation 后迟到返回，也不能继续发下一次请求，更不能把迟到 proof 计成功。
3. `QwenToolClient.complete(..., deadline=absolute_deadline)` 在每一个 HTTP 请求和每一个 retry 前计算剩余时间：

   ```text
   request_timeout = min(model.timeout_s, deadline - now)
   ```

   408/429/5xx、timeout 或 transport error 最多做 2 次 operation retry，但 retry/backoff 也不能越过 attempt deadline。若在截止边界才收到 transport exception，统一分类为 terminal attempt timeout，而不是可恢复 infrastructure error。

这修复了早期“一个 attempt 因模型 HTTP retry 消耗 2×/3× 9112.5 秒”的问题。当前 artifact 的 `model_retry_deadline_intervention_manifest.json` 记录回归测试通过，边界 timeout 稳定约为 9112.5 秒且未再出现 2× timeout。

attempt timeout 被记为 `status=complete, success=false, timed_out=true`：它是一条合法失败样本，会推进 pass@k。只有 deadline 之前的基础设施异常才是 `status=infrastructure_error`；后者允许 resume 替换，不计为完成样本。当前 stage-level `infrastructure_retries=0`。

检索单请求 timeout 为 300 秒、Lean 单调用 timeout 为 480 秒；返回后仍必须通过全局 deadline 检查。模型请求是当前唯一显式接收 absolute deadline 并据此裁剪每次 HTTP timeout/retry 的工具客户端。

## 10. 并发与 vLLM/检索服务设置

| 层 | 当前设置 | 含义 |
|---|---|---|
| 应用 runner | `max_concurrency=7` | 最多 7 条 `(problem,system)` 样本链同时处于 active attempt |
| vLLM GPU | physical GPU 2,3 | Qwen3.6-27B，TP=2 |
| vLLM | BF16, `gpu_memory_utilization=0.88` | 模型/KV 内存策略 |
| vLLM scheduler | `max_num_seqs=8` | 比应用并发多 1 个调度余量 |
| batched tokens | `32768` | 每个 scheduler iteration 的 token budget |
| model context | `262144` | 每请求 prompt + output 的总上限 |
| prefix cache | enabled | 三系统共享相同题目前缀时复用 prefix KV；不改变采样语义 |
| tool parser | `qwen3_coder` | vLLM 原生工具解析 |
| reasoning parser | `qwen3` | 当前 chat kwargs 禁用 thinking |
| retrieval GPU | physical GPU 6,7 | 对服务内部分别可见为 cuda:0,1 |
| retrieval device policy | multi-GPU | embedding 在 cuda:0（physical 6），一个 reranker replica 在 cuda:1（physical 7） |
| retrieval queue | enabled, max concurrent 1 | 最多一个检索请求进入 embedding/cuVS/rerank，其他请求排队 |
| rerank microbatch | 8 | Qwen reranker 分批处理候选 |

因此“7 条 attempt 并行”不代表检索也 7 并行：Qwen generation 由 vLLM 动态 continuous batching；Lean 子进程可以并发；GPU retrieval 服务则被显式串行化。某条 attempt 在 Lean 或 retrieval 阶段时，vLLM 的 running request 数可以暂时少于 7，这不等于 worker 丢失。

服务由 [`scripts/start_lean_imo_basic10_modelretrydeadline_services.sh`](../scripts/start_lean_imo_basic10_modelretrydeadline_services.sh) 在 tmux 中启动。pipeline 退出时会停止服务并用 `gg 70 168 2,3,6,7 0.5` 恢复 GPU 占位。

## 11. Resume、迁移、去重与冻结配置

### 11.1 frozen config 与 runtime attestation

`frozen_test_config.json` 是 content-addressed material：协议、dataset identity、代码/prompt/tool schema fingerprint、模型/检索/Mathlib runtime attestation、timeout decision 和 stage identity 都参与冻结。加载时会重新计算 frozen hash 和 protocol hash；运行 test stage 前还会检查：

- 当前 evaluator fingerprint 等于冻结值；
- live vLLM model/root/version/launch flags/GPU 与冻结值一致；
- live retrieval health、模型路径、graph artifact、edge-stats hash 与冻结值一致；
- model GPU 集合与 retrieval GPU 集合不重叠。

科学协议 hash 与 execution config hash 不同：当前 protocol hash 是 `4b0b...9027`；trajectory 的 `config_hash` 使用更强的 frozen config hash `def674...df51`。

### 11.2 append-only trajectory 与去重规则

一条 trajectory 的 durable key 是：

```text
(stage, split, problem_id, system, sample_index, config_hash)
```

`TrajectoryStore` 使用线程锁 + `flock`，append 后 `flush + fsync`。读取时严格验证 schema、config hash、新行结尾、文件 inode/size 未被替换或截断。

- 相同 key、相同 canonical JSON：append 是 no-op。
- 已 `complete` key 的不同 payload：拒绝冲突，不能覆盖。
- 旧记录是 `infrastructure_error`：允许追加同 key 的新执行；reader 取最新记录，同时旧失败行仍留在原始 JSONL 中。

resume 要求每个 `(problem,system)` 已有 sample indices 构成从 0 开始的连续前缀。它从第一个非-complete/缺失 index 恢复；已有 success 的链不再追加 tail。落盘是 early-stop commit point。

### 11.3 从 16K cap 迁移到 `max_tokens=null`

当前 pipeline 先执行 [`scripts/migrate_lean_imo_none_resume.py`](../scripts/migrate_lean_imo_none_resume.py)，再进入普通 `run-full`：

1. 从旧 pass@128 artifact 中只选择前 10 题、`sample_index<32` 的已有记录。
2. 检查源/目标 dataset identity 与 base seed 一致。
3. 把任何 model event 出现 `finish_reason == "length"` 的轨迹定义为被 16K 截断。
4. 未截断轨迹行为不受 `max_tokens` 变化影响，直接复用。
5. 截断轨迹用目标 frozen protocol、相同 `(problem,system,sample,seed)` 完整重跑，写入独立 replay store。
6. replay store 已有 `status=complete` 的 key 会被跳过，因此迁移本身可精确 resume。
7. 全部截断轨迹重放完成后才 merge：截断源记录替换为 replay，新 replay 若提前成功，则丢弃同链后续旧 tail；随后验证连续性和“成功后无记录”。
8. merged prefix 写入正式 `stages/basic10_pass32/<frozen_hash>/trajectories.jsonl`。
9. `run-full` 按正常 resume 规则补齐尚未成功且不足 32 的链。
10. stage 完成后运行成功 proof 的独立 Lean reverification、分析和 terminal `test_summary.json` 发布。

迁移计划当前记录：目标范围内源记录 425 条，其中 251 条未截断可复用、174 条需要重放。本文生成时（2026-07-28 12:21 PDT）replay store 为 153/174，正式 full-stage store 尚未创建；这是预期的两阶段提交语义，不表示前 251 条丢失。状态会继续变化，实时进度应以 replay JSONL 和 pipeline log 为准。

### 11.4 pipeline 串联顺序

[`scripts/run_lean_imo_basic10_pass32_none_modelretrydeadline_pipeline.sh`](../scripts/run_lean_imo_basic10_pass32_none_modelretrydeadline_pipeline.sh) 的顺序是：

```text
migrate/replay 16K-truncated records
    ↓ 全部 replay 完成
merge reusable + replay into formal stage store
    ↓
run-full exact resume until every unsolved chain reaches 32 or succeeds
    ↓
finalize: reverify successes → analyze → publish terminal summary
    ↓ pipeline exit
restore gg occupancy on GPU 2,3,6,7
```

## 12. pass@k 的实际定义

这里使用 deterministic-prefix pass@k，不是从 `n,c,k` 组合数估计出来的 OpenAI sampling estimator。对每个题、每个系统：

$$Pass_k(problem)=\mathbf{1}\{\exists i \in [0,k): success_i\}.$$

系统分数是 solved problem fraction。早停后缺失的更大 sample indices 只有在当前前缀的最后一条是成功记录时才被视作合法 early-stopped missing；否则必须补齐到 k。当前通用汇总代码会发布 `k ∈ {1,8,16,32}`（不自动发布 pass@2 或 pass@4）。

此外会做两组 paired comparison：

- compiler-only → standard query；
- standard query → graph query。

配对单位是同一 split/problem/sample seed，输出 rescue/loss 与 10,000 次 bootstrap CI。最终成功证明还会按唯一 `(problem_id, proof)` 重编译，只有 reverification 全通过才发布 terminal `PASSED` summary。

## 13. 已知边界与解释注意事项

1. **Graph 优势只作用于搜索调用。** 如果模型很少调用 `search_mathlib`、检索后不采用返回声明，或主要瓶颈是长生成/证明策略，graph 不会自动产生优势。
2. **当前是单向 dep-only 图。** source → dependency 的 PPR 更偏向从已检索声明走向其依赖；没有 reverse、same-module、semantic-kNN 或 co-premise 补充。这是明确的实验选择，不代表所有 graph retrieval 设计。
3. **最终 0.005 fusion 很弱。** z-score 只是对第二阶段 Qwen rerank 做小幅校正；graph 的更大影响往往来自“哪些 graph-only 候选进入 100 个 union”，而不是最终加分本身。
4. **`combined_score` 与 `fusion_score` 不可混用。** 前者做 candidate pruning，后者做最终排序。
5. **`max_tokens=null` 仍受 262K context 与 9112.5 秒 deadline 约束。** 超长首轮生成可能在产生首个完整 model event 之前就 timeout，所以记录可能显示 `model_calls=0`。
6. **prompt 中的 2,500 字符/80 行不是硬 verifier 限制。** 不能把它作为编译器拒绝 oversized proof 的保证。
7. **检索历史压缩不等于 artifact 丢失。** 模型上下文只保留最新完整查询，但所有完整结果仍在 events/retrieved_results。
8. **逻辑 960 不等于必须写 960 行。** 首次成功后的 early stop 是协议的一部分；完成判定接受这种带 terminal success 的连续短前缀。
9. **当前迁移完成前没有正式 stage store。** replay store 是独立的事务性中间层；只有 174 条截断记录全部 complete 后才执行 merge。
10. **Trajectory 不足以逐项复算 rank fusion。** 当前 adapter 保存 PPR `graph_score`，但不保存第二阶段 Qwen score 和最终 `fusion_score`；公式与启用状态由 frozen config 和 retrieval service 源码证明。

## 14. 关键证据索引

| 主题 | 权威文件/符号 |
|---|---|
| Qwen HTTP body、native tool call、deadline-aware retry | [`src/leansearchv2/minif2f_eval/model.py`](../src/leansearchv2/minif2f_eval/model.py), `QwenToolClient.complete` |
| 单 attempt 状态机、压缩、缓存、停止条件 | [`src/leansearchv2/minif2f_eval/trajectory.py`](../src/leansearchv2/minif2f_eval/trajectory.py), `AttemptRunner` |
| prompt 与工具 schema | [`src/leansearchv2/minif2f_eval/prompts.py`](../src/leansearchv2/minif2f_eval/prompts.py) |
| standard/graph backend 切换、模型可见结果 | [`src/leansearchv2/minif2f_eval/retrieval.py`](../src/leansearchv2/minif2f_eval/retrieval.py), `LeanSearchQueryTool` |
| cuVS、两次 rerank、fusion | [`src/leansearchv2/pipeline.py`](../src/leansearchv2/pipeline.py), `RetrievalPipeline.search` |
| PPR 候选 union、combined score | [`src/leansearchv2/graph/augment.py`](../src/leansearchv2/graph/augment.py), `augment_candidates` |
| PPR recurrence | [`src/leansearchv2/graph/ppr.py`](../src/leansearchv2/graph/ppr.py) |
| graph edge 构建方向 | [`src/leansearchv2/graph/artifact.py`](../src/leansearchv2/graph/artifact.py), `build_graph_artifact` |
| Lean source 验证、直接编译、axiom audit | [`src/leansearchv2/minif2f_eval/compiler.py`](../src/leansearchv2/minif2f_eval/compiler.py), `SubprocessLeanCompiler` |
| stage resume、early stop、pass@k 汇总 | [`src/leansearchv2/minif2f_eval/runner.py`](../src/leansearchv2/minif2f_eval/runner.py), `run_stage` |
| durable append/去重/替换规则 | [`src/leansearchv2/minif2f_eval/artifacts.py`](../src/leansearchv2/minif2f_eval/artifacts.py), `TrajectoryStore` |
| deterministic-prefix metrics | [`src/leansearchv2/minif2f_eval/metrics.py`](../src/leansearchv2/minif2f_eval/metrics.py), `pass_at_k` |
| live runtime attestation | [`src/leansearchv2/minif2f_eval/runtime.py`](../src/leansearchv2/minif2f_eval/runtime.py), `attest_runtime` |
| 当前服务参数 | [`configs/lean_imo_basic_retrieval_runtime.yaml`](../configs/lean_imo_basic_retrieval_runtime.yaml), [`scripts/start_lean_imo_basic10_modelretrydeadline_services.sh`](../scripts/start_lean_imo_basic10_modelretrydeadline_services.sh) |
| 当前串联/gg 恢复 | [`scripts/run_lean_imo_basic10_pass32_none_modelretrydeadline_pipeline.sh`](../scripts/run_lean_imo_basic10_pass32_none_modelretrydeadline_pipeline.sh) |
| 16K→None 迁移 | [`scripts/migrate_lean_imo_none_resume.py`](../scripts/migrate_lean_imo_none_resume.py) |
| 当前冻结协议与身份 | `artifacts/.../protocol.json`, `artifacts/.../frozen_test_config.json` |
| timeout 决策与修复证据 | `artifacts/.../timeout_decision.json`, `model_retry_deadline_intervention_manifest.json` |
