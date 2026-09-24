# 当前 Basic-10 pass@32 实验：搜索、图增强、Rank Fusion 与 Lean 工具循环

本文记录 **当前正在运行的冻结实验实现**，而不是早期设计稿。权威配置是
[`frozen_test_config.json`](../artifacts/lean_imo_basic10_qwen_tool_eval_pass32_fusionz005_bt32768_none_compact_timeout9112p5_mc7_modelretrydeadline_20260727/frozen_test_config.json)
中的冻结协议（hash `def674a708f753d8a33ddbe98e119a028701b40a792d0eca1190dd83bef2df51`），其可读源配置是
[`configs/lean_imo_basic_qwen_tool_eval_none_timeout_9112p5_compact.yaml`](../configs/lean_imo_basic_qwen_tool_eval_none_timeout_9112p5_compact.yaml)，
检索服务的实际启动配置是
[`configs/lean_imo_basic_retrieval_runtime.yaml`](../configs/lean_imo_basic_retrieval_runtime.yaml)。

## 1. 实验边界与当前参数

评测入口将 LEAN-IMO-Bench Basic 数据适配到通用 runner，并定义
`basic10_pass32 = StageSpec("basic10_pass32", "test", 10, 32)`；通用 runner 按数据集原顺序取前 10 道题。因此当前题目是
`PBBasic001`--`PBBasic010`，每题、每个系统最多运行 32 个确定性 seed。三个系统是：

1. `compiler_only`：只有 `compile_lean`；
2. `compiler_plus_standard_query`：`compile_lean` 加标准向量搜索；
3. `compiler_plus_graph_query`：`compile_lean` 加本文所述 graph/PPR/fusion 搜索。

定义及选题逻辑见
[`scripts/reproduce_lean_imo_basic_qwen_tool_eval.py:46-51`](../scripts/reproduce_lean_imo_basic_qwen_tool_eval.py#L46-L51)、
[`runner.py:234-242`](../src/leansearchv2/minif2f_eval/runner.py#L234-L242)；固定题序由
[`benchmark.py:85-127`](../src/leansearchv2/lean_imo_eval/benchmark.py#L85-L127)
和数据集 [`manifest.json`](../data/lean_imo_bench/superhuman-96fa-basic-solutions-25/manifest.json) 校验。

当前冻结参数中的关键项如下。

| 部分 | 当前值 |
|---|---|
| 证明模型 | Qwen3.6-27B，BF16，GPU 2,3，TP=2 |
| vLLM | 0.19.1，`max_model_len=262144`，`max_num_seqs=8`，`max_num_batched_tokens=32768`，prefix cache 开启 |
| 并发 | 评测 attempt 并发 7；检索请求队列并发 1 |
| 生成 | temperature 0.6，top-p 0.95，top-k 20，thinking 关闭，`max_tokens=None` |
| attempt | 总墙钟上限 9112.5 s；模型操作重试 2 次 |
| Lean | v4.28.0-rc1，单次编译上限 480 s，编译基础设施重试 1 次 |
| 向量检索 | Qwen3-Embedding-8B，BF16，cuVS CAGRA，初始候选 50 |
| reranker | Qwen3-Reranker-8B，microbatch 8，required=true |
| 图 | dep-only，PPR top-200，中间候选 top-100 |
| fusion | `qwen_ppr_zscore`，PPR z-score 权重 0.005 |
| 工具最终输出 | `query_top_k=50` |

服务启动命令（包括 prefix cache 和 batched-token 参数）见
[`start_lean_imo_basic10_modelretrydeadline_services.sh:11-15`](../scripts/start_lean_imo_basic10_modelretrydeadline_services.sh#L11-L15)。
`max_tokens=None` 的实际语义不是发送 `-1`：客户端在其为 `None` 时直接省略 API 请求里的 `max_tokens` 字段，见
[`model.py:87-105`](../src/leansearchv2/minif2f_eval/model.py#L87-L105)。

每个“题目 × 系统”组在第一次成功后立即持久化并停止后续 seed；若没有成功才跑满 32 条。因此理论上限是
`10 × 3 × 32 = 960` 条物理轨迹，但成功组的未运行尾部在 pass@32 中是合法的 exact early stop。实现见
[`runner.py:794-891`](../src/leansearchv2/minif2f_eval/runner.py#L794-L891)，指标是“前 k 个确定性 seed 中是否至少一次成功”，而不是从有限样本数套用组合估计式，见
[`metrics.py:70-129`](../src/leansearchv2/minif2f_eval/metrics.py#L70-L129)。

## 2. 一次 `search_mathlib` 的总览

```text
Qwen 产生 query 字符串
       │
       ├─ 非空校验；不做改写、分词、stemming 或 Lean 语法归一化
       │
       ▼
Embedding 输入 = "Instruction: <固定检索指令>. Query: <原 query>"
       │ Qwen3-Embedding-8B + L2 normalize
       ▼
cuVS CAGRA top-50
       │
       ▼
第一次 Qwen3-Reranker：50 个都得到 q_i^(1)
       │
       ├─ standard：按 q_i^(1) 排序，返回前 50
       │
       └─ graph：50 个 q_i^(1) 加权 seed
                    │
                    ▼
               dep-only 图上的 PPR
                    │
                    ▼
          原 50 ∪ 全图 PPR top-200（去重后至多 250）
                    │
                    ▼
          min-max(q^(1)) + min-max(PPR) - degree penalty
                    │
                    ▼
               中间筛选至多 100
                    │
                    ▼
          第二次 Qwen3-Reranker：这 100 个全部得到 q_i
                    │
                    ▼
             q_i + 0.005 · z(PPR_i)
                    │
                    ▼
        endpoint 至多 100 → 工具切至前 50 → 隐去分数后交给 Qwen
```

标准和图系统对模型暴露完全相同的工具名 `search_mathlib`、描述和
`{"query": string}` schema，见
[`retrieval.py:19-75`](../src/leansearchv2/minif2f_eval/retrieval.py#L19-L75)。差异只存在于隐藏的 backend 参数。

## 3. Query 在进入 embedding 前如何处理

模型产生的工具参数先经 JSON 解析。`LeanSearchQueryTool.search` 只检查它必须是非空字符串；
`query.strip()` **只用于判空**，随后传给 client 的仍是原字符串，并没有把空白归一化，也没有抽取 theorem 名、删除 Lean 代码、做同义词扩展或其他 NLP 预处理，见
[`retrieval.py:149-185`](../src/leansearchv2/minif2f_eval/retrieval.py#L149-L185)。

服务端真正送给 embedding 模型的文本是：

```python
q = f"Instruction: {INSTRUCTION}. Query: {query}"
```

其中 `INSTRUCTION` 是固定英文任务说明。`SentenceTransformer.encode([q])` 后，对向量做逐行 L2 归一化并转为 float32：

\[
e = \frac{E(\text{Instruction} \Vert \text{query})}
         {\lVert E(\text{Instruction} \Vert \text{query})\rVert_2}.
\]

代码见 [`pipeline.py:68-75`](../src/leansearchv2/pipeline.py#L68-L75) 和
[`pipeline.py:425-429`](../src/leansearchv2/pipeline.py#L425-L429)。需特别区分：

- embedding 看见的是带 `Instruction: ... Query: ...` 的包装字符串；
- reranker 使用原 query，但在自己的 `<Instruct>/<Query>/<Document>` 模板中包装；
- 图算法不再对 query 文本做处理，它只接收第一次 rerank 后的节点及分数。

## 4. Embedding 与 cuVS top-50

检索服务加载 Qwen3-Embedding-8B，并加载
`data/cuvs/mathlib-v4.28.0-rc1/cuvs_index.bin`。CAGRA 的实际搜索参数为
`itopk_size=1024, search_width=4, max_iterations=64`，见
[`pipeline.py:156-168`](../src/leansearchv2/pipeline.py#L156-L168)。

两种 query 系统都显式传入 `retrieve_k=50`。graph 模式还保证
`retrieve_k >= graph_initial_top_n`，而当前二者均为 50。因此 CAGRA 对归一化 query embedding 取 50 个邻居，过滤 index `-1` 后得到初始集合
\(C_0\)，通常 \(|C_0|=50\)。相关路径见
[`pipeline.py:431-446`](../src/leansearchv2/pipeline.py#L431-L446) 和
[`reproduce_minif2f_qwen_tool_eval.py:225-253`](../scripts/reproduce_minif2f_qwen_tool_eval.py#L225-L253)。

## 5. 第一次 rerank：只覆盖初始 top-50

对每个 \(i\in C_0\)，代码从 `texts.pkl` 取完整候选文本并构造：

```text
<Instruct>: <固定检索指令>
<Query>: <原 query>
<Document>: <候选文本>
```

见 [`pipeline.py:269-270`](../src/leansearchv2/pipeline.py#L269-L270) 和
[`pipeline.py:486-500`](../src/leansearchv2/pipeline.py#L486-L500)。reranker tokenizer 在其外再加固定 chat prefix/suffix；总长度上限 8192，body 使用 `longest_first` 截断并左 padding，见
[`pipeline.py:223-239`](../src/leansearchv2/pipeline.py#L223-L239)、
[`pipeline.py:272-292`](../src/leansearchv2/pipeline.py#L272-L292)。

Qwen3-Reranker-8B 不调用自由生成，而是读取最后位置的 `yes` 与 `no` logits。第一次分数记为
\(q_i^{(1)}\)：

\[
q_i^{(1)}
= \frac{\exp \ell_{i,\mathrm{yes}}}
        {\exp \ell_{i,\mathrm{yes}}+\exp \ell_{i,\mathrm{no}}}
= \operatorname{softmax}(\ell_{i,\mathrm{no}},\ell_{i,\mathrm{yes}})_{\mathrm{yes}}.
\]

实现见 [`pipeline.py:294-308`](../src/leansearchv2/pipeline.py#L294-L308)。当前 rerank microbatch 上限为 8；所有 pair 都必须得到分数。`reranker_required=true` 意味着模型不可用、OOM 或数量不匹配会让请求失败，不能静默退回向量顺序，见
[`pipeline.py:563-643`](../src/leansearchv2/pipeline.py#L563-L643)。

检索服务可见物理 GPU 6,7；`multi_gpu` device policy 将 embedding 放在进程内 `cuda:0`（物理 GPU 6），reranker replica 放在进程内 `cuda:1`（物理 GPU 7），见
[`deploy.py:250-276`](../src/leansearchv2/deploy.py#L250-L276)。检索请求又由容量 1 的 semaphore 串行化，见
[`server.py:61-66`](../src/leansearchv2/server.py#L61-L66)、
[`server.py:88-132`](../src/leansearchv2/server.py#L88-L132)。

对于 standard 系统，流程在这里结束：按 \(q_i^{(1)}\) 降序取前 50。对于 graph 系统，这 50 个分数只用于 PPR seed 和中间候选筛选；最终排序还会有第二次 rerank。

## 6. PPR graph augmentation

### 6.1 当前图的语义

当前图 artifact 是
[`jixia_merged_graph_dep_only`](../artifacts/graph_standard_real/jixia_merged_graph_dep_only/edge_stats.json)：

- 310,579 个 Mathlib declaration 节点；
- 4,528,330 条有向 dependency 边；
- `dep=1.0`，`rev_dep=same_module=semantic_knn=co_premise=0.0`；
- dependency 来源是 Jixia 合并数据中的 `typeReferences` 和 `valueReferences`；
- 没有文本推断边，也没有 semantic-kNN 边。

构图时，若 declaration \(u\) 的结构化 reference 指向 declaration \(v\)，则加入
\(u\to v\) 的 `dep` 边；当前 reverse weight 为 0，故不加入有效的 \(v\to u\) 反向边。实现见
[`artifact.py:330-382`](../src/leansearchv2/graph/artifact.py#L330-L382)。artifact 加载时直接构造稀疏 row-stochastic transition matrix 以及 dangling mask，见
[`artifact.py:589-638`](../src/leansearchv2/graph/artifact.py#L589-L638)。

### 6.2 Seed 分布

第一次 rerank 后的 50 个候选先按 \(q_i^{(1)}\) 排序。`initial_top_n=50`，所以它们全部进入 seed 集 \(S\)。精确的未归一化 seed weight 是：

\[
a_i=
\begin{cases}
q_i^{(1)}, & \text{只要 top-50 中存在正分且 }q_i^{(1)}>0,\\
1/\operatorname{rank}(i), & \text{否则（包括该项非正时的逐项 fallback）}.
\end{cases}
\qquad
v_i=\frac{a_i}{\sum_{j\in S}a_j}.
\]

实际 softmax 分数通常均为正，所以正常路径就是按第一次 reranker 分数归一化。见
[`augment.py:35-41`](../src/leansearchv2/graph/augment.py#L35-L41)、
[`ppr.py:11-19`](../src/leansearchv2/graph/ppr.py#L11-L19)。

### 6.3 PPR 递推与 dangling 节点

令 \(P\) 为由有向边权逐行归一化得到的转移矩阵，\(x^{(0)}=v\)，restart probability
\(r=0.15\)。第 \(t\) 轮先计算 dangling mass

\[
d_t=\sum_{u:\,\mathrm{outdeg}(u)=0}x_u^{(t)},
\]

再更新

\[
x^{(t+1)}
= r v +(1-r)x^{(t)}P +(1-r)d_t v.
\]

因此 dangling mass 不是均匀撒给全图，而是重新注入个性化 seed 分布 \(v\)。代码随后再次除以总和以抵御数值漂移；若
\(\lVert x^{(t+1)}-x^{(t)}\rVert_1\le 10^{-6}\) 就提前停止，否则最多 50 轮。当前 artifact 总能提供稀疏 transition，因此实际走
`personalized_pagerank_sparse`，见
[`ppr.py:86-139`](../src/leansearchv2/graph/ppr.py#L86-L139)、
[`augment.py:76-93`](../src/leansearchv2/graph/augment.py#L76-L93)。

### 6.4 PPR top-200 与候选并集

PPR 在全图上完成后，`top_ppr_nodes(..., limit=200, exclude=set())` 选取正 PPR 分数最高的 200 个节点，分数相同时按 node index 升序。注意 `exclude` 是空集合：**这里没有预先排除原始 top-50**。随后才用 map 去重并与 \(C_0\) 合并。因此候选池

\[
C_{\cup}=C_0\cup \operatorname{Top200}_{\mathrm{PPR}}
\]

至多有 250 项，但通常因 PPR top-200 包含一部分 seed 而少于 250，不能机械理解为固定 250。原始项保留
`standard_score=q_i^(1)`；新 graph-only 项的 `standard_score=0`，并记录 PPR 分数、来源和可得的直接边 evidence。见
[`augment.py:95-122`](../src/leansearchv2/graph/augment.py#L95-L122)、
[`ppr.py:142-155`](../src/leansearchv2/graph/ppr.py#L142-L155)。

## 7. 第二次 rerank 前的 top-100 中间筛选

不能对至多 250 项全部做第二次 rerank，因此代码先使用一个 **仅用于候选筛选的过渡分数**。在当前 query 的并集内，分别对第一次 reranker 分数和 PPR 分数做 min-max normalization：

\[
\widehat q_i^{(1)}=\operatorname{minmax}_{C_\cup}(q_i^{(1)}),
\qquad
\widehat p_i=\operatorname{minmax}_{C_\cup}(p_i).
\]

graph-only 项的 \(q_i^{(1)}\) 按 0 处理。若某列所有值相同，代码把正值映射为 1、非正值映射为 0。随后计算

\[
B_i
= \alpha\widehat q_i^{(1)}
+ \beta\widehat p_i
- \gamma\log(1+\deg_{in}(i)+\deg_{out}(i)),
\]

当前未覆盖 `GraphConfig` 默认值，故
\(\alpha=1,\beta=1,\gamma=0.05\)。按 \(B_i\) 降序排序；同分时先非 graph-only，再按 node index。当前
`preserve_standard_top_k=0`、`graph_only_slots_after_preserved=0`，没有额外保留槽逻辑，直接截取前
`graph_final_top_k=100`，得到 \(C_{100}\)。实现见
[`config.py:39-85`](../src/leansearchv2/graph/config.py#L39-L85)、
[`augment.py:25-32`](../src/leansearchv2/graph/augment.py#L25-L32)、
[`augment.py:124-160`](../src/leansearchv2/graph/augment.py#L124-L160)。

这里的 \(B_i\) **不是最终 fusion score**；它只决定谁能进入第二次 rerank。

## 8. 第二次 rerank：top-100 每个节点都有真实 \(q_i\)

pipeline 对 \(C_{100}\) 的每一项重新构造同样的 `<Instruct>/<Query>/<Document>` pair，并再次调用 Qwen3-Reranker-8B：

\[
q_i=\Pr(\mathrm{yes}\mid query,document_i),\qquad i\in C_{100}.
\]

这包括原 top-50 节点和 graph-only 节点。也就是说：

- 不在最初 top-50、但通过 PPR 和中间筛选进入 top-100 的节点，拥有真实计算的第二次 reranker 分数 \(q_i\)，**不是 0**；
- 没进入 \(C_{100}\) 的节点不参与最终 fusion，严格说没有计算最终 \(q_i\)，而不是“参与但令 \(q_i=0\)”；
- 第一次分数 \(q_i^{(1)}\) 不会替代第二次分数；它只影响 seed 和 top-100 筛选。

直接实现见
[`pipeline.py:499-518`](../src/leansearchv2/pipeline.py#L499-L518)。当前请求始终传
`rerank=True`，所以 graph 分支必做第二次 rerank；运行时 YAML 的 `rerank_graph_union=true` 描述了该意图，但当前 `search` 分支本身并不再用这个字段作条件判断。

## 9. Rank fusion 的精确公式

fusion 只在第二次 rerank 后的 \(C_{100}\) 内计算。令 \(p_i\) 是候选的原始 PPR 分数，使用 NumPy population standard deviation（`np.std`，即 `ddof=0`）：

\[
\mu_p=\frac1N\sum_{i=1}^{N}p_i,
\qquad
\sigma_p=\sqrt{\frac1N\sum_{i=1}^{N}(p_i-\mu_p)^2},
\qquad
z_i=\frac{p_i-\mu_p}{\sigma_p}.
\]

若 \(\sigma_p\le0\)，所有 \(z_i=0\)。最终分数为

\[
F_i=q_i+0.005z_i.
\]

按 \(F_i\) 降序排序，严格同分时保留中间候选的 `_position` 顺序。代码见
[`pipeline.py:38-65`](../src/leansearchv2/pipeline.py#L38-L65)、
[`pipeline.py:519-534`](../src/leansearchv2/pipeline.py#L519-L534)。

这里有三个容易混淆的量：

| 量 | 覆盖集合 | 用途 |
|---|---|---|
| \(q_i^{(1)}\) | cuVS top-50 | PPR seed 权重、中间候选筛选 |
| \(B_i\) | 原 50 与 PPR top-200 的并集 | 选择第二次 rerank 的 top-100 |
| \(q_i+0.005z_i\) | 第二次 rerank 的 top-100 | 最终 graph 排序 |

## 10. 最终返回的三个层次

1. **检索 endpoint：** graph pipeline 最终构造至多 100 条 `SearchResult`，其中 metadata 可含
   `graph_score`、`seed_source`、`graph_evidence`、`combined_score`、
   `graph_rerank_score`、`rank_fusion`、`fusion_score` 和 PPR z-score，见
   [`pipeline.py:523-536`](../src/leansearchv2/pipeline.py#L523-L536)。
2. **评测 query wrapper：** graph client 用 `top_k=100` 请求 endpoint，但随后统一执行
   `rows[:query_top_k]`，当前只保留前 50；standard 本来就请求并返回 50。wrapper 的持久化 payload 保留 declaration 内容、距离语义、`seed_source`、`graph_score` 和 `graph_evidence`，但不复制 endpoint 的 reranker/fusion 字段，见
   [`retrieval.py:82-101`](../src/leansearchv2/minif2f_eval/retrieval.py#L82-L101)、
   [`retrieval.py:164-210`](../src/leansearchv2/minif2f_eval/retrieval.py#L164-L210)。
3. **模型可见 tool message：** 为保证 standard/graph 对模型的 schema 一致，只显示前 50 条的
   `name`、`module_name`、`kind`、`signature`、`type`、`informal_name`、
   `informal_description`。距离、来源、PPR 分数、图 evidence、reranker 和 fusion 分数都不进入模型上下文，见
   [`retrieval.py:224-250`](../src/leansearchv2/minif2f_eval/retrieval.py#L224-L250)。

因此 rank fusion 确实改变“哪 50 个 declaration 被 Qwen 看见及其顺序”，但 Qwen 不会看到 fusion 数值，也不会被告知某条是 graph-only。

## 11. 从搜索结果到 `compile_lean` 的证明循环

### 11.1 初始 prompt 和工具

模型收到固定 system prompt，以及题目的 Lean header、不可修改的 formal statement 和 informal statement。prompt 要求只用工具调用：证明候选必须是完整 `by ...` proof，失败后根据 Lean 诊断修复；若有搜索工具，只在缺 lemma/definition 时用简洁 query。见
[`prompts.py:11-39`](../src/leansearchv2/minif2f_eval/prompts.py#L11-L39)。

所有系统都有 `compile_lean`；两个 query 系统另外拥有 schema 完全相同的 `search_mathlib`，见
[`prompts.py:42-74`](../src/leansearchv2/minif2f_eval/prompts.py#L42-L74)。当前模型级
`tool_choice=required`，thinking 关闭；每个 model turn 使用 attempt seed 和 turn number 哈希得到稳定 seed，见
[`trajectory.py:30-37`](../src/leansearchv2/minif2f_eval/trajectory.py#L30-L37)、
[`trajectory.py:340-401`](../src/leansearchv2/minif2f_eval/trajectory.py#L340-L401)。

### 11.2 搜索调用后的上下文

若模型调用 `search_mathlib`：

1. wrapper 执行 standard 或 graph backend；
2. 完整的 wrapper 结果写入 trajectory 的 query event 和 `retrieved_results`；
3. 去掉隐藏 metadata 后的 JSON 作为 tool message 送回模型；
4. 当前 `retrieval_history_full_results=1`，因此只有最近一次搜索回复在后续对话中保留完整 declaration 字段；更旧搜索回复被压缩成 `name/module_name/kind`，完整证据仍留在 trajectory artifact。

实现见
[`trajectory.py:108-171`](../src/leansearchv2/minif2f_eval/trajectory.py#L108-L171)、
[`trajectory.py:573-653`](../src/leansearchv2/minif2f_eval/trajectory.py#L573-L653)。当前
`max_query_calls_per_attempt=None`，即不按调用次数限制搜索；但仍受 9112.5 s 整体 attempt deadline 限制。

### 11.3 编译候选的构造和拒绝规则

若模型调用 `compile_lean({"proof": ...})`，runner 调用
`SubprocessLeanCompiler.compile`。编译器只把 formal statement **末尾那个精确的** `:= sorry`
替换为以 `by` 开头的候选；不会允许修改 statement 其余部分。它在忽略普通注释和普通字符串后拒绝
`sorry`、`admit`、`axiom`、`unsafe` 以及额外顶层 command 等 bypass，见
[`compiler.py:375-483`](../src/leansearchv2/minif2f_eval/compiler.py#L375-L483)。

随后只为 pinned Mathlib v4.28 兼容而改写两个已迁移的 import 名，将 header 和替换后的原 statement 拼接成临时 `Main.lean`，见
[`compiler.py:46-52`](../src/leansearchv2/minif2f_eval/compiler.py#L46-L52)、
[`compiler.py:570-603`](../src/leansearchv2/minif2f_eval/compiler.py#L570-L603)。

prompt/tool schema 要求 proof 少于 2500 字符、80 行，但当前 `_prepare_source` 并没有实现对应的硬长度拒绝；这是模型行为约束，不应误写成编译器安全检查。

### 11.4 当前 direct Lean 执行与成功条件

当前 `backend=exact_direct_lean_iterative` 实际构造 `SubprocessLeanCompiler`；
`use_os_sandbox=false`，所以它从 pinned Lake manifest 缓存构造 `LEAN_PATH` 等环境，并直接运行精确 Lean executable：

```text
lean -j1 <temporary Main.lean>
```

而不是每次执行 `lake env lean`。相关实现见
[`reproduce_minif2f_qwen_tool_eval.py:195-206`](../scripts/reproduce_minif2f_qwen_tool_eval.py#L195-L206)、
[`compiler.py:806-951`](../src/leansearchv2/minif2f_eval/compiler.py#L806-L951)、
[`compiler.py:1010-1052`](../src/leansearchv2/minif2f_eval/compiler.py#L1010-L1052)。单次编译墙钟上限 480 s，stdout+stderr 总上限 1 MiB。

真实编译还在 source 尾部加入 `#print axioms <declaration>`。一次成功要求：

- Lean exit code 为 0 且没有 error diagnostic；
- 没有 sorry diagnostic；
- axiom audit 只依赖允许的 `Classical.choice`、`Quot.sound`、`propext`，没有其他 axiom；
- audit 本身没有配置错误。

见 [`compiler.py:144-164`](../src/leansearchv2/minif2f_eval/compiler.py#L144-L164)、
[`compiler.py:974-1007`](../src/leansearchv2/minif2f_eval/compiler.py#L974-L1007)、
[`compiler.py:1108-1141`](../src/leansearchv2/minif2f_eval/compiler.py#L1108-L1141)。

### 11.5 反馈、缓存与终止

编译结果完整写入 trajectory；模型只看到压缩后的成功状态和至多 4000 字符的诊断。相同 proof 的稳定成功、proof failure 或 rejection 会在该 attempt 内缓存；基础设施/timeout 结果不缓存。失败后 Qwen 可继续搜索或提交新 proof。见
[`trajectory.py:71-105`](../src/leansearchv2/minif2f_eval/trajectory.py#L71-L105)、
[`trajectory.py:455-521`](../src/leansearchv2/minif2f_eval/trajectory.py#L455-L521)。

当前 compiler/query 调用次数上限都为 `None`，但有以下硬终止条件：

- 第一次成功 compile：该 trajectory 成功并立即结束；
- 连续 3 次“相同 proof + 相同稳定编译失败”触发 stagnation termination；
- 模型返回而没有任何 tool call：失败；
- 配置/基础设施错误：以 infrastructure error 结束；
- 整个 attempt 到 9112.5 s：计为一条完成但未解出的 timeout sample，晚到的 proof 不计成功。

对应状态机见
[`trajectory.py:215-320`](../src/leansearchv2/minif2f_eval/trajectory.py#L215-L320)、
[`trajectory.py:522-572`](../src/leansearchv2/minif2f_eval/trajectory.py#L522-L572)。

## 12. 最简结论

当前 graph 搜索的真实主链是：

\[
\boxed{
\text{raw query}
\to \text{instruction-wrapped embedding}
\to \text{cuVS top50}
\to \text{rerank}_1(50)
\to \text{PPR top200 union}
\to B_i\text{ 筛至 top100}
\to \text{rerank}_2(100)
\to q_i+0.005z(p_i)
\to \text{tool top50}
}
\]

最重要的实现事实是：**最终 fusion 中的 \(q_i\) 来自对 top-100 全体候选的第二次 rerank；进入 top-100 的 graph-only 节点也有真实 \(q_i\)，并不被置为 0。**
