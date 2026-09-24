# Graph-Augmented Standard Search

Graph augmentation is an optional standard-mode postprocessor. It is off by
default, so existing `/search` and `/search_with_profile` requests keep the
same behavior unless the request body sets `graph_augment: true`.

## Build The Graph Artifact

The graph builder reads the same declaration records used by the cuVS corpus:

```bash
conda run -n mtgraph python -m leansearchv2.graph.build \
  --metadata-pkl data/cuvs/mathlib-v4.28.0-rc1/metadata.pkl \
  --output-dir data/cuvs/mathlib-v4.28.0-rc1/graph
```

It writes:

- `graph_adjacency.npz`
- `nodes.json`
- `edges.json`
- `edge_stats.json`

Dependency edges use `dependencies`, `deps`, `references`, `typeReferences`,
and, for non-Prop declarations, `valueReferences` when those fields are present
in metadata. If published metadata lacks structured reference fields, the builder
reports that in `edge_stats.json`.

For metadata that has formal `signature`, `type`, or `value` text but no
structured reference lists, an opt-in fallback can infer dependency edges by
exact declaration-name matches:

```bash
conda run -n mtgraph python -m leansearchv2.graph.build \
  --metadata-pkl data/cuvs/mathlib-v4.28.0-rc1/metadata.pkl \
  --output-dir artifacts/graph_standard_real/graph_text_refs \
  --same-module-weight 0 \
  --infer-text-references \
  --max-text-refs-per-record 128
```

The text-inferred graph is useful as a reproducible fallback, but it should be
labeled separately from a graph built from authoritative dependency metadata.

## Configure

Defaults live under `graph:` in `config.yaml`. The recommended production
candidate-expansion profile is the real Jixia dep-only graph. Keep graph
augmentation opt-in, and preserve the standard head when no reranker is available:

```yaml
graph:
  graph_augment: false
  artifact_dir: artifacts/graph_standard_real/jixia_merged_graph_dep_only
  graph_edge_profile: dep_only
  graph_seed_top_n: 50
  graph_expand_m: 200
  final_top_k: 100
  preserve_top_k: 10
  ppr_restart_prob: 0.15
  ppr_max_iter: 50
  ppr_tol: 1.0e-6
  rerank_graph_union: true
  reranker_required: true
  edge_weights:
    dep: 1.0
    rev_dep: 0.0
    same_module: 0.0
    semantic_knn: 0.0
    co_premise: 0.0
```

The dep-only Jixia graph currently has the best MathlibQR fair810 standard-mode
tradeoff. In the local Qwen3 reranked evaluation, the recommended candidate
profile is local cuVS top50 plus dep-only `graph_expand_m=200`, reranked to
`final_top_k=100`. Treat dep+rev_dep, capped same-module, co-premise, and
semantic kNN as ablations unless a local reranked experiment justifies enabling
them.

## Query

Start the standard server as usual. To opt in for one request:

```bash
curl -X POST http://localhost:8000/search \
  -H 'Content-Type: application/json' \
  -d '{
    "query": ["the order of a group element divides the order of the group"],
    "num_results": 10,
    "rerank": true,
    "retrieve_k": 50,
    "graph_augment": true,
    "graph_initial_top_n": 50,
    "graph_expand_m": 200
  }'
```

When graph augmentation is enabled, returned result objects may include
`graph_score`, `seed_source`, `combined_score`, `graph_rerank_score`, and
`graph_evidence`. Graph-off responses do not include those extra fields.

## Fixture Eval

The CPU-only smoke eval does not require GPUs:

```bash
conda run -n mtgraph python scripts/reproduce_graph_standard.py \
  --fixture \
  --output artifacts/graph_standard_eval.json
```

It writes baseline and graph JSONL files plus `artifacts/graph_standard_eval.json`.

## Public Endpoint Baseline Eval

The public endpoint is used only as a standard-mode baseline. Do not send graph
flags upstream; local graph augmentation is applied after cached endpoint
responses are read.

```bash
conda run -n mtgraph python scripts/reproduce_graph_standard.py \
  --limit 5 \
  --num-results 100 \
  --rate-limit-s 1.0 \
  --output-dir artifacts/public_endpoint_graph_eval \
  --cache-dir artifacts/public_endpoint_cache \
  --benchmark benchmark/MathlibQR_shared171.json \
  --shared benchmark/MathlibQR_shared171.json \
  --graph-artifact-dir artifacts/graph_standard_real/graph_text_refs \
  --graph-alpha 1 \
  --graph-beta 20 \
  --graph-gamma 0.05 \
  --graph-preserve-standard-top-k 10 \
  --graph-only-slots-after-preserved 30 \
  --graph-expand-m 1000
```

It writes `smoke_result.json`, `baseline_per_query.jsonl`,
`graph_per_query.jsonl`, `config.json`, `endpoint_cache_manifest.json`, and
`summary.json` under `artifacts/public_endpoint_graph_eval/`. Full MathlibQR
gate evaluation still requires a compatible retriever/corpus pair with
authoritative declaration dependency metadata.


## Real Jixia Graphs

The standard-aligned real graph input is:

```text
data/corpus_jixia_mathlib_v4_28_refs/merged/mathlib_declarations.standard_aligned.graph_input.jsonl
```

Recommended default graph artifact:

```text
artifacts/graph_standard_real/jixia_merged_graph_dep_only
```

Useful ablation artifacts:

```text
artifacts/graph_standard_real/jixia_merged_graph                    # dep + rev_dep
artifacts/graph_standard_real/jixia_merged_graph_dep_only_capped_same_module
artifacts/graph_standard_real/jixia_merged_graph_dep_only_co_premise
artifacts/graph_standard_real/jixia_merged_graph_dep_only_co_premise_capped_same_module
```

Build capped same-module and co-premise profiles with explicit flags; do not rely
on full module cliques:

```bash
conda run -n mtgraph python -m leansearchv2.graph.build \
  --records-source data/corpus_jixia_mathlib_v4_28_refs/merged/mathlib_declarations.standard_aligned.graph_input.jsonl \
  --output-dir artifacts/graph_standard_real/jixia_merged_graph_dep_only_capped_same_module \
  --dep-weight 1.0 \
  --rev-dep-weight 0 \
  --same-module-weight 0.01 \
  --same-module-max-neighbors-per-node 16 \
  --same-module-max-module-size 512 \
  --dependency-source jixia_merged_jsonl
```

Co-premise edges are optional and use theorem-like `valueReferences`, standard
node filtering, high-frequency hub filtering, and a per-source reference cap.
They are not part of the default graph.

## Cap-Aware Fair810 Interpretation

The public endpoint fair810 cache requested `num_results=100`, but the endpoint
returned exactly 50 candidates per query. Because of that cap:

- `Recall@50` is the primary same-depth comparison.
- Baseline `Recall@100` is `baseline_available_recall@100`, capped at endpoint
  top-50 depth.
- Graph `Recall@100` is
  `expanded_depth_recall@100_from_endpoint_top50_seed`; it is not a graph top100
  versus endpoint top100 comparison.

Two fair810 interpretations are recorded:

```text
artifacts/public_endpoint_graph_eval_fair810_jixia_graph/summary.json
artifacts/public_endpoint_graph_eval_fair810_jixia_graph_append_only/summary.json
```

`replace_tail_preserve_top10` measures whether graph expansion improves top-50
candidate selection while preserving endpoint ranks 1-10. `append_only_preserve_top50`
measures pure expansion beyond the endpoint cap: ranks 1-50 preserve endpoint
top50 exactly and ranks 51-100 are graph-only additions.

## Paper-Aligned MathlibQR Standard Summary

The current evaluation focus is MathlibQR standard mode before MathlibMPR. This
keeps the benchmark aligned with the LeanSearch v2 paper's standard retrieval
table while preserving the cap-aware public-endpoint interpretation above.
MathlibMPR remains out of scope for the graph-standard claims here.

Canonical artifact:

```text
artifacts/mathlibqr_standard_paper_aligned/summary.json
```

Supporting diagnostics:

```text
artifacts/mathlibqr_standard_paper_aligned/head_metric_diagnostics.json
artifacts/mathlibqr_standard_paper_aligned/slice_summary.json
artifacts/mathlibqr_standard_paper_aligned/bootstrap_ci.json
```

The paper-aligned metric set is `nDCG@1`, `nDCG@5`, `nDCG@10`, `Recall@10`,
`Recall@50`, and `Recall@100`. The canonical summary is generated from cached
fair810 per-query rows only; it does not call the public endpoint, start a
server, or rescore reranker pairs.

```text
public_order_baseline       nDCG@1=0.4012345679012346  nDCG@5=0.5452435133415555  nDCG@10=0.5681532094908057  Recall@10=0.7407407407407407  Recall@50=0.782716049382716   Recall@100=0.782716049382716
local_rerank_endpoint_top50 nDCG@1=0.4691358024691358  nDCG@5=0.5901852447517381  nDCG@10=0.6062083443978155  Recall@10=0.7432098765432099  Recall@50=0.782716049382716   Recall@100=0.782716049382716
local_rerank_dep_only       nDCG@1=0.47530864197530864 nDCG@5=0.607976741844735   nDCG@10=0.6309056774844872  Recall@10=0.7950617283950617  Recall@50=0.9246913580246914  Recall@100=0.9543209876543209
```

Primary graph delta, `local_rerank_dep_only - local_rerank_endpoint_top50`:

```text
nDCG@1=+0.006172839506172867
nDCG@5=+0.01779149709299699
nDCG@10=+0.02469733308667177
Recall@10=+0.051851851851851816
Recall@50=+0.14197530864197538
Recall@100=+0.17160493827160495
```

The `Recall@50` comparison is the primary fair same-cutoff result. The
`Recall@100` result is graph-expanded depth from endpoint-top50 seeds, not a
graph top100 versus endpoint top100 comparison.

Head diagnostics for C-B: `nDCG@1` has 5 wins, 0 losses, 805 ties; `nDCG@5`
has 27 wins, 9 losses, 774 ties; `nDCG@10` has 42 wins, 11 losses, 757 ties.
All 27 `nDCG@5` wins come from graph-only ground-truth declarations entering
the top 5; the 9 `nDCG@5` losses have graph-only candidates in C's top 5.

Slice diagnostics are complete for difficulty, ground-truth declaration kind,
and query style. The strongest `nDCG@5` C-B gains are on Hard queries
(`+0.0314044760502386`) and "other" ground-truth declarations
(`+0.04644956792930902`); theorem-only `nDCG@5` is tied, so aggregate claims
should say "ground-truth declarations" rather than theorem-specific gains.

The paired bootstrap for C-B uses 10,000 resamples with seed `20260626`.
The 95% confidence intervals are positive for all paper metrics:
`nDCG@1 [0.0012345679012345679, 0.012345679012345678]`,
`nDCG@5 [0.010264124953173566, 0.026067844437114632]`,
`nDCG@10 [0.016906899872783664, 0.03318414532306213]`,
`Recall@10 [0.037037037037037035, 0.06790123456790123]`,
`Recall@50 [0.11851851851851852, 0.16666666666666666]`, and
`Recall@100 [0.145679012345679, 0.19753086419753085]`.

## Local Paper-Style Standard Reproduction

The local paper-style standard reproduction now runs without starting FastAPI or
calling the public endpoint. It uses the local cuVS index, official released
JSONL hydration, Qwen3-Embedding-8B query embeddings, and Qwen3-Reranker-8B
reranking sequentially on physical GPU5.

Canonical artifacts:

```text
artifacts/mathlibqr_local_paper_style/local_standard_summary.json
artifacts/mathlibqr_local_paper_style_graph/summary.json
artifacts/mathlibqr_local_paper_style_graph/bootstrap_ci.json
artifacts/mathlibqr_local_paper_style/comparison_to_endpoint_and_paper.json
```

Run settings:

```text
candidate_top_k_before_rerank=100
graph_artifact=artifacts/graph_standard_real/jixia_merged_graph_dep_only
graph_expand_m=200
final_top_k=100
CUDA_VISIBLE_DEVICES=5
```

Full fair810 results:

```text
L  local_paper_style_standard                nDCG@1=0.47160493827160493 nDCG@5=0.5964465678902185 nDCG@10=0.6164897740971484 Recall@10=0.7654320987654321 Recall@50=0.8209876543209876 Recall@100=0.8271604938271605
LG local_paper_style_standard_dep_only_graph nDCG@1=0.4728395061728395  nDCG@5=0.6044420087670207 nDCG@10=0.6288468980056123 Recall@10=0.7938271604938272 Recall@50=0.8987654320987655 Recall@100=0.9469135802469136
```

Primary local graph delta, `LG - L`:

```text
nDCG@1=+0.0012345679012345512
nDCG@5=+0.007995440876802151
nDCG@10=+0.012357123908463885
Recall@10=+0.02839506172839512
Recall@50=+0.07777777777777783
Recall@100=+0.11975308641975313
```

The paired bootstrap for LG-L uses 10,000 resamples with seed `20260626`.
The 95% confidence intervals are nonnegative or positive for the paper metrics:
`nDCG@1 [0.0, 0.003703703703703704]`,
`nDCG@5 [0.0036079233689463456, 0.013218185768870325]`,
`nDCG@10 [0.007268716027837607, 0.017943095348005485]`,
`Recall@10 [0.01728395061728395, 0.040740740740740744]`,
`Recall@50 [0.06049382716049383, 0.0962962962962963]`, and
`Recall@100 [0.09753086419753086, 0.1419753086419753]`.

The local standard L is close to the paper reference on head metrics, but it is
not labeled as an exact paper reproduction. Relative to the paper reference
(`nDCG@1=0.470`, `nDCG@5=0.601`, `nDCG@10=0.623`,
`Recall@10=0.780`, `Recall@50=0.847`, `Recall@100=0.858`), L is slightly
higher at `nDCG@1` and lower on the other listed metrics. LG exceeds the paper
reference on all listed metrics except for the caveat that this is a graph
augmentation experiment over the local candidate pool, not the paper's original
system.

The endpoint-seed B/C comparison remains useful but is not interchangeable with
L/LG. B and C start from the public endpoint's actual top-50 cap; L and LG start
from locally generated Qwen3-Embedding-8B + cuVS candidates. The main local claim
is therefore LG-L, while the endpoint-seed claim remains C-B under the cap-aware
interpretation above.

## nDCG@50 And Candidate-Budget Fairness

`nDCG@50` is now recorded as a supplemental MathlibQR standard-mode metric. It
is not reported in the LeanSearch v2 paper table. Because MathlibQR has one
ground-truth declaration per query, `nDCG@50` is `1/log2(rank+1)` when the
ground-truth declaration appears at rank 50 or better, and `0` otherwise.

Canonical artifacts:

```text
artifacts/mathlibqr_ndcg50_budget/ndcg50_summary.json
artifacts/mathlibqr_ndcg50_budget/ndcg50_diagnostics.json
artifacts/mathlibqr_ndcg50_budget/bootstrap_ci.json
artifacts/mathlibqr_ndcg50_budget/candidate_budget_summary.json
artifacts/mathlibqr_ndcg50_budget/local_standard_alignment_audit.json
artifacts/mathlibqr_ndcg50_budget/graph_budget_sweep.json
```

Updated full fair810 local metrics with `nDCG@50`:

```text
L  local_paper_style_standard                nDCG@1=0.47160493827160493 nDCG@5=0.5964465678902185 nDCG@10=0.6164897740971484 nDCG@50=0.6297177218349248 Recall@10=0.7654320987654321 Recall@50=0.8209876543209876 Recall@100=0.8271604938271605
LG local_paper_style_standard_dep_only_graph nDCG@1=0.4728395061728395  nDCG@5=0.6044420087670207 nDCG@10=0.6288468980056123 nDCG@50=0.6525717032174666 Recall@10=0.7938271604938272 Recall@50=0.8987654320987655 Recall@100=0.9469135802469136
```

Primary local delta, `LG - L`:

```text
nDCG@1=+0.0012345679012345512
nDCG@5=+0.007995440876802151
nDCG@10=+0.012357123908463885
nDCG@50=+0.0228539813825418
Recall@10=+0.02839506172839512
Recall@50=+0.07777777777777783
Recall@100=+0.11975308641975313
```

Endpoint-seed supplemental delta, `C - B`, includes
`nDCG@50=+0.04376777256102682`. It remains a cap-aware endpoint-top50-seed
comparison, not a graph top100 versus endpoint top100 comparison.

The paired bootstrap with 10,000 resamples and seed `20260626` gives:

```text
C-B nDCG@50 mean=+0.04376777256102696 95% CI=[0.03500080809672433, 0.053057240328012505]
LG-L nDCG@50 mean=+0.022853981382541765 95% CI=[0.01696042056727502, 0.02922975016634943]
```

The `LG-L` `nDCG@50` diagnostic has `63` wins, `10` losses, and `737` ties.
All `63` wins are already captured by `Recall@50` wins; the `10` losses are
rank degradations within top50 without a `Recall@50` loss.

Candidate-budget fairness uses local cuVS candidate pools and local reranking,
not public endpoint calls. The fair810 decision artifact reports:

```text
LG50_g200 - L50   nDCG@10=+0.02570076467245419  nDCG@50=+0.04444309461253371  Recall@50=+0.14197530864197538  Recall@100=+0.16913580246913584
LG50_g200 - L200  nDCG@10=+0.0077316686164322634 nDCG@50=+0.020264090469667928 Recall@50=+0.07777777777777783 Recall@100=+0.09382716049382711
```

`LG50_g200` therefore beats the larger cuVS-only `L200` baseline on the
primary nDCG@10, nDCG@50, and Recall@50 criteria while using a comparable
candidate budget (`197.316` average graph union size versus `200` L200
candidates).

The local standard alignment audit passed with no mismatches. It records the
standard query embedding template, cuVS corpus construction template, Qwen3
reranker prompt template, normalized query embeddings, exact `310579` local
corpus node count, fair810 query count, matching declaration-name
normalization, and theorem proof values excluded from reranker input.

The graph budget sweep used the winning `L50` seed pool and dep-only graph:

```text
graph_expand_m=50   nDCG@10=0.6270782584434168 nDCG@50=0.6538660843886017 Recall@50=0.9123456790123456 Recall@100=0.9259259259259259 avg_union=75.85185185185185
graph_expand_m=100  nDCG@10=0.6290400829742656 nDCG@50=0.6572779533503657 Recall@50=0.9246913580246914 Recall@100=0.9444444444444444 avg_union=104.39506172839506
graph_expand_m=200  nDCG@10=0.6303734260477426 nDCG@50=0.6588470709846844 Recall@50=0.9246913580246914 Recall@100=0.9518518518518518 avg_union=197.31604938271605
graph_expand_m=500  nDCG@10=0.6298795227948789 nDCG@50=0.6583534442109221 Recall@50=0.9246913580246914 Recall@100=0.9543209876543209 avg_union=455.7320987654321
graph_expand_m=1000 nDCG@10=0.6298795227948789 nDCG@50=0.6578517444784667 Recall@50=0.9222222222222223 Recall@100=0.9530864197530864 avg_union=773.7864197530864
```

Recommended default for local reranked MathlibQR standard-mode graph
experiments: `candidate_top_k_before_rerank=50`, `graph_expand_m=200`,
`final_top_k=100`, dep-only Jixia graph, Qwen3 reranker. Larger expansions do
not improve the primary nDCG@10/nDCG@50/Recall@50 tuple; they only add rerank
budget and at most small Recall@100 movement. Sweep runtime should be read with
the recorded cache diagnostics because smaller sweep points were cache-hot.

## Semantic kNN Status

Semantic kNN edges are implemented as an optional experimental edge type and
have now been built over the full 310,579-node standard corpus. They are not a
recommended default because neither the no-reranker nor local-reranker fair810
evaluations beat the dep-only Jixia graph on the primary dep-vs-semantic
criteria.

The local embedding model was loaded from:

```text
/data2/yihan/models/Qwen3-Embedding-8B
```

GPU commands must run only on an empty physical GPU5:

```bash
CUDA_VISIBLE_DEVICES=5 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  conda run -n mtgraph python scripts/reproduce_semantic_knn.py model-smoke
```

The completed CPU/GPU smoke stages are recorded under:

```text
artifacts/semantic_knn/model_smoke.json
artifacts/semantic_knn/qwen3_embedding_8b/full_310579/manifest.json
```

Full semantic artifacts:

```text
artifacts/graph_standard_real/semantic_knn_directed_k16
artifacts/graph_standard_real/semantic_knn_mutual_k16
artifacts/graph_standard_real/dep_only_semantic_directed_w001
artifacts/graph_standard_real/dep_only_semantic_directed_w005
artifacts/graph_standard_real/dep_only_semantic_mutual_w001
artifacts/graph_standard_real/dep_only_semantic_mutual_w005
```

No-reranker cap-aware fair810 ablation:

```text
artifacts/public_endpoint_graph_eval_fair810_semantic_knn_ablation/summary.json
```

In that ablation, dep-only reached same-depth `Recall@50=0.7876543209876543`
and expanded `Recall@100_from_endpoint_top50_seed=0.8814814814814815`.
Semantic-only and dep+semantic profiles were flat-to-worse versus dep-only; no
semantic profile improved same-depth `Recall@50`.

## Local Rerank Experiment

The reranker-aware semantic kNN evaluation uses only cached public endpoint
fair810 results and local models:

```text
/data2/yihan/models/Qwen3-Reranker-8B
artifacts/public_endpoint_graph_eval_fair810_semantic_knn_gpu5_rerank/summary.json
```

It compares:

- `public_order_baseline`: cached public endpoint order.
- `local_rerank_endpoint_top50`: local rerank of endpoint top50 candidates.
- `local_rerank_dep_only`: endpoint top50 plus dep-only graph candidates.
- `local_rerank_semantic_only`: endpoint top50 plus semantic kNN candidates.
- `local_rerank_dep_semantic`: endpoint top50 plus dep-only and semantic kNN
  candidates.

The primary semantic kNN rerank delta is
`local_rerank_dep_semantic - local_rerank_dep_only`, not a comparison against
public endpoint order. Full fair810 results:

```text
public_order_baseline:      Recall@10=0.7407407407407407  Recall@50=0.782716049382716   Recall@100=0.782716049382716   nDCG@10=0.5681532094908057
local_rerank_endpoint_top50 Recall@10=0.7432098765432099  Recall@50=0.782716049382716   Recall@100=0.782716049382716   nDCG@10=0.6062083443978155
local_rerank_dep_only       Recall@10=0.7950617283950617  Recall@50=0.9246913580246914  Recall@100=0.9543209876543209  nDCG@10=0.6309056774844872
local_rerank_semantic_only  Recall@10=0.7679012345679013  Recall@50=0.8493827160493828  Recall@100=0.8666666666666667  nDCG@10=0.6167923476761981
local_rerank_dep_semantic   Recall@10=0.7925925925925926  Recall@50=0.8950617283950617  Recall@100=0.937037037037037   nDCG@10=0.6279421026496855
```

Primary E-C delta:

```text
Recall@10=-0.0024691358024691024
Recall@50=-0.029629629629629672
Recall@100=-0.01728395061728394
nDCG@10=-0.0029635748348016966
```

Secondary guardrails under
`artifacts/public_endpoint_graph_eval_fair810_semantic_knn_gpu5_rerank/guardrails/`
also do not recover a semantic gain. `preserve_top1`, `preserve_top3`, and
`preserve_top10` all keep E-C `Recall@50=-0.029629629629629672`; top10 preserves
head `Recall@10` and `nDCG@10` exactly but still loses depth recall.

Recommendation: keep `artifacts/graph_standard_real/jixia_merged_graph_dep_only`
as the recommended default. Keep semantic kNN graph builders and artifacts as
optional experimental ablations only. Use only `CUDA_VISIBLE_DEVICES=5` on an
empty physical GPU5, do not start FastAPI, and do not run `scripts/serve.sh` for
offline reranker experiments.

## Dep + Semantic Fusion Optimization

The dep+semantic optimization pass asks whether semantic kNN can be used as a
controlled complement to dep-only rather than as a naive extra candidate source.
The current artifact set is:

```text
artifacts/dep_semantic_fusion/complementarity_diagnostics.json
artifacts/dep_semantic_fusion/complementarity_examples.jsonl
artifacts/dep_semantic_fusion/source_labeled_pools/fair810.jsonl
artifacts/dep_semantic_fusion/features_fair810.jsonl
artifacts/dep_semantic_fusion/semantic_budget_sweep.json
artifacts/dep_semantic_fusion/fusion_grid_summary.json
artifacts/dep_semantic_fusion/conditional_semantic_summary.json
artifacts/dep_semantic_fusion/semantic_anchor_then_dep_summary.json
artifacts/dep_semantic_fusion/bootstrap_ci.json
```

The pass is offline and cache-based: it reuses existing fair810 B/C/D/E
per-query outputs and cached Qwen3-Reranker-8B scores. It does not call the
public endpoint, start a local server, run `scripts/serve.sh`, download models,
or rerun Jixia.

Complementarity diagnostics show that semantic has a small unique signal but
also introduces noise. Semantic-only D rescues over dep-only C at `@10/@50/@100`
are `6/10/10`, while C rescues over D are `28/71/81`. The oracle best of C or D
improves over C by `nDCG@10=+0.004379223988300152`,
`nDCG@50=+0.0055587493091584506`, and `Recall@50=+0.012345679012345623`,
confirming some complementarity. Naive E still loses to C:
`nDCG@10=-0.0029635748348016966`, `nDCG@50=-0.008303323527269035`,
`Recall@50=-0.029629629629629672`, and `Recall@100=-0.01728395061728394`.
The diagnostics also record `13` semantic-only ground-truth declarations present
but ranked too low, and `79` cases where semantic candidates displaced a
dep-only ground truth downward.

All requested full semantic graph profiles now exist over the 310,579-node
corpus and have no text-inferred edges:

```text
semantic_knn_mutual_k16
semantic_knn_mutual_k8
semantic_knn_directed_k16
semantic_knn_directed_k16_similarity_p75
semantic_knn_directed_k16_similarity_p90
```

Only `semantic_mutual_k16` currently has a cached source-labeled rerank pool in
`artifacts/dep_semantic_fusion/semantic_budget_sweep.json`. The other graph
profiles are recorded as graph-artifact-available but rerank-pool-missing, so
they are not scored in the cache-only fusion table.

The best available semantic budget setting is `semantic_mutual_k16`,
`dep_expand_m=100`, `semantic_expand_m=5`. It is not recommended:
`nDCG@10=-0.0029635748348016966`, `nDCG@50=-0.0018445648137410675`,
`Recall@50=+0.0037037037037036535` versus dep-only. The fusion grid selected
`Qwen_dep_sem_penalty_0.2_0.03_0.1` on dev, but it failed eval:
`nDCG@10=-0.0025038233892372697`, `nDCG@50=-0.007509977098569709`,
`Recall@50=-0.027848101265822822`. Full fair810 for the selected variant had
`nDCG@10=+0.003952410053103761`, `nDCG@50=-0.0021704467272386507`, and
`Recall@50=-0.025925925925925908`; the bootstrap CI for `Recall@50` was
negative, `[-0.040740740740740744, -0.011111111111111112]`.

Conditional semantic activation found a theorem-only diagnostic improvement
(`Recall@50=+0.00864197530864197`, `nDCG@50=+0.003557700549131182`), but this
is a cache-only slice result and not enough to change the default. The
semantic-anchor-then-dep proxy was tied with dep-only. Recommendation remains:
keep dep-only Jixia graph as the default and treat semantic fusion as an
experimental follow-up unless a new held-out rerank pool beats dep-only under
the documented decision rule.

## Dependency Edge Refinement And Budget Fairness

The dep+semantic fusion conclusion is now final for the current artifact set:
semantic-only has signal, but it is weaker than dep-only; naive dep+semantic and
the tuned dep+semantic fusion grid did not beat dep-only on held-out eval; and
semantic kNN remains optional conditional/fallback machinery rather than a
default graph source.

| system | nDCG@10 | nDCG@50 | Recall@50 | Recall@100 | recommendation |
| --- | ---: | ---: | ---: | ---: | --- |
| C dep-only | 0.6309056774844872 | 0.6597074319557046 | 0.9246913580246914 | 0.9543209876543209 | default semantic comparison baseline |
| D semantic-only | 0.6167923476761981 | 0.6357405903173907 | 0.8493827160493828 | 0.8666666666666667 | weaker than dep-only |
| E dep+semantic | 0.6279421026496855 | 0.6514041084284355 | 0.8950617283950617 | 0.937037037037037 | worse than dep-only |
| best tuned dep+semantic | 0.634858087537591 | 0.6575369852284659 | 0.8987654320987655 | 0.9432098765432099 | not recommended; eval Recall@50 loss |

Dependency-edge refinement artifacts are under:

```text
artifacts/dep_edge_refinement/graph_profile_summary.json
artifacts/dep_edge_refinement/fair810_summary.json
artifacts/candidate_budget_fairness/summary.json
artifacts/dep_graph_rank_fusion/summary.json
artifacts/dep_optimization_bootstrap/summary.json
artifacts/conditional_semantic_followup/summary.json
```

The refined graph profiles are built from the existing standard-aligned Jixia
input:

```text
data/corpus_jixia_mathlib_v4_28_refs/merged/mathlib_declarations.standard_aligned.graph_input.jsonl
```

No Jixia extraction was rerun. The accidental cuVS metadata source was rejected
because it has no `typeReferences`/`valueReferences` fields.

Fair810 profile results use local MathlibQR standard mode, cuVS top50 seeds,
`graph_expand_m=200`, Qwen3-Reranker-8B, `final_top_k=100`, and physical GPU4
only. Current dep-only default is the equal type+value Jixia dep graph. Deltas
below are versus that default:

| profile | nDCG@10 | nDCG@50 | Recall@50 | Recall@100 | delta nDCG@10 | delta Recall@50 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| type_references_only | 0.6313874987154708 | 0.660077291042927 | 0.928395061728395 | 0.9567901234567902 | +0.0010140726677282386 | +0.0037037037037036535 |
| type_idf | 0.6313874987154708 | 0.6600479104160321 | 0.928395061728395 | 0.9567901234567902 | +0.0010140726677282386 | +0.0037037037037036535 |
| type025_value1 | 0.6298549142207187 | 0.6591997160916228 | 0.9271604938271605 | 0.9543209876543209 | -0.0005185118270238931 | +0.0024691358024691024 |
| type_value_idf | 0.6296932725496428 | 0.6590217709471866 | 0.9271604938271605 | 0.9530864197530864 | -0.0006801534980998003 | +0.0024691358024691024 |
| type_value_equal | 0.6303734260477426 | 0.6588470709846844 | 0.9246913580246914 | 0.9518518518518518 | 0.0 | 0.0 |
| generated_penalized_dep_only | 0.6303734260477426 | 0.6588470709846844 | 0.9246913580246914 | 0.9518518518518518 | 0.0 | 0.0 |
| hub_filtered_dep_only | 0.6191154885821559 | 0.6419122922030382 | 0.8753086419753087 | 0.8975308641975308 | -0.011257937465586676 | -0.04938271604938271 |
| value_references_only | 0.6184515035915757 | 0.638106920453908 | 0.8592592592592593 | 0.8691358024691358 | -0.011921922456166856 | -0.0654320987654321 |
| value_idf | 0.6179739075332615 | 0.6376274322742648 | 0.8580246913580247 | 0.8679012345679012 | -0.012399518514481067 | -0.06666666666666665 |

No refined dependency-edge profile meets the replacement decision threshold:
the best profile by primary tuple is `type_references_only`, but its
`nDCG@10=+0.0010140726677282386` and `Recall@50=+0.0037037037037036535` gains
are below the `+0.005` recommendation threshold. Keep the current dep-only
default graph.

Candidate-budget fairness remains favorable to graph expansion. The fair810
summary in `artifacts/candidate_budget_fairness/summary.json` reports:

| comparison | delta nDCG@10 | delta nDCG@50 | delta Recall@50 | delta Recall@100 |
| --- | ---: | ---: | ---: | ---: |
| LG50_g200 - L50 | +0.02570076467245419 | +0.04444309461253371 | +0.14197530864197538 | +0.16913580246913584 |
| LG100_g200 - L100 | +0.012357123908463885 | +0.0228539813825418 | +0.07777777777777783 | +0.11975308641975313 |
| LG50_g200 - L200 | +0.0077316686164322634 | +0.020264090469667928 | +0.07777777777777783 | +0.09382716049382711 |
| LG100_g500 - L200 | +0.007610009909808757 | +0.016023669480816904 | +0.05802469135802468 | +0.09506172839506166 |

Dep-only graph-rank fusion was evaluated as a cache-only top100 rerank-pool
diagnostic in `artifacts/dep_graph_rank_fusion/summary.json`. The selected
variant is `Qwen_plus_PPR_0.03`. On the declaration-held-out eval split, it
improves over Qwen-only by `nDCG@10=+0.008434305696011668`,
`nDCG@50=+0.007192592564809974`, and `Recall@50=0.0`, so it passes the
diagnostic decision rule. Full fair810 diagnostic deltas are
`nDCG@10=+0.007595318771886683`, `nDCG@50=+0.006947938135694498`, and
`Recall@50=+0.0012345679012345512`. Bootstrap over fair810 has
`nDCG@10` mean `+0.007595318771886877` with 95% CI
`[-0.000369586754754327, 0.015559268547263404]`, and `nDCG@50` mean
`+0.006947938135694582` with 95% CI
`[-0.0009408236542917782, 0.01477709977851124]`.

Recommendation: do not replace the graph artifact default with a refined edge
profile. The best new candidate is a scoring-layer diagnostic,
`Qwen_plus_PPR_0.03`, not a new graph artifact. Keep
`artifacts/graph_standard_real/jixia_merged_graph_dep_only` as the default graph
artifact, and treat dep-rank fusion as the next implementation candidate only
after a non-cache-only rerank-pool integration confirms the held-out gain.

The optional conditional semantic follow-up was rerun on the
declaration-held-out eval split in
`artifacts/conditional_semantic_followup/summary.json`. The best condition is
still theorem-only, with eval deltas `nDCG@10=+0.0017984754335145237`,
`nDCG@50=+0.0024136590607469754`, and `Recall@50=+0.005063291139240422`.
This is useful as a fallback diagnostic, not a default semantic recommendation.

## MathlibQR 10h Standard Optimization

The 10h standard-optimization wrapper collects the completed local artifacts
under one audit namespace:

```text
artifacts/mathlibqr_10h_standard_optimization/summary.json
artifacts/mathlibqr_10h_standard_optimization/ndcg50_summary.json
artifacts/mathlibqr_10h_standard_optimization/candidate_budget/fair810_summary.json
artifacts/mathlibqr_10h_standard_optimization/graph_budget_sweep/summary.json
artifacts/mathlibqr_10h_standard_optimization/dep_edge_refinement/fair810_summary.json
artifacts/mathlibqr_10h_standard_optimization/dep_rank_fusion/fusion_summary.json
artifacts/mathlibqr_10h_standard_optimization/bootstrap_best_variant.json
```

It is CPU/cache-only: no new server, public endpoint, model download, or Jixia
extraction is involved. The active GPU approval for new work was physical GPUs
0-4, but no new GPU stage was needed because all required fair810 runs already
had passed artifacts.

All phase flags in the top-level summary are `PASSED`. Candidate-budget fairness
confirms that graph expansion beats larger cuVS-only pools:

| comparison | delta nDCG@10 | delta nDCG@50 | delta Recall@50 | delta Recall@100 |
| --- | ---: | ---: | ---: | ---: |
| LG50_g200 - L50 | +0.02570076467245419 | +0.04444309461253371 | +0.14197530864197538 | +0.16913580246913584 |
| LG100_g200 - L100 | +0.012357123908463885 | +0.0228539813825418 | +0.07777777777777783 | +0.11975308641975313 |
| LG50_g200 - L200 | +0.0077316686164322634 | +0.020264090469667928 | +0.07777777777777783 | +0.09382716049382711 |
| LG100_g500 - L200 | +0.007610009909808757 | +0.016023669480816904 | +0.05802469135802468 | +0.09506172839506166 |

The graph-budget sweep recommends `graph_expand_m=200` as the default and
`graph_expand_m=500` as the high-recall setting. The default has
`nDCG@10=0.6303734260477426`, `nDCG@50=0.6588470709846844`,
`Recall@50=0.9246913580246914`, and `Recall@100=0.9518518518518518`.
The high-recall setting keeps the same `Recall@50` and raises `Recall@100` to
`0.9543209876543209`, but slightly lowers nDCG.

Dependency-edge refinement did not replace the graph artifact. The fair810 best
profile is `type_references_only`, but its gains over the current dep-only
default are below the replacement threshold:
`nDCG@10=+0.0010140726677282386`, `nDCG@50=+0.0012302200582425815`,
`Recall@50=+0.0037037037037036535`. Existing refined graph artifacts are also
exposed under `artifacts/graph_standard_real/dep_edge_refinement/`.

The best new optimization candidate is the dep-only rank-fusion scoring layer
`Qwen_plus_PPR_0.03`. It passes the held-out eval decision rule with
`nDCG@10=+0.008434305696011668`, `nDCG@50=+0.007192592564809974`, and no
`Recall@50` loss versus Qwen-only over the same dep-only candidate union. Full
fair810 diagnostic deltas are `nDCG@10=+0.007595318771886683`,
`nDCG@50=+0.006947938135694498`, and `Recall@50=+0.0012345679012345512`.
Bootstrap CIs still cross zero for the nDCG metrics, so this is a promising
scoring-layer default candidate rather than a new graph artifact.

Recommended graph artifact remains:

```text
artifacts/graph_standard_real/jixia_merged_graph_dep_only
```

Recommended candidate-expansion configuration remains local cuVS top50 plus
dep-only `graph_expand_m=200`, `final_top_k=100`, with semantic kNN disabled by
default. The next implementation candidate is to integrate and revalidate
`Qwen_plus_PPR_0.03` as the dep-only rank-fusion scorer.

## MathlibQR Fixed-Budget Dep-Graph Optimization

The fixed-budget optimization namespace is:

```text
artifacts/mathlibqr_fixed_budget_dep_optimization/summary.json
artifacts/mathlibqr_fixed_budget_dep_optimization/current_baseline_snapshot.json
artifacts/mathlibqr_fixed_budget_dep_optimization/fusion_expansion/summary.json
artifacts/mathlibqr_fixed_budget_dep_optimization/candidate_pruning/summary.json
artifacts/mathlibqr_fixed_budget_dep_optimization/dep_edge_refinement/fair810_summary.json
artifacts/mathlibqr_fixed_budget_dep_optimization/graph_evidence_prompt/stage_50_summary.json
artifacts/mathlibqr_fixed_budget_dep_optimization/combined_best/summary.json
artifacts/mathlibqr_fixed_budget_dep_optimization/bootstrap_best_variant.json
```

This pass freezes the graph budget: local cuVS top50 seeds, the dep-only Jixia
graph artifact, `graph_expand_m=200`, `final_top_k=100`, semantic kNN disabled,
and no graph-budget sweep. The wrapper is CPU/cache-only and uses the existing
fixed `top50_g200` per-query records, so no server, public endpoint, model
download, Jixia extraction, semantic graph, or new GPU job was involved.

The fixed Qwen-only baseline over the dep-only graph-expanded pool is:

| system | nDCG@1 | nDCG@5 | nDCG@10 | nDCG@50 | Recall@10 | Recall@50 | Recall@100 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| QwenOnly fixed top50 + dep g200 | 0.47160493827160493 | 0.6074874200986632 | 0.6303734260477426 | 0.6588470709846844 | 0.7962962962962963 | 0.9246913580246914 | 0.9518518518518518 |

The expanded scoring-layer grid selected `Qwen_plus_PPR_zscore_0.005` on the
declaration-held-out split with eval deltas versus Qwen-only:
`nDCG@10=+0.007561490338124921`, `nDCG@50=+0.00849973698409956`, and
`Recall@50=+0.0024630541871920597`. Full fair810 diagnostic deltas are
`nDCG@10=+0.008556498579343264`, `nDCG@50=+0.008249059346149723`, and
`Recall@50=+0.0037037037037036535`. Its fair810 metrics are
`nDCG@10=0.6389299246270859`, `nDCG@50=0.6670961303308341`, and
`Recall@50=0.928395061728395`.

The paired bootstrap for `Qwen_plus_PPR_zscore_0.005 - QwenOnly` used 10,000
resamples with seed `20260628`. `nDCG@10` mean is
`+0.008556498579343149` with 95% CI
`[-0.0023118750803675456, 0.019574747641674307]`; `nDCG@50` mean is
`+0.00824905934614954` with 95% CI
`[-0.00256811825310043, 0.019286311452186764]`; `Recall@50` mean is
`+0.003703703703703704` with 95% CI `[0.0, 0.008641975308641974]`.
Because the nDCG confidence intervals cross zero, this is an optional
scoring-layer candidate requiring revalidation, not the production default.

Candidate pruning/source balancing was also evaluated as a cache-only
post-score diagnostic over the returned top100 pool. No pruning variant beat
the current fixed pool on eval; the selected diagnostic variant,
`kind_balanced_graph`, has zero delta on all tracked fair810 metrics and is not
recommended.

Dependency-edge refinement is carried forward from the existing fixed-budget
dep-edge artifacts. The best fair810 profile remains `type_references_only`,
but it is still below the `+0.005` replacement threshold, so the default graph
artifact does not change.

The graph-evidence prompt phase is blocked as
`BLOCKED_REQUIRES_NEW_RERANKING`: no cached Qwen scores exist for the prompt
variants. Running it requires an explicit fresh local reranking stage on the
approved GPUs.

Current fixed-budget recommendation:

```text
candidate_top_k_before_rerank = 50
graph_artifact = artifacts/graph_standard_real/jixia_merged_graph_dep_only
graph_expand_m = 200
final_top_k = 100
rank_fusion_variant = QwenOnly_current_default
optional_rank_fusion_candidate = Qwen_plus_PPR_zscore_0.005
semantic_knn = disabled
```

## Local Dual-Server A/B

The local endpoint deployment was validated with two live FastAPI server
instances:

| server | physical GPUs | port | config |
| --- | --- | ---: | --- |
| baseline standard | `0,1` | 8000 | `config.local.baseline.yaml` |
| graph-augmented standard | `2,3` | 8001 | `config.local.graph.yaml` |

Both servers passed `/health`, one-query smoke, and a behavior-preservation
check showing that `graph_augment=false` on the graph server matches the
baseline top10 for the deterministic 5-query set. Graph augmentation remains
request opt-in; the graph server request must pass `graph_augment=true`.

The live fair810 A/B artifacts are under:

```text
artifacts/local_dual_server_ab/stage_50_summary.json
artifacts/local_dual_server_ab/fair810_summary.json
artifacts/local_dual_server_ab/fair810_per_query_baseline.jsonl
artifacts/local_dual_server_ab/fair810_per_query_graph.jsonl
artifacts/local_dual_server_ab/latency_summary.json
artifacts/local_dual_server_ab/comparison_to_offline.json
artifacts/local_dual_server_ab/gpu_process_audit.json
```

The live fair810 request shape pinned `num_results=100` and `retrieve_k=100`
for both systems. The graph request additionally used
`graph_initial_top_n=100`, `graph_expand_m=200`, and `graph_final_top_k=100`.
Both live systems returned a true depth of 100 for all 810 queries.

| live endpoint system | nDCG@1 | nDCG@5 | nDCG@10 | nDCG@50 | Recall@10 | Recall@50 | Recall@100 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline server | 0.4679012345679012 | 0.5958051317944062 | 0.6154454076788494 | 0.6286849358587105 | 0.7654320987654321 | 0.8209876543209876 | 0.8271604938271605 |
| graph server | 0.47530864197530864 | 0.6027400406460232 | 0.6252290999791392 | 0.6481906042541372 | 0.7814814814814814 | 0.8827160493827161 | 0.9185185185185185 |
| graph - baseline | +0.007407407407407418 | +0.006934908851616961 | +0.009783692300289859 | +0.019505668395426667 | +0.016049382716049387 | +0.06172839506172845 | +0.09135802469135801 |

Live graph diagnostics: graph-only candidates entered top1/top5/top10/top50/top100
`3/30/98/989/10631`; graph rescued `13/50/75` queries at
`Recall@10/50/100`, with losses `0/0/1`.

Latency was measured client-side per one-query endpoint call. Baseline median
latency was `2.8220272110775113s` with p95 `3.7474735951516776s`; graph median
latency was `5.643189559690654s` with p95 `7.372475609648973s`.

Compared with cached offline local paper-style artifacts, the live baseline is
close to offline L100 (`nDCG@10=-0.0010443664182990808`, same Recall@50/100).
The live graph endpoint is positive versus the live baseline but below cached
offline LG100_g200 by `nDCG@10=-0.003617798026473107`,
`Recall@50=-0.016049382716049387`, and
`Recall@100=-0.02839506172839512`. The mismatch audit records likely causes:
live recomputation instead of cached scores, request-level graph opt-in, and
the server graph union rerank semantics.

Optional server integration of `Qwen_plus_PPR_0.03` was skipped as
`SKIPPED_PPR_FUSION_SERVER_INTEGRATION_NONTRIVIAL`; the scorer exists in
offline diagnostics but is not already exposed as a safe config-only server
switch.

## Docker Deployment

The deployment target is one unified server per GPU, not two full servers
sharing one GPU. Standard mode and dep-only graph mode are served by the same
`/search` endpoint; deployment configs and request fields choose
`graph_augment=false` or `graph_augment=true`.

The offline asset-bundle deployment package is documented in
`docs/deployment.md` and includes three image flavors:

| flavor | file | large assets included |
| --- | --- | --- |
| slim runtime | `Dockerfile.runtime` | none |
| fat asset image | `Dockerfile.assets` | cuVS, official JSONL, dep-only graph |
| all-in image | `Dockerfile.allin` | cuVS, JSONL, graph, and Qwen models |

The default runtime image includes code, configs, scripts, and pinned
deployment dependencies from `requirements.deploy.txt`. It does not include
models, cuVS, JSONL, graph artifacts, experiment artifacts, or host conda state.
Large assets are mounted read-only or copied through the explicit
`docker_asset_context/` directory for fat/all-in builds.

Current deployment defaults remain:

```text
candidate_top_k_before_rerank = 50
graph_artifact = jixia_merged_graph_dep_only
graph_expand_m = 200
final_top_k = 100
rank_fusion = none
semantic_knn = disabled
```

The optional `rank_fusion=qwen_ppr_zscore` / `ppr_zscore_weight=0.005` config is
available only as an experimental candidate and is not the default because the
fixed-budget bootstrap nDCG confidence intervals crossed zero.

The new offline deployment audit artifacts are:

```text
artifacts/docker_offline_asset_bundle/summary.json
artifacts/docker_offline_asset_bundle/packaging_audit.json
artifacts/docker_offline_asset_bundle/asset_layout.json
artifacts/docker_offline_asset_bundle/asset_tooling_report.json
artifacts/docker_offline_asset_bundle/dependency_audit.json
artifacts/docker_offline_asset_bundle/docker_file_report.json
artifacts/docker_offline_asset_bundle/config_report.json
artifacts/docker_offline_asset_bundle/deploy_scripts_report.json
artifacts/docker_offline_asset_bundle/docker_build_report.json
artifacts/docker_offline_asset_bundle/container_smoke_report.json
artifacts/docker_offline_asset_bundle/deployment_design_answer.md
```

The audit status is `PASSED`. It created a checksum manifest for the local
cuVS/JSONL/graph assets under
`artifacts/docker_offline_asset_bundle/local_asset_manifest/`, ran one-click
download and deploy scripts in dry-run mode, and verified deployment imports and
`pip check`. No public endpoint was called, models were not downloaded, cuVS was
not rebuilt, and Jixia was not rerun.

On the current host, Docker is not installed on `PATH`, so Docker build and
container smoke are recorded as `SKIPPED_DOCKER_DAEMON_UNAVAILABLE` /
`SKIPPED_PENDING_DOCKER_BUILD_OR_RUNTIME`.
