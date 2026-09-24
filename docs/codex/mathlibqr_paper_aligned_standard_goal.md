# MathlibQR Paper-Aligned Standard-Mode Graph Evaluation Goal

## Background

We have completed the graph-standard MVP and semantic kNN reranker-aware evaluation.

Current key verified result on MathlibQR fair810:

A = public_order_baseline
B = local_rerank_endpoint_top50
C = local_rerank_dep_only
D = local_rerank_semantic_only
E = local_rerank_dep_semantic

Full fair810 metrics already recorded:
- B local_rerank_endpoint_top50:
  Recall@10 = 0.7432098765432099
  Recall@50 = 0.782716049382716
  Recall@100 = 0.782716049382716
  nDCG@10 = 0.6062083443978155

- C local_rerank_dep_only:
  Recall@10 = 0.7950617283950617
  Recall@50 = 0.9246913580246914
  Recall@100 = 0.9543209876543209
  nDCG@10 = 0.6309056774844872

- C - B:
  Recall@10 = +0.051851851851851816
  Recall@50 = +0.14197530864197538
  Recall@100 = +0.17160493827160495
  nDCG@10 = +0.02469733308667177

Semantic kNN result:
- semantic-only improves over endpoint baseline but remains below dep-only.
- dep+semantic hurts compared with dep-only.
- semantic kNN is not recommended as the default edge type.

Recommended current default:
- graph artifact:
  artifacts/graph_standard_real/jixia_merged_graph_dep_only
- edge profile:
  dep_only
- ranking:
  Qwen3-Reranker-8B over endpoint actual top50 + graph-expanded candidates

Important cap-aware fact:
- Public endpoint was requested with num_results=100.
- It actually returned exactly 50 candidates per query.
- Therefore endpoint Recall@100 is available-depth capped at 50.
- Recall@50 is the primary same-depth comparison for public-endpoint experiments.
- Graph-expanded Recall@100 is an expanded-depth diagnostic from endpoint-top50 seeds.

## Objective

Refocus the project on MathlibQR + standard mode and align evaluation with the LeanSearch v2 paper.

The paper-style MathlibQR standard-mode table must include:

- nDCG@1
- nDCG@5
- nDCG@10
- Recall@10
- Recall@50
- Recall@100

The immediate priority is to add missing nDCG@1 and nDCG@5 metrics to all relevant MathlibQR standard-mode graph/rerank evaluations, then produce a canonical paper-aligned summary.

Do not work on MathlibMPR in this goal.

## Hard constraints

1. Do not start a local LeanSearch server.
2. Do not run ./scripts/serve.sh.
3. Do not call the public endpoint in bulk.
4. Use cached public endpoint fair810 rows.
5. Use only physical GPU5 for reranking if needed:
   CUDA_VISIBLE_DEVICES=5
6. Use local model path only:
   /data2/yihan/models/Qwen3-Reranker-8B
7. Do not download models.
8. Do not use text-inferred graph artifacts for benchmark claims.
9. Do not rerun Jixia extraction.
10. Do not make semantic kNN default.
11. Keep MathlibMPR out of scope for this goal.
12. The primary benchmark is MathlibQR fair810.

## A. Add paper-aligned metrics everywhere

Update metric computation utilities so that every MathlibQR evaluation can compute:

- nDCG@1
- nDCG@5
- nDCG@10
- Recall@10
- Recall@50
- Recall@100

Optional supplemental metrics:
- Recall@1
- Recall@5

Notes:
- MathlibQR is single-ground-truth query-to-declaration retrieval.
- With binary single-document relevance, nDCG@1 equals Recall@1, but still report nDCG@1 because the paper table reports nDCG@1.
- nDCG@5 is important and must not be omitted.

Add tests for:
1. nDCG@1 on perfect rank-1 hit.
2. nDCG@1 on miss.
3. nDCG@5 with ground truth at ranks 1, 3, 5, and outside top5.
4. nDCG@10 consistency with existing metric implementation.
5. Recall@k behavior when result length is shorter than k.
6. Single-ground-truth duplicate handling.

## B. Backfill existing fair810 summaries

Backfill or regenerate the following artifacts so they include nDCG@1 and nDCG@5:

1. cap-aware replace-tail graph eval:
   artifacts/public_endpoint_graph_eval_fair810_jixia_graph/summary.json

2. append-only graph eval:
   artifacts/public_endpoint_graph_eval_fair810_jixia_graph_append_only/summary.json

3. edge ablation:
   artifacts/public_endpoint_graph_eval_fair810_edge_ablation/summary.json

4. semantic kNN no-reranker ablation:
   artifacts/public_endpoint_graph_eval_fair810_semantic_knn_ablation/summary.json
   if it exists

5. semantic kNN reranker-aware eval:
   artifacts/public_endpoint_graph_eval_fair810_semantic_knn_gpu5_rerank/summary.json

6. guardrail variants:
   artifacts/public_endpoint_graph_eval_fair810_semantic_knn_gpu5_rerank/guardrails/

Do not rescore Qwen reranker pairs if cached scores are sufficient. Recompute metrics from existing per-query ranked lists whenever possible.

## C. Canonical paper-aligned standard-mode summary

Create a canonical artifact:

artifacts/mathlibqr_standard_paper_aligned/summary.json

This summary should compare at least:

A. public_order_baseline
   Cached public endpoint order, actual top50.

B. local_rerank_endpoint_top50
   Public endpoint actual top50 reranked locally by Qwen3-Reranker-8B.

C. local_rerank_dep_only
   Public endpoint actual top50
   + dep-only Jixia graph-expanded candidates
   reranked locally by Qwen3-Reranker-8B.

D. local_rerank_semantic_only
   Optional, if existing artifact is available.

E. local_rerank_dep_semantic
   Optional, if existing artifact is available.

Main comparison:
- C - B

Secondary comparisons:
- B - A
- D - B
- E - C
- E - B

For every system report:
- nDCG@1
- nDCG@5
- nDCG@10
- Recall@10
- Recall@50
- Recall@100

For every delta report:
- nDCG@1 delta
- nDCG@5 delta
- nDCG@10 delta
- Recall@10 delta
- Recall@50 delta
- Recall@100 delta

Also include:
- number of queries
- benchmark name
- fair subset definition
- endpoint requested num_results
- endpoint actual min/median/max result counts
- endpoint_has_true_top100 = false
- graph artifact path
- graph edge profile
- reranker model path
- GPU device if reranker was used
- whether public endpoint was called
- whether cached responses were used

## D. Paper baseline reference table

Include a reference section in the canonical summary with the LeanSearch v2 paper Table 1 values:

LeanSearch v2 rerank paper reference:
- nDCG@1 = 0.470
- nDCG@5 = 0.601
- nDCG@10 = 0.623
- Recall@10 = 0.780
- Recall@50 = 0.847
- Recall@100 = 0.858

Important:
Do not claim exact reproduction of the paper baseline unless a local paper-style standard-mode run is performed.
The current public-endpoint-based setup differs because:
- the public endpoint returned only 50 candidates per query
- public endpoint deployment may differ from the paper local setup
- B reranks endpoint top50 rather than reranking a locally reproduced embedding-retrieval candidate pool

Therefore, comparisons to paper Table 1 should be labeled:
paper_reference_only

The primary claim should remain:
C - B under the same local reranker and same cached endpoint seed pool.

## E. nDCG@1 and nDCG@5 diagnostics

Create:

artifacts/mathlibqr_standard_paper_aligned/head_metric_diagnostics.json

Report for C - B:
- queries where C improves nDCG@1
- queries where C hurts nDCG@1
- queries where C improves nDCG@5
- queries where C hurts nDCG@5
- win/loss/tie counts for nDCG@1, nDCG@5, nDCG@10
- examples of top 20 largest nDCG@5 wins
- examples of top 20 largest nDCG@5 losses
- whether wins come from graph-only candidates entering top5
- whether losses come from graph-only candidates displacing endpoint candidates

Each example should include:
- query id
- query text
- ground-truth declaration
- B top10 names
- C top10 names
- ground-truth rank in B
- ground-truth rank in C
- source label of the ground-truth candidate in C:
  endpoint / graph_only / endpoint_and_graph

## F. Per-slice paper-aligned diagnostics

Produce slice summaries aligned with the paper appendix when data is available.

Slices:
1. difficulty:
   - Easy
   - Hard

2. ground-truth declaration kind:
   - theorem
   - def
   - instance
   - other

3. query style:
   - Lean
   - LaTeX
   - plain text
   - slogan
   - nickname
   - special case

For each slice and each system A/B/C, report:
- nDCG@1
- nDCG@5
- nDCG@10
- Recall@10
- Recall@50
- Recall@100

Save:
artifacts/mathlibqr_standard_paper_aligned/slice_summary.json

If a slice label is missing in the local benchmark file, report:
SKIPPED_MISSING_SLICE_LABELS
and list which labels were unavailable.

## G. Bootstrap confidence intervals

Run paired bootstrap confidence intervals for C - B on fair810.

Metrics:
- nDCG@1
- nDCG@5
- nDCG@10
- Recall@10
- Recall@50
- Recall@100

Use:
- 10,000 bootstrap resamples if cheap
- otherwise 2,000 with a note

Save:
artifacts/mathlibqr_standard_paper_aligned/bootstrap_ci.json

Report:
- mean delta
- 95% confidence interval
- win/loss/tie counts
- random seed

## H. Optional local paper-style standard-mode reproduction

This is optional and should not block metric backfill.

If local cuVS querying and local Qwen3-Embedding-8B are available, implement a sequential offline paper-style standard-mode reproduction on GPU5:

1. Embed MathlibQR queries with local Qwen3-Embedding-8B.
2. Query local cuVS index:
   data/cuvs/mathlib-v4.28.0-rc1/
3. Retrieve top candidates.
4. Rerank candidates with local Qwen3-Reranker-8B.
5. Evaluate with paper-aligned metrics:
   - nDCG@1
   - nDCG@5
   - nDCG@10
   - Recall@10
   - Recall@50
   - Recall@100

Use only:
CUDA_VISIBLE_DEVICES=5

Do not start a server.

Run stages:
- stage_5
- stage_50
- fair810

Save:
artifacts/mathlibqr_standard_paper_aligned/local_paper_style_standard/

If cuVS query backend is unavailable or incompatible, mark:
SKIPPED_LOCAL_PAPER_STYLE_STANDARD_CUVS_QUERY_UNAVAILABLE

If Qwen3-Embedding-8B model is missing, mark:
SKIPPED_LOCAL_PAPER_STYLE_STANDARD_EMBEDDING_MODEL_MISSING

If the local paper-style run succeeds, compare:
- local_paper_style_standard
- local_paper_style_standard + dep_only graph expansion + local reranker

But do not attempt this before sections A-G are complete.

## I. Recommendation rule

The current recommended default remains:

graph edge profile:
dep_only

graph artifact:
artifacts/graph_standard_real/jixia_merged_graph_dep_only

ranking:
Qwen3-Reranker-8B over endpoint top50 + graph-expanded candidates

Do not change this recommendation unless paper-aligned nDCG@1/nDCG@5 diagnostics reveal a serious head-ranking regression.

If C improves nDCG@10 but hurts nDCG@1 or nDCG@5, propose guardrail variants:
- preserve_top1
- preserve_top3
- endpoint-prior fusion
- PPR-rank feature fusion

Do not implement new fusion variants in this goal unless needed to explain the paper-aligned metrics.

## J. Documentation

Update:

- docs/graph_standard.md
- docs/codex/graph_standard_progress.md

Document:
1. why the project is refocusing on MathlibQR + standard mode before MathlibMPR
2. paper-aligned metrics
3. nDCG@1 and nDCG@5 results
4. cap-aware endpoint interpretation
5. C - B as the primary graph delta
6. per-slice results
7. bootstrap confidence intervals
8. whether local paper-style standard reproduction was attempted or skipped

## K. Tests and verification

Run:

conda run -n mtgraph python -m unittest discover -s tests -v

Run:

conda run -n mtgraph python -m compileall src scripts tests

Add tests for:
- nDCG@1
- nDCG@5
- metric backfill from existing per-query ranked files
- paper-aligned summary schema
- candidate depth cap fields
- slice summary generation on a tiny fixture

## Final response requirements

Report:
1. whether nDCG@1 and nDCG@5 were added everywhere
2. artifacts written
3. A/B/C paper-aligned metrics
4. C - B deltas for nDCG@1/5/10 and Recall@10/50/100
5. head-metric diagnostics
6. slice results
7. bootstrap confidence intervals
8. whether local paper-style standard reproduction was attempted
9. if skipped, exact reason
10. tests run
11. recommended default config
12. remaining blockers