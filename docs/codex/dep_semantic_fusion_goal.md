# Dep + Semantic Fusion Optimization Goal

Do not run this goal yet. This file is the planning artifact only.

## Background

Current MathlibQR standard-mode results show:

B = local_rerank_endpoint_top50
C = local_rerank_dep_only
D = local_rerank_semantic_only
E = local_rerank_dep_semantic

C beats B strongly.
D also beats B.
But E is worse than C on full fair810:
- E-C Recall@10 < 0
- E-C Recall@50 < 0
- E-C Recall@100 < 0
- E-C nDCG@10 < 0

This means semantic kNN has signal, but naive dep+semantic fusion introduces noise. The goal is to recover semantic complementarity without degrading dep-only.

Current recommended default remains:
artifacts/graph_standard_real/jixia_merged_graph_dep_only

## Objective

Optimize dep + semantic fusion for MathlibQR standard mode.

The primary question:
Can semantic kNN improve over dep-only when used as a controlled, source-aware, or conditional complement?

Main comparison:
optimized_dep_semantic - dep_only

Do not compare only against local baseline B.

## Hard constraints

1. Do not start a local server.
2. Do not run scripts/serve.sh.
3. Do not call the public endpoint.
4. Use local paper-style standard artifacts and cached local reranker scores when possible.
5. Use only physical GPU4:
   CUDA_VISIBLE_DEVICES=4
6. Use local models only:
   - /data2/yihan/models/Qwen3-Embedding-8B
   - /data2/yihan/models/Qwen3-Reranker-8B
7. Do not download models.
8. Do not rerun Jixia extraction.
9. Do not use text-inferred graph artifacts for benchmark claims.
10. Keep dep-only as default unless optimized dep+semantic beats it on held-out eval.

## A. Complementarity diagnostics

1. Load existing per-query outputs for:
   B, C, D, E

2. Compute:
   - D rescues over C @1/@5/@10/@50/@100
   - C rescues over D @1/@5/@10/@50/@100
   - E losses relative to C @1/@5/@10/@50/@100
   - semantic-only ground truth present in union but ranked too low
   - cases where semantic candidates displace dep-only ground truth downward

3. Compute oracle upper bounds:
   - oracle_best_C_or_D
   - oracle_union_C_D_candidate_hit
   - oracle_best_rank_within_C_union_D

4. Report metrics:
   - nDCG@1/5/10/50
   - Recall@10/50/100
   - win/loss/tie counts

5. Save:
   artifacts/dep_semantic_fusion/complementarity_diagnostics.json
   artifacts/dep_semantic_fusion/complementarity_examples.jsonl

## B. Source-labeled multi-channel candidate pools

Do not mix dep and semantic edges into one PPR graph for the first optimization.

Build candidate pools separately:

- endpoint/cuvS channel
- dep PPR channel
- semantic kNN channel

For every candidate, keep source labels:
- endpoint
- dep_only
- semantic_only
- endpoint_and_dep
- endpoint_and_semantic
- dep_and_semantic
- endpoint_dep_semantic

Save source-labeled per-query candidate pools under:
artifacts/dep_semantic_fusion/source_labeled_pools/

## C. Semantic budget sweep

Use dep-only as the baseline.

Sweep:

dep_expand_m:
- 100
- 200
- 500

semantic_expand_m:
- 0
- 5
- 10
- 20
- 50
- 100

Semantic profiles:
- semantic_mutual_k16
- semantic_mutual_k8
- semantic_directed_k16
- semantic_directed_k16_similarity_p75
- semantic_directed_k16_similarity_p90

For each setting:
- construct endpoint/cuvS + dep + semantic candidate union
- deduplicate by declaration name
- rerank with Qwen3-Reranker-8B
- use cached scores when available

Report:
- nDCG@1
- nDCG@5
- nDCG@10
- nDCG@50
- Recall@10
- Recall@50
- Recall@100
- union size
- semantic-only candidates entering top1/top5/top10/top50/top100
- dep-only candidates entering top1/top5/top10/top50/top100
- semantic rescues/losses relative to dep-only
- runtime

Run:
- stage_50
- fair810 only for promising settings

Save:
artifacts/dep_semantic_fusion/semantic_budget_sweep.json

Decision:
Identify whether any small semantic budget improves over dep-only.

## D. Rank-based fusion features

Extract features for each query-candidate pair:

- qwen_score
- qwen_score_zscore_within_query
- qwen_rank
- cuvs_rank
- cuvs_rank_discount = 1/log2(cuvs_rank+2)
- dep_ppr_rank
- dep_rank_discount = 1/log2(dep_ppr_rank+2)
- dep_ppr_score_zscore
- semantic_rank
- semantic_rank_discount = 1/log2(semantic_rank+2)
- semantic_similarity_score
- semantic_score_percentile
- is_endpoint
- is_dep_only
- is_semantic_only
- is_dep_and_semantic
- candidate_degree_penalty if available

Save:
artifacts/dep_semantic_fusion/features_fair810.jsonl

## E. Fusion model / grid search

Use a deterministic dev/eval split by ground-truth declaration, not by query row, to avoid same-target leakage.

Split:
- 50% declarations dev
- 50% declarations eval
- seed 20260626

Tune on dev only.

Evaluate on eval and full fair810 diagnostics.

Variants:
1. QwenOnly dep-only baseline
2. QwenOnly dep+semantic union
3. RRF(cuvs_rank, dep_rank, semantic_rank)
4. Qwen + lambda_dep * dep_rank_discount
5. Qwen + lambda_sem * semantic_rank_discount
6. Qwen + lambda_dep * dep_rank_discount + lambda_sem * semantic_rank_discount
7. Qwen + cuvs_rank_prior + dep_rank_prior + semantic_rank_prior
8. Qwen + semantic penalty:
   score = qwen_z + dep_bonus + semantic_bonus - penalty * is_semantic_only
9. Qwen tie-breaker:
   use dep/semantic rank only when Qwen scores differ by less than epsilon
10. Qwen promotion threshold:
   semantic-only candidate can enter top10 only if Qwen score is within margin m of the displaced candidate

Grid:
- lambda_dep in {0.01, 0.03, 0.05, 0.1, 0.2}
- lambda_sem in {-0.05, -0.02, 0.0, 0.005, 0.01, 0.03, 0.05}
- cuvs lambda in {0.0, 0.01, 0.03, 0.05}
- penalty in {0.0, 0.01, 0.03, 0.05, 0.1}
- epsilon in {0.001, 0.003, 0.01, 0.03}
- margin in {0.01, 0.03, 0.05, 0.1}

Metrics:
- nDCG@1/5/10/50
- Recall@10/50/100

Save:
artifacts/dep_semantic_fusion/fusion_grid_summary.json

Recommendation rule:
Recommend dep+semantic only if the selected eval variant beats dep-only on:
- nDCG@10 by at least +0.005 without Recall@50 loss, or
- nDCG@50 by at least +0.005 without nDCG@10 loss, or
- Recall@50 by at least +0.005 without nDCG@5/10 loss.

Otherwise keep dep-only default.

## F. Conditional semantic fallback

Evaluate conditional semantic activation.

Use benchmark labels first:
- hard only
- nickname only
- special case only
- plain text only
- def only
- instance only
- theorem only

Then try label-free heuristics:
- low Qwen top1 score
- small Qwen top1-top2 margin
- dep-only fails to add graph-only candidates to top50
- query contains no Lean-like identifiers
- cuVS retrieval confidence low

For each condition:
- apply semantic candidates only when condition is true
- compare against dep-only
- report slice and overall metrics

Save:
artifacts/dep_semantic_fusion/conditional_semantic_summary.json

## G. Semantic-anchor-then-dep experiment

Test semantic as a graph-entry-point finder rather than as a direct candidate source.

Procedure:
1. Use semantic kNN to select anchor declarations from the query.
2. Add top semantic anchors to the seed distribution.
3. Run dep-only PPR from endpoint/cuvS seeds plus semantic anchors.
4. Candidate set comes from dep PPR, not raw semantic candidates.
5. Rerank union with Qwen3-Reranker-8B.

Sweep:
- semantic_anchor_k in {3, 5, 10, 20}
- dep_expand_m in {100, 200, 500}

Compare against dep-only.

Save:
artifacts/dep_semantic_fusion/semantic_anchor_then_dep_summary.json

## H. Bootstrap and diagnostics

For the best dep+semantic candidate if any:
- run 10,000 paired bootstrap resamples for optimized_dep_semantic - dep_only
- metrics:
  nDCG@1/5/10/50
  Recall@10/50/100

Save:
artifacts/dep_semantic_fusion/bootstrap_ci.json

Also save:
- top 30 wins
- top 30 losses
- source labels
- ranks under dep-only and optimized dep+semantic
- whether improvement came from semantic-only or dep-and-semantic candidate

## I. Tests and verification

Add tests for:
- source-label merging
- semantic budget cap
- rank-discount feature extraction
- dev/eval split by declaration
- fusion score computation
- conditional semantic gating
- semantic-anchor-then-dep seed construction

Run:
conda run -n mtgraph python -m unittest discover -s tests -v

Run:
conda run -n mtgraph python -m compileall src scripts tests

## J. Documentation

Update:
- docs/graph_standard.md
- docs/codex/graph_standard_progress.md

Document:
- why semantic-only can beat baseline but dep+semantic can hurt dep-only
- complementarity diagnostics
- best semantic budget, if any
- fusion-grid result
- conditional fallback result
- semantic-anchor-then-dep result
- final recommendation

## Final response requirements

Report:
1. complementarity oracle results
2. whether semantic has unique rescues over dep-only
3. semantic budget sweep results
4. best fusion variant
5. eval-set metrics against dep-only
6. fair810 diagnostic metrics
7. conditional semantic result
8. semantic-anchor-then-dep result
9. bootstrap CI if a best variant exists
10. whether dep+semantic is recommended
11. artifacts written
12. tests run
13. remaining blockers
