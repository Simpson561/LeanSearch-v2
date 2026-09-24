# MathlibQR Fixed-Budget Dep-Graph Optimization Goal

## Context

We are continuing the LeanSearch v2 graph-augmented standard-mode project.

Current user priority:
- Keep focus on MathlibQR + standard mode.
- Do not work on MathlibMPR in this goal.
- Do not focus on server/offline consistency.
- Do not run dual local servers.
- Do not explore semantic kNN for now.
- Do not explore graph budget or dynamic graph_expand_m.
- Use a fixed graph budget.

Fixed default for this goal:
- local cuVS seed pool: top50
- graph artifact:
  artifacts/graph_standard_real/jixia_merged_graph_dep_only
- graph edge profile:
  dep_only
- graph_expand_m:
  200 fixed
- final_top_k:
  100
- semantic kNN:
  disabled
- same-module edges:
  disabled
- co-premise edges:
  disabled
- reverse-dependency edges:
  disabled unless explicitly part of a named diagnostic, but do not make it default

Current best default:
- local cuVS top50
- dep-only Jixia graph_expand_m=200
- Qwen3-Reranker-8B over the candidate union
- QwenOnly scoring

Current strongest optimization candidate:
- Qwen_plus_PPR_0.03
- Held-out eval from previous 10h run:
  nDCG@10 +0.00843
  nDCG@50 +0.00719
  Recall@50 0.0
- Full bootstrap nDCG confidence intervals crossed zero, so it is not yet production default.

Primary objective:
Improve MathlibQR standard-mode performance under the fixed dep-only graph budget.

Main target metrics:
- nDCG@1
- nDCG@5
- nDCG@10
- nDCG@50 supplemental
- Recall@10
- Recall@50
- Recall@100

The main comparison is against the current fixed-budget default:
QwenOnly over local cuVS top50 + dep-only graph_expand_m=200.

## Hard constraints

1. Do not call the public endpoint.
2. Do not download models.
3. Do not rerun Jixia extraction.
4. Do not use text-inferred graph artifacts for benchmark claims.
5. Do not use semantic kNN.
6. Do not build or evaluate semantic graph profiles.
7. Do not run graph budget sweeps.
8. Do not use dynamic graph_expand_m.
9. Do not start local servers.
10. Do not run scripts/serve.sh.
11. Do not modify package versions.
12. Use local models only:
    - /data2/yihan/models/Qwen3-Embedding-8B
    - /data2/yihan/models/Qwen3-Reranker-8B
13. Use local cuVS only:
    data/cuvs/mathlib-v4.28.0-rc1/
14. Use official released JSONL:
    data/jsonl/mathlib-v4.28.0-rc1/lsv2-mathlib-v4.28.0-rc1.jsonl
15. Use only GPUs 6 and 7 for new GPU work:
    CUDA_VISIBLE_DEVICES=6,7
16. If GPUs 6 and 7 are unavailable, run only CPU/cache-only phases and mark GPU phases blocked.

## Subagent permission

Codex is allowed to use subagents.

Subagents may:
- inspect code
- inspect artifacts
- analyze metrics
- draft docs
- audit feature schemas
- plan implementation
- compare per-query outputs

Subagents must not:
- launch GPU jobs
- start servers
- modify package versions
- download models
- rerun Jixia
- call the public endpoint
- edit the same source file concurrently with another agent

The main agent owns:
- GPU job launches
- final code edits
- final tests
- final artifact audit
- progress log update

Use at most 4 subagents concurrently.

Subagent reports should be saved under:
artifacts/mathlibqr_fixed_budget_dep_optimization/subagents/

## Phase 0: Baseline and artifact audit

Objective:
Freeze the current fixed-budget baseline and verify inputs.

Tasks:
1. Verify GPUs 6 and 7 availability:
   nvidia-smi -i 6,7

2. Verify required artifacts:
   - artifacts/graph_standard_real/jixia_merged_graph_dep_only
   - artifacts/mathlibqr_local_paper_style_graph/summary.json
   - artifacts/mathlibqr_local_paper_style_graph/local_standard_per_query.jsonl
   - artifacts/mathlibqr_local_paper_style_graph/local_standard_graph_per_query.jsonl
   - artifacts/mathlibqr_local_paper_style_graph/reranker_scores_cache.jsonl
   - artifacts/mathlibqr_10h_standard_optimization/summary.json
   - artifacts/mathlibqr_10h_standard_optimization/dep_rank_fusion/features_fair810.jsonl
   - data/cuvs/mathlib-v4.28.0-rc1/
   - data/jsonl/mathlib-v4.28.0-rc1/lsv2-mathlib-v4.28.0-rc1.jsonl

3. Create:
   artifacts/mathlibqr_fixed_budget_dep_optimization/current_baseline_snapshot.json

The snapshot must include:
- current QwenOnly metrics
- current Qwen_plus_PPR_0.03 metrics
- candidate union size
- graph_expand_m=200
- local cuVS seed top50
- graph artifact path
- current recommendation
- previous bootstrap summary if available

## Phase 1: Scoring-layer fusion expansion

Objective:
Improve final ranking over QwenOnly using graph rank features, without changing the fixed candidate pool.

Candidate pool is fixed:
- local cuVS top50
- dep-only graph_expand_m=200
- deduplicate by declaration name
- final_top_k=100

No new graph budget variants.

Feature extraction:
Use existing features if available; backfill if missing.

Required features:
- qwen_score
- qwen_rank
- qwen_score_zscore_within_query
- cuvs_rank
- cuvs_rank_discount = 1/log2(cuvs_rank+2)
- ppr_rank
- ppr_rank_discount = 1/log2(ppr_rank+2)
- ppr_score
- ppr_score_zscore_within_query
- ppr_score_percentile_within_query
- is_cuvs_seed
- is_graph_only
- is_seed_and_graph
- candidate_in_degree if available
- candidate_out_degree if available
- degree_penalty if available
- declaration kind
- query style label if available
- difficulty label if available

Fusion variants:
1. QwenOnly baseline.
2. Qwen_plus_PPR_rank_discount.
3. Qwen_plus_PPR_zscore.
4. Qwen_plus_cuVS_rank_discount.
5. Qwen_plus_PPR_plus_cuVS_rank_discount.
6. Qwen_plus_PPR_with_graph_only_penalty.
7. Qwen_plus_PPR_with_seed_and_graph_boost.
8. Qwen_plus_PPR_with_degree_penalty.
9. Qwen_tiebreak_by_PPR_rank.
10. Qwen_graph_promotion_threshold.
11. RRF(cuVS_rank, PPR_rank) as a no-Qwen diagnostic only.

Grid:
- ppr_lambda in {0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.1}
- cuvs_lambda in {0.0, 0.005, 0.01, 0.02, 0.03, 0.05}
- graph_only_penalty in {0.0, 0.005, 0.01, 0.02, 0.05}
- seed_and_graph_boost in {0.0, 0.005, 0.01, 0.02, 0.05}
- degree_penalty_lambda in {0.0, 0.005, 0.01, 0.02}
- tiebreak_epsilon in {0.001, 0.003, 0.005, 0.01, 0.03}
- promotion_margin in {0.005, 0.01, 0.03, 0.05, 0.1}

Use dev/eval split:
- split by ground-truth declaration, not query row
- seed 20260628
- tune only on dev
- report selected variant on eval
- report full fair810 as diagnostic only

Metrics:
- nDCG@1
- nDCG@5
- nDCG@10
- nDCG@50
- Recall@10
- Recall@50
- Recall@100

Decision rule:
A fusion variant can replace QwenOnly only if eval improves:
- nDCG@10 >= +0.005 without Recall@50 loss, or
- nDCG@50 >= +0.005 without nDCG@10 loss, or
- Recall@50 >= +0.005 without nDCG@5 or nDCG@10 loss.

Save:
- artifacts/mathlibqr_fixed_budget_dep_optimization/fusion_expansion/features_fair810.jsonl
- artifacts/mathlibqr_fixed_budget_dep_optimization/fusion_expansion/dev_eval_split.json
- artifacts/mathlibqr_fixed_budget_dep_optimization/fusion_expansion/summary.json

## Phase 2: Fixed-pool candidate pruning and source balancing

Objective:
Improve reranking quality while keeping graph_expand_m fixed at 200.

Important:
Do not vary graph_expand_m.
Do not run a graph budget sweep.
The full generated pool is always:
- cuVS top50
- dep-only graph_expand_m=200

This phase may prune or rebalance candidates before final reranking/fusion, but must record the resulting candidate counts.

Variants:
1. current_fixed_pool:
   all cuVS top50 + all graph top200.

2. graph_top100_pruned:
   all cuVS top50 + graph top100 selected from the fixed top200.

3. graph_top150_pruned:
   all cuVS top50 + graph top150 selected from the fixed top200.

4. source_balanced:
   keep all cuVS top50;
   add graph candidates in a balanced way across PPR rank buckets.

5. seed_and_graph_priority:
   prefer candidates that appear in both cuVS seed pool and graph expansion.

6. degree_penalized_graph:
   downweight or remove very high-degree graph candidates from the fixed top200.

7. kind_balanced_graph:
   avoid over-representing any single declaration kind if kind labels are available.

8. top10_graph_guardrail:
   do not prevent graph candidates from being reranked, but apply a post-rank guardrail limiting graph-only candidates in top10 to k in {3,5,8}; diagnostic only.

9. near_tie_graph_promotion:
   allow graph-only promotion only when Qwen score is within a small margin of the displaced candidate.

Metrics:
- nDCG@1
- nDCG@5
- nDCG@10
- nDCG@50
- Recall@10
- Recall@50
- Recall@100
- candidate count before rerank
- graph-only candidates entering top1/top5/top10/top50/top100
- rescued/lost @1/@5/@10/@50/@100
- average rerank time if new reranking is needed

Use dev/eval split:
- same split as Phase 1
- tune pruning choices on dev
- report selected variant on eval
- full fair810 as diagnostic only

Save:
- artifacts/mathlibqr_fixed_budget_dep_optimization/candidate_pruning/summary.json
- artifacts/mathlibqr_fixed_budget_dep_optimization/candidate_pruning/per_query_selected_eval.jsonl
- artifacts/mathlibqr_fixed_budget_dep_optimization/candidate_pruning/per_query_full_diagnostic.jsonl

Decision rule:
Recommend a pruning/source-balancing variant only if it beats current_fixed_pool on eval by:
- nDCG@10 >= +0.005 without Recall@50 loss, or
- nDCG@50 >= +0.005 without nDCG@10 loss, or
- same metrics with lower average candidate count and no measurable head-ranking loss.

## Phase 3: Dependency edge refinement with fixed graph budget

Objective:
Try refined dep-only graph artifacts without changing graph_expand_m.

Use existing standard-aligned Jixia graph input.
Do not rerun Jixia.
Do not use semantic edges.

Profiles:
1. type_references_only
2. value_references_only
3. type_value_weighted_0.5_1.0
4. type_value_weighted_0.25_1.0
5. type_idf_value_idf
6. type_only_plus_hub_filter
7. dep_only_plus_hub_filter
8. dep_only_plus_generated_decl_penalty if metadata is available
9. type_references_only_plus_idf
10. value_references_only_plus_idf

For every profile:
- build or reuse graph artifact
- use graph_expand_m=200 fixed
- use local cuVS top50 fixed
- rerank union with Qwen3-Reranker-8B or reuse cached scores if possible
- final_top_k=100

Run:
1. stage_50 for all profiles.
2. fair810 only for top 3 stage_50 profiles.
3. Do not run all fair810 profiles unless cheap.

Metrics:
- nDCG@1
- nDCG@5
- nDCG@10
- nDCG@50
- Recall@10
- Recall@50
- Recall@100
- graph-only candidates entering top1/top5/top10/top50/top100
- rescued/lost @10/@50/@100
- edge counts
- runtime
- candidate union size

Save:
- artifacts/mathlibqr_fixed_budget_dep_optimization/dep_edge_refinement/stage_50_summary.json
- artifacts/mathlibqr_fixed_budget_dep_optimization/dep_edge_refinement/fair810_summary.json

Decision rule:
Do not replace current dep-only graph unless a refined profile beats it on fair810 by:
- nDCG@10 >= +0.005 without Recall@50 loss, or
- nDCG@50 >= +0.005 without nDCG@10 loss, or
- Recall@50 >= +0.005 without nDCG@5 or nDCG@10 loss.

## Phase 4: Reranker prompt with compact graph evidence

Objective:
Test whether Qwen3-Reranker-8B can better rank graph candidates when given compact graph evidence.

Fixed candidate pool:
- local cuVS top50
- dep-only graph_expand_m=200

No semantic candidates.

Prompt variants:
1. doc_only baseline.
2. doc_plus_source_label:
   include source label:
   cuvs_seed / graph_only / seed_and_graph.

3. doc_plus_ppr_rank:
   include PPR rank and whether the candidate is graph-only.

4. doc_plus_edge_type_summary:
   include typeReference/valueReference counts if available.

5. doc_plus_best_seed:
   include best seed declaration name and seed rank if available.

6. doc_plus_compact_graph_evidence:
   include:
   - source label
   - PPR rank bucket
   - best seed rank
   - edge type summary
   - do not include long paths
   - do not include verbose graph neighborhoods

Run:
1. stage_50 for all prompt variants.
2. fair810 only for the top 2 prompt variants if stage_50 improves over doc_only.

Use GPUs 6 and 7 for reranking if needed:
CUDA_VISIBLE_DEVICES=6,7

Metrics:
- nDCG@1
- nDCG@5
- nDCG@10
- nDCG@50
- Recall@10
- Recall@50
- Recall@100
- prompt length stats
- rerank runtime
- score distribution stats
- graph-only candidates entering top1/top5/top10/top50/top100

Save:
- artifacts/mathlibqr_fixed_budget_dep_optimization/graph_evidence_prompt/stage_50_summary.json
- artifacts/mathlibqr_fixed_budget_dep_optimization/graph_evidence_prompt/fair810_summary.json

Decision rule:
Recommend a graph-evidence prompt only if it beats doc_only on eval/fair810 by:
- nDCG@10 >= +0.005 without Recall@50 loss, or
- nDCG@50 >= +0.005 without nDCG@10 loss,
and does not significantly increase rerank runtime.

## Phase 5: Combine the best safe improvements

Objective:
If Phases 1-4 find multiple positive variants, combine only safe compatible improvements.

Allowed combinations:
- best fusion scoring + current fixed pool
- best pruning + QwenOnly
- best fusion + best pruning
- best refined dep graph + best fusion
- best prompt + best fusion if reranker scores are available

Do not combine weak or negative variants.
Do not include semantic kNN.
Do not change graph_expand_m from 200.

Evaluate:
- stage_50 first
- fair810 only for top 2 combinations

Metrics:
- nDCG@1
- nDCG@5
- nDCG@10
- nDCG@50
- Recall@10
- Recall@50
- Recall@100

Save:
- artifacts/mathlibqr_fixed_budget_dep_optimization/combined_best/summary.json

Decision:
A combined variant can become the new recommendation only if it beats current fixed-budget default on fair810 and bootstrap does not clearly contradict the improvement.

## Phase 6: Bootstrap best variant

For the best new variant from Phases 1-5, run paired bootstrap against the current fixed-budget QwenOnly default.

Metrics:
- nDCG@1
- nDCG@5
- nDCG@10
- nDCG@50
- Recall@10
- Recall@50
- Recall@100

Use:
- 10,000 resamples if cheap
- otherwise 2,000 and record why

Save:
- artifacts/mathlibqr_fixed_budget_dep_optimization/bootstrap_best_variant.json

Bootstrap interpretation:
- If CI is fully positive for nDCG@10 or nDCG@50 and no recall metric regresses, mark as STRONG_RECOMMENDATION.
- If point estimate passes decision rule but CI crosses zero, mark as SCORING_LAYER_CANDIDATE_REQUIRES_REVALIDATION.
- If point estimate does not pass decision rule, keep current default.

## Phase 7: Documentation and config recommendation

Update:
- docs/graph_standard.md
- docs/codex/graph_standard_progress.md

Add section:
2026-06-28 MathlibQR fixed-budget dep-graph optimization

Document:
1. fixed assumptions:
   - local cuVS top50
   - dep-only graph_expand_m=200
   - semantic disabled
   - graph budget not explored
2. fusion expansion result
3. candidate pruning/source balancing result
4. dep edge refinement result
5. graph evidence prompt result
6. combined best result
7. bootstrap CI
8. final recommendation

If a new scoring-layer candidate is found, document it as optional unless bootstrap is strong.

## Tests and verification

Add tests for:
- fusion scoring variants
- PPR rank-discount feature extraction
- candidate pruning/source-balancing schema
- fixed graph budget enforcement
- dependency edge refinement summary schema
- graph evidence prompt formatting
- combined-best summary schema
- bootstrap summary schema

Run:
conda run -n mtgraph python -m unittest discover -s tests -v

Run:
conda run -n mtgraph python -m compileall src scripts tests

## Success criteria

Minimum success:
- Phase 0 complete
- Phase 1 fusion expansion complete
- tests pass
- docs updated

Strong success:
- Phase 2 candidate pruning complete
- Phase 3 dep-edge refinement complete
- bootstrap best variant complete

Excellent success:
- Phase 4 graph evidence prompt complete
- Phase 5 combined-best complete
- a new fixed-budget recommendation is justified

## Stop conditions

Stop and summarize if:
1. GPUs 6 and 7 are unavailable and GPU reranking is required.
2. local model loading fails.
3. reranker cache becomes inconsistent.
4. a package change would be required.
5. public endpoint would be needed.
6. semantic kNN would be needed.
7. graph budget sweep would be needed.
8. runtime exceeds practical limit.
9. all phases complete.

## Final response requirements

Report:
1. GPU usage
2. artifacts written
3. fixed baseline metrics
4. fusion expansion result
5. candidate pruning result
6. dep-edge refinement result
7. graph evidence prompt result
8. combined-best result
9. best variant metrics
10. bootstrap CI
11. whether a new recommendation is justified
12. recommended config
13. tests run
14. remaining blockers
