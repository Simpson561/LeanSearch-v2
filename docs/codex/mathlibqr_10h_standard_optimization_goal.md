# MathlibQR 10h Standard-Mode Graph Optimization Goal

## Context

We are continuing the LeanSearch v2 graph-augmented standard-mode project.

The project should remain focused on MathlibQR + standard mode for this goal. MathlibMPR is out of scope unless all higher-priority MathlibQR tasks complete early, in which case only inspect/plan MathlibMPR without running LLM or expensive jobs.

The LeanSearch v2 paper evaluates standard mode on MathlibQR fair810 with:
- nDCG@1
- nDCG@5
- nDCG@10
- Recall@10
- Recall@50
- Recall@100

nDCG@50 is now requested as a supplemental metric, not a paper Table 1 metric.

Current strongest result:
- local_paper_style_standard_dep_only_graph improves over local_paper_style_standard on MathlibQR fair810.
- dep-only Jixia graph is the recommended default.
- semantic kNN has signal, but dep+semantic fusion did not beat dep-only. Keep semantic kNN as optional/experimental only.

Existing key artifacts:
- artifacts/mathlibqr_local_paper_style/local_standard_summary.json
- artifacts/mathlibqr_local_paper_style_graph/summary.json
- artifacts/mathlibqr_local_paper_style_graph/local_standard_per_query.jsonl
- artifacts/mathlibqr_local_paper_style_graph/local_standard_graph_per_query.jsonl
- artifacts/mathlibqr_local_paper_style_graph/reranker_scores_cache.jsonl
- artifacts/mathlibqr_standard_paper_aligned/summary.json
- artifacts/dep_semantic_fusion/summary.json
- artifacts/graph_standard_real/jixia_merged_graph_dep_only
- data/jsonl/mathlib-v4.28.0-rc1/lsv2-mathlib-v4.28.0-rc1.jsonl
- data/cuvs/mathlib-v4.28.0-rc1/
- data/corpus_jixia_mathlib_v4_28_refs/merged/mathlib_declarations.standard_aligned.graph_input.jsonl

## Time budget

Target autonomous work time: about 10 hours.

Work in checkpoints:
- Write a short progress entry after each major phase.
- Save machine-readable artifacts for every completed experiment.
- Do not start a new expensive fair810 GPU stage after roughly 9 hours of elapsed work.
- If time is almost exhausted, finish the current stage, run tests if feasible, update progress, and stop with a clear summary.

## GPU policy

There has been a GPU-id inconsistency in previous logs: earlier work used GPU5, the latest dep+semantic checkpoint mentions physical GPU4.

First task:
1. Read docs/codex/graph_standard_progress.md and the most recent goal logs.
2. Determine which physical GPU is currently approved.
3. If the current approval is ambiguous, do not run GPU jobs. Run only CPU/cache-only tasks and mark GPU tasks as BLOCKED_GPU_APPROVAL_AMBIGUOUS.
4. If a GPU is clearly approved, use only that physical GPU via:
   CUDA_VISIBLE_DEVICES=<APPROVED_GPU_ID>

Do not use any other GPU.

## Hard constraints

1. Do not start a local LeanSearch server.
2. Do not run scripts/serve.sh.
3. Do not call the public endpoint.
4. Do not download models.
5. Do not rerun Jixia extraction.
6. Do not use text-inferred graph artifacts for benchmark claims.
7. Do not make semantic kNN the default.
8. Do not create a new conda environment.
9. Do not modify package versions unless a task is impossible without it; if package modification is needed, snapshot first and stop for a clear blocker instead of doing risky changes.
10. Use local models only:
    - /data2/yihan/models/Qwen3-Embedding-8B
    - /data2/yihan/models/Qwen3-Reranker-8B
11. Use local cuVS only:
    - data/cuvs/mathlib-v4.28.0-rc1/
12. Use dep-only Jixia graph as the current default:
    - artifacts/graph_standard_real/jixia_merged_graph_dep_only

## Phase 0: Sanity audit and nDCG@50 support

Objective:
Ensure all relevant MathlibQR metrics include nDCG@50.

Tasks:
1. Check whether metric utilities already compute nDCG@50.
2. If missing, add nDCG@50.
3. Add/verify tests:
   - nDCG@50 hit at rank 1
   - rank 5
   - rank 10
   - rank 50
   - miss at rank 51
   - result length shorter than 50
   - duplicate candidates
4. Backfill nDCG@50 into:
   - artifacts/mathlibqr_standard_paper_aligned/summary.json
   - artifacts/mathlibqr_standard_paper_aligned/bootstrap_ci.json
   - artifacts/mathlibqr_local_paper_style/local_standard_summary.json
   - artifacts/mathlibqr_local_paper_style_graph/summary.json
   - artifacts/mathlibqr_local_paper_style_graph/bootstrap_ci.json
   - artifacts/mathlibqr_local_paper_style/comparison_to_endpoint_and_paper.json
   - artifacts/dep_semantic_fusion/summary.json if applicable
5. Create:
   artifacts/mathlibqr_10h_standard_optimization/ndcg50_summary.json

Required metrics:
- nDCG@1
- nDCG@5
- nDCG@10
- nDCG@50
- Recall@10
- Recall@50
- Recall@100

Also include:
- L = local_paper_style_standard
- LG = local_paper_style_standard_dep_only_graph
- LG - L deltas
- paper reference section with nDCG@50=null because the paper table does not report nDCG@50

## Phase 1: Candidate-budget fairness

Objective:
Determine whether graph augmentation beats simply retrieving more cuVS embedding candidates.

This is the highest-priority experiment.

Systems:
1. L50:
   cuVS top50 + Qwen3-Reranker-8B
2. L100:
   cuVS top100 + Qwen3-Reranker-8B
3. L200:
   cuVS top200 + Qwen3-Reranker-8B
4. L500:
   cuVS top500 + Qwen3-Reranker-8B, optional only if stage_50 runtime is acceptable

Graph systems:
5. LG50_g200:
   cuVS top50 seed + dep-only graph_expand_m=200 + Qwen3-Reranker-8B
6. LG100_g200:
   cuVS top100 seed + dep-only graph_expand_m=200 + Qwen3-Reranker-8B
7. LG100_g500:
   cuVS top100 seed + dep-only graph_expand_m=500 + Qwen3-Reranker-8B
8. LG200_g200:
   optional if runtime permits

Main comparisons:
- LG50_g200 - L50
- LG100_g200 - L100
- LG50_g200 - L200
- LG100_g500 - L200

Run order:
1. stage_50 for all cheap systems
2. fair810 for L50, L100, L200, LG50_g200, LG100_g200
3. fair810 for LG100_g500 only if stage_50 suggests acceptable runtime
4. L500 and LG200 variants only if there is still time

Metrics:
- nDCG@1
- nDCG@5
- nDCG@10
- nDCG@50
- Recall@10
- Recall@50
- Recall@100
- average candidate pool size before rerank
- p95 candidate pool size
- average retrieval runtime
- p95 retrieval runtime
- average graph PPR runtime
- p95 graph PPR runtime
- average rerank runtime
- p95 rerank runtime
- max GPU memory if available

Save:
- artifacts/mathlibqr_10h_standard_optimization/candidate_budget/stage_50_summary.json
- artifacts/mathlibqr_10h_standard_optimization/candidate_budget/fair810_summary.json
- per-query JSONL for each completed fair810 system

Decision:
Graph is meaningfully useful beyond extra embedding candidates if LG50_g200 or LG100_g200 matches or beats a larger cuVS-only system such as L200 on nDCG@10/nDCG@50/Recall@50 while using comparable or lower rerank budget.

## Phase 2: Graph budget sweep

Objective:
Find the best Pareto graph_expand_m value for dep-only graph augmentation.

Use the best seed size from Phase 1, defaulting to cuVS top50 if Phase 1 is inconclusive.

Sweep:
- graph_expand_m = 50
- 100
- 200
- 500
- 1000

Use:
- dep-only graph only
- Qwen3-Reranker-8B
- final_top_k=100
- no semantic kNN
- no same-module
- no co-premise
- no reverse dependency unless already part of an explicitly named ablation

Run:
1. stage_50 for all m values
2. fair810 for the three most promising m values

Metrics:
- nDCG@1
- nDCG@5
- nDCG@10
- nDCG@50
- Recall@10
- Recall@50
- Recall@100
- average union size
- p95 union size
- graph-only candidates entering top1/top5/top10/top50/top100
- rescued/lost @10/@50/@100
- runtime

Save:
- artifacts/mathlibqr_10h_standard_optimization/graph_budget_sweep/summary.json

Decision:
Recommend a default graph_expand_m and a high-recall graph_expand_m.

## Phase 3: Dependency edge refinement

Objective:
Improve the current dep-only Jixia graph by splitting and weighting structured reference types.

Use existing standard-aligned Jixia graph input. Do not rerun Jixia.

Graph profiles:
1. dep_type_only
2. dep_value_only
3. dep_type_value_equal
4. dep_type_w025_value_w100
5. dep_type_idf
6. dep_value_idf
7. dep_type_value_idf
8. dep_hub_filtered
9. dep_idf_hub_filtered if cheap

Build each artifact under:
artifacts/graph_standard_real/dep_edge_refinement/

For each graph artifact report:
- num_nodes
- dep edge count
- type_reference_edge_count
- value_reference_edge_count
- reverse edge count
- same_module edge count
- co_premise edge count
- semantic edge count
- text_inferred_edge_count
- weight quantiles
- hub filtering stats
- graph_artifact_type
- dependency_source

Evaluation:
1. stage_50 for all profiles
2. fair810 only for the top 3 profiles by stage_50 nDCG@10/nDCG@50/Recall@50

Use:
- local paper-style standard seed pool
- Qwen3-Reranker-8B over union
- final_top_k=100
- no semantic kNN

Metrics:
- nDCG@1
- nDCG@5
- nDCG@10
- nDCG@50
- Recall@10
- Recall@50
- Recall@100
- graph-only candidates entering top1/top5/top10/top50/top100
- rescued/lost
- runtime

Save:
- artifacts/mathlibqr_10h_standard_optimization/dep_edge_refinement/stage_50_summary.json
- artifacts/mathlibqr_10h_standard_optimization/dep_edge_refinement/fair810_summary.json

Decision:
Replace dep-only default only if a refined dependency graph beats current dep-only on fair810 by:
- nDCG@10 >= +0.005 without Recall@50 loss, or
- nDCG@50 >= +0.005 without nDCG@10 loss, or
- Recall@50 >= +0.005 without nDCG@5/nDCG@10 loss.

## Phase 4: Dep-only rank fusion

Objective:
Test whether PPR rank features can improve final ranking beyond QwenOnly over the dep-only graph union.

Do not include semantic kNN.

Use existing scored candidates where possible.

Features:
- qwen_score
- qwen_rank
- cuvs_rank
- cuvs_rank_discount = 1/log2(cuvs_rank+2)
- ppr_rank
- ppr_rank_discount = 1/log2(ppr_rank+2)
- ppr_score
- ppr_score_zscore_within_query
- is_cuvs_seed
- is_graph_only
- is_seed_and_graph
- candidate_degree_penalty if available

Variants:
1. QwenOnly current default
2. PPRRankOnly diagnostic
3. RRF(cuvs_rank, ppr_rank)
4. Qwen + lambda * ppr_rank_discount
5. Qwen + lambda1 * ppr_rank_discount + lambda2 * cuvs_rank_discount
6. Qwen tie-breaker using PPR rank when Qwen scores differ by epsilon
7. Qwen promotion threshold for graph-only candidates

Use deterministic dev/eval split:
- split by ground-truth declaration, not query row
- seed 20260626
- tune on dev only
- report selected variant on eval
- full fair810 can be reported as diagnostic only

Grid:
- lambda in {0.01, 0.03, 0.05, 0.1, 0.2}
- lambda2 in {0.0, 0.01, 0.03, 0.05}
- epsilon in {0.001, 0.003, 0.01, 0.03}
- margin in {0.01, 0.03, 0.05, 0.1}

Metrics:
- nDCG@1
- nDCG@5
- nDCG@10
- nDCG@50
- Recall@10
- Recall@50
- Recall@100

Save:
- artifacts/mathlibqr_10h_standard_optimization/dep_rank_fusion/features_fair810.jsonl
- artifacts/mathlibqr_10h_standard_optimization/dep_rank_fusion/fusion_summary.json

Decision:
Recommend a fusion variant only if it beats QwenOnly on held-out eval by:
- nDCG@10 >= +0.005 without Recall@50 loss, or
- nDCG@50 >= +0.005 without nDCG@10 loss, or
- Recall@50 >= +0.005 without nDCG@5/nDCG@10 loss.

## Phase 5: Optional conditional semantic follow-up

This phase is low priority and should only run if Phases 0-4 are complete or blocked.

Do not attempt broad dep+semantic fusion again.

Only test conditional semantic fallback:
- theorem-only
- hard-only
- nickname-only
- special-case-only
- low reranker confidence
- small top1-top2 Qwen margin

Use held-out dev/eval, not just full fair810.

Save:
- artifacts/mathlibqr_10h_standard_optimization/conditional_semantic_followup/summary.json

Keep semantic kNN experimental unless it beats dep-only under the documented decision rule.

## Bootstrap

For the best new variant from Phases 1-4, run paired bootstrap against the current dep-only local graph default.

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
- artifacts/mathlibqr_10h_standard_optimization/bootstrap_best_variant.json

## Documentation

Update:
- docs/graph_standard.md
- docs/codex/graph_standard_progress.md

Add a new progress section:
2026-06-28 MathlibQR 10h standard optimization run

Document:
1. elapsed-time checkpoints
2. GPU approval resolution
3. nDCG@50 status
4. candidate-budget fairness results
5. graph budget sweep result
6. dep-edge refinement result
7. dep-rank fusion result
8. semantic follow-up, if any
9. best current recommendation
10. blockers

## Tests and verification

Add tests for:
- nDCG@50
- candidate-budget summary schema
- graph budget sweep schema
- type/value edge split
- IDF edge weighting
- hub filtering
- rank fusion scoring
- dev/eval split by declaration
- bootstrap summary schema

Run at least after code changes:
conda run -n mtgraph python -m unittest discover -s tests -v

Run:
conda run -n mtgraph python -m compileall src scripts tests

If time is low, run focused tests first, then full tests at the end.

## Success criteria

This goal is successful if, within the 10-hour budget, Codex completes:

Minimum success:
- nDCG@50 implemented/backfilled
- candidate-budget fairness stage_50 complete
- at least one fair810 budget comparison complete
- tests pass
- progress docs updated

Strong success:
- full candidate-budget fairness fair810 complete
- graph_expand_m sweep complete
- at least one dep-edge refinement fair810 run complete
- bootstrap for best new variant complete

Excellent success:
- plus dep-only rank fusion dev/eval complete
- a new recommended configuration is justified, or current dep-only default is reaffirmed with stronger evidence.

## Stop conditions

Stop and summarize if:
1. GPU approval is ambiguous and all CPU/cache-only phases are complete.
2. local model loading fails.
3. cuVS querying fails.
4. reranker cache or scoring becomes inconsistent.
5. a package/environment change would be required.
6. runtime is near 10 hours.
7. all success criteria are complete.

## Final response requirements

Report:
1. total elapsed time
2. GPU used, or why GPU work was skipped
3. artifacts written
4. commands run
5. nDCG@50 status
6. candidate-budget fairness result
7. whether graph beats larger cuVS-only candidate pools
8. graph_expand_m recommendation
9. dep-edge refinement winner, if any
10. rank-fusion winner, if any
11. bootstrap CI for best variant
12. recommended default config
13. tests run
14. remaining blockers
