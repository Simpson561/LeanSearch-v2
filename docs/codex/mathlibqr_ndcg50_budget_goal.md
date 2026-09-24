# MathlibQR nDCG@50 and Candidate-Budget Fairness Goal

## Background

The local paper-style MathlibQR standard-mode graph evaluation is complete.

Current systems:
L = local_paper_style_standard
LG = local_paper_style_standard_dep_only_graph

Fair810 metrics:
L:
- nDCG@1 = 0.47160493827160493
- nDCG@5 = 0.5964465678902185
- nDCG@10 = 0.6164897740971484
- Recall@10 = 0.7654320987654321
- Recall@50 = 0.8209876543209876
- Recall@100 = 0.8271604938271605

LG:
- nDCG@1 = 0.4728395061728395
- nDCG@5 = 0.6044420087670207
- nDCG@10 = 0.6288468980056123
- Recall@10 = 0.7938271604938272
- Recall@50 = 0.8987654320987655
- Recall@100 = 0.9469135802469136

LG-L:
- nDCG@1 = +0.0012345679012345512
- nDCG@5 = +0.007995440876802151
- nDCG@10 = +0.012357123908463885
- Recall@10 = +0.02839506172839512
- Recall@50 = +0.07777777777777783
- Recall@100 = +0.11975308641975313

Objective:
Add nDCG@50 as a supplemental MathlibQR standard-mode metric and evaluate whether graph gains remain under candidate-budget fairness tests.

This goal remains focused on MathlibQR + standard mode.
MathlibMPR is out of scope.

## Hard constraints

1. Do not start a local LeanSearch server.
2. Do not run ./scripts/serve.sh.
3. Do not call the public endpoint.
4. Use only physical GPU5:
   CUDA_VISIBLE_DEVICES=5
5. Use local models only:
   - /data2/yihan/models/Qwen3-Embedding-8B
   - /data2/yihan/models/Qwen3-Reranker-8B
6. Do not download models.
7. Do not rerun Jixia extraction.
8. Do not use text-inferred graph artifacts for benchmark claims.
9. Use existing local cuVS corpus:
   data/cuvs/mathlib-v4.28.0-rc1/
10. Use dep-only Jixia graph artifact:
    artifacts/graph_standard_real/jixia_merged_graph_dep_only

## A. Add nDCG@50

Update metric utilities to compute:

- nDCG@1
- nDCG@5
- nDCG@10
- nDCG@50
- Recall@10
- Recall@50
- Recall@100

Optional:
- Recall@1
- Recall@5

Notes:
- nDCG@50 is supplemental, not part of the LeanSearch v2 paper Table 1.
- For MathlibQR single-ground-truth relevance, nDCG@50 should be:
  1/log2(rank+1) if the ground-truth declaration is ranked at 1-indexed rank <= 50, otherwise 0.

Add tests:
1. nDCG@50 hit at rank 1.
2. nDCG@50 hit at rank 5.
3. nDCG@50 hit at rank 10.
4. nDCG@50 hit at rank 50.
5. nDCG@50 miss at rank 51.
6. nDCG@50 when ranked list length is shorter than 50.
7. duplicate candidate handling.

## B. Backfill nDCG@50 into existing artifacts

Backfill or regenerate metrics from existing per-query ranked JSONL rows.

Required artifacts:
1. artifacts/mathlibqr_standard_paper_aligned/summary.json
2. artifacts/mathlibqr_standard_paper_aligned/head_metric_diagnostics.json
3. artifacts/mathlibqr_standard_paper_aligned/slice_summary.json
4. artifacts/mathlibqr_standard_paper_aligned/bootstrap_ci.json
5. artifacts/mathlibqr_local_paper_style/local_standard_summary.json
6. artifacts/mathlibqr_local_paper_style_graph/summary.json
7. artifacts/mathlibqr_local_paper_style_graph/bootstrap_ci.json
8. artifacts/mathlibqr_local_paper_style/comparison_to_endpoint_and_paper.json

Also backfill if present:
- endpoint-seed graph summaries
- semantic kNN reranker summaries
- guardrail summaries
- edge ablation summaries

Do not rescore reranker pairs if existing ranked lists are sufficient.

## C. Canonical nDCG@50 summary

Create:

artifacts/mathlibqr_ndcg50_budget/ndcg50_summary.json

Include systems:
A = public_order_baseline
B = local_rerank_endpoint_top50
C = local_rerank_dep_only
L = local_paper_style_standard
LG = local_paper_style_standard_dep_only_graph

For each system report:
- nDCG@1
- nDCG@5
- nDCG@10
- nDCG@50
- Recall@10
- Recall@50
- Recall@100

For deltas report:
- C - B
- LG - L
- LG - paper_reference_only
- L - paper_reference_only

Paper reference section:
- nDCG@1 = 0.470
- nDCG@5 = 0.601
- nDCG@10 = 0.623
- Recall@10 = 0.780
- Recall@50 = 0.847
- Recall@100 = 0.858
- nDCG@50 = null
- note: nDCG@50 is not reported in the LeanSearch v2 paper table.

## D. nDCG@50 diagnostics

Create:

artifacts/mathlibqr_ndcg50_budget/ndcg50_diagnostics.json

For LG - L:
- nDCG@50 wins/losses/ties
- top 30 nDCG@50 wins
- top 30 nDCG@50 losses
- ground-truth rank in L
- ground-truth rank in LG
- whether ground truth in LG came from endpoint/cuvS seed, graph-only, or both
- whether graph-only candidates displaced the ground truth downward
- whether graph-only candidate introduced the ground truth into top50

Also report:
- how many LG nDCG@50 wins are already captured by Recall@50 wins
- how many are rank-improvements within top50
- how many losses are rank-degradations within top50 without Recall@50 loss

## E. Bootstrap CI with nDCG@50

Run paired bootstrap confidence intervals for:

C - B and LG - L.

Metrics:
- nDCG@1
- nDCG@5
- nDCG@10
- nDCG@50
- Recall@10
- Recall@50
- Recall@100

Use 10,000 resamples if cheap, otherwise 2,000.

Save:
artifacts/mathlibqr_ndcg50_budget/bootstrap_ci.json

## F. Candidate-budget fairness

Evaluate whether graph gains are due only to giving the reranker more candidates.

Construct local standard baselines with larger cuVS candidate pools:

L50:
- local cuVS top50
- Qwen3-Reranker-8B
- final_top_k=100 if possible, otherwise report actual depth

L100:
- local cuVS top100
- Qwen3-Reranker-8B

L200:
- local cuVS top200
- Qwen3-Reranker-8B

L500:
- local cuVS top500
- Qwen3-Reranker-8B
- optional; run only if stage_50 runtime is acceptable

Graph systems:
LG50_g200:
- local cuVS top50 seed
- dep-only graph_expand_m=200
- rerank union

LG100_g200:
- local cuVS top100 seed
- dep-only graph_expand_m=200
- rerank union

LG100_g500:
- local cuVS top100 seed
- dep-only graph_expand_m=500
- rerank union

Optional:
LG200_g200 if runtime permits.

Main comparisons:
1. LG50_g200 - L50
2. LG100_g200 - L100
3. LG100_g500 - L100
4. LG50_g200 - L200
   This checks whether graph expansion beats simply retrieving more embedding neighbors.

For each system report:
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
- average graph PPR runtime
- average rerank runtime
- peak GPU memory

Run in stages:
1. stage_50
2. fair810

Do not run fair810 for L500 or LG200 variants unless stage_50 suggests runtime is acceptable.

Save:
artifacts/mathlibqr_ndcg50_budget/candidate_budget_summary.json

Decision:
Graph gain is stronger if LG50_g200 beats or matches L200 on nDCG@10/nDCG@50/Recall@50 while using comparable or lower rerank budget.

## G. Local paper-style standard alignment audit

Investigate why L is close to but not identical to the LeanSearch v2 paper reference.

Create:
artifacts/mathlibqr_ndcg50_budget/local_standard_alignment_audit.json

Audit:
1. query embedding template/instruction used
2. corpus passage template/instruction assumed by local cuVS
3. reranker prompt/template used
4. candidate_top_k_before_rerank
5. cuVS similarity metric and normalization
6. whether query embeddings are normalized
7. whether candidate ordering before rerank matches expected cosine order
8. whether local corpus has exactly 310,579 nodes
9. whether fair810 query set exactly matches paper fair810
10. whether declaration name normalization matches paper eval
11. whether reranker kind-aware instruction matches standard pipeline
12. whether theorem proof values are excluded from reranker input

If a clear mismatch is found and cheap to fix, implement a corrected variant:
L_corrected
LG_corrected

Do not overfit to fair810.
Document every change.

## H. Graph budget sweep

For the current best local setup, sweep:

graph_expand_m in:
- 50
- 100
- 200
- 500
- 1000

Use:
- seed pool L50 or L100 depending on candidate-budget results
- dep-only graph only
- Qwen3-Reranker-8B
- final_top_k=100

Report:
- nDCG@1
- nDCG@5
- nDCG@10
- nDCG@50
- Recall@10
- Recall@50
- Recall@100
- average union size
- runtime
- graph-only candidates entering top1/top5/top10/top50/top100

Save:
artifacts/mathlibqr_ndcg50_budget/graph_budget_sweep.json

Recommendation:
Choose a Pareto default balancing nDCG@10, nDCG@50, Recall@50/100, and runtime.

## I. Documentation

Update:
- docs/graph_standard.md
- docs/codex/graph_standard_progress.md

Document:
1. nDCG@50 definition and why it is supplemental.
2. updated local L/LG metrics with nDCG@50.
3. bootstrap CI including nDCG@50.
4. candidate-budget fairness results.
5. local standard alignment audit.
6. graph budget sweep.
7. recommended default graph_expand_m and candidate_top_k.

## J. Tests and verification

Add tests for:
- nDCG@50
- metric backfill including nDCG@50
- candidate-budget summary schema
- graph budget sweep summary schema
- alignment audit schema

Run:
conda run -n mtgraph python -m unittest discover -s tests -v

Run:
conda run -n mtgraph python -m compileall src scripts tests

## Final response requirements

Report:
1. whether nDCG@50 was added everywhere
2. L and LG metrics including nDCG@50
3. LG-L deltas including nDCG@50
4. C-B deltas including nDCG@50
5. bootstrap CI including nDCG@50
6. nDCG@50 diagnostics
7. candidate-budget fairness results
8. whether graph beats larger cuVS-only candidate pools
9. local standard alignment audit result
10. graph_expand_m budget recommendation
11. artifacts written
12. tests run
13. remaining blockers
