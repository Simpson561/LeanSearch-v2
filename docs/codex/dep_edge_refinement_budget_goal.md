# Dep Edge Refinement + Candidate Budget Goal

Do not run this goal yet. This file is the planning artifact only.

## Goal

Continue optimizing MathlibQR standard-mode graph augmentation after the
dep+semantic fusion experiment.

## Current Conclusions

- Dep-only Jixia graph remains the recommended default.
- Semantic-only has signal but is weaker than dep-only.
- Naive and tuned dep+semantic fusion did not beat dep-only on held-out eval.
- Semantic kNN should remain optional/experimental, not default.
- Future semantic use should be conditional or fallback only.

## Primary Objectives

1. Refine the dependency graph itself.
2. Evaluate candidate-budget fairness.
3. Evaluate dep-only graph-rank fusion with Qwen reranking.
4. Keep MathlibQR + standard mode as the focus.
5. Keep MathlibMPR out of scope for this goal.

## Hard Constraints

1. Do not start a local server.
2. Do not run `scripts/serve.sh`.
3. Do not call the public endpoint.
4. Use local models only.
5. Do not download models.
6. Do not rerun Jixia extraction.
7. Do not use text-inferred graph artifacts for benchmark claims.
8. Use physical GPU4 only.

## A. Finalize Semantic Conclusion

1. Update `docs/graph_standard.md` and
   `docs/codex/graph_standard_progress.md`:
   - dep+semantic fusion was evaluated.
   - semantic-only has signal but is weaker than dep-only.
   - dep+semantic did not beat dep-only under decision rules.
   - keep dep-only as default.
   - keep semantic kNN as optional conditional/fallback ablation.
2. Add a short table:
   - C dep-only
   - D semantic-only
   - E dep+semantic
   - best tuned dep+semantic
   with `nDCG@10`, `nDCG@50`, `Recall@50`, `Recall@100`.

## B. Dependency Edge Refinement

Use existing standard-aligned Jixia graph input. Do not rerun Jixia.

Build graph profiles:

1. `typeReferences` only
2. `valueReferences` only
3. type + value equal
4. type weight `0.25`, value weight `1.0`
5. type IDF
6. value IDF
7. type + value IDF
8. hub-filtered dep-only
9. generated-declaration-penalized dep-only if generated metadata is available

For every graph artifact report:

- node count
- edge count
- type reference edge count
- value reference edge count
- hub-filter stats
- generated-declaration filter stats if applicable
- weight quantiles
- `graph_artifact_type`
- `dependency_source`

## C. Evaluate Each Refined Graph On MathlibQR Standard Mode

Use local paper-style standard setup.

For each graph profile:

- local cuVS seed pool
- graph expansion
- Qwen3-Reranker-8B over candidate union
- `final_top_k=100`

Report:

- `nDCG@1`
- `nDCG@5`
- `nDCG@10`
- `nDCG@50`
- `Recall@10`
- `Recall@50`
- `Recall@100`
- graph-only candidates entering top1/top5/top10/top50/top100
- rescued/lost `@10/@50/@100`
- runtime
- candidate union size

Compare every profile against current dep-only default.

Save:

```text
artifacts/dep_edge_refinement/fair810_summary.json
```

## D. Candidate-Budget Fairness

Evaluate whether graph expansion beats simply retrieving more embedding
candidates.

Systems:

- L50: cuVS top50 + Qwen rerank
- L100: cuVS top100 + Qwen rerank
- L200: cuVS top200 + Qwen rerank
- L500: optional if runtime permits
- LG50_g200: cuVS top50 + dep-only graph 200 + Qwen rerank
- LG100_g200: cuVS top100 + dep-only graph 200 + Qwen rerank
- LG100_g500: cuVS top100 + dep-only graph 500 + Qwen rerank

Main comparisons:

- LG50_g200 vs L50
- LG100_g200 vs L100
- LG50_g200 vs L200
- LG100_g500 vs L200

Report:

- `nDCG@1/5/10/50`
- `Recall@10/50/100`
- candidate pool size
- retrieval runtime
- PPR runtime
- rerank runtime
- peak GPU memory

Save:

```text
artifacts/candidate_budget_fairness/summary.json
```

## E. Dep-Only Graph-Rank Fusion

Use only dep-only graph candidates. Do not include semantic.

Variants:

1. QwenOnly current default
2. PPRRankOnly diagnostic
3. RRF(cuVS_rank, PPR_rank)
4. Qwen + lambda * PPRRankDiscount
5. Qwen + lambda1 * PPRRankDiscount + lambda2 * cuVSRankDiscount
6. Qwen tie-breaker with PPR rank when Qwen scores differ by epsilon
7. Qwen promotion threshold for graph-only candidates

Use dev/eval split by ground-truth declaration:

- seed `20260626`
- tune on dev
- report selected variant on eval
- also report full fair810 diagnostic

Metrics:

- `nDCG@1/5/10/50`
- `Recall@10/50/100`

Decision:

Recommend a fusion variant only if it beats QwenOnly on eval by:

- `nDCG@10 >= +0.005` without `Recall@50` loss, or
- `nDCG@50 >= +0.005` without `nDCG@10` loss, or
- `Recall@50 >= +0.005` without `nDCG@5/10` loss.

Save:

```text
artifacts/dep_graph_rank_fusion/summary.json
```

## F. Optional Conditional Semantic Follow-Up

Do not make this the main goal.

If cheap, evaluate:

- theorem-only semantic fallback
- hard-only semantic fallback
- nickname/special-case semantic fallback

Use held-out eval, not just full fair810.

Save:

```text
artifacts/conditional_semantic_followup/summary.json
```

## G. Bootstrap

For the best new dep-edge or dep-fusion variant:

- run paired bootstrap against current dep-only default
- metrics: `nDCG@1/5/10/50`, `Recall@10/50/100`
- 10,000 resamples if cheap

Save:

```text
artifacts/dep_optimization_bootstrap/summary.json
```

## H. Tests

Add tests for:

- type/value edge split
- IDF weighting
- hub filtering
- candidate-budget summary schema
- rank-fusion scoring
- dev/eval split by declaration
- bootstrap summary schema

Run:

```bash
conda run -n mtgraph python -m unittest discover -s tests -v
conda run -n mtgraph python -m compileall src scripts tests
```

## Final Response

Report:

1. semantic fusion final conclusion
2. refined dependency graph results
3. candidate-budget fairness results
4. whether graph beats larger cuVS-only pools
5. graph-rank fusion results
6. best new default if any
7. bootstrap CI
8. artifacts written
9. tests run
10. remaining blockers
