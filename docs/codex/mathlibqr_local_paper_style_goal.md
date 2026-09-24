# MathlibQR Local Paper-Style Standard-Mode Graph Goal

## Background

The MathlibQR paper-aligned endpoint-seed graph evaluation is complete.

Current best controlled comparison:
B = local_rerank_endpoint_top50
C = local_rerank_dep_only

C-B on fair810:
- nDCG@1 +0.006172839506172867
- nDCG@5 +0.01779149709299699
- nDCG@10 +0.02469733308667177
- Recall@10 +0.051851851851851816
- Recall@50 +0.14197530864197538
- Recall@100 +0.17160493827160495

The endpoint-seed setup is useful but cap-limited:
- public endpoint requested 100 results
- public endpoint actually returned 50 results per query
- endpoint_has_true_top100=false

Objective:
Run a local paper-style standard-mode reproduction on MathlibQR fair810 without starting a server, then evaluate graph augmentation on top of that local standard-mode candidate pool.

This goal remains focused on MathlibQR + standard mode. MathlibMPR is out of scope.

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
9. Use the existing local cuVS corpus:
   data/cuvs/mathlib-v4.28.0-rc1/
10. Use official released JSONL for hydration:
    data/jsonl/mathlib-v4.28.0-rc1/lsv2-mathlib-v4.28.0-rc1.jsonl
11. Use dep-only Jixia graph artifact:
    artifacts/graph_standard_real/jixia_merged_graph_dep_only

## A. Environment and asset probe

1. Verify local files:
   - data/cuvs/mathlib-v4.28.0-rc1/metadata.pkl
   - data/cuvs/mathlib-v4.28.0-rc1/texts.pkl
   - data/cuvs/mathlib-v4.28.0-rc1/cuvs_index.bin
   - /data2/yihan/models/Qwen3-Embedding-8B
   - /data2/yihan/models/Qwen3-Reranker-8B
   - artifacts/graph_standard_real/jixia_merged_graph_dep_only

2. Run offline model-load smoke tests:
   HF_HUB_OFFLINE=1
   TRANSFORMERS_OFFLINE=1
   CUDA_VISIBLE_DEVICES=5

3. Smoke test embedding model:
   - embed 2 query strings
   - report shape, dtype, finite values, peak GPU memory

4. Smoke test reranker model:
   - score 2 query-candidate pairs
   - report scores, dtype, peak GPU memory

5. Save:
   artifacts/mathlibqr_local_paper_style/model_smoke.json

If either model fails to load, stop with a clear status.

## B. Implement offline local standard-mode retrieval

Implement or reuse a server-free pipeline:

query text
→ Qwen3-Embedding-8B query embedding
→ local cuVS index search
→ retrieve topK declaration candidates
→ hydrate candidates
→ Qwen3-Reranker-8B rerank
→ ranked list

Do not run FastAPI.

Do not require two visible GPUs. Load and use models sequentially if necessary:
1. load embedding model for query embeddings
2. free embedding model
3. query cuVS index
4. load reranker model
5. rerank candidates

Use GPU5 only.

Settings:
- candidate_top_k_before_rerank: test 50 and 100 if supported
- final_top_k: 100
- batch query embeddings when possible
- cache query embeddings
- cache reranker scores

Artifacts:
artifacts/mathlibqr_local_paper_style/
- query_embeddings.*
- local_standard_per_query.jsonl
- local_standard_summary.json
- config.json
- cache_manifest.json
- failed_queries.jsonl

Metrics:
- nDCG@1
- nDCG@5
- nDCG@10
- Recall@10
- Recall@50
- Recall@100

## C. Local standard + graph augmentation

Using the same local standard-mode seed pool, evaluate:

L = local_paper_style_standard
LG = local_paper_style_standard_dep_only_graph

For LG:
- seed from local standard candidates
- graph artifact:
  artifacts/graph_standard_real/jixia_merged_graph_dep_only
- graph_expand_m: 200 first, optionally 500 or 1000
- deduplicate by declaration name
- rerank the union with Qwen3-Reranker-8B
- final_top_k=100

Primary comparison:
LG - L

Save:
artifacts/mathlibqr_local_paper_style_graph/
- local_standard_per_query.jsonl
- local_standard_graph_per_query.jsonl
- summary.json
- config.json
- reranker_cache_manifest.json
- failed_queries.jsonl

Report for L and LG:
- nDCG@1
- nDCG@5
- nDCG@10
- Recall@10
- Recall@50
- Recall@100

Report LG-L deltas:
- nDCG@1
- nDCG@5
- nDCG@10
- Recall@10
- Recall@50
- Recall@100

Diagnostics:
- graph-only candidates entering top1/top5/top10/top50/top100
- rescued/lost @1/@5/@10/@50/@100
- candidate union size
- average and p95 retrieval runtime
- average and p95 graph PPR runtime
- average and p95 rerank runtime
- peak GPU memory

## D. Compare with endpoint-seed result and paper reference

Create:
artifacts/mathlibqr_local_paper_style/comparison_to_endpoint_and_paper.json

Include:
1. paper reference:
   - nDCG@1 0.470
   - nDCG@5 0.601
   - nDCG@10 0.623
   - Recall@10 0.780
   - Recall@50 0.847
   - Recall@100 0.858

2. endpoint-seed systems:
   - A public_order_baseline
   - B local_rerank_endpoint_top50
   - C local_rerank_dep_only

3. local paper-style systems:
   - L local_paper_style_standard
   - LG local_paper_style_standard_dep_only_graph

Important interpretation:
- Do not claim exact paper reproduction unless local_paper_style_standard closely matches paper reference and the retrieval candidate pool is locally generated from Qwen3-Embedding-8B + cuVS.
- The main graph claim for this goal is LG - L.

## E. Staged execution

Run in stages:
1. stage_5
2. stage_50
3. fair810

Do not run fair810 until stage_5 and stage_50 pass.

For each stage, save per-query and summary artifacts.

If cuVS querying fails because the local index API is unavailable or incompatible, stop with:
SKIPPED_LOCAL_PAPER_STYLE_STANDARD_CUVS_QUERY_UNAVAILABLE

If one-GPU sequential loading fails, stop with:
SKIPPED_LOCAL_PAPER_STYLE_STANDARD_ONE_GPU_PIPELINE_UNAVAILABLE

## F. Bootstrap confidence intervals

If fair810 succeeds, run paired bootstrap CI for LG - L.

Metrics:
- nDCG@1
- nDCG@5
- nDCG@10
- Recall@10
- Recall@50
- Recall@100

Use 10,000 resamples if cheap, otherwise 2,000.

Save:
artifacts/mathlibqr_local_paper_style_graph/bootstrap_ci.json

## G. Documentation

Update:
- docs/graph_standard.md
- docs/codex/graph_standard_progress.md

Document:
- whether local paper-style standard reproduction succeeded
- how close L is to the paper reference
- whether graph still improves under local candidate generation
- LG-L deltas
- caveats
- recommended default config

## H. Tests and verification

Add tests for:
- offline local standard-mode result schema
- local graph summary schema
- LG-L delta computation
- cuVS-unavailable skip behavior
- bootstrap CI generation on a tiny fixture

Run:
conda run -n mtgraph python -m unittest discover -s tests -v

Run:
conda run -n mtgraph python -m compileall src scripts tests

## Final response requirements

Report:
1. whether local cuVS assets were found
2. whether Qwen3-Embedding-8B loaded
3. whether Qwen3-Reranker-8B loaded
4. whether GPU5 was used
5. whether local paper-style standard reproduction succeeded
6. local standard metrics L
7. local graph metrics LG
8. LG-L deltas
9. comparison to endpoint-seed B/C
10. comparison to paper reference, labeled carefully
11. bootstrap CI if available
12. artifacts written
13. tests run
14. remaining blockers
