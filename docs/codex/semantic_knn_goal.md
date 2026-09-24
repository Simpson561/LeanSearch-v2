# Semantic kNN Edge Goal for Graph-Augmented LeanSearch v2 Standard Mode

## Background

The previous graph-standard MVP is complete for candidate expansion and depth recall:
- Real Jixia dependency graph was built from Mathlib v4.28.0-rc1.
- Recommended default graph artifact is:
  artifacts/graph_standard_real/jixia_merged_graph_dep_only
- Cap-aware public endpoint fair810 eval exists.
- Public endpoint requested 100 results but actually returns 50 per query.
- Same-depth Recall@50 is the primary fair candidate-expansion metric.
- Dep-only Jixia graph is the current recommended default.
- Same-module and co-premise ablations were tested and did not beat dep-only.
- Semantic kNN readiness was previously reported as true because local cuVS files exist, but no semantic kNN graph has been built or evaluated.
- Qwen3-Embedding-8B has now been downloaded locally and may be used.
- Physical GPU 5 is available and may only be used via:
  CUDA_VISIBLE_DEVICES=5

## Objective

Implement, build, and evaluate semantic kNN edges as an optional graph edge type for standard-mode graph augmentation.

This goal should determine whether semantic kNN edges improve the already-strong dep-only Jixia graph candidate expansion. Semantic kNN must remain an ablation unless it beats dep-only on cap-aware fair810 metrics.

The main comparison is:
- dep_only Jixia graph baseline
- semantic_knn only
- dep_only + semantic_knn

The scientific question is not whether semantic kNN can replace standard retrieval. The question is whether semantic kNN edges add useful graph propagation beyond Jixia dependency edges.

## Hard constraints

1. Do not start a local LeanSearch server.
2. Do not run ./scripts/serve.sh.
3. Do not use public endpoint requests unless a required cached result is missing and this is explicitly reported.
4. Use cached public endpoint fair810 responses.
5. Do not download models from Hugging Face.
6. Use the local Qwen3-Embedding-8B model only.
7. Search for the embedding model under:
   - /data2/yihan/models/Qwen3-Embedding-8B
   - /data2/yihan/models/
   - /data2/junyizhang/
8. If the model is not found locally, stop with:
   SKIPPED_SEMANTIC_KNN_LOCAL_MODEL_NOT_FOUND
9. Use GPU only as:
   CUDA_VISIBLE_DEVICES=5
10. Do not use any GPU except physical GPU 5.
11. Do not create a new conda environment.
12. Do not create a Python venv.
13. Use mtgraph directly only after recording an environment snapshot.
14. Do not make semantic kNN the default unless eval artifacts show it improves dep-only.
15. Do not use text-inferred graph edges for benchmark claims.
16. Do not rerun Jixia extraction.
17. Do not rebuild the existing Jixia graph unless required for compatibility.

## A. Environment snapshot and model probe

1. Create:
   artifacts/env_snapshots/

2. Save current mtgraph environment state:
   - python version
   - pip freeze
   - conda list
   - conda explicit list
   - pip check

3. Write to:
   - artifacts/env_snapshots/mtgraph_before_semantic_knn_python.txt
   - artifacts/env_snapshots/mtgraph_before_semantic_knn_pip_freeze.txt
   - artifacts/env_snapshots/mtgraph_before_semantic_knn_conda_list.txt
   - artifacts/env_snapshots/mtgraph_before_semantic_knn_conda_explicit.txt
   - artifacts/env_snapshots/mtgraph_before_semantic_knn_pip_check.txt

4. Probe Qwen3-Embedding-8B local model path.
   Preferred path:
   /data2/yihan/models/Qwen3-Embedding-8B

5. Use offline mode:
   HF_HUB_OFFLINE=1
   TRANSFORMERS_OFFLINE=1
   CUDA_VISIBLE_DEVICES=5

6. Run a tiny model-load smoke on GPU5:
   - load tokenizer/model or SentenceTransformer wrapper, depending on repository-supported embedding code
   - embed 2 short strings
   - verify output shape
   - verify finite values
   - record dtype
   - record max GPU memory if possible

7. Save:
   artifacts/semantic_knn/model_smoke.json

8. If model load fails due to dependency mismatch, perform one minimal mtgraph repair only if obvious.
   Record before/after package state.
   Do not reinstall torch unless absolutely required.

9. If model load fails due to OOM:
   SKIPPED_SEMANTIC_KNN_GPU5_OOM

10. If model load fails due to package/model architecture mismatch:
    SKIPPED_SEMANTIC_KNN_MODEL_LOAD_ERROR

## B. Inspect existing semantic assets before embedding

1. Inspect local cuVS files:
   data/cuvs/mathlib-v4.28.0-rc1/metadata.pkl
   data/cuvs/mathlib-v4.28.0-rc1/texts.pkl
   data/cuvs/mathlib-v4.28.0-rc1/cuvs_index.bin

2. Inspect whether existing embeddings/vectors are locally available under:
   - data/cuvs/
   - data/embeddings/
   - artifacts/
   - /data2/yihan/
   - /data2/junyizhang/

3. Look for files such as:
   - embeddings.npy
   - embeddings.memmap
   - vectors.npy
   - corpus_embeddings.*
   - *.f16
   - *.float16
   - *.float32
   - faiss index files
   - cuVS vector files

4. Save inspection report:
   artifacts/semantic_knn/asset_inspection.json

5. Prefer reuse order:
   a. existing corpus embeddings aligned to the 310,579 official declarations
   b. existing cuVS index if it supports querying and returning corpus neighbors
   c. new Qwen3-Embedding-8B embedding pass over official corpus passages

6. Do not do O(n^2) brute-force all-pairs similarity.

7. If no ANN backend exists and cuVS cannot be used for all-node kNN:
   SKIPPED_SEMANTIC_KNN_NO_ANN_BACKEND

## C. Passage construction

1. Use official released JSONL as the node universe and hydration source:
   data/jsonl/mathlib-v4.28.0-rc1/lsv2-mathlib-v4.28.0-rc1.jsonl

2. Use exactly 310,579 standard-mode declaration nodes.

3. Reuse existing LeanSearch v2 passage formatting helpers if present.

4. If no helper is available, construct semantic embedding text with:
   - declaration name
   - kind
   - type or signature
   - informal_name
   - informal_description
   - value only for definitions, classes, and instances when appropriate
   - do not include theorem proof terms as semantic content

5. Save passage manifest:
   artifacts/semantic_knn/passages_manifest.json

6. The manifest must include:
   - corpus JSONL path
   - row count
   - distinct declaration names
   - passage template version
   - field inclusion policy
   - hash of passage text file
   - whether theorem values were excluded

## D. Embedding cache

1. If new embeddings are required, embed all 310,579 passages using local Qwen3-Embedding-8B on GPU5.

2. Use resumable batching.

3. Save embeddings as memory-mapped or chunked artifacts:
   artifacts/semantic_knn/qwen3_embedding_8b/
   including:
   - embeddings.float16.memmap or equivalent
   - names.jsonl
   - manifest.json
   - batch_progress.json
   - failed_batches.jsonl if any

4. Use float16 storage if accuracy is acceptable, but normalize vectors using float32 computation where appropriate.

5. Record:
   - model path
   - embedding dimension
   - dtype
   - batch size
   - total rows embedded
   - elapsed time
   - GPU device
   - max GPU memory
   - package versions

6. Run in stages:
   - stage_128 smoke
   - stage_4096
   - full_310579

7. Do not run full embedding until stage_128 and stage_4096 pass.

## E. Build semantic kNN edges

1. Build semantic kNN edges over the official 310,579-node universe.

2. Initial raw k:
   raw_top_k = 64

3. Export two semantic profiles:
   - semantic_knn_directed_k16
   - semantic_knn_mutual_k16

4. Edge rules:
   - exclude self edges
   - deduplicate declaration names
   - keep only neighbors in official corpus node set
   - keep top 16 semantic neighbors after filtering
   - store cosine similarity if available
   - optional threshold default 0.0 for first run, but report similarity quantiles
   - support thresholded variants later

5. Edge type:
   semantic_knn

6. Save graph artifacts:
   artifacts/graph_standard_real/semantic_knn_directed_k16
   artifacts/graph_standard_real/semantic_knn_mutual_k16

7. Save edge stats with:
   - num_nodes
   - semantic_knn_edge_count
   - average semantic degree
   - p50/p90/p99 degree
   - similarity min/p25/p50/p75/p95/max
   - mutual filter retention rate
   - embedding_model_path
   - embedding_manifest_path
   - source = qwen3_embedding_8b_local

## F. Mixed graph artifacts

Build mixed graph artifacts by combining dep-only Jixia edges with semantic kNN edges.

Base graph:
artifacts/graph_standard_real/jixia_merged_graph_dep_only

Semantic graphs:
artifacts/graph_standard_real/semantic_knn_directed_k16
artifacts/graph_standard_real/semantic_knn_mutual_k16

Create:
1. dep_only_semantic_directed_w001
2. dep_only_semantic_directed_w005
3. dep_only_semantic_mutual_w001
4. dep_only_semantic_mutual_w005

Save under:
artifacts/graph_standard_real/

Each mixed artifact must report:
- dep edge count
- semantic_knn edge count
- reverse edge count
- same_module edge count
- co_premise edge count
- text_inferred edge count
- edge weight profile
- graph_artifact_type
- dependency_source
- semantic_source

Do not mix reverse-dependency, same-module, co-premise, or text-inferred edges into these first semantic experiments.

## G. Evaluation

Use cached public endpoint fair810 responses.

Endpoint cap-aware facts:
- endpoint requested num_results=100
- endpoint actually returns 50 candidates per query
- PPR actual seed count is 50
- preserve_top_k=10 for no-reranker guardrail
- same-depth Recall@50 is the primary metric
- Recall@100 is graph-expanded depth from endpoint-top50 seeds, not endpoint-top100 comparison

Evaluate the following profiles:
1. dep_only baseline
2. semantic_knn_directed_k16 only
3. semantic_knn_mutual_k16 only
4. dep_only_semantic_directed_w001
5. dep_only_semantic_directed_w005
6. dep_only_semantic_mutual_w001
7. dep_only_semantic_mutual_w005

Use:
- endpoint actual top50 as seeds
- graph_expand_m=1000
- preserve_top_k=10
- final_top_k=100
- no local reranker
- no public endpoint calls unless cache miss is explicitly reported

Save:
artifacts/public_endpoint_graph_eval_fair810_semantic_knn_ablation/summary.json

For every profile report:
- nDCG@1
- nDCG@5
- nDCG@10
- Recall@10
- same-depth Recall@50
- expanded-depth Recall@100_from_endpoint_top50_seed
- rescued@50 vs dep_only
- lost@50 vs dep_only
- rescue_loss_ratio@50 vs dep_only
- graph_only_candidates@50
- graph_only_queries@50
- average PPR runtime
- p95 PPR runtime
- average candidate union size
- p95 candidate union size
- edge counts by type
- memory footprint of graph artifact

Main decision:
Compare each semantic profile against dep_only, not just against public endpoint baseline.

## H. Optional smaller diagnostics

If full fair810 semantic eval is too slow, run:
- stage_50
- stage_200
- fair810 only after stage_50 and stage_200 pass

Save staged outputs under:
artifacts/public_endpoint_graph_eval_fair810_semantic_knn_ablation/stage_50/
artifacts/public_endpoint_graph_eval_fair810_semantic_knn_ablation/stage_200/

## I. Acceptance criteria

This goal succeeds if one of the following is true.

Success:
- Qwen3-Embedding-8B local model loads on GPU5
- semantic kNN graph is built over all 310,579 standard nodes
- at least one semantic-only graph artifact is produced
- at least one dep_only + semantic mixed artifact is produced
- cap-aware fair810 or staged eval exists
- summary.json compares semantic profiles against dep_only
- docs explain whether semantic kNN should or should not be recommended

Blocked:
- local Qwen3-Embedding-8B model not found
- GPU5 OOM
- package/model mismatch prevents model load
- no ANN backend can build/query kNN without O(n^2)
- full embedding or kNN build exceeds practical runtime/storage and needs human approval

## J. Recommendation rule

Do not make semantic kNN default unless it satisfies at least one of:

1. same-depth Recall@50 improves over dep_only by at least +0.005 absolute without nDCG@10 or Recall@10 loss.
2. theorem-only or hard-query slice improves meaningfully without overall Recall@50 regression.
3. semantic kNN improves rescue/loss balance over dep_only and runtime remains acceptable.

If semantic kNN does not beat dep_only:
- keep dep_only as recommended default
- document semantic kNN as evaluated but not recommended
- keep semantic graph builder as optional experimental feature

## K. Tests and verification

Run:
conda run -n mtgraph python -m unittest discover -s tests -v

Run:
conda run -n mtgraph python -m compileall src scripts tests

Add tests for:
- semantic kNN graph excludes self edges
- semantic kNN graph respects k cap
- mutual kNN keeps only mutual edges
- mixed graph edge counts are correctly separated
- graph_artifact_type and semantic_source metadata are correct
- no text-inferred edges are introduced

## L. Documentation

Update:
- docs/graph_standard.md
- docs/codex/graph_standard_progress.md

Add:
- semantic kNN build instructions
- model path and GPU5 usage
- cap-aware evaluation interpretation
- semantic kNN ablation result
- recommended/default decision

# M. Reranker-aware semantic kNN evaluation

## Purpose

The earlier semantic kNN evaluation is a no-reranker candidate-expansion ablation with preserve_top_k=10. It tests whether semantic kNN edges improve depth recall.

This section tests whether semantic kNN edges can improve final top-k ranking after local reranking over graph-expanded candidate unions.

This is necessary because LeanSearch v2 standard mode is an embedding + reranker pipeline, and graph expansion should ultimately be evaluated as candidate-pool expansion followed by reranking, not as graph-score-only head ranking.

## Additional constraints

1. Do not start a local LeanSearch server.
2. Do not run ./scripts/serve.sh.
3. Do not create a new conda environment.
4. Do not create a Python venv.
5. Use mtgraph directly only after environment snapshot.
6. Use only physical GPU 5:
   CUDA_VISIBLE_DEVICES=5
7. Use offline model loading:
   HF_HUB_OFFLINE=1
   TRANSFORMERS_OFFLINE=1
8. Do not download models from Hugging Face.
9. Use local models only:
   - embedding model: /data2/yihan/models/Qwen3-Embedding-8B
   - reranker model: /data2/yihan/models/Qwen3-Reranker-8B
10. If Qwen3-Reranker-8B is not found locally, mark:
    SKIPPED_SEMANTIC_KNN_RERANK_LOCAL_MODEL_NOT_FOUND
11. If package repair is needed, snapshot mtgraph before and after.
12. Do not reinstall torch unless absolutely necessary.
13. Do not compare graph+rerank directly against public endpoint order as the main graph gain.
14. The primary semantic-kNN rerank delta is:
    local_rerank_dep_semantic - local_rerank_dep_only

## M1. Environment and reranker model probe

1. Save mtgraph environment snapshot if not already saved for this semantic kNN goal:
   artifacts/env_snapshots/mtgraph_before_semantic_knn_rerank_pip_freeze.txt
   artifacts/env_snapshots/mtgraph_before_semantic_knn_rerank_conda_list.txt
   artifacts/env_snapshots/mtgraph_before_semantic_knn_rerank_pip_check.txt

2. Probe local reranker model path:
   /data2/yihan/models/Qwen3-Reranker-8B

3. Run import probe in mtgraph:
   conda run -n mtgraph python - <<'PY'
   import transformers, huggingface_hub
   print("transformers", transformers.__version__)
   print("huggingface_hub", huggingface_hub.__version__)
   try:
       import sentence_transformers
       print("sentence_transformers", sentence_transformers.__version__)
   except Exception as e:
       print("sentence_transformers import failed:", repr(e))
       raise
   PY

4. If the known Hugging Face mismatch appears:
   transformers requires huggingface-hub>=0.34.0,<1.0 but huggingface-hub==1.20.1 is installed

   then repair mtgraph directly with the minimal change:
   conda run -n mtgraph python -m pip install --upgrade --force-reinstall "huggingface-hub>=0.34.0,<1.0"

5. If sentence-transformers or accelerate are missing, install:
   conda run -n mtgraph python -m pip install --upgrade "sentence-transformers" "accelerate"

6. Run:
   conda run -n mtgraph python -m pip check

7. Run existing tests after package repair:
   conda run -n mtgraph python -m unittest discover -s tests -v
   conda run -n mtgraph python -m compileall src scripts tests

8. If tests regress, stop and mark:
   SKIPPED_SEMANTIC_KNN_RERANK_MTGRAPH_REPAIR_REGRESSED_TESTS

9. Run a tiny reranker model smoke on GPU5:
   - load Qwen3-Reranker-8B from local path only
   - score 2 query-candidate pairs
   - save scores and model metadata

10. Save:
    artifacts/semantic_knn_rerank/model_smoke.json

11. If model load fails, mark one of:
    SKIPPED_SEMANTIC_KNN_RERANK_GPU5_OOM
    SKIPPED_SEMANTIC_KNN_RERANK_MODEL_LOAD_ERROR
    SKIPPED_SEMANTIC_KNN_RERANK_DEPENDENCY_CONFLICT

## M2. Candidate pools

Use cached public endpoint fair810 results.

Endpoint cap-aware facts:
- public endpoint requested 100 results
- public endpoint actually returns 50 results per query
- endpoint actual top50 is the seed candidate set
- same-depth Recall@50 is the primary candidate-expansion metric
- expanded Recall@100 is from endpoint-top50 seeds, not endpoint-top100

Candidate sources:

A. public_order_baseline
   Existing cached public endpoint order.

B. local_rerank_endpoint_top50
   Endpoint actual top50 candidates reranked locally.

C. local_rerank_dep_only
   Endpoint actual top50
   + dep-only Jixia graph-expanded candidates
   reranked locally.

D. local_rerank_semantic_only
   Endpoint actual top50
   + semantic kNN graph-expanded candidates
   reranked locally.

E. local_rerank_dep_semantic
   Endpoint actual top50
   + dep-only Jixia graph-expanded candidates
   + semantic kNN graph-expanded candidates
   reranked locally.

Primary deltas:
- C - B measures dep-only graph benefit after reranking.
- D - B measures semantic-only graph benefit after reranking.
- E - C measures added value of semantic kNN beyond dep-only.
- E - B measures full dep+semantic graph benefit after reranking.

Do not use C - A or E - A as the main graph claim, because that mixes local reranker quality with graph expansion quality.

## M3. Candidate settings

Use:
- endpoint_actual_top_n = 50
- final_top_k = 100
- dep graph artifact:
  artifacts/graph_standard_real/jixia_merged_graph_dep_only
- semantic graph artifact:
  choose the best completed semantic graph from no-reranker ablation
  preferred order:
    1. dep_only_semantic_mutual_w001 if built and good
    2. dep_only_semantic_directed_w001 if built and good
    3. semantic_knn_mutual_k16
    4. semantic_knn_directed_k16
- graph_expand_m for each graph source:
  start with 200
  optionally test 500 after stage_50 succeeds
- no text-inferred edges
- no same-module edges
- no co-premise edges
- no reverse-dependency edges unless explicitly part of a separate ablation

Deduplicate by declaration name.

Cache reranker scores by:
- query id
- query text hash
- declaration name
- candidate text hash
- reranker model path
- reranker prompt/template version

## M4. Reranker input formatting

Use existing LeanSearch v2 reranker formatting helpers if available.

If no helper exists, format candidate text with:
- declaration name
- kind
- type/signature
- informal_name
- informal_description
- value only for definitions, classes, and instances when appropriate
- do not include theorem proof terms as semantic content

Use a kind-aware reranker instruction if repository helpers support it.

Record:
- passage/reranker template version
- whether theorem proof values are excluded
- whether kind-aware formatting is used

## M5. Staged reranker eval

Run in stages:

1. stage_5
2. stage_50
3. fair810

Do not run fair810 until stage_5 and stage_50 pass.

Use cached public endpoint responses only. If fair810 cache is incomplete, stop and mark:
FAIR810_PUBLIC_ENDPOINT_CACHE_INCOMPLETE

Save artifacts under:
artifacts/public_endpoint_graph_eval_fair810_semantic_knn_gpu5_rerank/

Required files:
- public_order_baseline_per_query.jsonl
- local_rerank_endpoint_top50_per_query.jsonl
- local_rerank_dep_only_per_query.jsonl
- local_rerank_semantic_only_per_query.jsonl
- local_rerank_dep_semantic_per_query.jsonl
- summary.json
- config.json
- reranker_cache_manifest.json
- failed_queries.jsonl if any
- model_smoke.json

## M6. Metrics

For A/B/C/D/E, report:
- nDCG@1
- nDCG@5
- nDCG@10
- Recall@10
- Recall@50
- Recall@100

Report deltas:
- B - A
- C - B
- D - B
- E - C
- E - B
- E - A

Primary semantic-kNN rerank delta:
- E - C

Diagnostics:
- rescued@10/50/100 for C vs B
- lost@10/50/100 for C vs B
- rescued@10/50/100 for E vs C
- lost@10/50/100 for E vs C
- rescue_loss_ratio@50 for C vs B
- rescue_loss_ratio@50 for E vs C
- graph-only candidates surviving rerank into top10/top50/top100
- semantic-only candidates surviving rerank into top10/top50/top100
- dep-only candidates surviving rerank into top10/top50/top100
- average candidate union size
- p95 candidate union size
- average PPR runtime
- p95 PPR runtime
- average rerank runtime per query
- p95 rerank runtime per query
- GPU device used
- CUDA_VISIBLE_DEVICES
- max GPU memory observed if available
- reranker model path
- package versions after repair

## M7. Guardrail variants

If open reranking succeeds, run guardrail variants for C and E:
- preserve_top1_then_rerank_rest
- preserve_top3_then_rerank_rest
- preserve_top10_then_rerank_rest

Save under:
artifacts/public_endpoint_graph_eval_fair810_semantic_knn_gpu5_rerank/guardrails/

These are secondary. Do not run guardrails if open reranking fails.

## M8. Decision rule for semantic kNN with reranking

Do not recommend semantic kNN as a default edge type unless E beats C on at least one of:

1. nDCG@10 improves by at least +0.005 absolute without Recall@50 loss.
2. Recall@10 improves by at least +0.005 absolute without nDCG@10 loss.
3. Recall@50 improves by at least +0.005 absolute without nDCG@10 or Recall@10 loss.
4. theorem-only or hard-query slice improves meaningfully without overall regression.

If semantic kNN does not beat dep-only after reranking:
- keep dep_only as recommended default
- document semantic kNN as evaluated but not recommended
- keep semantic kNN builder as optional experimental feature

## M9. Final verification

Run:
conda run -n mtgraph python -m unittest discover -s tests -v

Run:
conda run -n mtgraph python -m compileall src scripts tests

Update:
- docs/graph_standard.md
- docs/codex/graph_standard_progress.md

Final response must include:
1. whether reranker-aware semantic kNN evaluation was attempted
2. whether mtgraph was modified directly
3. package repair result
4. whether Qwen3-Reranker-8B loaded from local path
5. whether GPU5 was used
6. stage_5 / stage_50 / fair810 status
7. artifact paths
8. A/B/C/D/E metrics if summary.json exists
9. primary semantic rerank delta E-C
10. whether semantic kNN is recommended after reranking
11. remaining blockers