Title: Graph-Augmented Standard Mode MVP for LeanSearch v2

Objective:
Implement an optional graph-augmented retrieval postprocessor for LeanSearch v2 standard mode. The goal is to improve candidate expansion and Recall@50-style behavior while preserving the existing embedding-reranker standard mode as the default.

Scientific design:
- Do not implement global PageRank as the main feature.
- Implement query-personalized PageRank seeded by standard-mode candidates.
- Use standard-mode top-N candidates as seeds.
- Seed distribution should use reranker scores if available; otherwise use reciprocal rank.
- Run PPR over a typed declaration graph.
- Expand the candidate pool with top graph-neighborhood nodes.
- Merge original standard candidates and graph-expanded candidates.
- If the reranker interface supports arbitrary candidates, rerank the merged pool.
- If not, compute a combined score:
  combined_score =
    alpha * normalized_standard_score
    + beta * normalized_ppr_score
    - gamma * hub_penalty
  where hub_penalty is based on log indegree/outdegree or declaration frequency.
- The final result object should expose graph_score, seed_source, and edge/path evidence when available, but existing response schemas must remain backward-compatible.

MVP graph:
Nodes:
- all extractable Mathlib declarations present in the existing corpus metadata
- use exactly the same declaration IDs/names as standard mode

Edges:
1. dep: declaration u depends on declaration v
2. rev_dep: reverse of dep
3. same_module: weak edge between declarations in the same module/file
4. semantic_knn: optional only if existing embeddings/index can be reused cheaply; do not recompute all embeddings
5. co_premise: optional only if proof dependency lists are already available

Edge weights:
- dep: 1.0
- rev_dep: 0.7
- same_module: 0.05
- semantic_knn: configurable, default off
- co_premise: configurable, default off
All weights must be configurable.

Implementation requirements:
- Add a graph config object or YAML/JSON config.
- Add graph artifact builder that loads corpus metadata and writes:
  - graph adjacency as sparse matrix or efficient serialized format
  - node_id to declaration_id/name mapping
  - edge statistics JSON
- Add deterministic PPR implementation:
  - restart probability configurable
  - max iterations configurable
  - tolerance configurable
  - sparse matrix implementation preferred
  - unit tests on a tiny graph
- Add standard-mode integration:
  - graph_augment default false
  - initial_top_n configurable, default 200
  - graph_expand_m configurable, default 300
  - final_top_k configurable
  - if graph files are missing and graph_augment is false, no error
  - if graph_augment is true and graph files are missing, return a clear actionable error
- Add CLI or config support following existing repository conventions.
- Add docs explaining how to build the graph and run graph-augmented search.
- Add tests:
  1. graph builder on tiny fixture
  2. PPR ranking on tiny fixture
  3. no-graph standard mode behavior is unchanged
  4. graph_augment mode gracefully handles missing graph artifact
  5. graph expansion can introduce graph-only candidates
- Add evaluation script or extend existing eval:
  - run baseline standard mode and graph-augmented mode on a small MathlibQR subset if available
  - report nDCG@1/5/10 and Recall@10/50 when ground truth exists
  - save results to artifacts/graph_standard_eval.json
  - do not claim improvement unless the artifact exists

Non-goals for this MVP:
- no reasoning mode changes
- no LLM judge
- no proof generation loop
- no fine-tuning
- no full GraphRAG prompt generation
- no global static PageRank as the main ranking method
- no default production behavior change

Acceptance criteria:
- Existing tests pass.
- New graph unit tests pass.
- Existing standard mode output is unchanged when graph_augment=false.
- A graph artifact can be built from the smallest available corpus fixture or a real metadata sample.
- A smoke query can run with graph_augment=true and returns results with graph_score metadata.
- An eval JSON artifact is produced comparing baseline vs graph_augment on the smallest available benchmark subset.
- The final response must summarize changed files, commands run, metrics observed, and remaining risks.

Benchmark Target Section

Primary benchmark:
- MathlibQR fair subset, the same 810-query subset used in the LeanSearch v2 paper.
- Compare baseline standard mode with graph_augment=false against graph_augment=true.
- Store baseline and graph outputs as JSONL so per-query deltas can be inspected.

Baseline numbers from LeanSearch v2 rerank:
- nDCG@1: 0.470
- nDCG@5: 0.601
- nDCG@10: 0.623
- Recall@10: 0.780
- Recall@50: 0.847
- Recall@100: 0.858

Merge gate:
- graph_augment=false must preserve existing standard-mode output exactly.
- graph_augment=true must satisfy:
  - nDCG@10 >= 0.620
  - Recall@10 >= 0.775
  - Recall@50 >= 0.847
  - Recall@100 >= 0.858
- The graph mode must introduce graph-only candidates into the merged candidate pool for at least 20% of evaluated queries.
- rescued@50 must be greater than or equal to lost@50.

Meaningful improvement target:
- nDCG@10 >= 0.628
- Recall@10 >= 0.790
- Recall@50 >= 0.860
- Recall@100 >= 0.875

Strong target:
- nDCG@10 >= 0.640
- Recall@10 >= 0.800
- Recall@50 >= 0.870
- Recall@100 >= 0.885

Slice diagnostics:
Report metrics for:
- hard queries
- nickname queries
- special-case queries
- declaration kind: theorem, def, instance

Slice targets:
- Hard nDCG@10 >= 0.585
- Hard Recall@10 >= 0.740
- Special-case nDCG@10 >= 0.530
- Special-case Recall@10 >= 0.820
These slice targets are diagnostics, not mandatory merge gates, because some slices are small.

Graph-specific diagnostics:
For every eval run, report:
- graph_only_candidates@50
- rescued@10, rescued@50, rescued@100
- lost@10, lost@50, lost@100
- rescue_loss_ratio@50
- average and p95 PPR runtime
- average node degree of top-50 returned declarations
- high-degree hub declaration frequency
- ablation by edge type:
  1. dep only
  2. dep + rev_dep
  3. dep + rev_dep + same_module
  4. optional semantic_knn if available

Rules:
- Do not claim improvement unless the JSON eval artifact exists.
- Report absolute metric values and deltas against baseline.
- Prefer paired per-query comparison and bootstrap confidence intervals when feasible.
- Do not tune on the final test split if a dev split exists.
- If no official dev split exists, create a deterministic dev/eval split and document the seed.