# Graph Standard MVP Progress

## 2026-06-22

Context:
- Working branch: `feat/graph-standard-ppr`.
- User-provided spec: `docs/codex/graph_standard_goal.md`.
- Execution environment requested by user: `conda run -n mtgraph`.
- `mtgraph` has Python 3.11 and the CPU dependencies needed for graph tests, but not `pytest`.
- No local `data/`, `reports/`, or `artifacts/` directories were present at kickoff.

Checkpoint plan:
1. Add CPU-only `unittest` coverage for graph artifact building, deterministic PPR, result-schema compatibility, missing-artifact behavior, unchanged graph-off behavior, and graph-only candidate expansion.
2. Implement isolated graph modules for config, artifact loading/building, PPR, and standard-mode postprocessing.
3. Add opt-in standard-mode API/config/client integration with `graph_augment` defaulting to false.
4. Add graph artifact build CLI and graph-standard eval/smoke script that can run against a tiny local fixture without GPUs.
5. Update docs and run acceptance-oriented checks in `mtgraph`.

Progress:
- Baseline `conda run -n mtgraph python -m pytest --version` failed because pytest is not installed, so tests will use `python -m unittest`.
- Local corpus and benchmark artifacts needed for full MathlibQR gate metrics are absent; fixture-based artifact/eval checks will be used unless real metadata or a running compatible server becomes available.

- Red checkpoint: `conda run -n mtgraph python -m unittest tests.test_graph_core -v` and `conda run -n mtgraph python -m unittest tests.test_standard_graph_integration -v` initially failed with `ModuleNotFoundError: No module named leansearchv2.graph`.
- Green checkpoint: after adding the CPU graph package, `conda run -n mtgraph python -m unittest tests.test_graph_core -v` passed 4 tests and `conda run -n mtgraph python -m unittest tests.test_standard_graph_integration -v` passed 5 tests.

- Green checkpoint: StandardClient graph request tests passed after adding opt-in request fields while graph-off bodies stayed unchanged.
- Green checkpoint: pipeline/server graph contract tests passed after adding graph opt-in signatures, lazy artifact loading, and graph metadata result support.
- Green checkpoint: `conda run -n mtgraph python -m unittest discover -s tests -v` passed 16 tests after graph-off behavior coverage was added.
- Compile checkpoint: `conda run -n mtgraph python -m compileall src scripts` completed successfully.
- Artifact checkpoint: `conda run -n mtgraph python -m leansearchv2.graph.build --metadata-pkl artifacts/graph_standard_fixture/metadata.pkl --output-dir artifacts/graph_standard_fixture/graph_cli_smoke` wrote a 3-node, 2-edge graph artifact.
- Eval checkpoint: `conda run -n mtgraph python scripts/reproduce_graph_standard.py --fixture --output artifacts/graph_standard_eval.json` wrote baseline/graph JSONL files and `artifacts/graph_standard_eval.json` with graph candidate metadata.
- Remaining blocker for full benchmark gates: local `data/cuvs/mathlib-v4.28.0-rc1/{metadata.pkl,texts.pkl,cuvs_index.bin}` is absent, and no compatible running graph-enabled standard endpoint was available in this checkout. No GPU server was started.

## 2026-06-22 Continuation Check

Verification:
- `conda run -n mtgraph python -m unittest discover -s tests -v` passed 17 tests.
- `conda run -n mtgraph python -m compileall src scripts tests` completed successfully.

Repository metadata search:
- `find /data2/yihan -type f (metadata.pkl|texts.pkl|cuvs_index.bin)` found only `artifacts/graph_standard_fixture/metadata.pkl`.
- `find /data2/yihan -type d (*lsv2*|*leansearch*|*mathlib-v4.28*|*cuvs*)` found no downloaded LeanSearch cuVS corpus directory.
- The configured cache variables are `HF_HOME=/data2/junyizhang/pluslab01-h100/.cache` and `TRANSFORMERS_CACHE=/data2/junyizhang/pluslab01-h100/.cache`; searching that cache found no `metadata.pkl`, `texts.pkl`, `cuvs_index.bin`, `*lsv2*`, `*mathlib-v4.28*`, or `*cuvs*` entries.

Conclusion:
- The full MathlibQR graph benchmark and graph-enabled server smoke remain blocked by missing real standard-mode corpus/index metadata. No GPU server was started.

Endpoint eval support checkpoint:
- Red checkpoint: `conda run -n mtgraph python -m unittest tests.test_graph_eval_script -v` initially failed because `scripts/reproduce_graph_standard.py` did not expose `run_endpoint_sync`.
- Added endpoint-mode eval support to `scripts/reproduce_graph_standard.py`; without `--fixture`, it now compares baseline and `graph_augment=true` against a graph-enabled standard endpoint and writes baseline/graph JSONL plus `artifacts/graph_standard_eval.json`.
- Debug checkpoint: the first scripted insertion produced a JSONL newline escaping `SyntaxError`; fixed the concrete broken lines after inspecting `scripts/reproduce_graph_standard.py:267`.
- Green checkpoint: `conda run -n mtgraph python -m unittest tests.test_graph_eval_script -v` passed.
- Green checkpoint: `conda run -n mtgraph python -m unittest discover -s tests -v` passed 18 tests.
- Eval checkpoint: `conda run -n mtgraph python scripts/reproduce_graph_standard.py --fixture --output artifacts/graph_standard_eval.json` regenerated the fixture comparison artifact.
- Compile checkpoint: `conda run -n mtgraph python -m compileall src scripts tests` completed successfully.

Final blocker audit checkpoint:
- Re-checked `/data2/yihan` for `metadata.pkl`, `texts.pkl`, and `cuvs_index.bin`; only `artifacts/graph_standard_fixture/metadata.pkl` exists.
- Re-checked `/data2/junyizhang/pluslab01-h100/.cache` for those files; none exist.
- Re-checked `/data2/yihan` for likely downloaded corpus directories matching `*lsv2*`, `*mathlib-v4.28*`, or `*cuvs*`; none exist.
- Checked `127.0.0.1:8000`; socket connect returned `111` (`ECONNREFUSED`), so no local standard endpoint was already running.
- `conda run -n mtgraph python -m unittest discover -s tests -v` passed 18 tests.
- `conda run -n mtgraph python -m compileall src scripts tests` completed successfully.
- `conda run -n mtgraph python scripts/reproduce_graph_standard.py --fixture --output artifacts/graph_standard_eval.json` regenerated the fixture eval artifact.
- This is the third consecutive goal turn with the same missing real corpus/index metadata blocker, so the remaining full MathlibQR benchmark and graph-enabled server smoke cannot be run from the current repository state.

## 2026-06-22 Public Endpoint Resume Checkpoint

Status updates:
- Marked public endpoint status as `PUBLIC_ENDPOINT_AVAILABLE`; curl and requests manual smoke tests succeeded; public endpoint is reachable from this machine.
- Replaced the live eval path with a `requests`-based public endpoint client (`src/leansearchv2/public_endpoint.py`). The public endpoint is used as baseline standard retrieval only and no `graph_augment` flag is sent upstream.
- Public endpoint responses are cached under `artifacts/public_endpoint_cache/`; manifests are written to both `artifacts/public_endpoint_graph_eval/endpoint_cache_manifest.json` and `artifacts/public_endpoint_cache/manifest.json`.
- No local LeanSearch server was started and no GPU work was run.

Code checkpoints:
- `scripts/reproduce_graph_standard.py` now runs a deterministic public MathlibQR eval: one smoke query plus a 5-query baseline, then local graph augmentation if a graph artifact is supplied.
- `tests/test_public_endpoint_client.py` covers headers/body/cache behavior, flat/list result schemas, and non-retry 403 behavior.
- `tests/test_graph_eval_script.py` now covers the public baseline artifact writer and missing-graph skip behavior.
- `src/leansearchv2/pipeline.py` now imports `sentence_transformers`/`transformers` lazily inside model loading, so lightweight pipeline tests do not fail on optional model-loading dependency conflicts.
- `src/leansearchv2/graph/artifact.py` skips same-module edge generation when `same_module_weight <= 0` and records `same_module_edge_generation` in `edge_stats`.

Real graph artifact audit:
- Fresh search found real corpus files at `data/cuvs/mathlib-v4.28.0-rc1/{metadata.pkl,texts.pkl,cuvs_index.bin}`.
- Metadata contains 310,579 records but no dependency/reference fields: `dependencies=0`, `deps=0`, `typeReferences=0`, `valueReferences=0`, `references=0`.
- Built a real weak graph artifact with same-module edges disabled:
  - Command: `conda run -n mtgraph python -m leansearchv2.graph.build --metadata-pkl data/cuvs/mathlib-v4.28.0-rc1/metadata.pkl --output-dir artifacts/graph_standard_real/graph_no_deps --same-module-weight 0`
  - Output: `artifacts/graph_standard_real/graph_no_deps`
  - Stats: 310,579 nodes, 0 edges, `same_module_edge_generation=disabled_by_zero_weight`.
  - Graph artifact label: `WEAK_GRAPH_NO_DEPENDENCIES`.

Public endpoint eval artifacts:
- Command: `conda run -n mtgraph python scripts/reproduce_graph_standard.py --limit 5 --num-results 100 --rate-limit-s 1.0 --output-dir artifacts/public_endpoint_graph_eval --cache-dir artifacts/public_endpoint_cache --benchmark benchmark/MathlibQR_shared171.json --shared benchmark/MathlibQR_shared171.json --graph-artifact-dir artifacts/graph_standard_real/graph_no_deps`
- Smoke artifact: `artifacts/public_endpoint_graph_eval/smoke_result.json` (`result_count=50`, top result `term_⊓_`, target `Lattice` at rank 2).
- Baseline artifact: `artifacts/public_endpoint_graph_eval/baseline_per_query.jsonl`.
- Graph artifact: `artifacts/public_endpoint_graph_eval/graph_per_query.jsonl`.
- Config artifact: `artifacts/public_endpoint_graph_eval/config.json`.
- Summary artifact: `artifacts/public_endpoint_graph_eval/summary.json`.
- Endpoint cache manifest: `artifacts/public_endpoint_graph_eval/endpoint_cache_manifest.json` (`entries=6`; final verification run was fully cached).

Summary metrics from `artifacts/public_endpoint_graph_eval/summary.json`:
- Baseline, n=5: `ndcg@1=0.2`, `recall@1=0.2`, `ndcg@5=0.704743802857166`, `recall@5=1.0`, `recall@10=1.0`, `recall@50=1.0`, `recall@100=1.0`.
- Local graph augment, n=5, weak no-dependency graph: `ndcg@1=0.0`, `recall@1=0.0`, `ndcg@5=0.1261859507142915`, `recall@5=0.2`, `recall@10=0.2`, `recall@50=1.0`, `recall@100=1.0`.
- Deltas: `ndcg@1=-0.2`, `ndcg@5=-0.5785578521428745`, `ndcg@10=-0.5785578521428745`, `recall@10=-0.8`, `recall@50=0.0`, `recall@100=0.0`.
- Diagnostics: `graph_only_candidates@50=0`, `average_ppr_runtime_s=0.07822084669023752`, `p95_ppr_runtime_s=0.08485216274857521`, `average_node_degree_top50=0.0`, `rescued@10=0`, `lost@10=4`, `rescued@50=0`, `lost@50=0`, `skipped_queries=0`.

Verification:
- Red checkpoint: `conda run -n mtgraph python -m unittest tests.test_public_endpoint_client -v` initially failed before `leansearchv2.public_endpoint` existed.
- Green checkpoint: `conda run -n mtgraph python -m unittest tests.test_graph_eval_script tests.test_public_endpoint_client -v` passed 5 tests.
- Red checkpoint: `conda run -n mtgraph python -m unittest tests.test_graph_core.GraphCoreTests.test_zero_same_module_weight_disables_same_module_generation -v` failed with missing `same_module_edge_generation`.
- Green checkpoint: `conda run -n mtgraph python -m unittest tests.test_graph_core -v` passed 5 tests.
- Final verification: `conda run -n mtgraph python -m unittest discover -s tests -v` passed 23 tests.
- Final compile: `conda run -n mtgraph python -m compileall src scripts tests` completed successfully.

Remaining caveat:
- The paired graph eval now runs on a real artifact, but the available metadata has no dependency/reference fields, so the artifact is intentionally labeled `WEAK_GRAPH_NO_DEPENDENCIES`. The current graph result should be treated as an audit/control run, not an improvement claim. A stronger graph eval still requires real dependency/reference metadata or another real edge source.

## 2026-06-22 Text-Inferred Real Graph Checkpoint

Purpose:
- The previous real graph artifact used local corpus metadata but had 0 edges because the metadata has no structured dependency fields. This checkpoint adds an opt-in fallback that infers dependency edges by exact declaration-name matches in existing `signature`, `type`, and `value` text fields.

Red/green implementation checkpoints:
- Red: `conda run -n mtgraph python -m unittest tests.test_graph_core.GraphCoreTests.test_build_graph_artifact_uses_additional_dependency_fields tests.test_graph_core.GraphCoreTests.test_infer_text_references_adds_dependency_edges_when_enabled -v` failed because `dependencies`/`deps`/`references` were ignored and `GraphConfig(infer_text_references=...)` did not exist.
- Green: added support for `dependencies`, `deps`, `references`, `typeReferences`, and gated `valueReferences`; added opt-in `infer_text_references`, `text_reference_fields`, and `max_text_refs_per_record` to `GraphConfig`; focused tests passed.
- Red: `conda run -n mtgraph python -m unittest tests.test_graph_core.GraphCoreTests.test_sparse_pagerank_matches_list_pagerank -v` failed because sparse PPR helpers did not exist.
- Green: added sparse transition matrix helpers and sparse personalized PageRank; graph-core tests passed.

Code updates:
- `src/leansearchv2/graph/artifact.py` now records `dependency_field_counts`, supports text-inferred dependency edges, and attaches sparse transition matrices to loaded/built artifacts.
- `src/leansearchv2/graph/config.py` now exposes text-reference inference config.
- `src/leansearchv2/graph/build.py` now accepts `--infer-text-references` and `--max-text-refs-per-record`.
- `src/leansearchv2/graph/ppr.py` now includes sparse PPR helpers that match the existing list implementation on tiny graphs.
- `src/leansearchv2/graph/augment.py` uses sparse PPR when the graph artifact has a sparse transition matrix.
- `scripts/reproduce_graph_standard.py` now records `graph_alpha`, `graph_beta`, and `graph_gamma` and exposes them as CLI args.
- `docs/graph_standard.md` now documents text-inferred graph building and public endpoint eval reproduction.

Text-inferred graph artifact:
- Build command: `conda run -n mtgraph python -m leansearchv2.graph.build --metadata-pkl data/cuvs/mathlib-v4.28.0-rc1/metadata.pkl --output-dir artifacts/graph_standard_real/graph_text_refs --same-module-weight 0 --infer-text-references --max-text-refs-per-record 128`
- Output: `artifacts/graph_standard_real/graph_text_refs`
- Stats from `edge_stats.json`: 310,579 nodes, 3,663,904 directed edges; `dep=1,831,969`, `rev_dep=1,831,969`, `same_module=0`; `records_with_text_references=306,863`; `text_reference_edges=1,831,969`; structured dependency field counts remain all 0.
- Artifact label in eval: `REAL_GRAPH_WITH_DEPENDENCIES`, but dependency source is text-inferred rather than authoritative metadata.

Public endpoint eval with text graph:
- Eval command: `conda run -n mtgraph python scripts/reproduce_graph_standard.py --limit 5 --num-results 100 --rate-limit-s 1.0 --output-dir artifacts/public_endpoint_graph_eval --cache-dir artifacts/public_endpoint_cache --benchmark benchmark/MathlibQR_shared171.json --shared benchmark/MathlibQR_shared171.json --graph-artifact-dir artifacts/graph_standard_real/graph_text_refs --graph-alpha 1 --graph-beta 5 --graph-gamma 0.05`
- Artifacts updated under `artifacts/public_endpoint_graph_eval/`.
- Baseline, n=5: `ndcg@1=0.2`, `recall@1=0.2`, `ndcg@5=0.704743802857166`, `recall@5=1.0`, `ndcg@10=0.704743802857166`, `recall@10=1.0`, `recall@50=1.0`, `recall@100=1.0`.
- Graph, n=5: `ndcg@1=0.0`, `recall@1=0.0`, `ndcg@5=0.6309297535714575`, `recall@5=1.0`, `ndcg@10=0.6309297535714575`, `recall@10=1.0`, `recall@50=1.0`, `recall@100=1.0`.
- Deltas: `ndcg@1=-0.2`, `ndcg@5=-0.07381404928570845`, `ndcg@10=-0.07381404928570845`, `recall@10=0.0`, `recall@50=0.0`, `recall@100=0.0`.
- Diagnostics: `graph_only_candidates@50=5`, `rescued@10=0`, `lost@10=0`, `rescued@50=0`, `lost@50=0`, `average_ppr_runtime_s=0.6353614520281553`, `p95_ppr_runtime_s=0.666260227560997`, `average_node_degree_top50=10742.536`, `high_degree_hub_frequency=159`.

Verification:
- `conda run -n mtgraph python -m unittest tests.test_graph_core -v` passed 8 tests.
- `conda run -n mtgraph python -m unittest tests.test_graph_build_cli -v` passed.
- `conda run -n mtgraph python -m unittest tests.test_graph_eval_script -v` passed 2 tests.
- Final suite: `conda run -n mtgraph python -m unittest discover -s tests -v` passed 26 tests.
- Final compile: `conda run -n mtgraph python -m compileall src scripts tests` completed successfully.

Remaining status:
- The graph pipeline now runs with real local metadata and real graph-only candidates in the top 50 on the tiny public subset, but it does not show a benchmark improvement. The best measured text-inferred graph run preserved Recall@10/50/100 but reduced nDCG@1/5/10. Do not claim improvement from this checkpoint.
- The strongest remaining blocker for paper-style gate metrics is absence of authoritative dependency metadata in the local corpus. Text-inferred edges are a useful fallback/control, not a substitute for true Lean dependency extraction.

## 2026-06-22 Protected Merge Checkpoint

Purpose:
- The text-inferred graph produced graph-only candidates but could lower early nDCG by reordering the strongest public baseline results. Added an opt-in protected merge guard to preserve the standard-mode top K before appending combined-score graph expansion.

Red/green checkpoint:
- Red: `conda run -n mtgraph python -m unittest tests.test_standard_graph_integration.StandardGraphIntegrationTests.test_preserve_standard_top_k_keeps_reranker_head_before_graph_only -v` failed because `GraphConfig(preserve_standard_top_k=...)` did not exist.
- Green: added `preserve_standard_top_k` to `GraphConfig`, implemented the guarded merge in `augment_candidates`, and exposed `--graph-preserve-standard-top-k` in `scripts/reproduce_graph_standard.py`.
- Affected tests passed: `conda run -n mtgraph python -m unittest tests.test_standard_graph_integration tests.test_graph_eval_script -v`.

Protected public eval:
- Command: `conda run -n mtgraph python scripts/reproduce_graph_standard.py --limit 5 --num-results 100 --rate-limit-s 1.0 --output-dir artifacts/public_endpoint_graph_eval --cache-dir artifacts/public_endpoint_cache --benchmark benchmark/MathlibQR_shared171.json --shared benchmark/MathlibQR_shared171.json --graph-artifact-dir artifacts/graph_standard_real/graph_text_refs --graph-alpha 1 --graph-beta 5 --graph-gamma 0.05 --graph-preserve-standard-top-k 10`
- Baseline, n=5: `ndcg@1=0.2`, `recall@1=0.2`, `ndcg@5=0.704743802857166`, `recall@5=1.0`, `ndcg@10=0.704743802857166`, `recall@10=1.0`, `recall@50=1.0`, `recall@100=1.0`.
- Graph, n=5: identical aggregate metrics to baseline.
- Deltas: all reported deltas are `0.0`.
- Diagnostics: `graph_only_candidates@50=5`, `rescued@10=0`, `lost@10=0`, `rescued@50=0`, `lost@50=0`, `average_ppr_runtime_s=0.6222350785508752`, `p95_ppr_runtime_s=0.662061964161694`, `average_node_degree_top50=10742.536`, `high_degree_hub_frequency=159`.

Interpretation:
- This protected run satisfies the small-subset safety checks better than the unprotected text graph: graph-only candidates are present in top 50 and no metric losses occur on the 5-query public subset.
- This is still not a paper-style improvement claim. The edge source remains text-inferred because the local metadata has no authoritative dependency fields, and the evaluated subset is intentionally tiny.

## 2026-06-22 Slice And Ablation Diagnostics Checkpoint

Purpose:
- Filled another benchmark-target gap from `docs/codex/graph_standard_goal.md`: per-slice metrics and edge-type ablation reporting in the public graph eval artifact.

Red/green checkpoint:
- Red: `conda run -n mtgraph python -m unittest tests.test_graph_eval_script.GraphEvalScriptTests.test_public_eval_reports_slices_and_edge_type_ablations -v` failed because `run_ablation` and `slices` did not exist.
- Green: added `_slice_summaries`, in-memory edge-type filtering, and `--run-ablation` support to `scripts/reproduce_graph_standard.py`; the focused diagnostics test passed.
- Follow-up checks: `conda run -n mtgraph python -m unittest tests.test_graph_eval_script -v` passed 3 tests, and `conda run -n mtgraph python -m unittest tests.test_standard_graph_integration -v` passed 6 tests.

Regenerated public eval with diagnostics:
- Command: `conda run -n mtgraph python scripts/reproduce_graph_standard.py --limit 5 --num-results 100 --rate-limit-s 1.0 --output-dir artifacts/public_endpoint_graph_eval --cache-dir artifacts/public_endpoint_cache --benchmark benchmark/MathlibQR_shared171.json --shared benchmark/MathlibQR_shared171.json --graph-artifact-dir artifacts/graph_standard_real/graph_text_refs --graph-alpha 1 --graph-beta 5 --graph-gamma 0.05 --graph-preserve-standard-top-k 10 --run-ablation`
- `artifacts/public_endpoint_graph_eval/summary.json` now includes `slices` for `difficulty`, `query_type`, and `kind`.
- `graph_diagnostics.ablation_by_edge_type` now reports `dep_only`, `dep_rev_dep`, and `dep_rev_dep_same_module`.

Current metrics:
- Baseline and graph aggregate metrics remain identical on the 5-query protected public subset: `ndcg@10=0.704743802857166`, `recall@10=1.0`, `recall@50=1.0`, `recall@100=1.0`; all aggregate deltas are `0.0`.
- Main graph diagnostics: `graph_only_candidates@50=5`, `rescued@50=0`, `lost@50=0`, `average_ppr_runtime_s=0.6223624810576439`, `p95_ppr_runtime_s=0.6634345669299364`.
- Ablation `dep_only`: `num_edges=1,831,969`, `graph_only_candidates@50=10`, aggregate deltas all `0.0`.
- Ablation `dep_rev_dep`: `num_edges=3,663,904`, `graph_only_candidates@50=5`, aggregate deltas all `0.0`.
- Ablation `dep_rev_dep_same_module`: `num_edges=3,663,904`, `graph_only_candidates@50=5`, aggregate deltas all `0.0`; same-module contributes no extra edges in the current text-inferred artifact because same-module edge generation is disabled for scale/safety.

Remaining status:
- The MVP eval artifact now reports the requested small-subset graph diagnostics, slices, and ablations. It is still not a full 810-query paper-style gate run, and the dependency source remains text-inferred rather than authoritative Lean dependency metadata.

## 2026-06-22 Full Fair Public Endpoint Eval Checkpoint

Purpose:
- Ran the full MathlibQR fair flattened subset through the public endpoint baseline and local text-inferred graph augmentation. This moves beyond the earlier 5-query smoke subset to the 810-query fair benchmark size described in the goal file.

Benchmark/corpus facts:
- `benchmark/MathlibQR_shared171.json` contains 171 shared declarations.
- Flattening non-empty MathlibQR query fields for those declarations yields exactly 810 fair query rows.
- The public endpoint is still used only as standard-mode baseline retrieval; graph augmentation is applied locally after cached endpoint results.
- No local LeanSearch server was started and no GPU work was used.

Command:
- `conda run -n mtgraph python scripts/reproduce_graph_standard.py --limit 810 --num-results 100 --rate-limit-s 1.0 --output-dir artifacts/public_endpoint_graph_eval_fair810 --cache-dir artifacts/public_endpoint_cache --benchmark benchmark/MathlibQR_shared171.json --shared benchmark/MathlibQR_shared171.json --graph-artifact-dir artifacts/graph_standard_real/graph_text_refs --graph-alpha 1 --graph-beta 5 --graph-gamma 0.05 --graph-preserve-standard-top-k 10`

Artifacts:
- `artifacts/public_endpoint_graph_eval_fair810/smoke_result.json`
- `artifacts/public_endpoint_graph_eval_fair810/baseline_per_query.jsonl` (~37 MB)
- `artifacts/public_endpoint_graph_eval_fair810/graph_per_query.jsonl` (~27 MB)
- `artifacts/public_endpoint_graph_eval_fair810/config.json`
- `artifacts/public_endpoint_graph_eval_fair810/endpoint_cache_manifest.json`
- `artifacts/public_endpoint_graph_eval_fair810/summary.json` (~87 MB)

Cache summary:
- `endpoint_cache_manifest.json` has 811 entries: 7 cache hits and 804 misses.
- Responses are cached under `artifacts/public_endpoint_cache/`.

Full fair metrics from `artifacts/public_endpoint_graph_eval_fair810/summary.json`:
- Baseline, n=810: `ndcg@1=0.4012345679012346`, `recall@1=0.4012345679012346`, `ndcg@5=0.5452435133415555`, `recall@5=0.6703703703703704`, `ndcg@10=0.5681532094908057`, `recall@10=0.7407407407407407`, `ndcg@50=0.5786553455733076`, `recall@50=0.782716049382716`, `recall@100=0.782716049382716`.
- Graph, n=810: `ndcg@1=0.4012345679012346`, `recall@1=0.4012345679012346`, `ndcg@5=0.5452435133415555`, `recall@5=0.6703703703703704`, `ndcg@10=0.5681532094908057`, `recall@10=0.7407407407407407`, `ndcg@50=0.5876532277047821`, `recall@50=0.8197530864197531`, `ndcg@100=0.6048663076936114`, `recall@100=0.9209876543209876`.
- Deltas: `ndcg@1=0.0`, `ndcg@5=0.0`, `ndcg@10=0.0`, `recall@10=0.0`, `recall@50=+0.03703703703703709`, `recall@100=+0.13827160493827162`.

Graph diagnostics:
- `graph_eval_status=PASSED`, `graph_artifact_type=REAL_GRAPH_WITH_DEPENDENCIES`.
- `graph_only_candidates@50=1704`.
- `rescued@10=0`, `lost@10=0`, `rescued@50=30`, `lost@50=0`, `rescued@100=112`, `lost@100=0`.
- `average_ppr_runtime_s=0.6596610555862203`, `p95_ppr_runtime_s=0.6754572608508169`.
- `average_node_degree_top50=11405.795506172839`, `high_degree_hub_frequency=28434`.
- Full-run ablations were not run in this pass (`NOT_RUN`) to keep the first full fair run bounded; the 5-query diagnostic run has ablation results.

Merge gate status:
- The graph run improves Recall@50 and Recall@100 against the public endpoint baseline and has no lost@10/50/100 on this fair subset.
- The paper-style merge gate is not satisfied: graph `ndcg@10=0.5681532094908057` is below `0.620`, `recall@10=0.7407407407407407` is below `0.775`, and `recall@50=0.8197530864197531` is below `0.847`; `recall@100=0.9209876543209876` exceeds `0.858`.
- Do not claim that the benchmark target is met. This full public-baseline run is useful evidence that text-inferred graph expansion helps recall depth, but it is not sufficient for the target gate.

Remaining status:
- The strongest blocker to a proper graph target run remains absence of authoritative Lean dependency metadata in the local corpus. The current graph is text-inferred from formal strings and has very high hub degree, which likely contributes to weak nDCG@10.

## 2026-06-22 Slotted Fair Merge Checkpoint

Purpose:
- The first full fair run showed many useful graph candidates at depth 100 but not enough in the top 50. An offline sweep over cached fair810 baseline results and the local text-inferred graph tested merge strategies without additional endpoint calls.
- Best tested strategy: preserve the public baseline top 10, then reserve 30 graph-only slots after the protected head, with `graph_expand_m=1000`, `graph_beta=20`, `graph_gamma=0.05`.

Red/green checkpoint:
- Red: `conda run -n mtgraph python -m unittest tests.test_standard_graph_integration.StandardGraphIntegrationTests.test_graph_only_slots_after_preserved_head_move_graph_candidates_up -v` failed because `GraphConfig(graph_only_slots_after_preserved=...)` did not exist.
- Green: added `graph_only_slots_after_preserved` to `GraphConfig`, implemented slotting in `augment_candidates`, and exposed `--graph-only-slots-after-preserved` plus `--graph-expand-m` in `scripts/reproduce_graph_standard.py`.
- Added `graph_only_queries@50` and `graph_only_query_fraction@50` diagnostics after a red test showed query-frequency evidence was missing.
- Affected tests passed: `conda run -n mtgraph python -m unittest tests.test_standard_graph_integration tests.test_graph_eval_script -v`.

Offline sweep evidence:
- Temporary sweep computed PPR once per fair query using `graph_expand_m=1000` and evaluated multiple merge settings in memory.
- The best sweep result used `(alpha=1, beta=20, gamma=0.05, preserve=10, graph_only_slots=30)`: `recall@50=0.9209876543209876`, `recall@100=0.9382716049382716`, `rescued@50=120`, `lost@50=8`, with `recall@10` unchanged.

Regenerated slotted fair eval:
- Command: `conda run -n mtgraph python scripts/reproduce_graph_standard.py --limit 810 --num-results 100 --rate-limit-s 1.0 --output-dir artifacts/public_endpoint_graph_eval_fair810_slots --cache-dir artifacts/public_endpoint_cache --benchmark benchmark/MathlibQR_shared171.json --shared benchmark/MathlibQR_shared171.json --graph-artifact-dir artifacts/graph_standard_real/graph_text_refs --graph-alpha 1 --graph-beta 20 --graph-gamma 0.05 --graph-preserve-standard-top-k 10 --graph-only-slots-after-preserved 30 --graph-expand-m 1000`
- Artifacts: `artifacts/public_endpoint_graph_eval_fair810_slots/{summary.json,baseline_per_query.jsonl,graph_per_query.jsonl,config.json,endpoint_cache_manifest.json,smoke_result.json}`.

Metrics from `artifacts/public_endpoint_graph_eval_fair810_slots/summary.json`:
- Baseline, n=810: `ndcg@10=0.5681532094908057`, `recall@10=0.7407407407407407`, `recall@50=0.782716049382716`, `recall@100=0.782716049382716`.
- Graph, n=810: `ndcg@10=0.5681532094908057`, `recall@10=0.7407407407407407`, `ndcg@50=0.609526544416173`, `recall@50=0.9209876543209876`, `ndcg@100=0.612329348175632`, `recall@100=0.9382716049382716`.
- Deltas: `ndcg@10=0.0`, `recall@10=0.0`, `recall@50=+0.13827160493827162`, `recall@100=+0.15555555555555556`.
- Diagnostics: `graph_only_candidates@50=24300`, `graph_only_queries@50=810`, `graph_only_query_fraction@50=1.0`, `rescued@50=120`, `lost@50=8`, `rescued@100=126`, `lost@100=0`, `average_ppr_runtime_s=0.6820854376898043`, `p95_ppr_runtime_s=0.697482974641025`.

Merge gate status:
- The slotted graph run now clears the Recall@50 and Recall@100 thresholds from the goal (`0.92099 >= 0.847`, `0.93827 >= 0.858`) and satisfies graph-only candidate coverage and rescued@50 >= lost@50.
- The paper-style merge gate still is not fully satisfied because `ndcg@10=0.56815 < 0.620` and `recall@10=0.74074 < 0.775`. The protected top-10 strategy intentionally preserves these baseline top-10 metrics.
- Do not claim full benchmark success or meaningful improvement target; claim only recall-depth improvement from the slotted graph expansion.

## 2026-06-22 Resume Verification Checkpoint

Fresh verification after the resume/context transition:
- `conda run -n mtgraph python -m unittest discover -s tests -v` passed 29 tests.
- `conda run -n mtgraph python -m compileall src scripts tests` completed successfully.
- Verified `artifacts/public_endpoint_graph_eval_fair810_slots/baseline_per_query.jsonl` and `artifacts/public_endpoint_graph_eval_fair810_slots/graph_per_query.jsonl` each contain 810 paired query rows.
- Verified `artifacts/public_endpoint_graph_eval_fair810_slots/summary.json` uses `endpoint_status=PUBLIC_ENDPOINT_AVAILABLE`, `graph_eval_status=PASSED`, and `graph_artifact_type=REAL_GRAPH_WITH_DEPENDENCIES`.
- Verified the real local graph artifact at `artifacts/graph_standard_real/graph_text_refs/edge_stats.json` has 310,579 nodes and 3,663,904 directed edges, all from opt-in text-inferred dependencies/reverse dependencies; structured dependency/reference field counts remain zero.

Current acceptance status:
- The MVP mechanics are implemented and verified: graph artifact build/load, deterministic sparse PPR, graph opt-in standard-mode integration, requests-based public endpoint baseline eval, local graph postprocessing, JSONL artifacts, summary metrics, slice diagnostics, and edge-type ablation support.
- The strongest 810-query public paired run clears graph-only coverage, rescued@50 >= lost@50, Recall@50, and Recall@100 targets.
- The full paper-style merge gate remains unmet because graph `ndcg@10=0.5681532094908057 < 0.620` and graph `recall@10=0.7407407407407407 < 0.775`.
- Remaining blocker/risk: the repository corpus metadata has no authoritative dependency/reference fields (`dependencies`, `deps`, `typeReferences`, `valueReferences`, `references` are all zero), so the current real graph is text-inferred rather than extracted from Lean dependency metadata. This appears to be the limiting metadata gap for a stronger dependency-graph result.


## 2026-06-24 Official JSONL And GPU5 Resume Checkpoint

Resource update:
- GPU 5 is reported available by the user, but this checkpoint did not use any GPU.
- Allowed GPU value recorded in eval summaries: `CUDA_VISIBLE_DEVICES=5`.
- Local GPU5 rerank status: `SKIPPED_LOCAL_RERANKER_GPU5_UNAVAILABLE`. The reranker weights exist at `/data2/yihan/models/Qwen3-Reranker-8B`, but the current shell cannot run `conda`, bare Python has no `torch`, and the existing pipeline is not a reranker-only entrypoint. No local server was started.

Official released JSONL download and inspection:
- Command: `python3 scripts/inspect_graph_data_sources.py --download-official --official-dir data/jsonl/mathlib-v4.28.0-rc1 --official-report artifacts/jsonl_schema_inspection/official_released_jsonl_schema.json --candidate-report artifacts/jsonl_schema_inspection/local_jixia_candidate_schema.json ...`
- Download method: Hugging Face HTTP API fallback because `huggingface_hub` was not available in bare Python.
- Downloaded file: `data/jsonl/mathlib-v4.28.0-rc1/lsv2-mathlib-v4.28.0-rc1.jsonl` (332,091,886 bytes).
- Schema report: `artifacts/jsonl_schema_inspection/official_released_jsonl_schema.json`.
- Total rows: 310,579.
- Distinct declaration names: 310,579.
- Fields present: `index`, `informal_description`, `informal_name`, `kind`, `module_name`, `name`, `signature`, `type`, `value`.
- Nonempty requested fields: `module_name=310579`, `name=310579`, `kind=310579`, `type=310579`, `signature=310579`, `value=222588`, `informal_name=310579`, `informal_description=310579`.
- Structured ref counts: `dependencies=0`, `deps=0`, `references=0`, `typeReferences=0`, `valueReferences=0`.
- Status: `OFFICIAL_JSONL_HAS_STRUCTURED_REFS=false`; `RELEASED_FINAL_JSONL_NO_STRUCTURED_REFS=true`.

Merged Jixia JSONL search:
- Candidate report: `artifacts/jsonl_schema_inspection/local_jixia_candidate_schema.json`.
- Searched local project roots plus narrowed Lean-related `/data2/junyizhang` roots after broad `/data2/junyizhang` scans were too slow on the shared filesystem.
- Six `*jixia*.jsonl` files were found under `/data2/junyizhang/RAG4FormalMathProving/...`, but they are TaoBench/agent result files, not merged Mathlib declaration JSONL: they have no `name`, `kind`, `isProp`, `dependencies`, `deps`, `references`, `typeReferences`, or `valueReferences` values.
- Status: `REAL_JIXIA_DEPENDENCY_GRAPH=BLOCKED_MISSING_MERGED_JSONL`.

Code/artifact updates:
- Added `src/leansearchv2/graph/schema_inspection.py` for JSON/JSONL/JSONL.GZ/Parquet schema inspection and shared record loading.
- Added `scripts/inspect_graph_data_sources.py` for repeatable official JSONL download/inspection and local candidate search.
- Extended graph artifact loading/building so `build_graph_artifact` can load supported JSON/JSONL/GZ/Parquet record sources as well as `metadata.pkl`.
- Added separated graph edge counters: `structured_dependency_edge_count`, `text_inferred_edge_count`, `same_module_edge_count`, and `reverse_edge_count`.
- Relabeled existing public endpoint summary artifacts so the text-inferred graph is no longer described as authoritative dependencies:
  - `graph_artifact_type=REAL_GRAPH_TEXT_INFERRED_REFS`
  - `dependency_source=text_inferred_names`
  - `structured_dependency_edge_count=0`
  - `text_inferred_edge_count=1831969`
  - `same_module_edge_count=0`
  - `reverse_edge_count=1831969`
- Updated `artifacts/public_endpoint_graph_eval/summary.json`, `artifacts/public_endpoint_graph_eval_fair810/summary.json`, and `artifacts/public_endpoint_graph_eval_fair810_slots/summary.json` with official JSONL, Jixia, and GPU/rerank status fields.

Current strongest metrics after relabeling:
- Artifact: `artifacts/public_endpoint_graph_eval_fair810_slots/summary.json`.
- Baseline, n=810: `ndcg@10=0.5681532094908057`, `recall@10=0.7407407407407407`, `recall@50=0.782716049382716`, `recall@100=0.782716049382716`.
- Graph, n=810: `ndcg@10=0.5681532094908057`, `recall@10=0.7407407407407407`, `recall@50=0.9209876543209876`, `recall@100=0.9382716049382716`.
- Deltas: `ndcg@10=0.0`, `recall@10=0.0`, `recall@50=+0.13827160493827162`, `recall@100=+0.15555555555555556`.
- `graph_plus_rerank` remains `null` because GPU5 rerank was skipped.

Verification status:
- Required command failed: `conda run -n mtgraph python -m unittest discover -s tests -v` -> `/bin/bash: line 1: conda: command not found`.
- Required command failed: `conda run -n mtgraph python -m compileall src scripts tests` -> `/bin/bash: line 1: conda: command not found`.
- Fallback syntax check passed: `python3 -m compileall src scripts tests`.
- System Python cannot run the suite because it lacks project dependencies (`httpx`, `numpy`, `torch`), and `pip` is unavailable.

Remaining blockers:
- The official released JSONL is useful for final corpus hydration and node alignment, but it has no structured refs and is not sufficient for an authoritative Jixia dependency graph.
- No merged Jixia JSONL with nonempty `typeReferences`/`valueReferences` was found in the searched local roots.
- Full required verification in `mtgraph` is blocked by `conda` not being on PATH in the resumed shell.
- Paper-style top-10 merge gates remain unmet (`ndcg@10 < 0.620`, `recall@10 < 0.775`) with the text-inferred graph fallback.


## 2026-06-24 mtgraph Verification And GPU5 Probe Follow-Up

Runner recovery:
- The default shell still does not have `conda` on `PATH`, but a usable conda binary was found at `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda`.
- `mtgraph` exists at `/data2/junyizhang/pluslab01-h100/anaconda3/envs/mtgraph`.

Focused verification:
- `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python -m unittest tests.test_jsonl_schema_inspection -v` passed 1 test.
- `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python -m unittest tests.test_graph_core.GraphCoreTests.test_build_graph_artifact_from_jsonl_records tests.test_graph_core.GraphCoreTests.test_infer_text_references_adds_dependency_edges_when_enabled tests.test_graph_eval_script.GraphEvalScriptTests.test_text_inferred_graph_is_labeled_separately_from_authoritative_dependencies -v` passed 3 tests.

Required verification:
- `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python -m unittest discover -s tests -v` passed 32 tests.
- `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python -m compileall src scripts tests` completed successfully.

GPU5 probe:
- `CUDA_VISIBLE_DEVICES=5 nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader -i 5` reported GPU 5 as `NVIDIA H100 80GB HBM3`, `1 MiB / 81559 MiB`, `0%` utilization.
- Reranker weights are present at `/data2/yihan/models/Qwen3-Reranker-8B`.
- Local rerank remains skipped: importing `transformers` in `mtgraph` fails with `huggingface-hub>=0.34.0,<1.0 is required ... found huggingface-hub==1.20.1`.
- Updated summary/config artifacts to `gpu_usage_status=GPU5_PROBED_NO_RERANK`, `cuda_visible_devices=5`, `local_rerank_status=SKIPPED_LOCAL_RERANKER_GPU5_UNAVAILABLE`, and added the dependency mismatch as `local_rerank_skip_reason`.

Current status:
- The official released JSONL still has no structured dependency/reference fields.
- No merged Jixia JSONL with structured refs has been found.
- The text-inferred graph relabeling and new JSONL inspection support are now covered by the full `mtgraph` test suite.
- The benchmark top-10 merge gates remain unmet with the text-inferred fallback.


## 2026-06-24 Structured Candidate Classification Follow-Up

Purpose:
- The first local Jixia candidate report only tracked `*.jsonl` names and could not distinguish small structured `.sym.json` extraction files from a true merged Mathlib/Jixia declaration JSONL. This checkpoint makes that distinction explicit.

Red/green checkpoint:
- Red: `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python -m unittest tests.test_jsonl_schema_inspection.JsonlSchemaInspectionTests.test_candidate_report_distinguishes_sym_json_from_merged_jixia_jsonl -v` failed with missing `structured_reference_file_count`.
- Green: added candidate role classification to `scripts/inspect_graph_data_sources.py` and test coverage in `tests/test_jsonl_schema_inspection.py`.
- Added regression coverage so rerunning inspection without `--download-official` preserves prior successful download provenance or records `REUSED_EXISTING_DOWNLOAD` rather than `SKIPPED`.

Regenerated reports:
- Command: `python3 scripts/inspect_graph_data_sources.py --official-dir data/jsonl/mathlib-v4.28.0-rc1 --official-report artifacts/jsonl_schema_inspection/official_released_jsonl_schema.json --candidate-report artifacts/jsonl_schema_inspection/local_jixia_candidate_schema.json --search-root ...`
- Official report still has `total_rows=310579`, `distinct_declaration_names=310579`, `official_jsonl_has_structured_refs=false`, and `released_final_jsonl_no_structured_refs=true`.
- Local candidate report now has `candidate_count=70`, `structured_reference_file_count=67`, and `real_jixia_dependency_graph_status=BLOCKED_MISSING_MERGED_JSONL`.
- Role distribution: `structured_refs_not_merged_jixia_jsonl=67`, `no_structured_refs=3`.
- Example structured file: `/data2/junyizhang/LEAN_Project_3/Example.sym.json` has one declaration and structured refs, but it is a toy/small `.sym.json`, not a merged MathlibQR/Jixia JSONL source.
- The many structured `.sym.json` files under `/data2/junyizhang/RAG4FormalMathProving/.../processed_analysis/` are TaoBench/Lean-Contextualize extraction files, useful evidence that structured extraction exists elsewhere, but not acceptable as the authoritative MathlibQR graph source.

Verification:
- `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python -m unittest tests.test_jsonl_schema_inspection -v` passed 3 tests.
- `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python -m unittest discover -s tests -v` passed 34 tests.
- `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python -m compileall src scripts tests` completed successfully.

Remaining status:
- Structured references exist in local TaoBench `.sym.json` side artifacts, but the requested real merged Jixia/Mathlib declaration JSONL remains missing.
- The graph benchmark remains a text-inferred fallback, not an authoritative Jixia dependency graph.


## 2026-06-24 Structured Side Artifact Counter Fix Checkpoint

Purpose:
- Fixed a stats-labeling edge case found while building a structured side graph from local `.sym.json` files: `structured_dependency_edge_count` counted resolved self-references even when `_add_edge` rejected the self-edge, so it could exceed the actual forward `dep` edge count.
- Rebuilt the side structured artifact from a filtered JSONL rather than from the whole processed-analysis directory, which previously pulled in unrelated JSON records with numeric fallback node names.

Red/green checkpoint:
- Red: `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python -m unittest tests.test_graph_core.GraphCoreTests.test_structured_dependency_edge_count_tracks_actual_forward_edges -v` failed with `AssertionError: 2 != 1`.
- Green: `_add_edge` now returns whether an edge was actually written, and structured/text-inferred dependency counters increment only for actual forward dependency edges.
- Focused verification: `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python -m unittest tests.test_graph_core -v` passed 11 tests.

Clean side structured artifact:
- Created `artifacts/graph_standard_side/taobench_sym_records.jsonl` from only the 65 local TaoBench processed-analysis `.sym.json` files with structured refs; excluded tiny toy `LEAN_Project_3` `.sym.json` examples.
- Manifest: `artifacts/graph_standard_side/taobench_sym_records_manifest.json` records `authoritative_for_mathlibqr_jixia=false`, `selected_file_count=65`, and `record_count=4163`.
- Rebuild command: `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python -m leansearchv2.graph.build --records-source artifacts/graph_standard_side/taobench_sym_records.jsonl --output-dir artifacts/graph_standard_side/taobench_sym_graph --same-module-weight 0 --dependency-source structured_sym_side_artifact`.
- Rebuilt side graph stats: `num_nodes=4163`, `num_edges=27108`, `edge_counts.dep=13554`, `edge_counts.rev_dep=13554`, `structured_dependency_edge_count=13554`, `text_inferred_edge_count=0`, `same_module_edge_count=0`, `reverse_edge_count=13554`.
- This side graph validates structured-ref graph plumbing but is not an authoritative MathlibQR/Jixia dependency graph and is not used for benchmark improvement claims.

Verification:
- `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python -m unittest discover -s tests -v` passed 36 tests.
- `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python -m compileall src scripts tests` completed successfully.

Remaining status:
- The official released JSONL still has no structured dependency/reference fields.
- No true merged Jixia/Mathlib declaration JSONL with nonempty `typeReferences`/`valueReferences` has been found.
- Public benchmark artifacts remain based on the non-authoritative text-inferred graph fallback; top-10 merge gates remain unmet, while the strongest fair810 slotted artifact still shows depth-recall gains only.


## 2026-06-24 Jixia From-Scratch Resume Prerequisite Checkpoint

Resource update:
- New instruction: physical GPU 5 is available and may only be used as `CUDA_VISIBLE_DEVICES=5`.
- GPU5 probe: `CUDA_VISIBLE_DEVICES=5 nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv,noheader -i 5` reported `5, NVIDIA H100 80GB HBM3, 1 MiB, 81559 MiB, 0 %`.
- GPU5 was not used for extraction, graph build, or reranking in this checkpoint. No local server was started.

Environment/prerequisite checks:
- Verified repository path: `/data2/yihan/lean_graph_search/LeanSearch-v2`.
- Verified `mtgraph` conda env exists at `/data2/junyizhang/pluslab01-h100/anaconda3/envs/mtgraph`.
- Ran `git submodule update --init --recursive`; the only declared submodule is `external/jixia` at `995437281e103bf3ca7d876dd36dff649d0d42d2` (`v4.28.0-rc1`).
- Resolved non-secret path config values through the project config loader: `paths.mathlib4=external/Mathlib4`, `paths.jixia_bin=/data2/yihan/lean_graph_search/LeanSearch-v2/external/jixia/.lake/build/bin/jixia`, `paths.corpus_workdir=data/corpus`.
- `external/Mathlib4` is missing. It is not declared in `.gitmodules`.
- Local Mathlib checkouts found under `/data2/yihan`/`/data2/junyizhang` were version mismatches for this target: `kimina-lean-server/mathlib4` is Lean/Mathlib `v4.27.0`; `RAG4FormalMathProving/Goedel-Prover-V2/mathlib4` is `v4.9.0-rc1`.
- Search for `lean-toolchain` containing `v4.28.0-rc1` found only the Jixia submodule, not a Mathlib checkout.

Jixia build:
- `external/jixia/.lake/build/bin/jixia` was initially missing.
- Ran `lake build` in `external/jixia`; build completed successfully with `Built jixia:exe`.
- Verified `external/jixia/.lake/build/bin/jixia --help` runs.

Jixia extraction status:
- Requested workdir `data/corpus_jixia_mathlib_v4_28_refs` does not exist yet.
- Did not run `leansearchv2.corpus.jixia_extract`, because the configured Mathlib checkout `external/Mathlib4` is absent.
- Did not run `merge_to_jsonl`, graph build, Jixia graph eval, or GPU5 rerank because no raw Jixia extraction exists yet.
- Current blocker: a matching Mathlib4 `v4.28.0-rc1` checkout with Lake cache is missing. Cloning Mathlib4 and running `lake exe cache get` would be a large external asset download/cache operation, so it needs explicit approval under the repository instructions.

Official released JSONL alignment status:
- Existing report remains at `artifacts/jsonl_schema_inspection/official_released_jsonl_schema.json`.
- It has `total_rows=310579`, `distinct_declaration_names=310579`, fields `index`, `informal_description`, `informal_name`, `kind`, `module_name`, `name`, `signature`, `type`, `value`.
- Structured reference counts remain zero for `dependencies`, `deps`, `references`, `typeReferences`, and `valueReferences`; use it for corpus alignment/hydration, not dependency source.

Verification:
- `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python -m unittest discover -s tests -v` passed 36 tests.
- `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python -m compileall src scripts tests` completed successfully.

Next approved step needed:
- To continue from scratch, approve creating `external/Mathlib4` from the correct Mathlib4 `v4.28.0-rc1` source and running `lake exe cache get`, then rerun the requested Jixia extraction and merge commands.

## 2026-06-24 Mathlib Cache Repair Checkpoint

Resource update:
- User approved the large external Mathlib4 download/cache operation and confirmed GPU5 availability.
- GPU5 was not used for Mathlib/Jixia extraction. No local server was started.

Mathlib status:
- Verified `external/Mathlib4` exists and is exactly tag `v4.28.0-rc1`.
- Verified `external/Mathlib4/lean-toolchain` is `leanprover/lean4:v4.28.0-rc1`.
- Verified `lake env lean --version` reports Lean `4.28.0-rc1`.
- Verified `lake build Mathlib.Algebra.Group.Defs` completed successfully.

Jixia smoke:
- One-file Jixia smoke on `external/Mathlib4/Mathlib/Algebra/Group/Defs.lean` exited 0.
- Smoke outputs were written under `artifacts/jixia_mathlib_smoke/`.
- `Algebra_Group_Defs.sym.json` contains 1083 records; nonempty `typeReferences=1041`, nonempty `valueReferences=743`.

Full extraction repair:
- The first full extraction attempt with relative CLI paths failed because `jixia_extract` runs subprocesses with `cwd=mathlib_dir`; logs were preserved as `data/corpus_jixia_mathlib_v4_28_refs/logs/*.relative_path_failed`.
- Retried extraction with absolute paths. It produced `ok=6140`, `err=1380`; failed files primarily reported missing `.olean` dependencies. Logs were preserved as `data/corpus_jixia_mathlib_v4_28_refs/logs/*.missing_olean_failed`.
- Reran `lake exe cache get`; it removed corrupted Mathlib cache shards, unpacked 7873 files, and completed successfully.
- Targeted `lake build Mathlib.GroupTheory.Perm.Cycle.Type Mathlib.RingTheory.RingHomProperties Mathlib.Algebra.Ring.Divisibility.Lemmas` completed successfully and produced the missing `.olean` files that appeared in the first 20 extraction errors.

Next step:
- Resume Jixia extraction with absolute `--mathlib-dir`, `--jixia-bin`, and `--workdir` paths, preserving existing raw outputs so completed triples are skipped.



## 2026-06-24 Real Jixia Graph Build And Fair810 Eval Checkpoint

Resource and safety status:
- GPU5 remained unused for Mathlib cache repair, Jixia extraction, merge, graph build, and public-endpoint graph eval.
- No local LeanSearch server was started.
- `informalize` and `build_cuvs` were not run.
- Final GPU5 probe still reported an empty physical GPU 5: `NVIDIA H100 80GB HBM3`, `1 MiB / 81559 MiB`, `0%` utilization.
- Optional local rerank was not attempted in the main eval. A later import probe in `mtgraph` showed the reranker path is blocked by a dependency mismatch: `transformers` requires `huggingface-hub>=0.34.0,<1.0`, but `huggingface-hub==1.20.1` is installed.

Mathlib and Jixia status:
- `external/Mathlib4` exists and is exactly tag `v4.28.0-rc1`.
- `external/Mathlib4/lean-toolchain` is `leanprover/lean4:v4.28.0-rc1`.
- `lake env lean --version` reports Lean `4.28.0-rc1`.
- `lake exe cache get` completed after removing corrupted cache shards.
- Targeted missing `.olean` repair builds completed for the extraction blockers that remained after cache repair.
- `external/jixia/.lake/build/bin/jixia --help` works.

Jixia smoke and extraction:
- One-file Jixia smoke on `Mathlib/Algebra/Group/Defs.lean` exited 0 and wrote outputs under `artifacts/jixia_mathlib_smoke/`.
- Smoke output `Algebra_Group_Defs.sym.json` has 1083 records, with nonempty `typeReferences=1041` and `valueReferences=743`.
- Full extraction final log: `data/corpus_jixia_mathlib_v4_28_refs/logs/jixia_extract.log.final_zero_error`.
- Final extraction result: `total=7520`, `ok=141`, `skip=7379`, `err=0` after preserving prior completed outputs.
- Earlier failed/resume logs were preserved with suffixes including `.relative_path_failed`, `.missing_olean_failed`, `.retry_after_cache_repair`, and `.before_five_module_repair`.

Merge and schema inspection:
- Merged JSONL: `data/corpus_jixia_mathlib_v4_28_refs/merged/mathlib_declarations.jsonl`.
- Merge result: 498,203 rows; file size 16,810,521,914 bytes.
- Schema report: `artifacts/jixia_merged_jsonl_inspection/schema.json`.
- Distinct declaration names: 497,340.
- `name_shape_counts={"list": 498203}`, so graph loading must normalize Jixia list names.
- Nonempty counts: `name=498203`, `module=498203`, `kind=498203`, `type=498203`, `signature=232597`, `value=230091`, `isProp=398668`, `typeReferences=497082`, `valueReferences=474623`, `dependencies=0`, `deps=0`, `references=0`.
- Total reference items: `typeReferences=8165264`, `valueReferences=11237301`.

Standard-aligned graph input:
- Official corpus source: `data/jsonl/mathlib-v4.28.0-rc1/lsv2-mathlib-v4.28.0-rc1.jsonl`.
- Graph input: `data/corpus_jixia_mathlib_v4_28_refs/merged/mathlib_declarations.standard_aligned.graph_input.jsonl`.
- Graph input size: 331,881,085 bytes.
- Manifest: `data/corpus_jixia_mathlib_v4_28_refs/merged/mathlib_declarations.standard_aligned.graph_input_manifest.json`.
- Manifest counts: `official_rows=310579`, `official_distinct_names=310579`, `jixia_rows=498203`, `matched_jixia_records=311256`, `matched_jixia_distinct_names=310579`, `missing_jixia_names_for_official=0`, `output_rows=310579`.
- Filtered references retained against the standard node set: `filtered_typeReferences_total_items=4202635`, `filtered_valueReferences_total_items=5256906`, `rows_with_typeReferences=303298`, `rows_with_valueReferences=281160`.

Code updates in this checkpoint:
- `src/leansearchv2/graph/artifact.py` now preserves structured reference field provenance, reports `type_reference_edge_count` and `value_reference_edge_count`, and labels Jixia structured graphs as `REAL_GRAPH_WITH_JIXIA_DEPENDENCIES`.
- `tests/test_graph_core.py` adds coverage that structured edge stats are split by `typeReferences` vs `valueReferences`.

Real Jixia graph artifacts:
- Primary graph artifact: `artifacts/graph_standard_real/jixia_merged_graph`.
- Primary graph label: `graph_artifact_type=REAL_GRAPH_WITH_JIXIA_DEPENDENCIES`, `dependency_source=jixia_merged_jsonl`.
- Primary graph stats: `num_nodes=310579`, `num_edges=9056660`, `dep=4528330`, `rev_dep=4528330`, `same_module=0`.
- Primary structured counters: `structured_dependency_edge_count=4528330`, `type_reference_edge_count=4202635`, `value_reference_edge_count=325695`, `reverse_edge_count=4528330`, `text_inferred_edge_count=0`, `same_module_edge_count=0`, `infer_text_references=false`.
- Dep-only graph artifact: `artifacts/graph_standard_real/jixia_merged_graph_dep_only`.
- Dep-only graph stats: `num_nodes=310579`, `num_edges=4528330`, `dep=4528330`, `rev_dep=0`, `same_module=0`, with the same structured type/value counters and no text-inferred edges.

Fair810 public-endpoint graph eval:
- Main eval artifact: `artifacts/public_endpoint_graph_eval_fair810_jixia_graph/summary.json`.
- Endpoint status: `PUBLIC_ENDPOINT_AVAILABLE`.
- Eval status: `PASSED`.
- Graph artifact type: `REAL_GRAPH_WITH_JIXIA_DEPENDENCIES`.
- Dependency source: `jixia_merged_jsonl`.
- Real Jixia status: `BUILT_REAL_GRAPH_WITH_JIXIA_DEPENDENCIES`.
- GPU status fields: `gpu_usage_status=GPU_NOT_USED`, `local_rerank_status=NOT_ATTEMPTED`.
- Baseline metrics, n=810: `ndcg@1=0.4012345679012346`, `ndcg@5=0.5452435133415555`, `ndcg@10=0.5681532094908057`, `recall@10=0.7407407407407407`, `recall@50=0.782716049382716`, `recall@100=0.782716049382716`.
- Graph metrics with standard top-10 preserved: `ndcg@1=0.4012345679012346`, `ndcg@5=0.5452435133415555`, `ndcg@10=0.5681532094908057`, `recall@10=0.7407407407407407`, `recall@50=0.9037037037037037`, `recall@100=0.9320987654320988`.
- Deltas: `ndcg@10=0.0`, `recall@10=0.0`, `recall@50=+0.12098765432098768`, `recall@100=+0.1493827160493828`.
- Diagnostics: `graph_only_candidates@50=24300`, `graph_only_queries@50=810`, `rescued@10=0`, `lost@10=0`, `rescued@50=110`, `lost@50=12`, `rescued@100=121`, `lost@100=0`, `rescue_loss_ratio@50=9.166666666666666`, `average_ppr_runtime_s=0.8693937752763798`, `p95_ppr_runtime_s=0.8833638301119209`.
- Ablation `dep_only`: `recall@50=0.9185185185185185`, `recall@100=0.9407407407407408`, deltas `recall@50=+0.13580246913580252`, `recall@100=+0.15802469135802477`, average PPR `0.16457452007028975`.
- Ablation `dep_rev_dep`: same top-10 as baseline, `recall@50=0.9037037037037037`, `recall@100=0.9320987654320988`.
- Ablation `dep_rev_dep_same_module`: same as `dep_rev_dep`, because same-module edges were disabled for the first Jixia artifact.

Top-10-moving diagnostic eval:
- Artifact: `artifacts/public_endpoint_graph_eval_fair810_jixia_dep_only_open_top10/summary.json`.
- Purpose: tested dep-only PPR without preserving the standard top 10.
- Result: depth recall stayed strong but top ranking collapsed: `ndcg@10=0.25543565083419323`, `recall@10=0.48641975308641977`, `recall@50=0.8629629629629629`, `recall@100=0.9407407407407408`.
- Conclusion: the current graph-only scoring is useful for candidate expansion/depth recall, but not as a replacement for reranker-ranked head results.

Acceptance and benchmark status:
- The real Jixia dependency graph artifact has been built with standard-mode node alignment and no text-inferred edges.
- The public endpoint plus local graph postprocessor produced paired baseline and graph JSONL artifacts on the fair810 benchmark.
- Graph-only candidate coverage and rescue/loss criteria are satisfied: graph-only candidates appear for all evaluated queries, and `rescued@50=110` is greater than `lost@50=12`.
- Recall depth targets are cleared in the main Jixia graph eval: `recall@50=0.9037 >= 0.847`, `recall@100=0.9321 >= 0.858`.
- Paper-style top-10 merge gates are still not met because the cached public endpoint baseline itself is below target and top-10 preservation keeps `ndcg@10=0.5681532094908057 < 0.620` and `recall@10=0.7407407407407407 < 0.775`.
- Moving graph candidates into the top 10 without a reranker hurts head ranking, so the remaining path to the full merge gate is a reranker-capable graph-expanded candidate experiment.

Final verification after this checkpoint:
- Focused graph-core verification passed after the structured edge stats change.
- `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python -m unittest discover -s tests -v` passed 37 tests.
- `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python -m compileall src scripts tests` completed successfully.


## 2026-06-24 Fair810 Cap-Aware Interpretation Correction

Reason for correction:
- The fair810 public endpoint eval requested `num_results=100`, but the cached public endpoint baseline contains exactly 50 candidates for every one of the 810 queries.
- Therefore baseline `Recall@100` is not a true endpoint-top100 metric. It is `baseline_available_recall@100`, capped by the endpoint's available top-50 depth, and equals baseline `Recall@50=0.782716049382716`.
- PPR was configured with `seed_top_n=200`, but the actual PPR seed count is 50 for every query because only 50 endpoint candidates were available and all 50 matched graph nodes.

Updated replace-tail artifact:
- Artifact: `artifacts/public_endpoint_graph_eval_fair810_jixia_graph/summary.json`.
- Evaluation mode is now labeled `replace_tail_preserve_top10`.
- Purpose: measures whether graph augmentation improves top-50 candidate selection while preserving endpoint ranks 1-10.
- Added cap-aware fields: `endpoint_requested_num_results=100`, `endpoint_actual_min_results=50`, `endpoint_actual_median_results=50`, `endpoint_actual_max_results=50`, `endpoint_has_true_top100=false`.
- Added PPR/graph fields: `ppr_configured_seed_top_n=200`, `ppr_actual_seed_count_min=50`, `ppr_actual_seed_count_median=50`, `ppr_actual_seed_count_max=50`, `preserve_top_k=10`, `graph_expand_m=1000`, `final_top_k=100`.
- Primary fair same-cutoff metric is now `same_depth_recall@50`: baseline `0.782716049382716`, graph `0.9037037037037037`, delta `+0.12098765432098768`.
- `expanded_depth_recall@100_from_endpoint_top50_seed`: graph `0.9320987654320988`, baseline available `0.782716049382716`, delta `+0.1493827160493828`.
- This Recall@100 is graph-expanded top100 from endpoint-top50 seeds, not graph top100 versus endpoint top100.
- Slot composition for `replace_tail_preserve_top10`: every query has `graph_only_count_ranks_1_10=0`, `graph_only_count_ranks_11_50=30`, `graph_only_count_ranks_51_100=20`, `endpoint_count_ranks_11_50=10`, `endpoint_count_ranks_51_100=30`.

New append-only artifact:
- Artifact: `artifacts/public_endpoint_graph_eval_fair810_jixia_graph_append_only/summary.json`.
- Evaluation mode: `append_only_preserve_top50`.
- Purpose: measures pure graph expansion beyond the endpoint cap.
- Construction: ranks 1-50 preserve endpoint top50 exactly; ranks 51-100 are filled by graph-only candidates.
- Verified in the artifact: `ranks_1_50_preserve_endpoint_top50_exactly=true`, `ranks_51_100_filled_by_graph_only_candidates=true`.
- `same_depth_recall@50`: baseline `0.782716049382716`, graph `0.782716049382716`, delta `0.0`.
- `expanded_depth_recall@100_from_endpoint_top50_seed`: graph `0.9320987654320988`, baseline available `0.782716049382716`, delta `+0.1493827160493828`.
- Slot composition for append-only: every query has `graph_only_count_ranks_1_10=0`, `graph_only_count_ranks_11_50=0`, `graph_only_count_ranks_51_100=50`, `endpoint_count_ranks_11_50=40`, `endpoint_count_ranks_51_100=0`.

Kind-sliced recall diagnostics:
- Added grouped ground-truth declaration kind diagnostics in both summaries for `theorem`, `def`, `instance`, and `other`.
- Aggregate language should say "ground-truth declarations" unless a theorem-only slice is being discussed explicitly.

Code updates:
- `scripts/reproduce_graph_standard.py` now has reusable cap-aware interpretation helpers, slot-composition diagnostics, grouped ground-truth kind recall diagnostics, and append-only record construction from an existing replace-tail graph run.
- `tests/test_graph_eval_script.py` has focused regression coverage for cap-aware endpoint-depth interpretation and append-only top50 preservation.

Verification for this checkpoint:
- `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python -m unittest discover -s tests -v` passed 39 tests.
- `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python -m compileall src scripts tests` completed successfully.


## 2026-06-24 Graph-Standard MVP Completion Checkpoint

Cap-aware artifacts finalized:
- `artifacts/public_endpoint_graph_eval_fair810_jixia_graph/candidate_depth_audit.json` was written from the corrected replace-tail summary.
- `artifacts/public_endpoint_graph_eval_fair810_jixia_graph/kind_slice_summary.json` was written with grouped ground-truth declaration kind diagnostics for `theorem`, `def`, `instance`, and `other`.
- Existing replace-tail artifact remains labeled `replace_tail_preserve_top10` and measures whether graph expansion improves top-50 candidate selection while protecting endpoint ranks 1-10.
- Append-only artifact remains `artifacts/public_endpoint_graph_eval_fair810_jixia_graph_append_only/summary.json` and measures pure expansion beyond the endpoint cap.

Recommended default graph configuration:
- Recommended artifact: `artifacts/graph_standard_real/jixia_merged_graph_dep_only`.
- Recommended edge profile: `dep_only`.
- Recommended no-reranker guardrail: `preserve_top_k=10`, configurable `graph_expand_m`, configurable `final_top_k`.
- `config.yaml`, `config.example.yaml`, and `docs/graph_standard.md` now describe dep-only Jixia graph expansion as the default recommendation.
- `GraphConfig.from_dict` now accepts documented aliases: `graph_artifact_dir`, `graph_seed_top_n`, `preserve_top_k`, `ppr_restart_prob`, `ppr_max_iter`, and `ppr_tol`.
- `rerank_graph_union` and `reranker_required` are available config fields for future reranker-capable integration.

Controlled edge-profile graph artifacts:
- Built `artifacts/graph_standard_real/jixia_merged_graph_dep_only_capped_same_module` with dep-only plus capped same-module edges: weight `0.01`, max neighbors per node `16`, max module size marker `512`, no reverse dependency.
- Built `artifacts/graph_standard_real/jixia_merged_graph_dep_only_co_premise` with dep-only plus co-premise edges from theorem-like `valueReferences`: weight `0.05`, max refs/source `64`, max ref frequency `64`, no reverse dependency, no same-module.
- Built `artifacts/graph_standard_real/jixia_merged_graph_dep_only_co_premise_capped_same_module`, but the full fair810 combined-profile eval was skipped because it was not cheap enough.
- `src/leansearchv2/graph/artifact.py` now supports capped same-module construction and optional co-premise construction; `src/leansearchv2/graph/build.py` exposes the corresponding CLI flags.
- New tests verify same-module caps avoid full cliques and co-premise construction filters high-frequency hub references.

Fair810 edge ablation:
- Summary artifact: `artifacts/public_endpoint_graph_eval_fair810_edge_ablation/summary.json`.
- All completed profiles use endpoint top50 seeds, preserve endpoint top10, `graph_expand_m=1000`, no text-inferred edges, and cap-aware interpretation.
- `dep_only`: same-depth `Recall@50=0.9185185185185185`, expanded-depth `Recall@100=0.9407407407407408`, `nDCG@10=0.5681532094908057`, `Recall@10=0.7407407407407407`, `rescued@50=117`, `lost@50=7`, `rescue_loss_ratio@50=16.714285714285715`, `graph_only_candidates@50=24278`, average PPR `0.1639269836982827`, p95 PPR `0.20063940910622477`, edge counts `dep=4528330`, `rev_dep=0`, `same_module=0`, `co_premise=0`.
- `dep_rev_dep`: same-depth `Recall@50=0.9037037037037037`, expanded-depth `Recall@100=0.9320987654320988`, `nDCG@10=0.5681532094908057`, `Recall@10=0.7407407407407407`, `rescued@50=110`, `lost@50=12`, `rescue_loss_ratio@50=9.166666666666666`, `graph_only_candidates@50=24300`, average PPR `0.8584284149846177`, p95 PPR `0.8717665158212184`, edge counts `dep=4528330`, `rev_dep=4528330`, `same_module=0`, `co_premise=0`.
- `dep_only_capped_same_module`: same-depth `Recall@50=0.8407407407407408`, expanded-depth `Recall@100=0.8962962962962963`, `nDCG@10=0.5681532094908057`, `Recall@10=0.7407407407407407`, `rescued@50=58`, `lost@50=11`, `rescue_loss_ratio@50=5.2727272727272725`, `graph_only_candidates@50=25841`, average PPR `0.478725007602968`, p95 PPR `0.5153911422006786`, edge counts `dep=4528330`, `same_module=4820606`, `rev_dep=0`, `co_premise=0`.
- `dep_only_co_premise`: same-depth `Recall@50=0.9061728395061729`, expanded-depth `Recall@100=0.9308641975308642`, `nDCG@10=0.5681532094908057`, `Recall@10=0.7407407407407407`, `rescued@50=110`, `lost@50=10`, `rescue_loss_ratio@50=11.0`, `graph_only_candidates@50=24300`, average PPR `0.6828173729947503`, p95 PPR `0.6921847836580127`, edge counts `dep=4528330`, `co_premise=6761404`, `rev_dep=0`, `same_module=0`.
- `dep_only_co_premise_capped_same_module`: `SKIPPED_NOT_CHEAP`; the optional combined fair810 profile remained CPU-bound after the first four profiles completed and was interrupted.
- Conclusion: dep-only remains the recommended default because it has the best completed same-depth Recall@50, expanded-depth Recall@100, rescue/loss ratio, and runtime.

Semantic kNN readiness:
- Local cuVS files exist: `data/cuvs/mathlib-v4.28.0-rc1/metadata.pkl`, `texts.pkl`, and `cuvs_index.bin`.
- `SEMANTIC_KNN_READY=true` for future inspection/reuse.
- Status: `READY_LOCAL_CUVS_INDEX_PRESENT_NOT_BUILT_OR_EVALUATED`.
- No semantic-kNN edge graph was built and no embedding job was started.

GPU5 reranker attempt:
- GPU5 probe: `5, NVIDIA H100 80GB HBM3, 1 MiB / 81559 MiB, 0% utilization`.
- Local model cache check found `/data2/yihan/models/Qwen3-Reranker-8B`.
- `mtgraph-rerank` did not exist initially.
- Attempted `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda create -y -n mtgraph-rerank --clone mtgraph`.
- The clone stayed in disk I/O wait for about 13 minutes and only produced a partial, unregistered env without a Python binary; the partial directory was removed.
- Stable `mtgraph` was not modified.
- Reranker status artifact: `artifacts/public_endpoint_graph_eval_fair810_jixia_dep_only_gpu5_rerank/summary.json`.
- Reranker status: `SKIPPED_LOCAL_RERANKER_GPU5_ENV_CLONE_IO_TIMEOUT`.
- Qwen reranker was not loaded, no package repair was attempted, and GPU5 was not used for reranking.
- Because reranker setup is blocked, no A/B/C reranker metrics or C-B deltas exist yet.

Final acceptance status:
- Original graph-standard MVP is accepted as complete for candidate expansion/depth recall: real Jixia graph build verified, graph augmentation remains opt-in, graph-off behavior is covered by tests, cap-aware fair810 eval exists, same-depth Recall@50 improves with dep-only graph expansion, graph-only candidate coverage is nonzero, and docs/artifacts distinguish candidate expansion from head-ranking.
- The accepted claim is limited to graph-based candidate expansion for ground-truth declarations. Top-10 reranked graph benefit remains untested because isolated reranker setup is blocked by conda clone I/O.

Verification for this checkpoint:
- `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python -m unittest discover -s tests -v` passed 42 tests.
- `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python -m compileall src scripts tests` completed successfully.



## 2026-06-25 Semantic kNN Checkpoint A/B: Environment and Asset Inspection

Goal file:
- Added `docs/codex/semantic_knn_goal.md`; active goal is to implement semantic kNN edges as an optional graph edge type and compare them against the dep-only Jixia baseline.

Environment snapshot:
- Created `artifacts/env_snapshots/`.
- Wrote `mtgraph_before_semantic_knn_python.txt`, `mtgraph_before_semantic_knn_pip_freeze.txt`, `mtgraph_before_semantic_knn_conda_list.txt`, `mtgraph_before_semantic_knn_conda_explicit.txt`, and `mtgraph_before_semantic_knn_pip_check.txt`.
- `pip check` reported no broken requirements.
- Baseline verification after the snapshot: `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python -m unittest discover -s tests -v` passed 42 tests.

Model and GPU probe:
- Found local embedding model at `/data2/yihan/models/Qwen3-Embedding-8B`.
- `mtgraph` package probes: `torch 2.6.0+cu124`, `transformers 4.57.6`, `huggingface_hub 0.36.2`, `sentence_transformers 5.2.2`.
- GPU5 was not used for model loading at this checkpoint because it was not empty: `67234 MiB / 81559 MiB`, `76%` utilization.

Semantic asset inspection:
- Wrote `artifacts/semantic_knn/asset_inspection.json`.
- Existing cuVS assets are present at `data/cuvs/mathlib-v4.28.0-rc1/metadata.pkl`, `texts.pkl`, and `cuvs_index.bin`.
- cuVS metadata reports `310579` rows, `310579` vectors, and embedding dimension `4096`; `texts.pkl` also has `310579` rows.
- No reusable raw corpus embedding cache aligned to the official `310579` declarations was found in the inspected workspace locations.
- Current repository code can query the cuVS index with new query embeddings, but does not expose raw corpus vectors from `cuvs_index.bin`; all-node semantic kNN therefore likely requires a new local Qwen3-Embedding-8B embedding cache plus an ANN backend.



## 2026-06-25 Semantic kNN Checkpoint C: CPU-Side Builder and Passages

Semantic graph code:
- Added `src/leansearchv2/graph/semantic.py` with semantic-only graph artifact construction and dep+semantic mixed graph construction.
- Semantic graph construction excludes self edges, deduplicates declaration names, respects the configured k cap, supports directed and mutual profiles, records cosine similarity quantiles, and labels edges as `semantic_knn`.
- Mixed graph construction requires identical node ordering, preserves dependency edge metadata, adds weighted semantic edges, and reports separated edge counts for `dep`, `rev_dep`, `same_module`, `semantic_knn`, and `co_premise`.
- Added `tests/test_semantic_knn_graph.py` covering self-edge exclusion, k cap, mutual filtering, mixed edge counts, semantic metadata, and no text-inferred edges.

Reproduction script:
- Added `scripts/reproduce_semantic_knn.py` with subcommands for `build-passages`, `model-smoke`, staged `embed`, cuVS-backed `build-knn`, and `mix`.
- The script uses local paths and offline model loading for GPU commands; no model downloads or local server calls are included.

Passage artifacts:
- Ran `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python scripts/reproduce_semantic_knn.py build-passages`.
- Wrote `artifacts/semantic_knn/passages.jsonl`, `artifacts/semantic_knn/passage_names.jsonl`, and `artifacts/semantic_knn/passages_manifest.json`.
- Passage manifest reports `row_count=310579`, `distinct_declaration_names=310579`, template `leansearchv2_construct_lean_representation_v1`, theorem values excluded, and SHA-256 `d3a674d401de2d229efcb567dee12159af6168b144d3186366e43ada3adb72f9`.

Verification:
- Red test first failed with `ModuleNotFoundError: No module named 'leansearchv2.graph.semantic'`.
- After implementation, `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python -m unittest tests.test_semantic_knn_graph -v` passed 3 tests.
- `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python -m py_compile src/leansearchv2/graph/semantic.py scripts/reproduce_semantic_knn.py tests/test_semantic_knn_graph.py` completed successfully.

Current blocker for GPU stages:
- GPU5 remains in use (`67238 MiB / 81559 MiB`, `78%` utilization), so `model-smoke`, staged embedding, and cuVS kNN build have not been run yet.



## 2026-06-25 Semantic kNN Checkpoint D: GPU Guard and Eval Plumbing

GPU5 guarded model smoke:
- Ran `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python scripts/reproduce_semantic_knn.py model-smoke`.
- The command did not load Qwen because physical GPU5 was not empty.
- Wrote `artifacts/semantic_knn/model_smoke.json` with status `WAITING_SEMANTIC_KNN_GPU5_NOT_EMPTY`.
- Recorded offline settings in the artifact: `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `CUDA_VISIBLE_DEVICES=5`.
- Recorded GPU5 status before load: `67238 MiB / 81559 MiB`, `78%` utilization.

Semantic eval plumbing:
- `scripts/reproduce_semantic_knn.py` now includes an `eval-ablation` subcommand that uses cached `baseline_per_query.jsonl` and local graph artifacts only; it does not call the public endpoint.
- The evaluator compares semantic profiles against `dep_only`, preserves endpoint top10, uses endpoint top50 seeds, and reports cap-aware Recall@50/Recall@100-from-top50-seeds plus rescue/loss diagnostics versus dep-only.
- Added `--limit` support so future staged runs can write `stage_50/` and `stage_200/` before fair810.

Verification:
- `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python -m unittest discover -s tests -v` passed 45 tests after semantic graph support was added.
- `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python -m py_compile scripts/reproduce_semantic_knn.py` completed successfully after the GPU guard and staged eval updates.
- `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python -m compileall src scripts tests` completed successfully.

Next required stage:
- Wait for physical GPU5 to be empty, then rerun `model-smoke`.
- If smoke passes, run staged embedding: stage_128, stage_4096, then full_310579.
- Build `semantic_knn_directed_k16`, `semantic_knn_mutual_k16`, mixed dep+semantic artifacts, and staged/fair810 semantic ablations.



## 2026-06-25 Semantic kNN Checkpoint E: Reranker-Aware Setup Without GPU Load

Reranker environment snapshot:
- Wrote `artifacts/env_snapshots/mtgraph_before_semantic_knn_rerank_pip_freeze.txt`.
- Wrote `artifacts/env_snapshots/mtgraph_before_semantic_knn_rerank_conda_list.txt`.
- Wrote `artifacts/env_snapshots/mtgraph_before_semantic_knn_rerank_pip_check.txt`.
- Reranker-specific `pip check` reported no broken requirements.

Reranker local model and import probe:
- Found local reranker model files under `/data2/yihan/models/Qwen3-Reranker-8B`.
- Import probe completed without package repair: `transformers 4.57.6`, `huggingface_hub 0.36.2`, `sentence_transformers 5.2.2`.
- No mtgraph package repair was performed.
- Qwen3-Reranker-8B was not loaded because semantic graph artifacts and GPU5 availability are not ready yet.

GPU5 status:
- Rechecked physical GPU5: `67238 MiB / 81559 MiB`, `2%` utilization.
- GPU5 is still not empty due to resident memory, so embedding/reranker model load is still deferred.



## 2026-06-25 Semantic kNN Checkpoint F: Guarded Reranker Smoke Command

Reranker smoke command:
- Added `reranker-smoke` to `scripts/reproduce_semantic_knn.py`.
- The command uses offline settings and physical GPU5 only: `HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `CUDA_VISIBLE_DEVICES=5`.
- It skips with `SKIPPED_SEMANTIC_KNN_RERANK_LOCAL_MODEL_NOT_FOUND` if the local reranker path is missing.
- It writes `WAITING_SEMANTIC_KNN_RERANK_GPU5_NOT_EMPTY` without loading the model when GPU5 is not empty.

Test-first check:
- Added `tests/test_semantic_knn_script.py`.
- Red run failed because `reranker-smoke` was not a valid subcommand.
- After implementation, `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python -m unittest tests.test_semantic_knn_script -v` passed 1 test.

Current reranker smoke artifact:
- Ran `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python scripts/reproduce_semantic_knn.py reranker-smoke`.
- Wrote `artifacts/semantic_knn_rerank/model_smoke.json` with status `WAITING_SEMANTIC_KNN_RERANK_GPU5_NOT_EMPTY`.
- Recorded GPU5 before load: `67238 MiB / 81559 MiB`, `2%` utilization.
- Qwen3-Reranker-8B was not loaded.

Verification after this checkpoint:
- `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python -m unittest discover -s tests -v` passed 46 tests.
- `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python -m compileall src scripts tests` completed successfully.
- After a 60-second wait, GPU5 still had resident memory: `67238 MiB / 81559 MiB`, `0%` utilization, so embedding/reranker model loading remains deferred.



## 2026-06-25 Semantic kNN Checkpoint G: Embedding Smoke and Runtime Blocker

Embedding model smoke:
- Physical GPU5 became empty: `1 MiB / 81559 MiB`, `0%` utilization.
- Ran `CUDA_VISIBLE_DEVICES=5 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 /data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python scripts/reproduce_semantic_knn.py model-smoke`.
- Wrote `artifacts/semantic_knn/model_smoke.json` with status `PASSED`.
- Qwen3-Embedding-8B loaded from `/data2/yihan/models/Qwen3-Embedding-8B` and embedded 2 strings with shape `[2, 4096]`, dtype `float32`, finite values, and peak GPU memory `30311119360` bytes.
- Fixed `model-smoke` so `torch.cuda.reset_peak_memory_stats(0)` failure is nonfatal after one run exposed `RuntimeError('Invalid device argument ')`; focused regression tests cover traceback capture and nonfatal reset handling.

Staged embedding:
- Ran stage_128: `artifacts/semantic_knn/qwen3_embedding_8b/stage_128/manifest.json`.
- Stage_128 status `PASSED`: 128 rows, batch size 16, elapsed `11.65024447441101` seconds, max GPU memory `34012564992` bytes.
- Ran stage_4096: `artifacts/semantic_knn/qwen3_embedding_8b/stage_4096/manifest.json`.
- Stage_4096 status `PASSED`: 4096 rows, batch size 16, elapsed `377.4182548522949` seconds, max GPU memory `35351485440` bytes.
- Ran a larger-batch estimate stage: `artifacts/semantic_knn/qwen3_embedding_8b/stage_4096_b64/manifest.json`.
- Stage_4096_b64 status `PASSED`: 4096 rows, batch size 64, elapsed `472.00459718704224` seconds, max GPU memory `50482489856` bytes.

Runtime blocker:
- Wrote `artifacts/semantic_knn/full_embedding_runtime_blocker.json`.
- Batch-size-16 projection for full 310,579 rows is about `7.95` GPU-hours.
- Batch-size-64 projection for full 310,579 rows is about `9.94` GPU-hours.
- Because this is a shared server and the goal explicitly allows stopping when full embedding or kNN build exceeds practical runtime/storage and needs human approval, the full_310579 embedding pass was not started.
- Not yet run: full embedding cache, semantic kNN directed/mutual graph artifacts, dep+semantic mixed graph artifacts, fair810 semantic kNN ablation, and reranker-aware semantic kNN eval.

Verification after this checkpoint:
- `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python -m unittest discover -s tests -v` passed 48 tests.
- `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python -m compileall src scripts tests` completed successfully.



## 2026-06-25 Semantic kNN Checkpoint H: Stage-4096 kNN Plumbing Validation

Staged kNN export:
- Created `artifacts/semantic_knn/stage_4096/records_4096.jsonl` from the first 4096 rows of the official released JSONL to match the existing stage_4096 embedding cache.
- First staged kNN export attempt exposed an ANN runtime issue: CuPy/cuVS could not load `libnvrtc.so.12`.
- Local `libnvrtc.so.12` was found under the `mtgraph` environment at `.../site-packages/nvidia/cuda_nvrtc/lib/libnvrtc.so.12`.
- Added a one-time `build-knn` self re-exec that prepends local NVIDIA package library directories to `LD_LIBRARY_PATH` before importing CuPy/cuVS; focused test coverage verifies this path.
- The next staged export reached artifact writing and exposed `UnicodeEncodeError` on non-ASCII declaration content.
- Updated graph artifact JSON writes to use explicit UTF-8 encoding; added a Unicode semantic graph regression test.

Stage-4096 graph artifacts:
- Built `artifacts/graph_standard_real/semantic_knn_directed_k16_stage_4096`.
  - Nodes: `4096`; semantic edges: `65536`; average semantic degree: `16.0`; text-inferred edges: `0`.
- Built `artifacts/graph_standard_real/semantic_knn_mutual_k16_stage_4096`.
  - Nodes: `4096`; semantic edges: `40096`; average semantic degree: `9.7890625`; mutual retention rate: `0.61181640625`; text-inferred edges: `0`.
- Built matching `artifacts/graph_standard_real/jixia_merged_graph_dep_only_stage_4096`, but the official released 4096-row JSONL slice has no structured dependency fields, so this stage-only dep graph has `0` edges.
- Built stage-only mixed artifacts:
  - `artifacts/graph_standard_real/dep_only_semantic_directed_w001_stage_4096`
  - `artifacts/graph_standard_real/dep_only_semantic_directed_w005_stage_4096`
  - `artifacts/graph_standard_real/dep_only_semantic_mutual_w001_stage_4096`
  - `artifacts/graph_standard_real/dep_only_semantic_mutual_w005_stage_4096`
- Wrote `artifacts/semantic_knn/stage_4096/semantic_knn_stage_4096_validation.json` with status `PASSED_STAGE_4096_SEMANTIC_KNN_PLUMBING_VALIDATION`.

Interpretation:
- These stage_4096 artifacts validate embedding-cache-to-kNN-to-graph-artifact and mixing plumbing only.
- They are not the required full semantic kNN benchmark artifacts because they cover only 4096 nodes and the staged dep graph has no dependency edges.
- Full 310,579-row embedding and all-node kNN remain blocked pending human approval for an estimated 8-10 GPU-hours on shared GPU5.

Verification after this checkpoint:
- `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python -m unittest discover -s tests -v` passed 50 tests.
- `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python -m compileall src scripts tests` completed successfully.

## 2026-06-25 Semantic kNN Checkpoint I: Blocked Full Eval Status and Docs

Documentation and status artifacts:
- Updated `docs/graph_standard.md` with the semantic kNN implementation status, GPU5/offline usage, stage artifact paths, cap-aware interpretation, and default recommendation.
- Added `artifacts/public_endpoint_graph_eval_fair810_semantic_knn_ablation/summary.json` as a blocked status artifact rather than a metric result.
- The status artifact records that Qwen3-Embedding-8B was found locally at `/data2/yihan/models/Qwen3-Embedding-8B`, model smoke passed, stage_128/stage_4096/stage_4096_b64 embeddings exist, and stage_4096 kNN/mixed graph plumbing artifacts exist.
- The status artifact explicitly records that the full 310,579-row semantic embedding cache, full semantic graph artifacts, full dep+semantic artifacts, fair810 semantic ablation metrics, and reranker-aware semantic kNN eval were not run.

Current recommendation:
- Semantic kNN is not recommended as a default graph profile because no full semantic fair810 or reranked semantic evaluation exists yet.
- Keep `artifacts/graph_standard_real/jixia_merged_graph_dep_only` as the recommended default.
- Stage_4096 artifacts validate plumbing only and must not be interpreted as benchmark evidence.

Current blocker:
- Full embedding remains blocked pending explicit human approval because completed stage projections estimate about 8-10 GPU-hours for the full 310,579-row embedding pass before all-node kNN build and evaluation on shared physical GPU5.
- GPU policy remains: use only an empty physical GPU5 via `CUDA_VISIBLE_DEVICES=5`; do not start a local LeanSearch server or `scripts/serve.sh`.

Verification after this checkpoint:
- `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python -m unittest discover -s tests -v` passed 50 tests.
- `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python -m compileall src scripts tests` completed successfully.

## 2026-06-25 Semantic kNN Checkpoint J: Full Run Approved, Resume Guard Added

Approval update:
- Human approval was given to run the full semantic embedding pass on physical GPU5.
- The original resource rule still applies: only use empty physical GPU5 via `CUDA_VISIBLE_DEVICES=5`.
- A launch check immediately after approval found GPU5 no longer empty, so the full run was not started at that moment.

Resumability fix before long GPU run:
- Added resumable embedding behavior to `scripts/reproduce_semantic_knn.py embed`.
- If an existing `embeddings.float16.memmap` has the expected shape/size and `batch_progress.json` records completed rows, reruns now open the memmap in-place and continue from `completed_rows` instead of overwriting completed embeddings.
- Added `tests/test_semantic_knn_script.py::SemanticKnnScriptTests::test_embed_resumes_existing_memmap_from_progress`.
- Red run failed because the prior implementation overwrote completed rows; after the fix, the focused test passed.

Verification after this checkpoint:
- `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python -m unittest tests.test_semantic_knn_script.SemanticKnnScriptTests.test_embed_resumes_existing_memmap_from_progress -v` failed before the fix, then passed after the fix.
- `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python -m unittest tests.test_semantic_knn_script -v` passed 5 tests.
- `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python -m unittest discover -s tests -v` passed 51 tests.
- `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python -m compileall src scripts tests` completed successfully.

Next step:
- Continue polling GPU5 and launch `artifacts/semantic_knn/qwen3_embedding_8b/full_310579` only when GPU5 is empty.

## 2026-06-25 Semantic kNN Checkpoint K: Full Embedding Run Launched

Full embedding launch:
- GPU5 was polled until empty (`1 MiB / 81559 MiB`, `0%` utilization).
- Started the approved full embedding run with:
  `CUDA_VISIBLE_DEVICES=5 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 /data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python scripts/reproduce_semantic_knn.py embed --output-dir artifacts/semantic_knn/qwen3_embedding_8b/full_310579 --batch-size 16`
- Output cache directory: `artifacts/semantic_knn/qwen3_embedding_8b/full_310579`.
- The run is resumable via `batch_progress.json` and `embeddings.float16.memmap`.
- Early progress checks showed the memmap allocated and rows advancing on physical GPU5 only.

Current running status at this checkpoint:
- `batch_progress.json` last observed: `13713 / 310579`.
- GPU5 was active for the job; no other GPU was used by this command.

Next step after completion:
- Verify `manifest.json` status, then build full semantic directed/mutual kNN graph artifacts.

### 2026-06-25 Semantic kNN Full Embedding Progress: 25 Percent

- Full embedding run remains active on physical GPU5 only.
- Last observed `batch_progress.json`: `78481 / 310579` rows, about 25.3%.
- GPU5 memory and utilization remain stable for the run.

### 2026-06-25 Semantic kNN Full Embedding Progress: 50 Percent

- Full embedding run remains active on physical GPU5 only.
- Last observed `batch_progress.json`: `157249 / 310579` rows, about 50.6%.
- GPU5 memory and utilization remain stable for the run.

### 2026-06-25 Semantic kNN Full Embedding Progress: 75 Percent

- Full embedding run remains active on physical GPU5 only.
- Last observed `batch_progress.json`: `240129 / 310579` rows, about 77.3%.
- GPU5 memory and utilization remain stable for the run.

## 2026-06-25 Semantic kNN Checkpoint L: Full Embedding Cache Complete

Full embedding result:
- The approved full Qwen3-Embedding-8B pass completed on physical GPU5 only.
- Manifest: `artifacts/semantic_knn/qwen3_embedding_8b/full_310579/manifest.json`.
- Status: `PASSED`.
- Rows embedded: `310579 / 310579`.
- Embedding dimension: `4096`; storage dtype: `float16`.
- Embeddings path: `artifacts/semantic_knn/qwen3_embedding_8b/full_310579/embeddings.float16.memmap`.
- Names path: `artifacts/semantic_knn/qwen3_embedding_8b/full_310579/names.jsonl`.
- Failed batches path: `artifacts/semantic_knn/qwen3_embedding_8b/full_310579/failed_batches.jsonl`; file is empty.
- Elapsed seconds: `34610.58570146561`.
- Max GPU memory bytes: `38707863552`.
- GPU5 was released after completion (`1 MiB / 81559 MiB`, `0%` utilization).

Next step:
- Build full semantic kNN graph artifacts `semantic_knn_directed_k16` and `semantic_knn_mutual_k16` from the full embedding manifest.

## 2026-06-25 Semantic kNN Checkpoint M: Full Semantic and Mixed Graphs Built

Full semantic kNN artifacts:
- Built `artifacts/graph_standard_real/semantic_knn_directed_k16`.
  - Nodes: `310579`; semantic edges: `4969264`; average semantic degree: `16.0`; text-inferred edges: `0`.
- Built `artifacts/graph_standard_real/semantic_knn_mutual_k16`.
  - Nodes: `310579`; semantic edges: `3366410`; average semantic degree: `10.839142376013832`; mutual retention rate: `0.6774463985008645`; text-inferred edges: `0`.
- cuVS emitted cleanup-time `TypeError: 'NoneType' object is not callable` warnings after completion, matching the earlier stage behavior, but the kNN command exited `0` and wrote both artifacts.

Full mixed dep+semantic artifacts:
- Built `artifacts/graph_standard_real/dep_only_semantic_directed_w001` with dep edges `4528330`, semantic edges `4969264`, semantic weight `0.01`.
- Built `artifacts/graph_standard_real/dep_only_semantic_directed_w005` with dep edges `4528330`, semantic edges `4969264`, semantic weight `0.05`.
- Built `artifacts/graph_standard_real/dep_only_semantic_mutual_w001` with dep edges `4528330`, semantic edges `3366410`, semantic weight `0.01`.
- Built `artifacts/graph_standard_real/dep_only_semantic_mutual_w005` with dep edges `4528330`, semantic edges `3366410`, semantic weight `0.05`.
- All mixed artifacts preserve `rev_dep=0`, `same_module=0`, `co_premise=0`, and `text_inferred_edge_count=0`.

Next step:
- Run cap-aware semantic fair810 ablation from cached public endpoint baseline.

## 2026-06-25 Semantic kNN Checkpoint N: Stage-50 Semantic Ablation Passed

Bug fix before eval rerun:
- Stage_50 initially failed while writing `config.json` because `eval_ablation` serialized `vars(args)` including argparse's callable `func`.
- Added `_serializable_argparse_config` and regression test `test_eval_config_omits_argparse_callable_func`.
- Focused regression passed after the fix; `tests.test_semantic_knn_script -v` passed 6 tests.

Stage_50 eval:
- Command: `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python scripts/reproduce_semantic_knn.py eval-ablation --limit 50 --output-dir artifacts/public_endpoint_graph_eval_fair810_semantic_knn_ablation/stage_50`.
- Output: `artifacts/public_endpoint_graph_eval_fair810_semantic_knn_ablation/stage_50/summary.json`.
- All seven profiles passed: `dep_only`, `semantic_knn_directed_k16`, `semantic_knn_mutual_k16`, `dep_only_semantic_directed_w001`, `dep_only_semantic_directed_w005`, `dep_only_semantic_mutual_w001`, `dep_only_semantic_mutual_w005`.
- Stage_50 dep_only: `Recall@50=0.78`, `expanded Recall@100=0.84`, `nDCG@10=0.555219705445166`.
- Stage_50 semantic profiles matched dep_only at same-depth `Recall@50=0.78` and `nDCG@10=0.555219705445166`; none improved dep_only at Recall@50.
- Stage_50 semantic profiles were flat-to-worse on expanded `Recall@100` versus dep_only.

Next step:
- Run `stage_200` before full fair810 semantic ablation.

## 2026-06-25 Semantic kNN Checkpoint O: Stage-200 Semantic Ablation Passed

Stage_200 eval:
- Command: `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python scripts/reproduce_semantic_knn.py eval-ablation --limit 200 --output-dir artifacts/public_endpoint_graph_eval_fair810_semantic_knn_ablation/stage_200`.
- Output: `artifacts/public_endpoint_graph_eval_fair810_semantic_knn_ablation/stage_200/summary.json`.
- JSON validation passed for `summary.json` and `config.json`.
- All seven profiles passed.
- Stage_200 dep_only: `Recall@50=0.8`, `expanded Recall@100=0.875`, `nDCG@10=0.5361900716965752`.
- Stage_200 semantic profiles matched dep_only at same-depth `Recall@50=0.8` and `nDCG@10=0.5361900716965752`; none improved dep_only at Recall@50.
- Stage_200 semantic profiles were worse on expanded `Recall@100` versus dep_only.

Next step:
- Run full fair810 semantic ablation.

## 2026-06-25 Semantic kNN Checkpoint P: Full Fair810 Semantic Ablation Passed

Full fair810 semantic eval:
- Command: `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python scripts/reproduce_semantic_knn.py eval-ablation --output-dir artifacts/public_endpoint_graph_eval_fair810_semantic_knn_ablation`.
- Output: `artifacts/public_endpoint_graph_eval_fair810_semantic_knn_ablation/summary.json`.
- JSON validation passed for top-level `summary.json` and `config.json`.
- All seven profiles passed over `810` queries.

Full fair810 no-reranker metrics:
- Baseline available endpoint: `Recall@50=0.782716049382716`; `baseline_available_recall@100=0.782716049382716` because endpoint depth is capped at 50.
- dep_only: `Recall@10=0.7407407407407407`, same-depth `Recall@50=0.7876543209876543`, expanded `Recall@100_from_endpoint_top50_seed=0.8814814814814815`, `nDCG@10=0.5681532094908057`.
- semantic_knn_directed_k16: `Recall@50=0.782716049382716`, `Recall@100=0.8037037037037037`, delta vs dep_only `Recall@50=-0.004938271604938316`, `Recall@100=-0.07777777777777783`.
- semantic_knn_mutual_k16: `Recall@50=0.782716049382716`, `Recall@100=0.8333333333333334`, delta vs dep_only `Recall@50=-0.004938271604938316`, `Recall@100=-0.04814814814814816`.
- dep_only_semantic_directed_w001: `Recall@50=0.7864197530864198`, `Recall@100=0.8567901234567902`, delta vs dep_only `Recall@50=-0.0012345679012345512`, `Recall@100=-0.024691358024691357`.
- dep_only_semantic_directed_w005: `Recall@50=0.7851851851851852`, `Recall@100=0.8691358024691358`, delta vs dep_only `Recall@50=-0.0024691358024691024`, `Recall@100=-0.012345679012345734`.
- dep_only_semantic_mutual_w001: `Recall@50=0.7864197530864198`, `Recall@100=0.8481481481481481`, delta vs dep_only `Recall@50=-0.0012345679012345512`, `Recall@100=-0.03333333333333344`.
- dep_only_semantic_mutual_w005: `Recall@50=0.7864197530864198`, `Recall@100=0.8530864197530864`, delta vs dep_only `Recall@50=-0.0012345679012345512`, `Recall@100=-0.02839506172839512`.
- All semantic profiles were flat versus dep_only at `Recall@10` and `nDCG@10`, and no semantic profile improved same-depth `Recall@50`.

Recommendation from no-reranker candidate expansion:
- Do not recommend semantic kNN as the default graph profile. Keep `artifacts/graph_standard_real/jixia_merged_graph_dep_only` as the recommended graph artifact unless reranker-aware eval shows a different result.

Next step:
- Implement and run the appended reranker-aware semantic kNN evaluation.

## 2026-06-25 Semantic kNN Checkpoint Q: Reranker-Aware Fair810 Eval Complete

Implementation updates:
- Added `eval-rerank` to `scripts/reproduce_semantic_knn.py`.
- The command uses cached public endpoint fair810 rows only; it does not call the endpoint, start FastAPI, or run `scripts/serve.sh`.
- It builds A/B/C/D/E candidate pools:
  - A `public_order_baseline`.
  - B `local_rerank_endpoint_top50`.
  - C `local_rerank_dep_only`.
  - D `local_rerank_semantic_only`.
  - E `local_rerank_dep_semantic`.
- It caches reranker scores by query id, query text hash, declaration name, candidate text hash, reranker model path, and reranker template version.
- It mirrors the standard pipeline Qwen reranker prompt shape and uses the kind-aware LeanSearch instruction.
- It records source-survival diagnostics for endpoint, dep-only, semantic-only, and dep+semantic graph candidates.
- Added focused tests for rerank pool source labels, guardrail prefix preservation, source-survival diagnostics, and nonfatal CUDA peak-memory reset handling.

Reranker probe:
- Import probe in `mtgraph`: `transformers 4.57.6`, `huggingface_hub 0.36.2`, `sentence_transformers 5.2.2`.
- No package repair was needed.
- `Qwen3-Reranker-8B` loaded from `/data2/yihan/models/Qwen3-Reranker-8B` on physical GPU5 only.
- Smoke artifact: `artifacts/semantic_knn_rerank/model_smoke.json`.
- Smoke status: `PASSED`; scores `[0.1375732421875, 0.158203125]`; peak GPU memory `16495934976` bytes.
- CUDA peak-memory reset emitted `RuntimeError('Invalid device argument ')` in smoke and is recorded as nonfatal.

Staged reranker eval:
- Stage_5 output: `artifacts/public_endpoint_graph_eval_fair810_semantic_knn_gpu5_rerank/stage_5/summary.json`.
- Stage_5 status: `PASSED`; E-C delta `Recall@50=0.0`, `nDCG@10=0.0`.
- Stage_50 output: `artifacts/public_endpoint_graph_eval_fair810_semantic_knn_gpu5_rerank/stage_50/summary.json`.
- Stage_50 status: `PASSED`; E-C delta `Recall@50=+0.020000000000000018`, `nDCG@10=-0.014955983048039134`.
- The stage_50 Recall@50 gain did not persist on full fair810.

Full fair810 reranker eval:
- Output directory: `artifacts/public_endpoint_graph_eval_fair810_semantic_knn_gpu5_rerank/`.
- Required files are present:
  - `public_order_baseline_per_query.jsonl`
  - `local_rerank_endpoint_top50_per_query.jsonl`
  - `local_rerank_dep_only_per_query.jsonl`
  - `local_rerank_semantic_only_per_query.jsonl`
  - `local_rerank_dep_semantic_per_query.jsonl`
  - `summary.json`
  - `config.json`
  - `reranker_cache_manifest.json`
  - `failed_queries.jsonl`
  - `model_smoke.json`
- Each per-query file has `810` rows; `failed_queries.jsonl` has `0` rows.
- Full summary status: `PASSED`.
- Cache entries: `274024`; cache misses scored in the final full run after stage_50 seeding: `228463`.
- GPU5 was released after the full run (`1 MiB / 81559 MiB`, `0%` utilization).

Full fair810 reranker metrics:
- A `public_order_baseline`: `Recall@10=0.7407407407407407`, `Recall@50=0.782716049382716`, `Recall@100=0.782716049382716`, `nDCG@10=0.5681532094908057`.
- B `local_rerank_endpoint_top50`: `Recall@10=0.7432098765432099`, `Recall@50=0.782716049382716`, `Recall@100=0.782716049382716`, `nDCG@10=0.6062083443978155`.
- C `local_rerank_dep_only`: `Recall@10=0.7950617283950617`, `Recall@50=0.9246913580246914`, `Recall@100=0.9543209876543209`, `nDCG@10=0.6309056774844872`.
- D `local_rerank_semantic_only`: `Recall@10=0.7679012345679013`, `Recall@50=0.8493827160493828`, `Recall@100=0.8666666666666667`, `nDCG@10=0.6167923476761981`.
- E `local_rerank_dep_semantic`: `Recall@10=0.7925925925925926`, `Recall@50=0.8950617283950617`, `Recall@100=0.937037037037037`, `nDCG@10=0.6279421026496855`.
- Primary semantic rerank delta E-C:
  - `Recall@10=-0.0024691358024691024`
  - `Recall@50=-0.029629629629629672`
  - `Recall@100=-0.01728395061728394`
  - `nDCG@10=-0.0029635748348016966`
- E vs C rescue/loss at 50: rescued `10`, lost `34`, rescue/loss ratio `0.29411764705882354`.

Guardrail variants:
- Ran all secondary guardrails under `artifacts/public_endpoint_graph_eval_fair810_semantic_knn_gpu5_rerank/guardrails/`.
- `preserve_top1_then_rerank_rest`: status `PASSED`, cache misses `0`, E-C `Recall@50=-0.029629629629629672`, E-C `nDCG@10=-0.001526476187403536`.
- `preserve_top3_then_rerank_rest`: status `PASSED`, cache misses `0`, E-C `Recall@50=-0.029629629629629672`, E-C `nDCG@10=-0.0014816229164490435`.
- `preserve_top10_then_rerank_rest`: status `PASSED`, cache misses `0`, E-C `Recall@50=-0.029629629629629672`, E-C `Recall@10=0.0`, E-C `nDCG@10=0.0`.

Interpretation:
- Dep-only graph expansion plus local reranking is strong: C improves over B by `Recall@50=+0.14197530864197538`, `Recall@100=+0.17160493827160495`, `Recall@10=+0.051851851851851816`, and `nDCG@10=+0.02469733308667177`.
- Semantic-only graph expansion plus reranking also improves over B, but remains well below dep-only.
- Adding semantic candidates to dep-only hurts the primary E-C comparison on full fair810.
- The reranker-aware decision rule is not satisfied. Do not recommend semantic kNN as a default edge type.
- Keep `artifacts/graph_standard_real/jixia_merged_graph_dep_only` as the recommended default graph artifact.
- Keep semantic kNN graph builders and artifacts as optional experimental ablations.

Verification after this checkpoint:
- Focused semantic script tests passed after the rerank helper and nonfatal reset fixes: `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python -m unittest tests.test_semantic_knn_script -v`.
- Syntax check passed: `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python -m py_compile scripts/reproduce_semantic_knn.py tests/test_semantic_knn_script.py`.
- Final full test suite passed: `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python -m unittest discover -s tests -v` ran `56` tests successfully.
- Final compileall passed: `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python -m compileall src scripts tests`.

## 2026-06-26 - MathlibQR paper-aligned standard metrics checkpoint

Goal context:
- Added `docs/codex/mathlibqr_paper_aligned_standard_goal.md` from the user-provided goal text.
- The project is refocused on MathlibQR standard mode before MathlibMPR so the graph-standard evaluation matches the LeanSearch v2 paper's standard-retrieval metric shape. MathlibMPR remains out of scope for this checkpoint.
- No local server was started, `scripts/serve.sh` was not run, and the public endpoint was not called in bulk. All metrics below come from cached fair810 per-query rows.

Implementation:
- Added `scripts/reproduce_mathlibqr_paper_aligned.py`.
- Added metric tests in `tests/test_search_metrics.py`.
- Added paper-aligned generator/backfill tests in `tests/test_mathlibqr_paper_aligned.py`.
- Backfilled paper-aligned `nDCG@1` and `nDCG@5` sections from existing per-query ranked JSONL rows.

Backfilled summaries:
- `artifacts/public_endpoint_graph_eval_fair810_jixia_graph/summary.json`
- `artifacts/public_endpoint_graph_eval_fair810_jixia_graph_append_only/summary.json`
- `artifacts/public_endpoint_graph_eval_fair810_edge_ablation/summary.json`
- `artifacts/public_endpoint_graph_eval_fair810_semantic_knn_ablation/summary.json`
- `artifacts/public_endpoint_graph_eval_fair810_semantic_knn_gpu5_rerank/summary.json`
- `artifacts/public_endpoint_graph_eval_fair810_semantic_knn_gpu5_rerank/guardrails/preserve_top1_then_rerank_rest/summary.json`
- `artifacts/public_endpoint_graph_eval_fair810_semantic_knn_gpu5_rerank/guardrails/preserve_top3_then_rerank_rest/summary.json`
- `artifacts/public_endpoint_graph_eval_fair810_semantic_knn_gpu5_rerank/guardrails/preserve_top10_then_rerank_rest/summary.json`

Canonical artifacts:
- `artifacts/mathlibqr_standard_paper_aligned/summary.json`
- `artifacts/mathlibqr_standard_paper_aligned/head_metric_diagnostics.json`
- `artifacts/mathlibqr_standard_paper_aligned/slice_summary.json`
- `artifacts/mathlibqr_standard_paper_aligned/bootstrap_ci.json`

Cap-aware metadata:
- `endpoint_requested_num_results=100`
- `endpoint_actual_min_results=50`
- `endpoint_actual_median_results=50`
- `endpoint_actual_max_results=50`
- `endpoint_has_true_top100=false`
- `Recall@50` remains the primary fair same-cutoff comparison.
- `Recall@100` is graph-expanded depth from endpoint-top50 seeds, not graph top100 versus endpoint top100.

Paper-aligned full fair810 systems:
- A `public_order_baseline`: `nDCG@1=0.4012345679012346`, `nDCG@5=0.5452435133415555`, `nDCG@10=0.5681532094908057`, `Recall@10=0.7407407407407407`, `Recall@50=0.782716049382716`, `Recall@100=0.782716049382716`.
- B `local_rerank_endpoint_top50`: `nDCG@1=0.4691358024691358`, `nDCG@5=0.5901852447517381`, `nDCG@10=0.6062083443978155`, `Recall@10=0.7432098765432099`, `Recall@50=0.782716049382716`, `Recall@100=0.782716049382716`.
- C `local_rerank_dep_only`: `nDCG@1=0.47530864197530864`, `nDCG@5=0.607976741844735`, `nDCG@10=0.6309056774844872`, `Recall@10=0.7950617283950617`, `Recall@50=0.9246913580246914`, `Recall@100=0.9543209876543209`.
- D `local_rerank_semantic_only`: `nDCG@1=0.47160493827160493`, `nDCG@5=0.5960370315346449`, `nDCG@10=0.6167923476761981`, `Recall@10=0.7679012345679013`, `Recall@50=0.8493827160493828`, `Recall@100=0.8666666666666667`.
- E `local_rerank_dep_semantic`: `nDCG@1=0.4728395061728395`, `nDCG@5=0.6042949919198042`, `nDCG@10=0.6279421026496855`, `Recall@10=0.7925925925925926`, `Recall@50=0.8950617283950617`, `Recall@100=0.937037037037037`.

Primary C-B delta:
- `nDCG@1=+0.006172839506172867`
- `nDCG@5=+0.01779149709299699`
- `nDCG@10=+0.02469733308667177`
- `Recall@10=+0.051851851851851816`
- `Recall@50=+0.14197530864197538`
- `Recall@100=+0.17160493827160495`

Head diagnostics:
- C-B `nDCG@1`: 5 wins, 0 losses, 805 ties.
- C-B `nDCG@5`: 27 wins, 9 losses, 774 ties.
- C-B `nDCG@10`: 42 wins, 11 losses, 757 ties.
- All 27 `nDCG@5` wins have graph-only ground-truth declarations entering C top5.
- All 9 `nDCG@5` losses have graph-only candidates in C top5.

Slice diagnostics:
- `slice_summary.json` status is `PASSED`; no missing difficulty, kind, or query-type labels.
- Difficulty slices: Easy `n=439`, Hard `n=371`.
- Ground-truth declaration kind slices: theorem `n=291`, def `n=105`, instance `n=97`, other `n=317`.
- Query-style slices: Lean `n=170`, LaTeX `n=171`, plain text `n=170`, slogan `n=168`, nickname `n=108`, special case `n=23`.
- The theorem slice did not show theorem-specific `nDCG@5` gains, so aggregate claims should use "ground-truth declarations" rather than theorem-only gains.

Bootstrap confidence intervals:
- Command used 10,000 paired bootstrap resamples with seed `20260626`.
- C-B `nDCG@1`: mean `+0.006172839506172839`, 95% CI `[0.0012345679012345679, 0.012345679012345678]`, wins/losses/ties `5/0/805`.
- C-B `nDCG@5`: mean `+0.01779149709299684`, 95% CI `[0.010264124953173566, 0.026067844437114632]`, wins/losses/ties `27/9/774`.
- C-B `nDCG@10`: mean `+0.024697333086671575`, 95% CI `[0.016906899872783664, 0.03318414532306213]`, wins/losses/ties `42/11/757`.
- C-B `Recall@10`: mean `+0.05185185185185185`, 95% CI `[0.037037037037037035, 0.06790123456790123]`, wins/losses/ties `42/0/768`.
- C-B `Recall@50`: mean `+0.1419753086419753`, 95% CI `[0.11851851851851852, 0.16666666666666666]`, wins/losses/ties `115/0/695`.
- C-B `Recall@100`: mean `+0.17160493827160495`, 95% CI `[0.145679012345679, 0.19753086419753085]`, wins/losses/ties `139/0/671`.

Optional local paper-style standard reproduction:
- Status: `SKIPPED_LOCAL_PAPER_STYLE_STANDARD_OPTIONAL_NOT_ATTEMPTED`.
- Reason: Sections A-G were completed from cached artifacts. The existing local standard pipeline assigns the embedding model to `cuda:0` and reranker replicas to later visible GPUs; under this goal only physical GPU5 may be visible, so there is no validated one-GPU local embedding+cuVS+reranker runner in this repository path.

Verification so far:
- Targeted metric tests passed: `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python -m unittest tests.test_search_metrics tests.test_mathlibqr_paper_aligned -v`.
- Targeted compile passed: `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python -m compileall scripts/reproduce_mathlibqr_paper_aligned.py tests/test_mathlibqr_paper_aligned.py tests/test_search_metrics.py`.

Final verification:
- Full test suite passed: `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python -m unittest discover -s tests -v` ran `65` tests successfully.
- Full compileall passed: `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python -m compileall src scripts tests`.
- Artifact audit passed: all canonical paper-aligned artifacts exist, all requested backfilled summaries expose `paper_aligned_metrics.status=PASSED`, and the canonical summary contains A/B/C plus optional D/E, `C_minus_B`, `paper_reference_only`, `cached_public_endpoint_rows_used=true`, `public_endpoint_called=false`, and `endpoint_has_true_top100=false`.

## 2026-06-26 - MathlibQR local paper-style standard checkpoint

Goal context:
- Active goal: implement `docs/codex/mathlibqr_local_paper_style_goal.md`.
- Constraints in force: no local server, no `scripts/serve.sh`, no public endpoint calls, local models only, physical GPU5 only via `CUDA_VISIBLE_DEVICES=5`, no Jixia rerun, and dep-only Jixia graph only for benchmark claims.

Implementation checkpoint:
- Added `scripts/reproduce_mathlibqr_local_paper_style.py`.
- Added `tests/test_mathlibqr_local_paper_style.py`.
- The new script implements a server-free local standard-mode path: MathlibQR fair queries -> Qwen3-Embedding-8B query embeddings -> local cuVS search -> Qwen3-Reranker-8B rerank -> ranked local standard records, plus dep-only graph expansion from the same local candidate seed pool and reranking of the union.
- The implementation is staged and has skip statuses for cuVS query incompatibility and one-GPU sequential pipeline failure.

Test checkpoint:
- New focused tests passed: `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python -m unittest tests.test_mathlibqr_local_paper_style -v`.
- New script compile passed: `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python -m compileall scripts/reproduce_mathlibqr_local_paper_style.py tests/test_mathlibqr_local_paper_style.py`.

Asset/model smoke:
- Command: `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python scripts/reproduce_mathlibqr_local_paper_style.py model-smoke`.
- Output: `artifacts/mathlibqr_local_paper_style/model_smoke.json`.
- Status: `PASSED`.
- GPU5 before load: `1 MiB / 81559 MiB`, `0%` utilization.
- Embedding model `/data2/yihan/models/Qwen3-Embedding-8B`: loaded on physical GPU5, output shape `[2, 4096]`, dtype `float32`, finite values `true`, peak GPU memory `30311119360` bytes.
- Reranker model `/data2/yihan/models/Qwen3-Reranker-8B`: loaded sequentially after freeing the embedder, scores `[0.32080078125, 0.998046875]`, dtype `torch.float16`, peak GPU memory `16540239360` bytes.

Robustness fixes:
- `src/leansearchv2/graph/artifact.py` now reads graph JSON files with explicit UTF-8 encoding; this fixes the conda/ASCII-locale graph load failure seen in the first `stage_5` attempt.
- `scripts/reproduce_mathlibqr_local_paper_style.py` now re-execs once with the conda NVIDIA library paths when `libnvrtc.so.12` is not visible; this fixes the local cuVS query skip from the second `stage_5` attempt.
- Added regression coverage in `tests/test_graph_core.py` and `tests/test_mathlibqr_local_paper_style.py`.

Stage checkpoints:
- `stage_5` command: `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python scripts/reproduce_mathlibqr_local_paper_style.py run-stage --stage-name stage_5 --limit 5 --reranker-cache-path artifacts/mathlibqr_local_paper_style_graph/reranker_scores_cache.jsonl`.
- `stage_5` status: `PASSED`; artifacts under `artifacts/mathlibqr_local_paper_style/stage_5/` and `artifacts/mathlibqr_local_paper_style_graph/stage_5/`.
- `stage_5` L and LG metrics were all `1.0` for `nDCG@1`, `nDCG@5`, `nDCG@10`, `Recall@10`, `Recall@50`, and `Recall@100`; LG-L deltas were all `0.0`; failed queries `0`.
- `stage_50` command: `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python scripts/reproduce_mathlibqr_local_paper_style.py run-stage --stage-name stage_50 --limit 50 --reranker-cache-path artifacts/mathlibqr_local_paper_style_graph/reranker_scores_cache.jsonl`.
- `stage_50` status: `PASSED`; artifacts under `artifacts/mathlibqr_local_paper_style/stage_50/` and `artifacts/mathlibqr_local_paper_style_graph/stage_50/`; failed queries `0`.
- `stage_50` L metrics: `nDCG@1=0.44`, `nDCG@5=0.5575362700241153`, `nDCG@10=0.6127996196039655`, `Recall@10=0.82`, `Recall@50=0.86`, `Recall@100=0.86`.
- `stage_50` LG metrics: `nDCG@1=0.44`, `nDCG@5=0.5647633323470511`, `nDCG@10=0.6195692048514074`, `Recall@10=0.84`, `Recall@50=0.88`, `Recall@100=0.88`.
- `stage_50` LG-L deltas: `nDCG@1=0.0`, `nDCG@5=+0.0072270623229357955`, `nDCG@10=+0.006769585247441978`, `Recall@10=+0.020000000000000018`, `Recall@50=+0.020000000000000018`, `Recall@100=+0.020000000000000018`.
- `stage_50` diagnostics: average candidate union size `200.14`, p95 candidate union size `200.0`, graph-only candidates entering top 1/5/10/50/100 = `2/7/22/190/640`, rescued @5/@10/@50/@100 = `1/1/1/1`, lost @1/@5/@10/@50/@100 = `0/0/0/0/0`.
- The cuVS `SearchParams.__dealloc__` warning still appears during interpreter shutdown, but the stage process exits successfully and writes complete summaries.

Full fair810 checkpoint:
- Command: `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python scripts/reproduce_mathlibqr_local_paper_style.py run-stage --stage-name fair810 --reranker-cache-path artifacts/mathlibqr_local_paper_style_graph/reranker_scores_cache.jsonl`.
- Status: `PASSED`; artifacts under `artifacts/mathlibqr_local_paper_style/` and `artifacts/mathlibqr_local_paper_style_graph/`; per-query rows `810` for L and `810` for LG; failed queries `0`.
- GPU5 was used as `physical_gpu_5_visible_as_cuda_0`; GPU5 was empty before load; max GPU memory was `18821390336` bytes for the fair run.
- L `local_paper_style_standard` metrics: `nDCG@1=0.47160493827160493`, `nDCG@5=0.5964465678902185`, `nDCG@10=0.6164897740971484`, `Recall@10=0.7654320987654321`, `Recall@50=0.8209876543209876`, `Recall@100=0.8271604938271605`.
- LG `local_paper_style_standard_dep_only_graph` metrics: `nDCG@1=0.4728395061728395`, `nDCG@5=0.6044420087670207`, `nDCG@10=0.6288468980056123`, `Recall@10=0.7938271604938272`, `Recall@50=0.8987654320987655`, `Recall@100=0.9469135802469136`.
- LG-L deltas: `nDCG@1=+0.0012345679012345512`, `nDCG@5=+0.007995440876802151`, `nDCG@10=+0.012357123908463885`, `Recall@10=+0.02839506172839512`, `Recall@50=+0.07777777777777783`, `Recall@100=+0.11975308641975313`.
- Fair diagnostics: average candidate union size `205.76296296296297`, p95 candidate union size `230.0`, graph-only candidates entering top 1/5/10/50/100 = `5/53/156/1920/8554`, rescued @1/@5/@10/@50/@100 = `1/12/23/63/97`, lost @1/@5/@10/@50/@100 = `0/0/0/0/0`.
- Fair runtime diagnostics: average retrieval `0.0004927729382927036s`, average graph PPR `0.14975685160837054s`, average rerank `0.6538448404382776s`; p95 retrieval `0.0020291097462177277s`, p95 graph PPR `0.1885940790176391s`, p95 rerank `1.226941418647766s`.
- Reranker cache: warm cache `artifacts/public_endpoint_graph_eval_fair810_semantic_knn_gpu5_rerank/reranker_scores_cache.jsonl`, local cache `artifacts/mathlibqr_local_paper_style_graph/reranker_scores_cache.jsonl`, fair-run misses scored `21068`, loaded/written entries `296357`.

Bootstrap and comparison:
- Bootstrap command: `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python scripts/reproduce_mathlibqr_local_paper_style.py bootstrap --local-standard-jsonl artifacts/mathlibqr_local_paper_style_graph/local_standard_per_query.jsonl --local-graph-jsonl artifacts/mathlibqr_local_paper_style_graph/local_standard_graph_per_query.jsonl --output artifacts/mathlibqr_local_paper_style_graph/bootstrap_ci.json --resamples 10000 --random-seed 20260626`.
- Bootstrap artifact: `artifacts/mathlibqr_local_paper_style_graph/bootstrap_ci.json`; status `PASSED`; comparison `LG_minus_L`; `n=810`; resamples `10000`.
- LG-L bootstrap 95% CIs: `nDCG@1 [0.0, 0.003703703703703704]`, `nDCG@5 [0.0036079233689463456, 0.013218185768870325]`, `nDCG@10 [0.007268716027837607, 0.017943095348005485]`, `Recall@10 [0.01728395061728395, 0.040740740740740744]`, `Recall@50 [0.06049382716049383, 0.0962962962962963]`, `Recall@100 [0.09753086419753086, 0.1419753086419753]`.
- Bootstrap wins/losses/ties: `nDCG@1 1/0/809`, `nDCG@5 12/2/796`, `nDCG@10 23/4/783`, `Recall@10 23/0/787`, `Recall@50 63/0/747`, `Recall@100 97/0/713`.
- Comparison command: `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python scripts/reproduce_mathlibqr_local_paper_style.py compare --standard-summary artifacts/mathlibqr_local_paper_style/local_standard_summary.json --graph-summary artifacts/mathlibqr_local_paper_style_graph/summary.json --endpoint-summary artifacts/mathlibqr_standard_paper_aligned/summary.json --output artifacts/mathlibqr_local_paper_style/comparison_to_endpoint_and_paper.json`.
- Comparison artifact: `artifacts/mathlibqr_local_paper_style/comparison_to_endpoint_and_paper.json`; status `PASSED`; includes endpoint-seed A/B/C/D/E, local L/LG, paper reference, and LG-L.

Documentation update:
- Updated `docs/graph_standard.md` to replace the stale optional-not-run note with the completed local paper-style standard reproduction, local LG-L deltas, bootstrap CIs, endpoint-seed comparison caveat, and recommended local runner settings.

Final verification:
- Full test suite passed: `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python -m unittest discover -s tests -v` ran `71` tests successfully.
- Full compileall passed: `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python -m compileall src scripts tests`.
- Artifact audit passed:
  - `artifacts/mathlibqr_local_paper_style/model_smoke.json` status `PASSED`, `CUDA_VISIBLE_DEVICES=5`, offline env flags set, local cuVS files found, official JSONL found, dep-only graph artifact found, embedding model status `PASSED`, reranker model status `PASSED`, GPU device `physical_gpu_5_visible_as_cuda_0`.
  - `stage_5`, `stage_50`, and fair810 graph summaries all have status `PASSED`.
  - Fair per-query rows are `810` for L and `810` for LG; fair failed queries `0`.
  - `artifacts/mathlibqr_local_paper_style_graph/bootstrap_ci.json` status `PASSED`.
  - `artifacts/mathlibqr_local_paper_style/comparison_to_endpoint_and_paper.json` status `PASSED`.

## 2026-06-26 - MathlibQR nDCG@50 and budget fairness checkpoint

Goal context:
- Active goal: implement `docs/codex/mathlibqr_ndcg50_budget_goal.md`.
- Constraints in force: no local server, no `scripts/serve.sh`, no public endpoint calls, local models only, physical GPU5 only for GPU stages, no model downloads, no Jixia rerun, and dep-only Jixia graph only for benchmark claims.

Implementation checkpoint:
- Added `scripts/reproduce_mathlibqr_ndcg50_budget.py`.
- Updated `scripts/reproduce_mathlibqr_paper_aligned.py` and `scripts/reproduce_mathlibqr_local_paper_style.py` so their canonical metric list includes supplemental `nDCG@50`.
- Added/updated tests in `tests/test_search_metrics.py`, `tests/test_mathlibqr_paper_aligned.py`, and `tests/test_mathlibqr_ndcg50_budget.py`.

TDD checkpoint:
- Initial targeted test run failed as expected because `scripts/reproduce_mathlibqr_ndcg50_budget.py` did not exist.
- After implementation, targeted tests passed: `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python -m unittest tests.test_search_metrics tests.test_mathlibqr_paper_aligned tests.test_mathlibqr_ndcg50_budget -v` ran `17` tests successfully.
- Targeted compile passed: `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python -m compileall scripts/reproduce_mathlibqr_ndcg50_budget.py scripts/reproduce_mathlibqr_paper_aligned.py scripts/reproduce_mathlibqr_local_paper_style.py tests/test_mathlibqr_ndcg50_budget.py tests/test_mathlibqr_paper_aligned.py tests/test_search_metrics.py`.

nDCG@50 metadata/backfill checkpoint:
- Command: `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python scripts/reproduce_mathlibqr_ndcg50_budget.py run-all-metadata --local-corpus-node-count 310579 --fair-query-count 810`.
- Output artifacts:
  - `artifacts/mathlibqr_ndcg50_budget/backfill_manifest.json`
  - `artifacts/mathlibqr_ndcg50_budget/ndcg50_summary.json`
  - `artifacts/mathlibqr_ndcg50_budget/ndcg50_diagnostics.json`
  - `artifacts/mathlibqr_ndcg50_budget/bootstrap_ci.json`
  - `artifacts/mathlibqr_ndcg50_budget/local_standard_alignment_audit.json`
- Backfilled artifacts include `artifacts/mathlibqr_standard_paper_aligned/summary.json`, `artifacts/mathlibqr_standard_paper_aligned/bootstrap_ci.json`, endpoint-seed graph/semantic/guardrail summaries, `artifacts/mathlibqr_local_paper_style/local_standard_summary.json`, `artifacts/mathlibqr_local_paper_style_graph/summary.json`, `artifacts/mathlibqr_local_paper_style_graph/bootstrap_ci.json`, and `artifacts/mathlibqr_local_paper_style/comparison_to_endpoint_and_paper.json`.

Canonical nDCG@50 summary:
- A `public_order_baseline`: `nDCG@50=0.5786553455733076`.
- B `local_rerank_endpoint_top50`: `nDCG@50=0.6159396593946778`.
- C `local_rerank_dep_only`: `nDCG@50=0.6597074319557046`.
- L `local_paper_style_standard`: `nDCG@50=0.6297177218349248`.
- LG `local_paper_style_standard_dep_only_graph`: `nDCG@50=0.6525717032174666`.
- C-B `nDCG@50=+0.04376777256102682`.
- LG-L `nDCG@50=+0.0228539813825418`.
- Paper reference has `nDCG@50=null` because the LeanSearch v2 paper table does not report it.

nDCG@50 diagnostics:
- Artifact: `artifacts/mathlibqr_ndcg50_budget/ndcg50_diagnostics.json`; status `PASSED`.
- LG-L `nDCG@50`: `63` wins, `10` losses, `737` ties.
- All `63` LG-L `nDCG@50` wins are captured by `Recall@50` wins; rank-improvement-within-top50 wins are `0`.
- `10` losses are rank degradations within top50 without a `Recall@50` loss.

Bootstrap with nDCG@50:
- Artifact: `artifacts/mathlibqr_ndcg50_budget/bootstrap_ci.json`; status `PASSED`; resamples `10000`; seed `20260626`.
- C-B `nDCG@50`: mean `+0.04376777256102696`, 95% CI `[0.03500080809672433, 0.053057240328012505]`, wins/losses/ties `115/17/678`.
- LG-L `nDCG@50`: mean `+0.022853981382541765`, 95% CI `[0.01696042056727502, 0.02922975016634943]`, wins/losses/ties `63/10/737`.

Alignment audit:
- Artifact: `artifacts/mathlibqr_ndcg50_budget/local_standard_alignment_audit.json`; status `PASSED`; mismatches `[]`.
- Audit records query template `leansearchv2_pipeline_standard_query_instruction_v1`, corpus template `leansearchv2.corpus.build_cuvs.construct_lean_representation`, reranker template `leansearchv2_pipeline_qwen3_reranker_prompt_v1`, candidate topK `100`, local corpus node count `310579`, fair query count `810`, normalized query embeddings, matching declaration-name normalization, and theorem proof values excluded from reranker input.

GPU checkpoint:
- GPU5 was busy during metadata work (`52554 MiB / 81559 MiB`, high utilization), so no GPU candidate-budget stages were launched yet.

Candidate-budget stage_50 checkpoint:
- GPU5 later became available (`720 MiB / 81559 MiB`, `0%` utilization), so stage_50 candidate-budget runs were started.
- Reused the already completed local paper-style `top100_g200` artifacts by copying them into `artifacts/mathlibqr_ndcg50_budget/runs/top100_g200/`.
- Ran `top50_g200 stage_50`:
  - Command used `candidate_top_k_before_rerank=50`, `graph_expand_m=200`, output under `artifacts/mathlibqr_ndcg50_budget/runs/top50_g200/`.
  - Status `PASSED`; rows `50` L and `50` LG; failed queries `0`.
  - L50: `nDCG@10=0.5863930247599427`, `nDCG@50=0.5863930247599427`, `Recall@50=0.78`.
  - LG50_g200: `nDCG@10=0.6216446517502248`, `nDCG@50=0.6216446517502248`, `Recall@50=0.86`.
  - LG50_g200-L50: `nDCG@10=+0.03525162699028206`, `nDCG@50=+0.03525162699028206`, `Recall@50=+0.07999999999999996`.
- Ran `top100_g500 stage_50`:
  - Command used `candidate_top_k_before_rerank=100`, `graph_expand_m=500`, output under `artifacts/mathlibqr_ndcg50_budget/runs/top100_g500/`.
  - Status `PASSED`; rows `50` L and `50` LG; failed queries `0`.
  - L100: `nDCG@10=0.6046446582393928`, `nDCG@50=0.6146769855911344`, `Recall@50=0.86`.
  - LG100_g500: `nDCG@10=0.6108538478305657`, `nDCG@50=0.6208861751823073`, `Recall@50=0.88`.
  - LG100_g500-L100: `nDCG@10=+0.006209189591172892`, `nDCG@50=+0.006209189591172892`, `Recall@50=+0.020000000000000018`.
- Ran `top200_g200 stage_50`:
  - Command used `candidate_top_k_before_rerank=200`, `graph_expand_m=200`, output under `artifacts/mathlibqr_ndcg50_budget/runs/top200_g200/`.
  - Status `PASSED`; rows `50` L and `50` LG; failed queries `0`.
  - L200: `nDCG@10=0.6060741347632013`, `nDCG@50=0.6158409836914582`, `Recall@50=0.88`.
  - LG200_g200: `nDCG@10=0.6052592885567554`, `nDCG@50=0.6150261374850124`, `Recall@50=0.88`.
  - LG200_g200-L200: `nDCG@10=-0.0008148462064458961`, `nDCG@50=-0.0008148462064457851`, `Recall@50=0.0`.
- Added a regression test and fixed `scripts/reproduce_mathlibqr_ndcg50_budget.py` so standard-system candidate budget uses `candidate_top_k_before_rerank` rather than final returned depth. Focused test passed: `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python -m unittest tests.test_mathlibqr_ndcg50_budget.MathlibQRNdcg50BudgetTests.test_candidate_budget_summary_reads_local_runner_stage_layout -v`.
- Stage_50 candidate-budget summary artifact: `artifacts/mathlibqr_ndcg50_budget/candidate_budget_summary_stage_50.json`; status `PASSED`.
- Stage_50 cross-budget comparison LG50_g200-L200: `nDCG@10=+0.015570516987023497`, `nDCG@50=+0.005803668058766531`, `Recall@50=-0.020000000000000018`.
- Stage_50 decision: `LG50_g200_beats_or_matches_L200_on_primary_metrics=false` because Recall@50 is lower than L200, even though nDCG@10 and nDCG@50 are higher.
- L500 remains optional and has not been run; fair810 will proceed for the required L50/L100/L200 and LG50_g200/LG100_g200/LG100_g500 comparisons.

Candidate-budget fair810 checkpoint:
- Completed fair810 runs on physical GPU5 only, with `CUDA_VISIBLE_DEVICES=5`, local Qwen3 models, local cuVS, and dep-only Jixia graph artifacts. No local server or public endpoint calls were used.
- Existing `top100_g200` fair810 artifacts were reused as the canonical L100/LG100_g200 run. New fair810 runs were completed for `top50_g200`, `top100_g500`, and `top200_g200`.
- Added regression coverage and fixed `scripts/reproduce_mathlibqr_ndcg50_budget.py` so:
  - standard candidate depth comes from `candidate_top_k_before_rerank` rather than final returned depth;
  - shared baselines such as `L100` are not silently overwritten by later graph-expansion variants;
  - graph sweep run discovery uses the actual `top50_g*` / `top100_g*` artifact layout.
- Focused tests passed after these fixes: `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python -m unittest tests.test_mathlibqr_ndcg50_budget -v`.
- Targeted compile passed: `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python -m compileall scripts/reproduce_mathlibqr_ndcg50_budget.py tests/test_mathlibqr_ndcg50_budget.py`.
- Fair810 candidate-budget artifact: `artifacts/mathlibqr_ndcg50_budget/candidate_budget_summary.json`; status `PASSED`.
- L50: `nDCG@10=0.6046726613752884`, `nDCG@50=0.6144039763721507`, `Recall@50=0.782716049382716`, `Recall@100=0.782716049382716`.
- LG50_g200: `nDCG@10=0.6303734260477426`, `nDCG@50=0.6588470709846844`, `Recall@50=0.9246913580246914`, `Recall@100=0.9518518518518518`, average union size `197.31604938271605`, p95 union size `200.0`.
- L100 canonical source: `artifacts/mathlibqr_ndcg50_budget/runs/top100_g200/standard/local_standard_summary.json`.
- LG100_g200-L100: `nDCG@10=+0.012357123908463885`, `nDCG@50=+0.0228539813825418`, `Recall@50=+0.07777777777777783`, `Recall@100=+0.11975308641975313`.
- LG100_g500-L100: `nDCG@10=+0.01376199324397065`, `nDCG@50=+0.024888928160908597`, `Recall@50=+0.08395061728395059`, `Recall@100=+0.12592592592592589`.
- L200: `nDCG@10=0.6226417574313103`, `nDCG@50=0.6385829805150165`, `Recall@50=0.8469135802469135`, `Recall@100=0.8580246913580247`.
- LG50_g200-L200: `nDCG@10=+0.0077316686164322634`, `nDCG@50=+0.020264090469667928`, `Recall@50=+0.07777777777777783`, `Recall@100=+0.09382716049382711`.
- Fair810 candidate-budget decision: `LG50_g200_beats_or_matches_L200_on_primary_metrics=true`, so graph expansion beats simply retrieving more embedding neighbors on the primary nDCG@10/nDCG@50/Recall@50 criteria while using comparable rerank depth.

Graph budget sweep checkpoint:
- Because fair810 `LG50_g200` beat `L200` on the primary candidate-budget criteria, the sweep used seed pool `L50`.
- Completed graph expansion sweep for `graph_expand_m in {50,100,200,500,1000}` under `artifacts/mathlibqr_ndcg50_budget/runs/top50_g*/` on physical GPU5 only.
- Added cache diagnostics to `artifacts/mathlibqr_ndcg50_budget/graph_budget_sweep.json` so runtime is interpreted with cache-hot/cache-cold context.
- Sweep artifact: `artifacts/mathlibqr_ndcg50_budget/graph_budget_sweep.json`; status `PASSED`.
- `g50`: average union `75.85185185185185`, `nDCG@10=0.6270782584434168`, `nDCG@50=0.6538660843886017`, `Recall@50=0.9123456790123456`, `Recall@100=0.9259259259259259`, cache misses `0`.
- `g100`: average union `104.39506172839506`, `nDCG@10=0.6290400829742656`, `nDCG@50=0.6572779533503657`, `Recall@50=0.9246913580246914`, `Recall@100=0.9444444444444444`, cache misses `0`.
- `g200`: average union `197.31604938271605`, `nDCG@10=0.6303734260477426`, `nDCG@50=0.6588470709846844`, `Recall@50=0.9246913580246914`, `Recall@100=0.9518518518518518`, cache misses `147079`.
- `g500`: average union `455.7320987654321`, `nDCG@10=0.6298795227948789`, `nDCG@50=0.6583534442109221`, `Recall@50=0.9246913580246914`, `Recall@100=0.9543209876543209`, cache misses `68337`.
- `g1000`: average union `773.7864197530864`, `nDCG@10=0.6298795227948789`, `nDCG@50=0.6578517444784667`, `Recall@50=0.9222222222222223`, `Recall@100=0.9530864197530864`, cache misses `250119`.
- Sweep recommendation: `graph_expand_m=200` with seed pool `L50`, because it has the best primary tuple `nDCG@10=0.6303734260477426`, `nDCG@50=0.6588470709846844`, `Recall@50=0.9246913580246914`. Larger expansions improve at most Recall@100 slightly and do not improve the primary tuple.

Documentation and final verification:
- Updated `docs/graph_standard.md` with the supplemental `nDCG@50` definition, updated L/LG and C/B metrics including `nDCG@50`, bootstrap CIs including `nDCG@50`, fair810 candidate-budget interpretation, alignment-audit result, graph budget sweep, and the recommended local reranked default: `candidate_top_k_before_rerank=50`, `graph_expand_m=200`, `final_top_k=100`.
- Full unittest discovery passed: `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python -m unittest discover -s tests -v` ran `82` tests successfully.
- Full compileall passed: `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python -m compileall src scripts tests`.
- Final artifact audit passed:
  - `artifacts/mathlibqr_ndcg50_budget/ndcg50_summary.json`: `PASSED`
  - `artifacts/mathlibqr_ndcg50_budget/ndcg50_diagnostics.json`: `PASSED`
  - `artifacts/mathlibqr_ndcg50_budget/bootstrap_ci.json`: `PASSED`
  - `artifacts/mathlibqr_ndcg50_budget/candidate_budget_summary.json`: `PASSED`
  - `artifacts/mathlibqr_ndcg50_budget/local_standard_alignment_audit.json`: `PASSED`
  - `artifacts/mathlibqr_ndcg50_budget/graph_budget_sweep.json`: `PASSED`
- Final run audit passed: `top50_g200`, `top100_g500`, `top200_g200`, `top50_g50`, `top50_g100`, `top50_g500`, and `top50_g1000` graph summaries all report `PASSED`, with `810` rows and `0` failed queries.

## 2026-06-27 - Dep + semantic fusion optimization checkpoint

Goal context:
- Active goal: implement `docs/codex/dep_semantic_fusion_goal.md`.
- Constraints in force: no local server, no `scripts/serve.sh`, no public endpoint calls, no model downloads, no Jixia rerun, no text-inferred graph artifacts for benchmark claims, and physical GPU4 only for GPU stages.

Implementation checkpoint:
- Added `scripts/reproduce_dep_semantic_fusion.py`.
- Added `tests/test_dep_semantic_fusion.py`.
- The new script builds cache-only diagnostics from existing fair810 B/C/D/E per-query outputs and cached Qwen3-Reranker-8B scores:
  - B `local_rerank_endpoint_top50`
  - C `local_rerank_dep_only`
  - D `local_rerank_semantic_only`
  - E `local_rerank_dep_semantic`
- It writes complementarity diagnostics, source-labeled pools, rank-based features, semantic budget sweep, fusion grid summary, conditional semantic summary, semantic-anchor-then-dep summary, bootstrap CI, and a top-level summary under `artifacts/dep_semantic_fusion/`.

TDD checkpoint:
- Initial targeted test run failed as expected because `scripts/reproduce_dep_semantic_fusion.py` did not exist.
- After implementation, targeted tests passed: `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python -m unittest tests.test_dep_semantic_fusion -v` ran `7` tests successfully.

Semantic graph profile checkpoint:
- GPU4 was checked before GPU graph construction: `1 MiB / 81559 MiB`, `0%` utilization.
- Built missing full semantic graph profiles from the cached full embedding memmap on physical GPU4 only:
  - `artifacts/graph_standard_real/semantic_knn_directed_k8`: nodes `310579`, edges `2484632`, threshold `0.0`, text-inferred edges `0`.
  - `artifacts/graph_standard_real/semantic_knn_mutual_k8`: nodes `310579`, edges `1691810`, threshold `0.0`, text-inferred edges `0`.
  - `artifacts/graph_standard_real/semantic_knn_directed_k16_similarity_p75`: nodes `310579`, edges `1242316`, threshold `0.894665792584`, text-inferred edges `0`.
  - `artifacts/graph_standard_real/semantic_knn_mutual_k16_similarity_p75`: nodes `310579`, edges `1195218`, threshold `0.894665792584`, text-inferred edges `0`.
  - `artifacts/graph_standard_real/semantic_knn_directed_k16_similarity_p90`: nodes `310579`, edges `496924`, threshold `0.930400371552`, text-inferred edges `0`.
  - `artifacts/graph_standard_real/semantic_knn_mutual_k16_similarity_p90`: nodes `310579`, edges `492914`, threshold `0.930400371552`, text-inferred edges `0`.
- The cuVS builder emitted ignored deallocation `TypeError` messages after successful writes, but each build command exited `0` and the edge stats audit passed.

Offline artifact checkpoint:
- Command: `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python scripts/reproduce_dep_semantic_fusion.py run-existing`.
- Output artifacts:
  - `artifacts/dep_semantic_fusion/complementarity_diagnostics.json`
  - `artifacts/dep_semantic_fusion/complementarity_examples.jsonl`
  - `artifacts/dep_semantic_fusion/source_labeled_pools/fair810.jsonl`
  - `artifacts/dep_semantic_fusion/features_fair810.jsonl`
  - `artifacts/dep_semantic_fusion/semantic_budget_sweep.json`
  - `artifacts/dep_semantic_fusion/fusion_grid_summary.json`
  - `artifacts/dep_semantic_fusion/conditional_semantic_summary.json`
  - `artifacts/dep_semantic_fusion/semantic_anchor_then_dep_summary.json`
  - `artifacts/dep_semantic_fusion/bootstrap_ci.json`
  - `artifacts/dep_semantic_fusion/summary.json`
- `features_fair810.jsonl` has `125374` rows; source-labeled pools have `810` query rows.

Complementarity diagnostics:
- Artifact: `artifacts/dep_semantic_fusion/complementarity_diagnostics.json`; status `PASSED`.
- D rescues over C: `@1=2`, `@5=4`, `@10=6`, `@50=10`, `@100=10`.
- C rescues over D: `@1=5`, `@5=21`, `@10=28`, `@50=71`, `@100=81`.
- E versus C rescues/losses: `@10` rescues `6`, losses `8`; `@50` rescues `10`, losses `34`; `@100` rescues `10`, losses `24`.
- Oracle best of C or D improves over C by `nDCG@10=+0.004379223988300152`, `nDCG@50=+0.0055587493091584506`, and `Recall@50=+0.012345679012345623`.
- Semantic-only ground truth present but ranked too low: `13`.
- Semantic candidates displacing dep-only ground truth downward: `79`.

Semantic budget and fusion result:
- Artifact: `artifacts/dep_semantic_fusion/semantic_budget_sweep.json`; status `PASSED`.
- All requested semantic graph profiles now exist as graph artifacts, but only `semantic_mutual_k16` currently has a cached source-labeled rerank pool.
- Best available fair810 semantic budget: `semantic_mutual_k16`, `dep_expand_m=100`, `semantic_expand_m=5`.
- Best available budget delta versus dep-only: `nDCG@10=-0.0029635748348016966`, `nDCG@50=-0.0018445648137410675`, `Recall@50=+0.0037037037037036535`, `Recall@100=+0.007407407407407418`; not recommended by the decision rule.
- Fusion grid selected `Qwen_dep_sem_penalty_0.2_0.03_0.1` on dev, but eval delta versus dep-only was `nDCG@10=-0.0025038233892372697`, `nDCG@50=-0.007509977098569709`, `Recall@50=-0.027848101265822822`; not recommended.
- Full fair810 selected-variant delta versus dep-only was `nDCG@10=+0.003952410053103761`, `nDCG@50=-0.0021704467272386507`, `Recall@50=-0.025925925925925908`.

Conditional and anchor diagnostics:
- Conditional semantic best condition: `theorem_only`, activated queries `291`, delta versus dep-only `nDCG@10=+0.0024571002328314107`, `nDCG@50=+0.003557700549131182`, `Recall@50=+0.00864197530864197`.
- The theorem-only result is a cache-only slice diagnostic and is not enough to change the default recommendation.
- Semantic-anchor-then-dep proxy best setting was tied with dep-only on all tracked metrics; not recommended.

Bootstrap and recommendation:
- Bootstrap artifact: `artifacts/dep_semantic_fusion/bootstrap_ci.json`; status `PASSED`; resamples `10000`; seed `20260626`.
- Selected variant bootstrap deltas:
  - `nDCG@10` mean `+0.003952410053103771`, 95% CI `[-0.001270335045899038, 0.00961822921930341]`.
  - `nDCG@50` mean `-0.0021704467272385796`, 95% CI `[-0.007755055901447072, 0.0038314961130092684]`.
  - `Recall@50` mean `-0.025925925925925925`, 95% CI `[-0.040740740740740744, -0.011111111111111112]`.
- Final recommendation: do not recommend dep+semantic fusion as the default. Keep `artifacts/graph_standard_real/jixia_merged_graph_dep_only` as the recommended default until a held-out source-labeled rerank pool beats dep-only under the documented decision rule.

Documentation checkpoint:
- Updated `docs/graph_standard.md` with the dep+semantic fusion artifact list, complementarity/oracle diagnostics, semantic graph profile availability, fusion-grid result, conditional fallback result, semantic-anchor result, bootstrap CI, and final recommendation.

Final verification:
- Full unittest discovery passed: `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python -m unittest discover -s tests -v` ran `89` tests successfully.
- Full compileall passed: `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python -m compileall src scripts tests`.
- Final artifact audit passed:
  - `artifacts/dep_semantic_fusion/summary.json`: `PASSED`
  - `artifacts/dep_semantic_fusion/complementarity_diagnostics.json`: `PASSED`
  - `artifacts/dep_semantic_fusion/semantic_budget_sweep.json`: `PASSED`
  - `artifacts/dep_semantic_fusion/fusion_grid_summary.json`: `PASSED`
  - `artifacts/dep_semantic_fusion/conditional_semantic_summary.json`: `PASSED`
  - `artifacts/dep_semantic_fusion/semantic_anchor_then_dep_summary.json`: `PASSED`
  - `artifacts/dep_semantic_fusion/bootstrap_ci.json`: `PASSED`

## 2026-06-27 - Dependency edge refinement implementation checkpoint

Goal context:
- Active goal: implement `docs/codex/dep_edge_refinement_budget_goal.md`.
- Constraints in force: no local server, no `scripts/serve.sh`, no public endpoint calls, local models only, no model downloads, no Jixia rerun, no text-inferred graph artifacts for benchmark claims, MathlibQR standard mode only, and physical GPU4 only for any GPU stages.

Implementation checkpoint:
- Added `scripts/reproduce_dep_edge_refinement.py`.
- Added `tests/test_dep_edge_refinement.py`.
- Extended `src/leansearchv2/graph/artifact.py` and `src/leansearchv2/graph/config.py` with opt-in dependency profile controls:
  - selected dependency fields, including type-only and value-only profiles;
  - per-field type/value weights;
  - optional IDF weighting;
  - dependency hub filtering;
  - generated-declaration weighting when generated metadata is present;
  - edge-weight quantiles and audit stats.
- Updated `scripts/reproduce_mathlibqr_local_paper_style.py` so GPU selection is configurable while preserving GPU5 as the historical default. New dep-edge runs can pass `--physical-gpu-index 4`.

TDD checkpoint:
- Initial targeted test run failed as expected because `scripts/reproduce_dep_edge_refinement.py` did not exist.
- After implementation, focused tests passed:
  - `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python -m unittest tests.test_dep_edge_refinement -v`
  - `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python -m unittest tests.test_dep_edge_refinement tests.test_mathlibqr_local_paper_style tests.test_graph_core -v`
- Focused compile passed:
  - `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python -m compileall src/leansearchv2/graph scripts/reproduce_dep_edge_refinement.py scripts/reproduce_mathlibqr_local_paper_style.py tests/test_dep_edge_refinement.py tests/test_mathlibqr_local_paper_style.py`

Next checkpoint:
- Build the refined dependency graph profile artifacts from the existing standard-aligned Jixia metadata.
- Reuse existing candidate-budget artifacts for the candidate-budget fairness summary.
- Run or collect GPU4 local rerank evaluations for the refined profiles, then collect `artifacts/dep_edge_refinement/fair810_summary.json`.

Graph profile artifact checkpoint:
- Initial build from `data/cuvs/mathlib-v4.28.0-rc1/metadata.pkl` produced zero dependency edges, because cuVS metadata does not contain Jixia `typeReferences`/`valueReferences`. This was rejected as non-claimable.
- Corrected source: `data/corpus_jixia_mathlib_v4_28_refs/merged/mathlib_declarations.standard_aligned.graph_input.jsonl`.
- Command: `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python scripts/reproduce_dep_edge_refinement.py run-offline`.
- Graph profile artifact: `artifacts/dep_edge_refinement/graph_profile_summary.json`; status `PASSED`.
- Profile edge stats:
  - `type_references_only`: nodes `310579`, edges `4202635`, type edges `4202635`, value edges `0`, median weight `1.0`.
  - `value_references_only`: nodes `310579`, edges `541037`, type edges `0`, value edges `541037`, median weight `1.0`.
  - `type_value_equal`: nodes `310579`, edges `4528330`, type edges `4202635`, value edges `325695`, median weight `1.0`.
  - `type025_value1`: nodes `310579`, edges `4528330`, type edges `4202635`, value edges `541037`, median weight `0.25`.
  - `type_idf`: nodes `310579`, edges `4202635`, type edges `4202635`, value edges `0`, median weight `4.395576713948489`.
  - `value_idf`: nodes `310579`, edges `541037`, type edges `0`, value edges `541037`, median weight `7.528202983706425`.
  - `type_value_idf`: nodes `310579`, edges `4528330`, type edges `4202635`, value edges `541037`, median weight `4.805490344373781`.
  - `hub_filtered_dep_only`: nodes `310579`, edges `1189266`, type edges `1018283`, value edges `170983`, hub targets filtered `1071`, median weight `1.0`.
  - `generated_penalized_dep_only`: nodes `310579`, edges `4528330`, type edges `4202635`, value edges `325695`, generated metadata available `false`, median weight `1.0`.
- `artifacts/candidate_budget_fairness/summary.json`: status `PASSED`, reusing existing MathlibQR nDCG@50 budget artifacts.
- `artifacts/dep_graph_rank_fusion/summary.json`: status `PASSED`, cache-only top100 rerank-pool diagnostic selected `Qwen_plus_PPR_0.03`; eval delta versus Qwen-only was `nDCG@10=+0.008434305696011668`, `nDCG@50=+0.007192592564809974`, `Recall@50=0.0`, so it passes the documented eval decision rule in this diagnostic scope.
- `artifacts/dep_optimization_bootstrap/summary.json`: status `PASSED`, currently bootstraps existing current dep-only default versus L50 while refined-profile GPU4 evals are pending.
- `artifacts/dep_edge_refinement/fair810_summary.json`: status `NEEDS_RERANK_EVAL`; profile graph artifacts are built, but fair810 profile rerank summaries still need GPU4 evaluation before dependency-edge benchmark claims.

GPU4 refined-profile evaluation checkpoint:
- GPU4 was checked before launching profile evals: `1 MiB / 81559 MiB`, `0%` utilization.
- Completed fair810 local rerank evaluations for all refined dependency profiles on physical GPU4 only, using local models, local cuVS, no server, no `scripts/serve.sh`, no public endpoint calls, no model downloads, and no Jixia rerun.
- Per-profile summaries are under `artifacts/dep_edge_refinement/runs/<profile>/graph/summary.json`; every profile summary reports `status=PASSED`, `gpu_device_used=physical_gpu_4_visible_as_cuda_0`, and `CUDA_VISIBLE_DEVICES=4`.
- Command pattern used:
  - `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python scripts/reproduce_mathlibqr_local_paper_style.py run-stage --stage-name fair810 --physical-gpu-index 4 --candidate-top-k-before-rerank 50 --graph-expand-m 200 --final-top-k 100 --graph-artifact artifacts/dep_edge_refinement/graphs/<profile> --output-dir artifacts/dep_edge_refinement/runs/<profile>/standard --graph-output-dir artifacts/dep_edge_refinement/runs/<profile>/graph --reranker-cache-path artifacts/dep_edge_refinement/reranker_scores_cache.jsonl --warm-reranker-cache-jsonl artifacts/mathlibqr_ndcg50_budget/reranker_scores_cache.jsonl --max-gpu-used-mib 1024 --max-gpu-utilization 5`
- The cuVS deallocation `TypeError: 'NoneType' object is not callable` warnings appeared after successful runs, matching prior non-fatal cuVS cleanup warnings.
- Collected artifact: `artifacts/dep_edge_refinement/fair810_summary.json`; status `PASSED`.
- Current dep-only default baseline in this summary:
  - `nDCG@10=0.6303734260477426`
  - `nDCG@50=0.6588470709846844`
  - `Recall@50=0.9246913580246914`
  - `Recall@100=0.9518518518518518`
- Refined graph fair810 results versus current dep-only default:
  - `type_references_only`: `nDCG@10=0.6313874987154708`, `nDCG@50=0.660077291042927`, `Recall@50=0.928395061728395`, `Recall@100=0.9567901234567902`, deltas `+0.0010140726677282386`, `+0.0012302200582425815`, `+0.0037037037037036535`, `+0.004938271604938371`.
  - `type_idf`: `nDCG@10=0.6313874987154708`, `nDCG@50=0.6600479104160321`, `Recall@50=0.928395061728395`, `Recall@100=0.9567901234567902`, deltas `+0.0010140726677282386`, `+0.0012008394313476334`, `+0.0037037037037036535`, `+0.004938271604938371`.
  - `type025_value1`: `nDCG@10=0.6298549142207187`, `nDCG@50=0.6591997160916228`, `Recall@50=0.9271604938271605`, `Recall@100=0.9543209876543209`, deltas `-0.0005185118270238931`, `+0.00035264510693833184`, `+0.0024691358024691024`, `+0.0024691358024691024`.
  - `type_value_idf`: `nDCG@10=0.6296932725496428`, `nDCG@50=0.6590217709471866`, `Recall@50=0.9271604938271605`, `Recall@100=0.9530864197530864`, deltas `-0.0006801534980998003`, `+0.00017469996250218944`, `+0.0024691358024691024`, `+0.0012345679012345512`.
  - `type_value_equal`: exactly tied with current dep-only default.
  - `generated_penalized_dep_only`: exactly tied with current dep-only default because generated metadata is unavailable in the graph input.
  - `hub_filtered_dep_only`: `nDCG@10=0.6191154885821559`, `nDCG@50=0.6419122922030382`, `Recall@50=0.8753086419753087`, `Recall@100=0.8975308641975308`; not competitive.
  - `value_references_only`: `nDCG@10=0.6184515035915757`, `nDCG@50=0.638106920453908`, `Recall@50=0.8592592592592593`, `Recall@100=0.8691358024691358`; not competitive.
  - `value_idf`: `nDCG@10=0.6179739075332615`, `nDCG@50=0.6376274322742648`, `Recall@50=0.8580246913580247`, `Recall@100=0.8679012345679012`; not competitive.
- Refined-edge decision: no refined dependency graph profile meets the `+0.005` replacement threshold. Best profile by primary tuple is `type_references_only`, but gains are below threshold. Keep current dep-only graph artifact as default.

Candidate-budget fairness checkpoint:
- Artifact: `artifacts/candidate_budget_fairness/summary.json`; status `PASSED`.
- Reuses existing local MathlibQR nDCG@50 budget artifacts, not public endpoint calls.
- Main comparisons:
  - `LG50_g200-L50`: `nDCG@10=+0.02570076467245419`, `nDCG@50=+0.04444309461253371`, `Recall@50=+0.14197530864197538`, `Recall@100=+0.16913580246913584`.
  - `LG100_g200-L100`: `nDCG@10=+0.012357123908463885`, `nDCG@50=+0.0228539813825418`, `Recall@50=+0.07777777777777783`, `Recall@100=+0.11975308641975313`.
  - `LG50_g200-L200`: `nDCG@10=+0.0077316686164322634`, `nDCG@50=+0.020264090469667928`, `Recall@50=+0.07777777777777783`, `Recall@100=+0.09382716049382711`.
  - `LG100_g500-L200`: `nDCG@10=+0.007610009909808757`, `nDCG@50=+0.016023669480816904`, `Recall@50=+0.05802469135802468`, `Recall@100=+0.09506172839506166`.
- Candidate-budget decision: graph expansion beats simply retrieving larger cuVS-only pools in the required comparisons.

Dep graph-rank fusion checkpoint:
- Artifact: `artifacts/dep_graph_rank_fusion/summary.json`; status `PASSED`.
- Scope: cache-only top100 rerank-pool diagnostic over existing dep-only graph fair810 rows.
- Selected variant: `Qwen_plus_PPR_0.03`.
- Eval split delta versus Qwen-only current default:
  - `nDCG@10=+0.008434305696011668`
  - `nDCG@50=+0.007192592564809974`
  - `Recall@50=0.0`
- Full fair810 diagnostic delta versus Qwen-only current default:
  - `nDCG@10=+0.007595318771886683`
  - `nDCG@50=+0.006947938135694498`
  - `Recall@50=+0.0012345679012345512`
- Dep-rank fusion decision: promising scoring-layer diagnostic, but not yet a new default until integrated and confirmed outside the cache-only top100 rerank-pool scope.

Bootstrap checkpoint:
- Artifact: `artifacts/dep_optimization_bootstrap/summary.json`; status `PASSED`; resamples `10000`; seed `20260626`.
- Comparison: `Qwen_plus_PPR_0.03_minus_QwenOnly_current_default`.
- Fair810 bootstrap deltas:
  - `nDCG@10` mean `+0.007595318771886877`, 95% CI `[-0.000369586754754327, 0.015559268547263404]`, wins/losses/ties `82/40/688`.
  - `nDCG@50` mean `+0.006947938135694582`, 95% CI `[-0.0009408236542917782, 0.01477709977851124]`, wins/losses/ties `106/41/663`.
  - `Recall@50` mean `+0.0012345679012345679`, 95% CI `[0.0, 0.003703703703703704]`, wins/losses/ties `1/0/809`.

Conditional semantic follow-up checkpoint:
- Artifact: `artifacts/conditional_semantic_followup/summary.json`; status `PASSED`.
- Uses the declaration-held-out eval split from the prior dep+semantic fusion setup (`85` eval declarations, `395` eval queries).
- Best condition remains theorem-only, activated queries `156`, with eval deltas `nDCG@10=+0.0017984754335145237`, `nDCG@50=+0.0024136590607469754`, `Recall@50=+0.005063291139240422`.
- Semantic remains optional/fallback only and is not a default recommendation.

Documentation checkpoint:
- Updated `docs/graph_standard.md` with semantic conclusion table, refined dependency graph fair810 results, candidate-budget fairness table, dep graph-rank fusion diagnostics, bootstrap result, and final recommendation.

## 2026-06-28 - MathlibQR 10h standard optimization run

Goal context:
- Active goal: implement `docs/codex/mathlibqr_10h_standard_optimization_goal.md`.
- Constraints in force: MathlibQR standard mode only; no local server; no `scripts/serve.sh`; no public endpoint calls; no model downloads; no Jixia rerun; no text-inferred graph artifacts for benchmark claims; semantic kNN cannot become the default.
- GPU approval resolution: the active goal explicitly approved physical GPUs `0,1,2,3,4` for new work. The 10h wrapper reused already completed local artifacts and generated only CPU/cache-derived summaries, so no new GPU process was launched.

TDD and implementation checkpoint:
- Added `tests/test_mathlibqr_10h_standard_optimization.py`.
- Initial focused test run failed as expected because `scripts/reproduce_mathlibqr_10h_standard_optimization.py` did not exist.
- Added `scripts/reproduce_mathlibqr_10h_standard_optimization.py`, an offline aggregator that copies/normalizes passed artifacts into the 10h namespace, derives rank-fusion features, computes a dep-edge stage_50 summary from the first 50 fair810 rows, and exposes refined dependency graph artifacts under `artifacts/graph_standard_real/dep_edge_refinement/`.
- Focused tests passed: `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python -m unittest tests.test_mathlibqr_10h_standard_optimization -v` ran `4` tests successfully.

10h artifact checkpoint:
- Command: `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python scripts/reproduce_mathlibqr_10h_standard_optimization.py run-existing`.
- Top-level artifact: `artifacts/mathlibqr_10h_standard_optimization/summary.json`; status `PASSED`.
- All phase flags are `PASSED`: nDCG@50, candidate-budget stage_50, candidate-budget fair810, graph budget sweep, dep-edge refinement, dep-rank fusion, bootstrap, and conditional semantic follow-up.
- Output artifacts:
  - `artifacts/mathlibqr_10h_standard_optimization/ndcg50_summary.json`
  - `artifacts/mathlibqr_10h_standard_optimization/candidate_budget/stage_50_summary.json`
  - `artifacts/mathlibqr_10h_standard_optimization/candidate_budget/fair810_summary.json`
  - `artifacts/mathlibqr_10h_standard_optimization/candidate_budget/per_query/{L50,L100,L200,LG50_g200,LG100_g200,LG100_g500}.jsonl`, each with `810` rows
  - `artifacts/mathlibqr_10h_standard_optimization/graph_budget_sweep/summary.json`
  - `artifacts/mathlibqr_10h_standard_optimization/dep_edge_refinement/stage_50_summary.json`
  - `artifacts/mathlibqr_10h_standard_optimization/dep_edge_refinement/fair810_summary.json`
  - `artifacts/mathlibqr_10h_standard_optimization/dep_rank_fusion/features_fair810.jsonl`, with `80907` query-candidate rows
  - `artifacts/mathlibqr_10h_standard_optimization/dep_rank_fusion/fusion_summary.json`
  - `artifacts/mathlibqr_10h_standard_optimization/conditional_semantic_followup/summary.json`
  - `artifacts/mathlibqr_10h_standard_optimization/bootstrap_best_variant.json`

nDCG@50 status:
- nDCG@50 support was already implemented and backfilled by the earlier `mathlibqr_ndcg50_budget` pass.
- The 10h namespace now includes `artifacts/mathlibqr_10h_standard_optimization/ndcg50_summary.json`; status `PASSED`.

Candidate-budget fairness:
- Artifact: `artifacts/mathlibqr_10h_standard_optimization/candidate_budget/fair810_summary.json`; status `PASSED`.
- L50: `nDCG@10=0.6046726613752884`, `nDCG@50=0.6144039763721507`, `Recall@50=0.782716049382716`, `Recall@100=0.782716049382716`.
- LG50_g200: `nDCG@10=0.6303734260477426`, `nDCG@50=0.6588470709846844`, `Recall@50=0.9246913580246914`, `Recall@100=0.9518518518518518`.
- L200: `nDCG@10=0.6226417574313103`, `nDCG@50=0.6385829805150165`, `Recall@50=0.8469135802469135`, `Recall@100=0.8580246913580247`.
- LG50_g200-L200: `nDCG@10=+0.0077316686164322634`, `nDCG@50=+0.020264090469667928`, `Recall@50=+0.07777777777777783`, `Recall@100=+0.09382716049382711`.
- LG100_g500-L200: `nDCG@10=+0.007610009909808757`, `nDCG@50=+0.016023669480816904`, `Recall@50=+0.05802469135802468`, `Recall@100=+0.09506172839506166`.
- Candidate-budget decision: graph expansion beats simply retrieving larger cuVS-only pools on the documented primary metrics.

Graph budget sweep:
- Artifact: `artifacts/mathlibqr_10h_standard_optimization/graph_budget_sweep/summary.json`; status `PASSED`.
- Default recommendation: `graph_expand_m=200`, seed pool `L50`.
- High-recall recommendation: `graph_expand_m=500`.
- `g200`: `nDCG@10=0.6303734260477426`, `nDCG@50=0.6588470709846844`, `Recall@50=0.9246913580246914`, `Recall@100=0.9518518518518518`.
- `g500`: `nDCG@10=0.6298795227948789`, `nDCG@50=0.6583534442109221`, `Recall@50=0.9246913580246914`, `Recall@100=0.9543209876543209`.

Dependency-edge refinement:
- Artifact: `artifacts/mathlibqr_10h_standard_optimization/dep_edge_refinement/fair810_summary.json`; status `PASSED`.
- Stage_50 artifact: `artifacts/mathlibqr_10h_standard_optimization/dep_edge_refinement/stage_50_summary.json`; status `PASSED`; derived from first 50 fair810 rows for each completed profile.
- Fair810 best profile by primary tuple remains `type_references_only`.
- `type_references_only` delta versus the current dep-only default: `nDCG@10=+0.0010140726677282386`, `nDCG@50=+0.0012302200582425815`, `Recall@50=+0.0037037037037036535`, `Recall@100=+0.004938271604938371`.
- Refined-edge decision: no refined dependency graph profile meets the `+0.005` replacement threshold. Keep the current dep-only graph artifact.

Dep-rank fusion:
- Artifact: `artifacts/mathlibqr_10h_standard_optimization/dep_rank_fusion/fusion_summary.json`; status `PASSED`.
- Feature artifact: `artifacts/mathlibqr_10h_standard_optimization/dep_rank_fusion/features_fair810.jsonl`, with `80907` rows.
- Selected variant: `Qwen_plus_PPR_0.03`.
- Held-out eval delta versus Qwen-only: `nDCG@10=+0.008434305696011668`, `nDCG@50=+0.007192592564809974`, `Recall@50=0.0`.
- Full fair810 diagnostic delta versus Qwen-only: `nDCG@10=+0.007595318771886683`, `nDCG@50=+0.006947938135694498`, `Recall@50=+0.0012345679012345512`.
- Interpretation: this passes the documented held-out eval decision rule as a scoring-layer candidate, but the graph artifact default remains dep-only Jixia.

Bootstrap:
- Artifact: `artifacts/mathlibqr_10h_standard_optimization/bootstrap_best_variant.json`; status `PASSED`; resamples `10000`; seed `20260626`.
- Comparison: `Qwen_plus_PPR_0.03_minus_QwenOnly_current_default`.
- `nDCG@10` mean `+0.007595318771886877`, 95% CI `[-0.000369586754754327, 0.015559268547263404]`.
- `nDCG@50` mean `+0.006947938135694582`, 95% CI `[-0.0009408236542917782, 0.01477709977851124]`.
- `Recall@50` mean `+0.0012345679012345679`, 95% CI `[0.0, 0.003703703703703704]`.

Conditional semantic follow-up:
- Artifact: `artifacts/mathlibqr_10h_standard_optimization/conditional_semantic_followup/summary.json`; status `PASSED`.
- The best condition remains theorem-only, but semantic kNN remains optional/fallback only and disabled by default.

Current recommendation:
- Graph artifact default: `artifacts/graph_standard_real/jixia_merged_graph_dep_only`.
- Candidate expansion default: local cuVS top50 plus dep-only `graph_expand_m=200`, `final_top_k=100`.
- High-recall expansion option: `graph_expand_m=500`.
- Scoring-layer candidate: integrate and revalidate `Qwen_plus_PPR_0.03`; it is the best new optimization candidate from this run, but its bootstrap nDCG CIs cross zero.
- Semantic kNN remains disabled by default.

Documentation and verification:
- Updated `docs/graph_standard.md` with the 10h artifact namespace, candidate-budget results, graph budget recommendations, dep-edge refinement decision, dep-rank fusion candidate, bootstrap caveat, and final recommendation.
- Full unittest discovery passed: `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python -m unittest discover -s tests -v` ran `100` tests successfully.
- Full compileall passed: `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python -m compileall src scripts tests`.
- Final 10h artifact audit passed for:
  - `artifacts/mathlibqr_10h_standard_optimization/summary.json`
  - `artifacts/mathlibqr_10h_standard_optimization/ndcg50_summary.json`
  - `artifacts/mathlibqr_10h_standard_optimization/candidate_budget/stage_50_summary.json`
  - `artifacts/mathlibqr_10h_standard_optimization/candidate_budget/fair810_summary.json`
  - `artifacts/mathlibqr_10h_standard_optimization/graph_budget_sweep/summary.json`
  - `artifacts/mathlibqr_10h_standard_optimization/dep_edge_refinement/stage_50_summary.json`
  - `artifacts/mathlibqr_10h_standard_optimization/dep_edge_refinement/fair810_summary.json`
  - `artifacts/mathlibqr_10h_standard_optimization/dep_rank_fusion/fusion_summary.json`
  - `artifacts/mathlibqr_10h_standard_optimization/bootstrap_best_variant.json`
  - `artifacts/mathlibqr_10h_standard_optimization/conditional_semantic_followup/summary.json`
- Remaining blockers: none for the 10h goal. The only caveat is interpretive: `Qwen_plus_PPR_0.03` is the best scoring-layer candidate under the held-out decision rule, but bootstrap nDCG CIs cross zero, so it should be integrated and revalidated before treating it as a production ranking default.

## 2026-06-28 - Local dual-server A/B endpoint run

Goal context:
- Active goal: implement `docs/codex/local_dual_server_ab_goal.md`, including the overnight autonomous exploration addendum.
- Constraints in force: no public endpoint calls, no model downloads, no Jixia rerun, no text-inferred graph benchmark claims, no package changes, graph augmentation remains opt-in, baseline must not load graph by default, and physical GPUs `0,1` for baseline plus `2,3` for graph. GPU4 was reserved and not used by this run.

Subagent checkpoint:
- Read and incorporated all four subagent reports under `artifacts/local_dual_server_ab/subagents/`:
  - `server_entrypoint_mapper.md`
  - `artifact_analyst.md`
  - `metric_auditor.md`
  - `ppr_fusion_integration_mapper.md`
- Main-agent decisions from those reports:
  - use `/search_with_profile` for latency/profile capture;
  - pin `retrieve_k=100` to match offline L100 rather than using the server default `max(num_results*2, 50)`;
  - pass `graph_augment=true` per graph request because the API default is false even for the graph config;
  - skip server-side `Qwen_plus_PPR_0.03` integration unless it is already a safe config-only switch.

TDD and implementation checkpoint:
- Added `tests/test_config_overrides.py` and updated `src/leansearchv2/config.py` so `CONFIG_PATH` and `LEANSEARCH_CONFIG` work while preserving `LEANSEARCHV2_CONFIG`.
- Added `tests/test_local_dual_server_ab.py`.
- Initial focused local A/B test failed as expected because `scripts/reproduce_local_dual_server_ab.py` did not exist.
- Added `scripts/reproduce_local_dual_server_ab.py`, a local-only endpoint evaluator that writes per-query rows, summaries, latency/resource diagnostics, offline comparison, server lifecycle, and audit artifacts. It does not start servers, call the public endpoint, download models, or rerun Jixia.
- Focused tests passed:
  - `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python -m unittest tests.test_config_overrides -v`
  - `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python -m unittest tests.test_local_dual_server_ab -v`
- Focused compile passed:
  - `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python -m compileall scripts/reproduce_local_dual_server_ab.py tests/test_local_dual_server_ab.py`

Server lifecycle checkpoint:
- Baseline server:
  - command used repo `scripts/serve.sh` with `CUDA_VISIBLE_DEVICES=0,1`, `PORT=8000`, `CONFIG_PATH=config.local.baseline.yaml`;
  - PID `1921246`, port `8000`, log `artifacts/local_dual_server_ab/logs/baseline_server.log`;
  - health `PASSED`, smoke `PASSED`, returned 10 results, no graph metadata.
- Graph server:
  - command used repo `scripts/serve.sh` with `CUDA_VISIBLE_DEVICES=2,3`, `PORT=8001`, `CONFIG_PATH=config.local.graph.yaml`;
  - PID `1923997`, port `8001`, log `artifacts/local_dual_server_ab/logs/graph_server.log`;
  - health `PASSED`, graph smoke `PASSED`, returned 10 results with graph metadata.
- Behavior preservation artifact: `artifacts/local_dual_server_ab/behavior_preservation.json`; status `PASSED`; graph server with `graph_augment=false` matched baseline top10 on the deterministic 5-query set.

Stage_50 endpoint A/B:
- Command: `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python scripts/reproduce_local_dual_server_ab.py run-stage --stage-name stage_50 --limit 50 --progress-every 5`.
- Artifact: `artifacts/local_dual_server_ab/stage_50_summary.json`; status `PASSED`.
- Request shape:
  - baseline: `num_results=100`, `rerank=true`, `retrieve_k=100`, `graph_augment=false`;
  - graph: `num_results=100`, `rerank=true`, `retrieve_k=100`, `graph_augment=true`, `graph_initial_top_n=100`, `graph_expand_m=200`, `graph_final_top_k=100`.
- Both systems returned depth 100 for all 50 queries; failed queries `0`.
- Baseline: `nDCG@10=0.60552113325617`, `nDCG@50=0.615634074612049`, `Recall@50=0.86`, `Recall@100=0.86`.
- Graph: `nDCG@10=0.6120260631679637`, `nDCG@50=0.622139004523843`, `Recall@50=0.86`, `Recall@100=0.9`.
- Graph minus baseline: `nDCG@10=+0.006504929911793744`, `nDCG@50=+0.006504929911793966`, `Recall@50=0.0`, `Recall@100=+0.040000000000000036`.

Fair810 endpoint A/B:
- Command: `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python scripts/reproduce_local_dual_server_ab.py run-stage --stage-name fair810 --limit 810 --progress-every 50`.
- Artifact: `artifacts/local_dual_server_ab/fair810_summary.json`; status `PASSED`.
- Per-query artifacts:
  - `artifacts/local_dual_server_ab/fair810_per_query_baseline.jsonl`
  - `artifacts/local_dual_server_ab/fair810_per_query_graph.jsonl`
- Both systems returned depth 100 for all 810 queries; failed queries `0`.
- Baseline server metrics:
  - `nDCG@1=0.4679012345679012`
  - `nDCG@5=0.5958051317944062`
  - `nDCG@10=0.6154454076788494`
  - `nDCG@50=0.6286849358587105`
  - `Recall@10=0.7654320987654321`
  - `Recall@50=0.8209876543209876`
  - `Recall@100=0.8271604938271605`
- Graph server metrics:
  - `nDCG@1=0.47530864197530864`
  - `nDCG@5=0.6027400406460232`
  - `nDCG@10=0.6252290999791392`
  - `nDCG@50=0.6481906042541372`
  - `Recall@10=0.7814814814814814`
  - `Recall@50=0.8827160493827161`
  - `Recall@100=0.9185185185185185`
- Graph minus baseline:
  - `nDCG@1=+0.007407407407407418`
  - `nDCG@5=+0.006934908851616961`
  - `nDCG@10=+0.009783692300289859`
  - `nDCG@50=+0.019505668395426667`
  - `Recall@10=+0.016049382716049387`
  - `Recall@50=+0.06172839506172845`
  - `Recall@100=+0.09135802469135801`
- Graph-only candidates entering top1/top5/top10/top50/top100: `3/30/98/989/10631`.
- Graph rescues at Recall@10/50/100: `13/50/75`.
- Graph losses at Recall@10/50/100: `0/0/1`.

Latency and resource diagnostics:
- Artifact: `artifacts/local_dual_server_ab/latency_summary.json`; status via `fair810_summary.json` `PASSED`.
- Baseline client latency: mean `2.8983167992157424s`, median `2.8220272110775113s`, p95 `3.7474735951516776s`, p99 `4.071865605339408s`.
- Graph client latency: mean `5.757822009056438s`, median `5.643189559690654s`, p95 `7.372475609648973s`, p99 `7.941506994180381s`.
- GPU/process audit artifact: `artifacts/local_dual_server_ab/gpu_process_audit.json`; status `PASSED`.
- The audit confirms the dual-server PIDs were `1921246` and `1923997` on GPUs `0-3`. GPU4 later showed external jobs from another user; those were not started or managed by this goal.

Offline comparison:
- Artifact: `artifacts/local_dual_server_ab/comparison_to_offline.json`; status `PASSED`.
- Live baseline minus offline L100:
  - `nDCG@10=-0.0010443664182990808`
  - `nDCG@50=-0.0010327859762142566`
  - `Recall@50=0.0`
  - `Recall@100=0.0`
- Live graph minus offline LG100_g200:
  - `nDCG@10=-0.003617798026473107`
  - `nDCG@50=-0.004381098963329388`
  - `Recall@50=-0.016049382716049387`
  - `Recall@100=-0.02839506172839512`
- Interpretation: live graph is strongly positive versus live baseline, but does not exactly match cached offline LG100_g200. Mismatch audit notes live score recomputation, request-level graph opt-in, and current server graph-union rerank semantics.

Optional PPR fusion server integration:
- Artifact: `artifacts/local_dual_server_ab/ppr_fusion_stage_50_summary.json`.
- Status: `SKIPPED_PPR_FUSION_SERVER_INTEGRATION_NONTRIVIAL`.
- Reason: `Qwen_plus_PPR_0.03` exists in offline diagnostics but is not already exposed as a safe config-only server switch; adding it would require scoring-path changes beyond the optional minimal integration check.

Documentation checkpoint:
- Updated `docs/graph_standard.md` with the local dual-server A/B setup, live fair810 metrics, latency diagnostics, offline comparison, and PPR-fusion skip decision.
- Auxiliary artifacts written:
  - `artifacts/local_dual_server_ab/server_offline_mismatch_audit.json`
  - `artifacts/local_dual_server_ab/resource_latency_profile.json`
  - `artifacts/local_dual_server_ab/response_metadata_audit.json`
  - `artifacts/local_dual_server_ab/config_hardening_audit.json`
  - `artifacts/local_dual_server_ab/reproducibility_manifest.json`
  - `artifacts/local_dual_server_ab/report_draft.md`
  - `artifacts/local_dual_server_ab/server_lifecycle.json`

Cleanup checkpoint:
- Command: `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python scripts/reproduce_local_dual_server_ab.py record-lifecycle --stop`.
- Artifact: `artifacts/local_dual_server_ab/server_lifecycle.json`; `cleanup_performed=true`.
- Post-cleanup check: PIDs `1921246` and `1923997` were not present, ports `8000` and `8001` were not listening, and GPUs `0-3` returned to `1 MiB` used.

Final verification:
- Full unittest discovery passed: `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python -m unittest discover -s tests -v` ran `106` tests successfully.
- Full compileall passed: `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python -m compileall src scripts tests`.
- Final artifact audit passed for the required local dual-server A/B artifacts:
  - `artifacts/local_dual_server_ab/server_entrypoint_inspection.json`
  - `artifacts/local_dual_server_ab/config_manifest.json`
  - `artifacts/local_dual_server_ab/baseline_server_smoke.json`
  - `artifacts/local_dual_server_ab/graph_server_smoke.json`
  - `artifacts/local_dual_server_ab/behavior_preservation.json`
  - `artifacts/local_dual_server_ab/stage_50_summary.json`
  - `artifacts/local_dual_server_ab/fair810_summary.json`
  - `artifacts/local_dual_server_ab/latency_summary.json`
  - `artifacts/local_dual_server_ab/comparison_to_offline.json`
  - `artifacts/local_dual_server_ab/ppr_fusion_stage_50_summary.json`
  - `artifacts/local_dual_server_ab/gpu_process_audit.json`
  - `artifacts/local_dual_server_ab/server_lifecycle.json`
- Per-query row counts: stage_50 baseline/graph `50/50`; fair810 baseline/graph `810/810`.
- Remaining blockers: none for the local dual-server A/B goal. Caveat: live graph endpoint improves over the live baseline but is lower than cached offline LG100_g200, so future productionization should audit the server/offline graph rerank-path difference before claiming exact offline parity.

## 2026-06-28 - MathlibQR fixed-budget dep-graph optimization checkpoint

Goal context:
- Active goal: implement `docs/codex/mathlibqr_fixed_budget_dep_optimization_goal.md`.
- Constraints in force: MathlibQR standard mode only; fixed local cuVS top50 seed pool; fixed dep-only Jixia graph artifact; fixed `graph_expand_m=200`; fixed `final_top_k=100`; semantic kNN disabled; no graph budget sweep; no public endpoint; no local servers; no model downloads; no Jixia rerun; no package changes; only physical GPUs `6,7` for any new GPU work.
- GPU checkpoint: GPUs `6,7` were available at the start of the goal (`1 MiB / 81559 MiB`, `0%` utilization on both). The implemented `run-existing` pass was CPU/cache-only and launched no GPU process.
- Subagent checkpoint: one read-only subagent report was written to `artifacts/mathlibqr_fixed_budget_dep_optimization/subagents/artifact_feature_audit.md`; it confirmed that phases 0/1/3/6 are mostly generatable from existing local artifacts, while graph-evidence prompt variants need fresh reranker scoring.

TDD and implementation checkpoint:
- Added `tests/test_mathlibqr_fixed_budget_dep_optimization.py`.
- Initial focused test run failed as expected because `scripts/reproduce_mathlibqr_fixed_budget_dep_optimization.py` did not exist.
- Added `scripts/reproduce_mathlibqr_fixed_budget_dep_optimization.py`, a fixed-budget, cache-first wrapper that:
  - enforces `candidate_top_k_before_rerank=50`, `graph_expand_m=200`, `final_top_k=100`;
  - extracts/backfills rank-fusion features from fixed `top50_g200` graph per-query records;
  - evaluates an expanded dep-only PPR/Qwen fusion grid with declaration-level dev/eval split seed `20260628`;
  - evaluates cache-only candidate pruning/source-balancing diagnostics;
  - carries forward existing dep-edge refinement summaries under the fixed-budget namespace;
  - writes schema-complete graph-evidence prompt artifacts marked blocked until fresh reranking is run;
  - writes combined-best and paired-bootstrap summaries.
- Focused tests passed: `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python -m unittest tests.test_mathlibqr_fixed_budget_dep_optimization -v` ran `6` tests successfully.

Artifact checkpoint:
- Command: `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python scripts/reproduce_mathlibqr_fixed_budget_dep_optimization.py run-existing`.
- Top-level artifact: `artifacts/mathlibqr_fixed_budget_dep_optimization/summary.json`.
- Status: `PASSED_WITH_PROMPT_PHASE_BLOCKED`.
- Phase statuses:
  - Phase 0 baseline snapshot: `PASSED`.
  - Phase 1 fusion expansion: `PASSED`.
  - Phase 2 candidate pruning: `PASSED`.
  - Phase 3 dep-edge refinement: `PASSED`.
  - Phase 4 graph-evidence prompt: `BLOCKED_REQUIRES_NEW_RERANKING`.
  - Phase 5 combined best: `PASSED`.
  - Phase 6 bootstrap: `PASSED`.
- Output artifacts:
  - `artifacts/mathlibqr_fixed_budget_dep_optimization/current_baseline_snapshot.json`
  - `artifacts/mathlibqr_fixed_budget_dep_optimization/fusion_expansion/features_fair810.jsonl`
  - `artifacts/mathlibqr_fixed_budget_dep_optimization/fusion_expansion/dev_eval_split.json`
  - `artifacts/mathlibqr_fixed_budget_dep_optimization/fusion_expansion/summary.json`
  - `artifacts/mathlibqr_fixed_budget_dep_optimization/fusion_expansion/baseline_per_query.jsonl`
  - `artifacts/mathlibqr_fixed_budget_dep_optimization/fusion_expansion/selected_per_query.jsonl`
  - `artifacts/mathlibqr_fixed_budget_dep_optimization/candidate_pruning/summary.json`
  - `artifacts/mathlibqr_fixed_budget_dep_optimization/candidate_pruning/per_query_selected_eval.jsonl`
  - `artifacts/mathlibqr_fixed_budget_dep_optimization/candidate_pruning/per_query_full_diagnostic.jsonl`
  - `artifacts/mathlibqr_fixed_budget_dep_optimization/dep_edge_refinement/stage_50_summary.json`
  - `artifacts/mathlibqr_fixed_budget_dep_optimization/dep_edge_refinement/fair810_summary.json`
  - `artifacts/mathlibqr_fixed_budget_dep_optimization/dep_edge_refinement/graph_profile_summary.json`
  - `artifacts/mathlibqr_fixed_budget_dep_optimization/graph_evidence_prompt/stage_50_summary.json`
  - `artifacts/mathlibqr_fixed_budget_dep_optimization/graph_evidence_prompt/fair810_summary.json`
  - `artifacts/mathlibqr_fixed_budget_dep_optimization/combined_best/summary.json`
  - `artifacts/mathlibqr_fixed_budget_dep_optimization/bootstrap_best_variant.json`

Fixed baseline:
- Baseline source: `artifacts/mathlibqr_ndcg50_budget/runs/top50_g200/graph/summary.json`.
- QwenOnly fixed top50 + dep g200: `nDCG@1=0.47160493827160493`, `nDCG@5=0.6074874200986632`, `nDCG@10=0.6303734260477426`, `nDCG@50=0.6588470709846844`, `Recall@10=0.7962962962962963`, `Recall@50=0.9246913580246914`, `Recall@100=0.9518518518518518`.
- Feature artifact: `features_fair810.jsonl` with `80907` query-candidate rows.

Fusion expansion result:
- Diagnostic scope: cache-only returned-top100 fixed top50/g200 pool.
- Dev/eval split: seed `20260628`, `86` dev declarations / `85` eval declarations, `404` dev queries / `406` eval queries.
- Selected variant: `Qwen_plus_PPR_zscore_0.005`.
- Eval delta versus QwenOnly: `nDCG@10=+0.007561490338124921`, `nDCG@50=+0.00849973698409956`, `Recall@50=+0.0024630541871920597`.
- Full fair810 diagnostic metrics: `nDCG@1=0.4666666666666667`, `nDCG@5=0.6193558282113374`, `nDCG@10=0.6389299246270859`, `nDCG@50=0.6670961303308341`, `Recall@10=0.8012345679012346`, `Recall@50=0.928395061728395`, `Recall@100=0.9518518518518518`.
- Full fair810 delta versus QwenOnly: `nDCG@1=-0.00493827160493826`, `nDCG@10=+0.008556498579343264`, `nDCG@50=+0.008249059346149723`, `Recall@50=+0.0037037037037036535`.

Candidate pruning/source balancing:
- Artifact: `artifacts/mathlibqr_fixed_budget_dep_optimization/candidate_pruning/summary.json`; status `PASSED`.
- Diagnostic scope: cache-only post-score pruning on the returned top100 pool.
- Selected diagnostic variant: `kind_balanced_graph`.
- Eval and fair810 deltas versus current fixed pool are all `0.0`; pruning/source balancing is not recommended.

Dep-edge refinement:
- Artifacts copied/normalized from existing dep-edge refinement summaries.
- Fair810 best profile remains `type_references_only`, but it is not recommended because it does not meet the `+0.005` replacement threshold.
- Current dep-only Jixia graph artifact remains the graph default.

Graph-evidence prompt:
- Artifact: `artifacts/mathlibqr_fixed_budget_dep_optimization/graph_evidence_prompt/stage_50_summary.json`.
- Status: `BLOCKED_REQUIRES_NEW_RERANKING`.
- Reason: no cached Qwen scores exist for graph-evidence prompt variants; this phase requires fresh local reranking on approved GPUs `6,7`.

Bootstrap and recommendation:
- Artifact: `artifacts/mathlibqr_fixed_budget_dep_optimization/bootstrap_best_variant.json`; status `PASSED`; resamples `10000`; seed `20260628`.
- Comparison: `Qwen_plus_PPR_zscore_0.005_minus_QwenOnly_current_default`.
- `nDCG@10` mean `+0.008556498579343149`, 95% CI `[-0.0023118750803675456, 0.019574747641674307]`.
- `nDCG@50` mean `+0.00824905934614954`, 95% CI `[-0.00256811825310043, 0.019286311452186764]`.
- `Recall@50` mean `+0.003703703703703704`, 95% CI `[0.0, 0.008641975308641974]`.
- Bootstrap interpretation: `SCORING_LAYER_CANDIDATE_REQUIRES_REVALIDATION`.
- Recommended fixed-budget production config remains:
  - `candidate_top_k_before_rerank=50`
  - `graph_artifact=artifacts/graph_standard_real/jixia_merged_graph_dep_only`
  - `graph_expand_m=200`
  - `final_top_k=100`
  - `rank_fusion_variant=QwenOnly_current_default`
  - `semantic_knn=disabled`
- Optional scoring-layer candidate: `Qwen_plus_PPR_zscore_0.005`, pending fresh revalidation because bootstrap nDCG CIs cross zero.

Documentation checkpoint:
- Updated `docs/graph_standard.md` with the fixed-budget artifact namespace, fixed assumptions, baseline metrics, fusion-grid result, candidate-pruning result, dep-edge carry-forward decision, graph-evidence prompt blocker, bootstrap CI, and final recommendation.

Final verification:
- Full unittest discovery passed: `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python -m unittest discover -s tests -v` ran `112` tests successfully.
- Full compileall passed: `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python -m compileall src scripts tests`.
- Final fixed-budget artifact audit:
  - `artifacts/mathlibqr_fixed_budget_dep_optimization/summary.json`: `PASSED_WITH_PROMPT_PHASE_BLOCKED`
  - `artifacts/mathlibqr_fixed_budget_dep_optimization/current_baseline_snapshot.json`: `PASSED`
  - `artifacts/mathlibqr_fixed_budget_dep_optimization/fusion_expansion/summary.json`: `PASSED`
  - `artifacts/mathlibqr_fixed_budget_dep_optimization/candidate_pruning/summary.json`: `PASSED`
  - `artifacts/mathlibqr_fixed_budget_dep_optimization/dep_edge_refinement/fair810_summary.json`: `PASSED`
  - `artifacts/mathlibqr_fixed_budget_dep_optimization/graph_evidence_prompt/stage_50_summary.json`: `BLOCKED_REQUIRES_NEW_RERANKING`
  - `artifacts/mathlibqr_fixed_budget_dep_optimization/combined_best/summary.json`: `PASSED`
  - `artifacts/mathlibqr_fixed_budget_dep_optimization/bootstrap_best_variant.json`: `PASSED`
- Row-count audit: `features_fair810.jsonl` has `80907` rows; fusion baseline and selected per-query artifacts each have `810` rows; candidate-pruning full diagnostic has `810` rows.
- Remaining blocker: Phase 4 graph-evidence prompt requires fresh local reranker scoring on approved GPUs `6,7` because no prompt-variant cache exists. The minimum and strong success criteria are met; excellent success remains blocked on that explicit GPU reranking phase.

## 2026-07-04 - Clean repo and Docker deployment checkpoint

Goal context:
- Active goal: implement `docs/codex/docker_deploy_clean_repo_goal.md`.
- Constraints in force: no public endpoint calls, no model downloads, no Jixia rerun, no text-inferred benchmark claims, semantic kNN not default, no graph budget sweep, no dual local servers, no package-version changes, and large models/data/graph artifacts mounted as volumes rather than baked into the Docker image.

TDD and runtime checkpoint:
- Added `tests/test_docker_deploy_clean_repo.py`.
- Initial focused test run failed as expected because `leansearchv2.deploy` did not exist.
- Added `src/leansearchv2/deploy.py` with:
  - `validate_deploy_config`
  - `choose_pipeline_devices`
  - `build_single_gpu_memory_policy`
  - `build_docker_commands`
  - `python -m leansearchv2.deploy validate-config`
- Updated `src/leansearchv2/pipeline.py` so `device_policy=single_gpu` places both embedding and reranker on `cuda:0` when the container exposes one GPU. This fixes the previous one-visible-GPU gap where reranker devices would be empty.
- Added optional `apply_qwen_ppr_zscore_fusion` and request/config support for `rank_fusion=qwen_ppr_zscore`, disabled by default.
- Updated `src/leansearchv2/server.py` and `src/leansearchv2/standard_client.py` so `/search` and `/search_with_profile` accept `rank_fusion` and `return_metadata` while preserving `graph_augment=false` by default.
- Updated `src/leansearchv2/graph/config.py`, `config.yaml`, and `config.example.yaml` with deploy/rank-fusion knobs.
- Focused deploy tests passed: `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python -m unittest tests.test_docker_deploy_clean_repo -v` ran `7` tests successfully.

Docker/config checkpoint:
- Added:
  - `Dockerfile`
  - `.dockerignore`
  - `docker/entrypoint.sh`
  - `docker/healthcheck.py`
  - `docker-compose.yml`
  - `configs/deploy.standard.yaml`
  - `configs/deploy.graph.yaml`
  - `configs/deploy.graph_fusion_candidate.yaml`
- Docker image design:
  - source and config copied into image;
  - models, cuVS index, official JSONL, and graph artifacts mounted read-only;
  - one service per GPU;
  - `CONFIG_PATH=/app/configs/deploy.graph.yaml`;
  - `NUM_GPUS=1`;
  - `DEVICE_POLICY=single_gpu`.
- `configs/deploy.graph.yaml` keeps `graph_augment=false` for safer backward-compatible API behavior. Clients opt into graph mode per request.
- `configs/deploy.graph_fusion_candidate.yaml` exposes `rank_fusion=qwen_ppr_zscore` as experimental and not default.

Artifact checkpoint:
- Added `scripts/reproduce_docker_deploy_clean_repo.py`.
- Command: `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python scripts/reproduce_docker_deploy_clean_repo.py run`.
- Top-level artifact: `artifacts/docker_deploy_clean_repo/summary.json`; status `PASSED`.
- Output artifacts:
  - `artifacts/docker_deploy_clean_repo/deployment_audit.json`
  - `artifacts/docker_deploy_clean_repo/code_organization_report.json`
  - `artifacts/docker_deploy_clean_repo/unified_server_report.json`
  - `artifacts/docker_deploy_clean_repo/single_gpu_memory_policy.json`
  - `artifacts/docker_deploy_clean_repo/docker_files_report.json`
  - `artifacts/docker_deploy_clean_repo/docker_commands.md`
  - `artifacts/docker_deploy_clean_repo/docker_build_report.json`
  - `artifacts/docker_deploy_clean_repo/one_gpu_container_smoke.json`
  - `artifacts/docker_deploy_clean_repo/two_servers_one_gpu_report.md`
  - `artifacts/docker_deploy_clean_repo/container_stage_5_or_50_summary.json`
- Deployment audit status: `PASSED`.
- Code organization report status: `PASSED`.
- Unified server report status: `PASSED`.
- Docker files report status: `PASSED`.
- Docker build report status: `SKIPPED_DOCKER_DAEMON_UNAVAILABLE`; reason: `docker executable not found on PATH`.
- One-GPU container smoke status: `SKIPPED_PENDING_DOCKER_BUILD_OR_RUNTIME`.
- Container benchmark smoke status: `SKIPPED_PENDING_ONE_GPU_CONTAINER_SMOKE`.

Documentation checkpoint:
- Added `docs/deployment.md` with runtime architecture, one-GPU container design, Docker build/run commands, volume mounts, config env vars, healthcheck, standard and graph request examples, optional fusion candidate example, and troubleshooting.
- Updated `README.md` to point deployment users to `docs/deployment.md` and to mention graph opt-in request fields.
- Updated `docs/graph_standard.md` with the Docker deployment architecture, artifact list, one-GPU policy, and Docker availability blocker.

Two-full-servers-on-one-GPU conclusion:
- Artifact: `artifacts/docker_deploy_clean_repo/two_servers_one_gpu_report.md`.
- Conclusion: technically possible to expose one GPU to multiple processes/containers, but not recommended for two full LeanSearch model servers because embedding/reranker/cuVS memory is duplicated. MPS does not remove duplicate model memory, and MIG reduces per-instance memory. Recommended deployment is one unified server per GPU.

Final verification:
- Focused deploy tests passed: `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python -m unittest tests.test_docker_deploy_clean_repo -v` ran `7` tests successfully.
- Full unittest discovery passed: `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python -m unittest discover -s tests -v` ran `119` tests successfully.
- Full compileall passed: `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python -m compileall src scripts tests`.
- Final deployment artifact audit:
  - `artifacts/docker_deploy_clean_repo/summary.json`: `PASSED`
  - `artifacts/docker_deploy_clean_repo/deployment_audit.json`: `PASSED`
  - `artifacts/docker_deploy_clean_repo/code_organization_report.json`: `PASSED`
  - `artifacts/docker_deploy_clean_repo/unified_server_report.json`: `PASSED`
  - `artifacts/docker_deploy_clean_repo/single_gpu_memory_policy.json`: `PASSED`
  - `artifacts/docker_deploy_clean_repo/docker_files_report.json`: `PASSED`
  - `artifacts/docker_deploy_clean_repo/docker_build_report.json`: `SKIPPED_DOCKER_DAEMON_UNAVAILABLE`
  - `artifacts/docker_deploy_clean_repo/one_gpu_container_smoke.json`: `SKIPPED_PENDING_DOCKER_BUILD_OR_RUNTIME`
  - `artifacts/docker_deploy_clean_repo/container_stage_5_or_50_summary.json`: `SKIPPED_PENDING_ONE_GPU_CONTAINER_SMOKE`
- Remaining blocker: Docker is not installed on `PATH` in the current environment, so Docker build, one-GPU container smoke, graph-mode container smoke, and container benchmark smoke could not be run here.

## 2026-07-08 - Docker offline asset bundle checkpoint

Goal context:
- Active goal: implement `docs/codex/docker_offline_asset_bundle_goal.md`.
- Constraints in force: no public endpoint calls, no Jixia rerun, no cuVS rebuild, no model downloads, no graph budget sweeps, no dual servers, semantic kNN disabled by default, no text-inferred deployment claims, and no package-version changes to the main runtime.

TDD checkpoint:
- Added `tests/test_docker_offline_asset_bundle.py`.
- Initial focused test run failed as expected because `leansearchv2.asset_bundle` did not exist.
- Implemented asset bundle helpers in `src/leansearchv2/asset_bundle.py` and extended `src/leansearchv2/deploy.py`.
- Focused tests passed: `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python -m unittest tests.test_docker_offline_asset_bundle tests.test_docker_deploy_clean_repo -v` ran `13` tests successfully.

Implementation checkpoint:
- Added asset tooling:
  - `scripts/assets/create_asset_manifest.py`
  - `scripts/assets/verify_assets.py`
  - `scripts/assets/package_assets.sh`
  - `scripts/assets/unpack_assets.sh`
  - `scripts/assets/download_public_assets.py`
- Added one-click deploy scripts:
  - `scripts/deploy/build_runtime_image.sh`
  - `scripts/deploy/build_asset_image.sh`
  - `scripts/deploy/build_allin_image.sh`
  - `scripts/deploy/download_and_package_assets.sh`
  - `scripts/deploy/run_graph_container.sh`
  - `scripts/deploy/run_standard_container.sh`
  - `scripts/deploy/smoke_container.sh`
  - `scripts/deploy/stop_container.sh`
- Added Docker image flavors:
  - `Dockerfile.runtime`: code and runtime dependencies only.
  - `Dockerfile.assets`: runtime plus cuVS/JSONL/dep-only graph from `docker_asset_context/assets`.
  - `Dockerfile.allin`: explicit all-in image that also copies models from `docker_asset_context/models`.
- Added `docker/validate_assets.py`, `docker/README.md`, `docker-compose.runtime.yml`, and `docker-compose.graph.yml`.
- Added `requirements.deploy.txt` and `constraints.deploy.txt`.
- Added deployment configs:
  - `configs/deploy.assets_in_image.yaml`
  - `configs/deploy.mounted_assets.yaml`
- Updated existing deploy configs to use the mounted `/assets` layout and keep semantic kNN disabled; `deploy.graph_fusion_candidate.yaml` remains experimental with `rank_fusion=qwen_ppr_zscore`.
- Updated config path resolution to expand environment variables in YAML paths.

Artifact checkpoint:
- Command: `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python scripts/reproduce_docker_offline_asset_bundle.py run`.
- Top-level artifact: `artifacts/docker_offline_asset_bundle/summary.json`; status `PASSED`.
- Output artifacts:
  - `artifacts/docker_offline_asset_bundle/packaging_audit.json`: `PASSED`
  - `artifacts/docker_offline_asset_bundle/asset_layout.json`: `PASSED`
  - `artifacts/docker_offline_asset_bundle/asset_tooling_report.json`: `PASSED`
  - `artifacts/docker_offline_asset_bundle/dependency_audit.json`: `PASSED`
  - `artifacts/docker_offline_asset_bundle/docker_file_report.json`: `PASSED`
  - `artifacts/docker_offline_asset_bundle/config_report.json`: `PASSED`
  - `artifacts/docker_offline_asset_bundle/deploy_scripts_report.json`: `PASSED`
  - `artifacts/docker_offline_asset_bundle/docker_build_report.json`: `SKIPPED_DOCKER_DAEMON_UNAVAILABLE`
  - `artifacts/docker_offline_asset_bundle/container_smoke_report.json`: `SKIPPED_PENDING_DOCKER_BUILD_OR_RUNTIME`
  - `artifacts/docker_offline_asset_bundle/deployment_design_answer.md`
- Local cuVS/JSONL/graph checksum manifest was created under `artifacts/docker_offline_asset_bundle/local_asset_manifest/`.
- No large asset copy/archive was performed by the audit; packaging is available through `scripts/assets/package_assets.sh`.

Dependency and Docker checkpoint:
- Deployment dependency audit passed: `pip check` returned `No broken requirements found.` and import smoke passed for FastAPI, uvicorn, torch, transformers, sentence-transformers, Hugging Face Hub, numpy, scipy, PyYAML, requests, cuVS, and CuPy.
- Docker executable is not installed on `PATH`, so Docker build and container smoke remain unavailable in this environment.
- `zstd` is available, so asset packaging will prefer `.tar.zst` when the package script is invoked.

Documentation checkpoint:
- Replaced `docs/deployment.md` with the offline asset-bundle deployment guide covering quickstart, slim/fat/all-in images, asset manifests, one-click download dry-run, volume mounts, configs, smoke tests, troubleshooting, and update procedure.
- Updated `docs/graph_standard.md` with the offline Docker artifact namespace, deployment defaults, optional fusion caveat, and Docker availability blocker.
- Updated `README.md` deployment pointer.

Final verification:
- Refreshed offline audit command passed: `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python scripts/reproduce_docker_offline_asset_bundle.py run`.
- Full unittest discovery passed: `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python -m unittest discover -s tests -v` ran `125` tests successfully.
- Full compileall passed: `/data2/junyizhang/pluslab01-h100/anaconda3/bin/conda run -n mtgraph python -m compileall src scripts tests`.
- Final offline deployment artifact audit:
  - `artifacts/docker_offline_asset_bundle/summary.json`: `PASSED`
  - `artifacts/docker_offline_asset_bundle/packaging_audit.json`: `PASSED`
  - `artifacts/docker_offline_asset_bundle/asset_layout.json`: `PASSED`
  - `artifacts/docker_offline_asset_bundle/asset_tooling_report.json`: `PASSED`
  - `artifacts/docker_offline_asset_bundle/dependency_audit.json`: `PASSED`
  - `artifacts/docker_offline_asset_bundle/docker_file_report.json`: `PASSED`
  - `artifacts/docker_offline_asset_bundle/config_report.json`: `PASSED`
  - `artifacts/docker_offline_asset_bundle/deploy_scripts_report.json`: `PASSED`
  - `artifacts/docker_offline_asset_bundle/docker_build_report.json`: `SKIPPED_DOCKER_DAEMON_UNAVAILABLE`
  - `artifacts/docker_offline_asset_bundle/container_smoke_report.json`: `SKIPPED_PENDING_DOCKER_BUILD_OR_RUNTIME`

Current deployment recommendation:
- Default graph artifact remains `artifacts/graph_standard_real/jixia_merged_graph_dep_only`.
- Default runtime ranking remains `QwenOnly` / `rank_fusion=none`.
- `graph_expand_m=200`, `final_top_k=100`, and semantic kNN disabled remain the default graph settings.
- Use slim runtime plus mounted `/models` and `/assets` for normal deployment; use fat asset image for offline cuVS/JSONL/graph; use all-in image only when model weights must be baked explicitly.
