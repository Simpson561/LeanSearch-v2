# Local Dual-Server A/B Goal for Graph-Augmented LeanSearch v2

## Context

We now have physical GPUs 0,1,2,3,4 available.

Goal:
Verify and benchmark true local server deployment for LeanSearch v2 standard mode and graph-augmented standard mode.

This goal should use two dual-GPU local server instances:

- Baseline server:
  physical GPUs 0,1
  CUDA_VISIBLE_DEVICES=0,1
  port 8000

- Graph server:
  physical GPUs 2,3
  CUDA_VISIBLE_DEVICES=2,3
  port 8001

- Reserve physical GPU 4 for fallback/offline experiments. Do not use GPU 4 unless explicitly needed.

The main purpose is to move from offline scripts to real local endpoint verification:
1. local standard server smoke
2. graph-enabled server smoke
3. MathlibQR fair810 local endpoint A/B
4. latency and resource diagnostics
5. graph_augment=false behavior preservation

## Hard constraints

1. Do not call the public endpoint.
2. Do not download models.
3. Do not rerun Jixia extraction.
4. Do not use text-inferred graph artifacts for benchmark claims.
5. Do not use GPUs outside 0,1,2,3 unless explicitly justified.
6. Do not modify package versions.
7. Do not start long-running server processes without recording PID, port, GPU mapping, log path, and cleanup command.
8. Prefer tmux or nohup only if the repo's current development workflow expects it.
9. If `scripts/serve.sh` does not support multiple ports/configs, inspect it and add minimal environment-variable support rather than hardcoding.
10. Keep graph augmentation opt-in.
11. Baseline server must not load graph augmentation by default.

## Assets

Use local assets only:

- cuVS corpus:
  data/cuvs/mathlib-v4.28.0-rc1/

- official released JSONL:
  data/jsonl/mathlib-v4.28.0-rc1/lsv2-mathlib-v4.28.0-rc1.jsonl

- dep-only graph artifact:
  artifacts/graph_standard_real/jixia_merged_graph_dep_only

- embedding model:
  /data2/yihan/models/Qwen3-Embedding-8B

- reranker model:
  /data2/yihan/models/Qwen3-Reranker-8B

## Phase 0: Inspect server entrypoints

1. Inspect:
   - scripts/serve.sh
   - server/FastAPI entrypoint if present
   - config.yaml
   - config.example.yaml
   - standard-mode retrieval API schema
   - any graph_augment API/config support

2. Determine:
   - how to set host/port
   - how to set CUDA_VISIBLE_DEVICES
   - how to point to local model paths
   - how to point to cuVS corpus
   - how to enable graph augmentation
   - how to enable rerank_graph_union if available
   - whether Qwen_plus_PPR_0.03 scoring layer is integrated or only offline

3. If port override is missing, add minimal support via environment variable:
   PORT=8000 or PORT=8001

4. If config override is missing, add minimal support for:
   CONFIG_PATH
   or
   LEANSEARCH_CONFIG

5. Do not refactor the server.

Save:
artifacts/local_dual_server_ab/server_entrypoint_inspection.json

## Phase 1: Prepare configs

Create two explicit config files if needed:

1. config.local.baseline.yaml
   - graph_augment=false
   - cuVS path points to local cuVS corpus
   - local model paths
   - standard reranker enabled

2. config.local.graph.yaml
   - graph_augment=true
   - graph_artifact_dir=artifacts/graph_standard_real/jixia_merged_graph_dep_only
   - graph_edge_profile=dep_only
   - graph_expand_m=200
   - final_top_k=100
   - rerank_graph_union=true if supported
   - semantic_knn=false
   - Qwen_plus_PPR_0.03 disabled unless already implemented and explicitly configurable

Save:
artifacts/local_dual_server_ab/config_manifest.json

## Phase 2: Start baseline server on GPUs 0,1

Start one local baseline server only:

CUDA_VISIBLE_DEVICES=0,1
PORT=8000
CONFIG_PATH=config.local.baseline.yaml

Use the repository-supported serve command.

Record:
- command
- PID
- port
- GPU mapping
- log path
- start time
- health check response

Health check:
GET http://127.0.0.1:8000/health

Smoke search:
POST http://127.0.0.1:8000/search
with 1 query and num_results=10.

Save:
artifacts/local_dual_server_ab/baseline_server_smoke.json

If baseline server fails, stop and report.

## Phase 3: Start graph server on GPUs 2,3

Start graph server only after baseline server passes.

CUDA_VISIBLE_DEVICES=2,3
PORT=8001
CONFIG_PATH=config.local.graph.yaml

Record:
- command
- PID
- port
- GPU mapping
- log path
- start time
- health check response

Health check:
GET http://127.0.0.1:8001/health

Smoke search:
POST http://127.0.0.1:8001/search
with the same 1 query and num_results=10.

Graph smoke:
- If API supports graph_augment request parameter, call graph_augment=true.
- If graph augmentation is config-level only, verify response metadata indicates graph mode.
- Confirm graph_score or graph_source metadata if available.
- If metadata is unavailable, compare result candidate set against baseline and record.

Save:
artifacts/local_dual_server_ab/graph_server_smoke.json

If graph server fails, stop and report.

## Phase 4: Behavior preservation check

Verify baseline behavior:

1. graph_augment=false on baseline server should match standard local server behavior.
2. If graph server supports graph_augment=false per request, verify it can disable graph augmentation.
3. Compare top10 results for a deterministic 5-query set:
   - baseline server
   - graph server with graph disabled, if supported

Save:
artifacts/local_dual_server_ab/behavior_preservation.json

## Phase 5: MathlibQR stage_50 local endpoint A/B

Use MathlibQR fair810 query file already used by prior experiments.

Run stage_50 first.

Systems:
A. baseline_server
   http://127.0.0.1:8000/search

B. graph_server
   http://127.0.0.1:8001/search

For each:
- num_results=100 if server supports it
- record actual returned candidate depth
- hydrate/normalize declaration names
- compute:
  nDCG@1
  nDCG@5
  nDCG@10
  nDCG@50
  Recall@10
  Recall@50
  Recall@100

Save:
artifacts/local_dual_server_ab/stage_50_summary.json
artifacts/local_dual_server_ab/stage_50_per_query_baseline.jsonl
artifacts/local_dual_server_ab/stage_50_per_query_graph.jsonl

If stage_50 fails, do not run fair810.

## Phase 6: MathlibQR fair810 local endpoint A/B

Run only if stage_50 passes.

Evaluate:
- baseline server
- graph server

Metrics:
- nDCG@1
- nDCG@5
- nDCG@10
- nDCG@50
- Recall@10
- Recall@50
- Recall@100

Diagnostics:
- graph-only candidates entering top1/top5/top10/top50/top100
- rescued/lost @1/@5/@10/@50/@100
- actual returned depth
- failed queries
- average latency
- p50/p95/p99 latency
- server-side or client-side timeout count
- GPU memory before/after if available

Save:
artifacts/local_dual_server_ab/fair810_summary.json
artifacts/local_dual_server_ab/fair810_per_query_baseline.jsonl
artifacts/local_dual_server_ab/fair810_per_query_graph.jsonl
artifacts/local_dual_server_ab/latency_summary.json

## Phase 7: Compare to offline local paper-style results

Compare endpoint A/B to existing offline artifacts:

- offline local standard:
  artifacts/mathlibqr_local_paper_style/local_standard_summary.json

- offline local graph:
  artifacts/mathlibqr_local_paper_style_graph/summary.json

- 10h optimization summary:
  artifacts/mathlibqr_10h_standard_optimization/summary.json

Create:
artifacts/local_dual_server_ab/comparison_to_offline.json

Report:
- whether baseline server matches offline L approximately
- whether graph server matches offline LG approximately
- differences in returned candidate depth
- differences in nDCG/Recall
- possible causes:
  prompt/template mismatch
  candidate_top_k mismatch
  reranker config mismatch
  graph_expand_m mismatch
  graph fusion setting mismatch

## Phase 8: Optional Qwen_plus_PPR_0.03 server integration check

Only do this if:
- baseline server passes
- graph server passes
- fair810 A/B passes
- Qwen_plus_PPR_0.03 is already implemented as a config option or can be exposed with minimal safe changes

Do not make it default.

Create optional config:
config.local.graph_ppr_fusion.yaml

Run stage_50 only:
- graph + QwenOnly
- graph + Qwen_plus_PPR_0.03

Save:
artifacts/local_dual_server_ab/ppr_fusion_stage_50_summary.json

If integration requires nontrivial refactor, skip and report:
SKIPPED_PPR_FUSION_SERVER_INTEGRATION_NONTRIVIAL

## Phase 9: Cleanup policy

Do not leave servers running silently.

At the end:
- If user explicitly asked to keep servers alive, leave them running and report PIDs.
- Otherwise stop both servers gracefully.
- In either case, write cleanup commands.

Save:
artifacts/local_dual_server_ab/server_lifecycle.json

## Tests and verification

Run:
conda run -n mtgraph python -m unittest discover -s tests -v

Run:
conda run -n mtgraph python -m compileall src scripts tests

If server-specific tests are added, include them.

## Success criteria

Minimum success:
- baseline server starts on GPUs 0,1
- graph server starts on GPUs 2,3
- both pass health checks
- both pass 1-query smoke
- behavior preservation check is recorded

Strong success:
- stage_50 local endpoint A/B passes
- metrics are computed and artifacts written

Excellent success:
- fair810 local endpoint A/B passes
- latency/resource report exists
- endpoint results are compared to offline local paper-style artifacts

## Stop conditions

Stop and summarize if:
1. server entrypoint cannot support two local instances safely
2. baseline server fails to start
3. graph server fails to start
4. model/corpus paths are missing
5. GPU allocation is not respected
6. a package/environment change would be required
7. server fair810 would call public endpoint
8. graph integration is absent and cannot be added minimally

## Final response requirements

Report:
1. whether baseline server started
2. whether graph server started
3. GPU mapping
4. ports
5. PIDs/log paths
6. smoke results
7. stage_50 metrics if run
8. fair810 metrics if run
9. latency/resource diagnostics
10. comparison to offline local paper-style results
11. whether Qwen_plus_PPR_0.03 server integration was attempted
12. server cleanup status
13. commands run
14. artifacts written
15. tests run
16. remaining blockers

# Overnight Autonomous Exploration Addendum

## Purpose

The user will be offline/resting. Continue working autonomously for roughly 10 hours.

Primary priority remains:
1. Start and validate the baseline local standard server.
2. Start and validate the graph-augmented local standard server.
3. Run local endpoint A/B evaluation on MathlibQR.
4. Compare local endpoint results against existing offline local paper-style artifacts.

If the primary dual-server path completes early or becomes blocked, continue with the autonomous exploration backlog below.

Do not stop merely because one phase is blocked if there are safe CPU/cache-only or read-only exploratory tasks remaining.

## Explicit subagent authorization

Codex is explicitly allowed to use subagents for this goal.

Subagents may be used for:
- codebase inspection
- server entrypoint inspection
- config inspection
- artifact analysis
- metric comparison
- documentation drafting
- latency-log analysis
- offline candidate/result analysis
- test planning
- failure triage
- implementation planning for isolated small changes

Subagents must not:
1. Start or stop server processes.
2. Launch GPU jobs.
3. Modify package versions.
4. Download models.
5. Call the public endpoint.
6. Rerun Jixia extraction.
7. Modify shared server lifecycle files concurrently with the main agent.
8. Edit the same source files concurrently unless the main agent explicitly assigns a narrow file ownership.
9. Leave background processes running.
10. Claim benchmark improvement without writing machine-readable summary artifacts.

The main agent owns:
- server lifecycle
- GPU allocation
- PID tracking
- kill/cleanup commands
- final merge of subagent findings
- final artifact audit
- final progress update

Recommended subagents:
1. server_entrypoint_mapper
   Read-only. Inspect scripts/serve.sh, config loading, FastAPI entrypoint, port overrides, model path config, graph config support.

2. artifact_analyst
   Read-only. Compare existing offline artifacts:
   - artifacts/mathlibqr_local_paper_style/local_standard_summary.json
   - artifacts/mathlibqr_local_paper_style_graph/summary.json
   - artifacts/mathlibqr_10h_standard_optimization/summary.json
   - artifacts/mathlibqr_standard_paper_aligned/summary.json

3. metric_auditor
   Read-only or isolated artifact writes only. Verify metric computation, nDCG@1/5/10/50, Recall@10/50/100, candidate-depth fields, and per-query schema consistency.

4. ppr_fusion_integration_mapper
   Read-only unless assigned. Inspect whether Qwen_plus_PPR_0.03 scoring layer can be exposed in server config with minimal safe changes.

5. documentation_agent
   Docs-only. Draft updates to docs/graph_standard.md and docs/codex/graph_standard_progress.md after the main agent produces validated results.

Subagent output protocol:
- Every subagent must write a short JSON or Markdown report under:
  artifacts/local_dual_server_ab/subagents/
- Suggested filenames:
  server_entrypoint_mapper.md
  artifact_analyst.md
  metric_auditor.md
  ppr_fusion_integration_mapper.md
  documentation_agent.md
- The main agent must read and summarize these reports before final response.

Concurrency limit:
- Use at most 4 subagents at once.
- Do not run multiple GPU/server tasks in parallel except the explicitly intended baseline and graph server processes.
- Do not allow subagents to spawn nested subagents unless there is a clear reason and the main agent remains aware.

## Overnight priority order

Follow this priority order.

### Priority 1: Dual-server local A/B

Complete the original dual-server plan:

- baseline server on physical GPUs 0,1
- graph server on physical GPUs 2,3
- reserve physical GPU 4

If a server is started, record:
- PID
- command
- port
- log path
- CUDA_VISIBLE_DEVICES
- physical GPU mapping
- start time
- health check result
- cleanup command

Never leave server processes undocumented.

### Priority 2: Stage_50 A/B

If both servers pass smoke:
- run MathlibQR stage_50 through both local endpoints
- compute:
  nDCG@1
  nDCG@5
  nDCG@10
  nDCG@50
  Recall@10
  Recall@50
  Recall@100
- record latency:
  average
  p50
  p95
  p99
- record actual returned candidate depth

Save:
artifacts/local_dual_server_ab/stage_50_summary.json

### Priority 3: Fair810 A/B

If stage_50 passes:
- run full fair810 through both local endpoints
- do not call the public endpoint
- compute all metrics and latency diagnostics
- compare graph server to baseline server
- compare both against offline local paper-style artifacts

Save:
artifacts/local_dual_server_ab/fair810_summary.json
artifacts/local_dual_server_ab/comparison_to_offline.json

### Priority 4: Behavior preservation

Verify graph augmentation remains opt-in.

Required checks:
1. Baseline server default should be graph_augment=false.
2. Graph server should expose graph behavior through config or request flag.
3. If graph server supports disabling graph per request, graph_augment=false should match baseline behavior as closely as possible.
4. Existing standard-mode behavior should not change when graph_augment=false.

Save:
artifacts/local_dual_server_ab/behavior_preservation.json

### Priority 5: Qwen_plus_PPR_0.03 server integration inspection

Do this only after baseline and graph server smoke pass.

First inspect only:
- Is Qwen_plus_PPR_0.03 already implemented in offline scripts only?
- Is there a reusable scoring module?
- Is there a server config hook?
- Can it be exposed with minimal safe changes?

If minimal:
- implement a config flag, disabled by default
- run stage_50 only
- compare graph QwenOnly vs graph Qwen_plus_PPR_0.03

If nontrivial:
- skip implementation
- write a plan

Save:
artifacts/local_dual_server_ab/ppr_fusion_server_integration_plan_or_stage50.json

Important:
Do not make Qwen_plus_PPR_0.03 production default yet. Previous bootstrap nDCG confidence intervals crossed zero, so it remains a scoring-layer candidate that requires endpoint revalidation.

### Priority 6: Independent exploration backlog

If primary server A/B is blocked or completes early, work through this backlog.

#### Backlog A: Server/offline mismatch audit

Compare local endpoint output against offline local paper-style artifacts.

Questions:
- Does baseline endpoint match offline L?
- Does graph endpoint match offline LG?
- If not, why?
  - candidate_top_k mismatch
  - reranker prompt mismatch
  - graph_expand_m mismatch
  - final_top_k mismatch
  - PPR scoring mismatch
  - model dtype or prompt template mismatch
  - candidate hydration mismatch

Save:
artifacts/local_dual_server_ab/server_offline_mismatch_audit.json

#### Backlog B: Latency and resource profile

If servers are running:
- collect latency distribution for stage_50 or fair810
- sample GPU memory before/after
- inspect server logs for errors/warnings
- report whether graph PPR or reranking dominates latency

Save:
artifacts/local_dual_server_ab/resource_latency_profile.json

#### Backlog C: Request schema and response metadata

Inspect and improve endpoint response metadata if cheap.

Desired graph response metadata:
- graph_augment status
- graph_artifact
- graph_expand_m
- preserve_top_k or rerank_graph_union
- graph_score if available
- source labels:
  endpoint_seed
  graph_only
  endpoint_and_graph
- PPR rank if available
- candidate union size

Do not break backward compatibility.

Save:
artifacts/local_dual_server_ab/response_metadata_audit.json

#### Backlog D: Config hardening

Inspect config defaults.

Ensure:
- graph_augment=false by default
- semantic_knn=false by default
- graph_artifact missing gives clear error only when graph_augment=true
- dep-only graph path is documented
- graph_expand_m=200 is recommended default
- graph_expand_m=500 is high-recall option
- final_top_k=100
- Qwen_plus_PPR_0.03 disabled by default

Save:
artifacts/local_dual_server_ab/config_hardening_audit.json

#### Backlog E: Reproducibility bundle

Create a reproducibility manifest for the full project.

Include:
- model paths
- graph artifact paths
- cuVS path
- JSONL path
- Mathlib version
- Jixia graph source
- key scripts
- key commands
- key artifacts
- default config
- server A/B commands
- cleanup commands

Save:
artifacts/local_dual_server_ab/reproducibility_manifest.json

#### Backlog F: Paper-aligned reporting draft

Draft a concise report section for the current state.

Must include:
- LeanSearch v2 Table 1 paper metrics
- local paper-style standard L
- local paper-style graph LG
- candidate-budget fairness result
- dep-edge refinement result
- semantic kNN negative result
- Qwen_plus_PPR_0.03 candidate result and caveat
- server A/B result if available
- caveats:
  nDCG@50 is supplemental
  public endpoint top100 was capped at 50
  Qwen_plus_PPR bootstrap CI crosses zero
  semantic kNN not default

Save:
artifacts/local_dual_server_ab/report_draft.md

## Server lifecycle and cleanup

At the end of the run:

If the user did not explicitly ask to keep servers running:
- stop both servers gracefully
- verify ports are closed
- write cleanup status

If servers are kept running:
- report PIDs
- report ports
- report log paths
- report cleanup commands
- report GPU mapping

Save:
artifacts/local_dual_server_ab/server_lifecycle.json

## Overnight stop policy

Do not ask the user for clarification unless one of these occurs:
1. A model download would be required.
2. A package/environment change would be required.
3. Jixia would need to be rerun.
4. The public endpoint would need to be called in bulk.
5. A server process cannot be cleaned up safely.
6. GPU assignment conflicts with the goal.
7. A nontrivial server refactor is required.

For all other choices:
- make conservative choices
- save artifacts
- update progress
- continue to the next priority task

## Progress logging

Update:
docs/codex/graph_standard_progress.md

Add a section:
2026-06-28 overnight local dual-server and independent exploration run

For each major phase include:
- status
- commands run
- artifacts written
- metrics if available
- blockers
- next action

## Final response requirements

The final response must include:

1. whether subagents were used
2. if subagents were used, list each subagent and its report path
3. baseline server status
4. graph server status
5. GPU mapping
6. ports and PIDs
7. cleanup status
8. stage_50 metrics if run
9. fair810 metrics if run
10. latency/resource diagnostics if available
11. comparison to offline local paper-style artifacts
12. Qwen_plus_PPR_0.03 integration status
13. independent exploration artifacts written
14. tests run
15. remaining blockers
