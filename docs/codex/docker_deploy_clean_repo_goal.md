# Clean Repo and Docker Deployment Goal

## Context

We are preparing the LeanSearch v2 graph-augmented standard-mode project for clean deployment.

Current research default:
- candidate_top_k_before_rerank = 50
- graph artifact:
  artifacts/graph_standard_real/jixia_merged_graph_dep_only
- graph edge profile:
  dep_only
- graph_expand_m = 200
- final_top_k = 100
- semantic kNN disabled
- ranking default:
  QwenOnly
- optional scoring-layer candidate:
  Qwen_plus_PPR_zscore_0.005
  but disabled by default because bootstrap CIs crossed zero.

The production deployment target:
- one Docker container per GPU
- one unified server per container
- the server supports both standard and graph-augmented modes
- do not deploy two full model servers on one GPU by default
- do not start dual local servers for this goal

Important design choice:
A one-GPU container should run one unified service that loads one copy of Qwen3-Embedding-8B and one copy of Qwen3-Reranker-8B, then exposes graph_augment as a config/request option. Do not run two independent full servers in one GPU container.

## Hard constraints

1. Do not call the public endpoint.
2. Do not download models.
3. Do not rerun Jixia extraction.
4. Do not use text-inferred graph artifacts for benchmark claims.
5. Do not make semantic kNN default.
6. Do not run graph budget sweeps.
7. Do not start dual local servers.
8. Do not modify package versions unless a Docker build requires a pinned dependency file update; if needed, explain and keep it minimal.
9. Do not bake large models, cuVS indexes, or graph artifacts into the Docker image by default. They should be mounted as volumes.
10. Use local assets only:
    - /data2/yihan/models/Qwen3-Embedding-8B
    - /data2/yihan/models/Qwen3-Reranker-8B
    - data/cuvs/mathlib-v4.28.0-rc1/
    - data/jsonl/mathlib-v4.28.0-rc1/lsv2-mathlib-v4.28.0-rc1.jsonl
    - artifacts/graph_standard_real/jixia_merged_graph_dep_only

## Subagent permission

Codex may use subagents.

Subagents may:
- inspect code structure
- inspect server entrypoints
- inspect Docker/deployment files
- audit config
- draft docs
- analyze existing artifacts
- plan refactors

Subagents must not:
- launch GPU jobs
- start servers
- modify package versions
- download models
- call public endpoint
- rerun Jixia
- edit the same files concurrently

The main agent owns:
- final code edits
- Docker build/test commands
- final artifact audit
- progress log update

Use at most 4 subagents.

Subagent reports should go under:
artifacts/docker_deploy_clean_repo/subagents/

## Phase 0: Deployment audit

Inspect current repository structure.

Report:
1. server entrypoints
2. config loading path
3. model path config
4. cuVS path config
5. graph artifact config
6. graph_augment request/config support
7. rerank_graph_union support
8. Qwen_plus_PPR_zscore support
9. scripts that are experiments only
10. modules that are production runtime dependencies

Save:
artifacts/docker_deploy_clean_repo/deployment_audit.json

## Phase 1: Clean code organization

Goal:
Separate production runtime from experiment/reproduction scripts.

Do not delete experimental scripts unless clearly obsolete. Prefer moving or documenting.

Recommended structure:
- src/leansearchv2/graph/
  production graph artifact loading, PPR, candidate expansion, source labels
- src/leansearchv2/retrieval/
  candidate union, ranking/fusion helpers
- src/leansearchv2/server/
  FastAPI / API schemas / server entrypoint if present
- scripts/reproduce_*.py
  remain as reproduction/experiment scripts
- docker/
  entrypoint scripts, healthcheck scripts
- configs/
  deploy config examples

Tasks:
1. Ensure production server imports do not depend on reproduction scripts.
2. Ensure experiment scripts import production modules, not vice versa.
3. Add clear comments/docstrings for graph augmentation runtime path.
4. Add a module-level config validation function:
   - validates model paths
   - cuVS path
   - graph artifact path if graph_augment=true
   - final_top_k
   - graph_expand_m
   - semantic disabled by default
5. Add tests for config validation.

Save:
artifacts/docker_deploy_clean_repo/code_organization_report.json

## Phase 2: Unified one-GPU server mode

Goal:
Create or verify one unified service that can run both standard and graph modes in one process.

Required behavior:
1. Load one embedding model.
2. Load one reranker model.
3. Load local cuVS index.
4. Optionally load dep-only graph artifact.
5. Expose a single /search endpoint.
6. Request can choose:
   - graph_augment=false
   - graph_augment=true
7. Server config can set default graph mode.
8. graph_augment=false should use standard local search path.
9. graph_augment=true should:
   - retrieve local cuVS top50
   - run dep-only graph expansion with graph_expand_m=200
   - rerank candidate union
   - return final_top_k=100 or requested k
10. semantic kNN must be disabled unless explicitly enabled by a non-default config.
11. Qwen_plus_PPR_zscore_0.005 should be exposed only as optional scoring config, disabled by default.

Request/response schema:
- query
- num_results
- rerank
- graph_augment optional
- graph_expand_m optional but default 200
- rank_fusion optional
- return_metadata optional

Response metadata should optionally include:
- graph_augment used
- graph_artifact
- graph_expand_m
- candidate_top_k_before_rerank
- candidate_union_size
- source labels if available:
  cuvs_seed
  graph_only
  seed_and_graph
- ppr_rank if available
- rank_fusion used

Backward compatibility:
Existing clients should still work if they only pass query and num_results.

Save:
artifacts/docker_deploy_clean_repo/unified_server_report.json

## Phase 3: Single-GPU memory policy

Goal:
Make one-GPU container deployment explicit.

Implement config options:
- device_policy: single_gpu
- cuda_visible_devices expected to expose one physical GPU to the container
- embedding_device: cuda:0
- reranker_device: cuda:0
- sequential_model_loading: false by default
- max_rerank_batch_size configurable
- max_concurrent_requests configurable
- request_queue_enabled configurable

If memory is tight:
- provide sequential_model_loading=true as a fallback, but document that it is slower.
- do not enable it by default unless joint loading fails.

Add startup memory log:
- GPU name
- visible GPU count
- allocated memory after embedding load
- after reranker load
- after cuVS/graph load if measurable

Save:
artifacts/docker_deploy_clean_repo/single_gpu_memory_policy.json

## Phase 4: Docker files

Add Docker deployment files:

1. Dockerfile
   Recommended:
   - CUDA runtime base image compatible with installed torch/cuVS stack
   - install system dependencies
   - install Python dependencies from pinned file
   - copy source code
   - do not copy models or large artifacts
   - set entrypoint

2. docker/entrypoint.sh
   - validates required env vars
   - validates mounted model/data paths
   - prints config summary
   - starts server

3. docker/healthcheck.py or curl-based healthcheck
   - checks /health
   - optionally checks /search smoke in dry-run mode

4. docker-compose.yml or compose example:
   - one service
   - one GPU
   - volume mounts:
     models
     cuVS data
     JSONL data
     graph artifacts
   - port mapping

5. .dockerignore
   Exclude:
   - large artifacts by default
   - models
   - .lake/build if not needed
   - caches
   - logs
   - __pycache__
   - test outputs
   - checkpoint artifacts

6. configs/deploy.graph.yaml
   Production graph default:
   - graph_augment default true or false; choose false for safer API compatibility, document both
   - graph artifact path from env var
   - graph_expand_m=200
   - final_top_k=100
   - semantic disabled
   - rank_fusion=none by default

7. configs/deploy.standard.yaml
   Standard-only config:
   - graph_augment=false

8. configs/deploy.graph_fusion_candidate.yaml
   Optional:
   - rank_fusion=qwen_ppr_zscore
   - ppr_zscore_weight=0.005
   - marked experimental

Save:
artifacts/docker_deploy_clean_repo/docker_files_report.json

## Phase 5: Docker build and CPU-level smoke

Build image locally.

Do not require GPU for build.

Commands should be written into:
artifacts/docker_deploy_clean_repo/docker_commands.md

Run:
1. docker build
2. container config validation dry-run if implemented
3. CPU-only import smoke if possible
4. no model download

If Docker is unavailable, mark:
SKIPPED_DOCKER_DAEMON_UNAVAILABLE

Save:
artifacts/docker_deploy_clean_repo/docker_build_report.json

## Phase 6: One-GPU container smoke

Only run if a GPU is available and Docker can access it.

Use one physical GPU, e.g. supplied via:
docker run --gpus '"device=6"'

Inside container, the process should see it as cuda:0.

Run graph service smoke:
1. /health
2. /search with graph_augment=false
3. /search with graph_augment=true
4. compare basic response schema
5. confirm metadata shows graph mode when enabled

Save:
artifacts/docker_deploy_clean_repo/one_gpu_container_smoke.json

If memory OOM occurs:
- record OOM
- try smaller batch size
- do not silently switch to CPU
- if still OOM, mark:
  BLOCKED_ONE_GPU_OOM

## Phase 7: Two full servers on one GPU investigation

Answer the deployment question explicitly.

Investigate but do not run by default:
- Can two full server processes share one GPU?
- Estimate memory if each loads embedding+reranker+cuVS.
- Compare:
  A. one unified server with two modes
  B. two independent servers on one GPU
  C. two containers sharing same GPU
  D. MIG partition
  E. MPS

Conclusion should explain:
- technically possible to expose same GPU to multiple containers
- not recommended for two full model servers because models are duplicated
- MPS can improve multi-process scheduling but does not eliminate duplicate model memory
- MIG provides isolation but reduces per-instance memory and may not fit both models
- recommended deployment is one unified server per GPU

Save:
artifacts/docker_deploy_clean_repo/two_servers_one_gpu_report.md

## Phase 8: Minimal benchmark smoke

If one-GPU container smoke passes, run a small benchmark:
- 5 queries
- maybe stage_50 if runtime acceptable

Metrics:
- latency average/p50/p95
- nDCG@1/5/10/50
- Recall@10/50/100 if ground truth file is available

Save:
artifacts/docker_deploy_clean_repo/container_stage_5_or_50_summary.json

Do not run full fair810 unless explicitly cheap and safe.

## Phase 9: Documentation

Update:
- README deployment section or docs/deployment.md
- docs/graph_standard.md
- docs/codex/graph_standard_progress.md

Document:
1. clean runtime architecture
2. one-GPU container design
3. why one unified server is preferred over two full servers on one GPU
4. Docker build command
5. docker run command
6. required volume mounts
7. config env vars
8. healthcheck
9. graph_augment request examples
10. standard-only example
11. graph mode example
12. optional Qwen_plus_PPR_zscore candidate mode
13. troubleshooting:
    - CUDA not visible
    - model path missing
    - graph artifact missing
    - OOM
    - cuVS index not found

## Tests and verification

Add tests for:
- deploy config validation
- graph artifact missing error when graph_augment=true
- graph disabled default behavior
- response schema backward compatibility
- Docker command generation if applicable
- one-GPU device policy config

Run:
conda run -n mtgraph python -m unittest discover -s tests -v

Run:
conda run -n mtgraph python -m compileall src scripts tests

If Docker build runs, record command and status.

## Success criteria

Minimum success:
- clean deploy config added
- unified server path validated or implemented
- Dockerfile and entrypoint added
- docs added
- tests pass

Strong success:
- Docker image builds
- one-GPU container config dry-run passes
- /health smoke passes

Excellent success:
- one-GPU graph /search smoke passes
- stage_5 or stage_50 container benchmark passes

## Stop conditions

Stop and summarize if:
1. Docker daemon unavailable.
2. NVIDIA Container Toolkit unavailable.
3. package changes would be required.
4. model/corpus/artifact paths missing.
5. one-GPU OOM cannot be fixed by smaller batch size.
6. server entrypoint requires nontrivial refactor.
7. all phases complete.

## Final response requirements

Report:
1. clean code changes
2. runtime architecture
3. Docker files added
4. config files added
5. whether Docker build passed
6. whether one-GPU smoke passed
7. whether graph mode smoke passed
8. answer to two full servers on one GPU
9. recommended deployment command
10. volume mounts
11. tests run
12. artifacts written
13. remaining blockers
