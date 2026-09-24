# Docker Offline Asset Bundle and One-Click Deployment Goal

## Context

We are preparing the graph-augmented LeanSearch v2 standard-mode system for deployment.

Deployment target:
- one GPU per service container
- one unified server per container
- standard mode and graph mode exposed by one /search endpoint
- graph_augment=false for standard mode
- graph_augment=true for dep-only graph mode
- no dual full servers in one GPU container

Current recommended runtime config:
- candidate_top_k_before_rerank = 50
- graph artifact:
  artifacts/graph_standard_real/jixia_merged_graph_dep_only
- graph_expand_m = 200
- final_top_k = 100
- semantic kNN disabled
- ranking default:
  QwenOnly
- optional scoring-layer candidate:
  Qwen_plus_PPR_zscore_0.005
  disabled by default

New packaging policy:
1. Runtime Docker image must include all code and runtime dependencies.
2. Runtime Docker image should not rely on host conda env.
3. Private/nontrivial deployment assets should be packaged:
   - dep-only Jixia graph artifact
   - local cuVS corpus, optionally
   - official JSONL corpus, optionally
4. Provide one-click scripts for downloading public assets:
   - Qwen3-Embedding-8B
   - Qwen3-Reranker-8B
   - official LeanSearch v2 cuVS corpus
   - official LeanSearch v2 JSONL corpus
5. Provide fat/offline build option that includes cuVS + JSONL + graph artifact in the image.
6. Provide optional all-in build mode that also includes model weights, but do not make it default.

## Hard constraints

1. Do not call the public endpoint.
2. Do not rerun Jixia extraction.
3. Do not rebuild cuVS unless explicitly needed.
4. Do not download models during normal Docker build unless an explicit build/download flag is set.
5. Do not bake large assets into the default runtime image.
6. Do not make semantic kNN default.
7. Do not use text-inferred graph artifacts for deployment claims.
8. Do not run graph budget sweeps.
9. Do not start dual servers.
10. Do not modify package versions unless required for reproducible Docker build; if changed, document exactly why.
11. Use local assets for validation:
    - /data2/yihan/models/Qwen3-Embedding-8B
    - /data2/yihan/models/Qwen3-Reranker-8B
    - data/cuvs/mathlib-v4.28.0-rc1/
    - data/jsonl/mathlib-v4.28.0-rc1/lsv2-mathlib-v4.28.0-rc1.jsonl
    - artifacts/graph_standard_real/jixia_merged_graph_dep_only

## Subagent permission

Codex may use subagents.

Subagents may:
- inspect Docker files
- inspect dependency files
- inspect server entrypoints
- audit deployment assets
- draft docs
- inspect artifact manifests
- plan scripts

Subagents must not:
- launch GPU jobs
- start servers
- download models
- modify package versions
- call public endpoint
- rerun Jixia
- edit same files concurrently

The main agent owns:
- final code edits
- Docker build commands
- dependency lock decisions
- final artifact audit
- progress log update

Use at most 4 subagents.

Subagent reports go under:
artifacts/docker_offline_asset_bundle/subagents/

## Phase 0: Packaging audit

Inspect current repository.

Report:
1. Dockerfile status
2. dependency file status
3. server entrypoint
4. config loading
5. model path config
6. cuVS path config
7. graph artifact config
8. graph_augment support
9. single-GPU support
10. which assets are currently required at runtime
11. whether runtime depends on host mtgraph env

Save:
artifacts/docker_offline_asset_bundle/packaging_audit.json

## Phase 1: Define deployment artifact layout

Create a clear asset layout.

Recommended runtime paths inside container:

/opt/leansearch/app
  source code

/opt/leansearch/configs
  deployment configs

/opt/leansearch/assets
  optional bundled assets

/opt/leansearch/assets/cuvs/mathlib-v4.28.0-rc1/
  metadata.pkl
  texts.pkl
  cuvs_index.bin

/opt/leansearch/assets/jsonl/mathlib-v4.28.0-rc1/
  lsv2-mathlib-v4.28.0-rc1.jsonl

/opt/leansearch/assets/graph/jixia_merged_graph_dep_only/
  graph artifact files

/models/Qwen3-Embedding-8B
/models/Qwen3-Reranker-8B
  model mounts or optional bundled model paths

Host-side asset bundle layout:

dist/assets/leansearch_graph_assets_<version>/
  cuvs/
  jsonl/
  graph/
  manifest.json
  SHA256SUMS
  README.assets.md

Create:
artifacts/docker_offline_asset_bundle/asset_layout.json

## Phase 2: Asset manifest and checksum tooling

Add scripts:

1. scripts/assets/create_asset_manifest.py
   Inputs:
   - cuVS dir
   - JSONL path or dir
   - graph artifact dir
   - optional model dirs
   Output:
   - manifest.json
   - SHA256SUMS

2. scripts/assets/verify_assets.py
   Verifies:
   - required files exist
   - checksums match
   - graph edge_stats.json exists
   - cuVS metadata.pkl/texts.pkl/cuvs_index.bin exist
   - JSONL exists
   - model config/tokenizer files exist if models included

3. scripts/assets/package_assets.sh
   Creates:
   - dist/leansearch_graph_assets_<version>.tar.zst
   or .tar.gz if zstd unavailable

4. scripts/assets/unpack_assets.sh
   Unpacks into a deployment directory.

5. scripts/assets/download_public_assets.py
   Downloads public assets into a chosen directory:
   - Qwen/Qwen3-Embedding-8B
   - Qwen/Qwen3-Reranker-8B
   - FrenzyMath/lsv2-mathlib-v4.28.0-rc1-cuvs
   - FrenzyMath/lsv2-mathlib-v4.28.0-rc1-jsonl

Requirements:
- support --models-only
- support --corpus-only
- support --skip-models
- support --skip-corpus
- support --hf-cache-dir
- support --local-dir
- support --dry-run
- support --verify
- never download during Docker build unless explicitly invoked by user

Save:
artifacts/docker_offline_asset_bundle/asset_tooling_report.json

## Phase 3: Docker dependency specification

Create or update deployment dependency files:

- requirements.deploy.txt
- constraints.deploy.txt if needed

The Docker image must explicitly install runtime dependencies for:
- leansearchv2 package
- FastAPI/uvicorn server
- torch
- transformers
- sentence-transformers if used
- accelerate
- huggingface_hub
- numpy
- scipy
- pydantic
- pyyaml
- requests
- cuVS / pylibraft / rmm if used by local search
- graph/PPR sparse dependencies
- any server/runtime dependencies

Do not rely on host conda env.

Add:
artifacts/docker_offline_asset_bundle/dependency_audit.json

Include:
- Python version
- base image
- CUDA version
- torch version
- transformers version
- huggingface_hub version
- sentence_transformers version
- cuVS / pylibraft / rmm versions if installed
- fastapi / uvicorn versions
- pip check status
- import smoke status

## Phase 4: Docker image flavors

Create Docker deployment files.

Required:

1. Dockerfile.runtime
   Slim runtime image:
   - code + dependencies only
   - no models
   - no cuVS
   - no graph artifact
   - no experiment artifacts

2. Dockerfile.assets
   Optional fat asset image:
   - FROM runtime image
   - includes cuVS + JSONL + graph artifact
   - does not include Qwen models by default

3. Dockerfile.allin
   Optional all-in image:
   - includes runtime + cuVS + JSONL + graph + models
   - disabled by default
   - requires explicit build command and warning

If maintaining three Dockerfiles is too much, create one Dockerfile with clearly documented build targets:
- runtime
- assets
- allin

Add:
- .dockerignore
- docker/entrypoint.sh
- docker/healthcheck.py
- docker/validate_assets.py
- docker/README.md
- docker-compose.graph.yml
- docker-compose.runtime.yml

Important .dockerignore:
Exclude by default:
- artifacts/
- data/cuvs/
- data/jsonl/
- models/
- .git/
- .lake/
- __pycache__/
- *.safetensors
- *.bin
- *.memmap
- *.pkl
- logs/
- reports/

But allow explicit asset build context under:
- docker_asset_context/
or
- dist/assets_context/

Do not accidentally include all artifacts.

Save:
artifacts/docker_offline_asset_bundle/docker_file_report.json

## Phase 5: Deployment configs

Create configs:

1. configs/deploy.standard.yaml
   - graph_augment=false
   - local model paths from env
   - cuVS path from env
   - JSONL path from env
   - one-GPU mode

2. configs/deploy.graph.yaml
   - graph_augment=true
   - graph artifact path from env
   - graph_expand_m=200
   - final_top_k=100
   - semantic disabled
   - rank_fusion=none

3. configs/deploy.graph_fusion_candidate.yaml
   - graph_augment=true
   - rank_fusion=qwen_ppr_zscore
   - ppr_zscore_weight=0.005
   - marked experimental
   - not default

4. configs/deploy.assets_in_image.yaml
   - paths point to /opt/leansearch/assets/...

5. configs/deploy.mounted_assets.yaml
   - paths point to /assets and /models mounts

Config validation must check:
- model paths
- cuVS files
- JSONL file
- graph artifact if graph_augment=true
- graph disabled does not require graph artifact
- semantic disabled by default
- final_top_k
- graph_expand_m

Save:
artifacts/docker_offline_asset_bundle/config_report.json

## Phase 6: One-click deployment scripts

Add scripts:

1. scripts/deploy/build_runtime_image.sh
2. scripts/deploy/build_asset_image.sh
3. scripts/deploy/build_allin_image.sh
4. scripts/deploy/download_and_package_assets.sh
5. scripts/deploy/run_graph_container.sh
6. scripts/deploy/run_standard_container.sh
7. scripts/deploy/smoke_container.sh
8. scripts/deploy/stop_container.sh

Required behavior:
- print commands before running
- fail fast on missing Docker/NVIDIA runtime
- validate assets before starting
- support --gpu DEVICE
- support --port PORT
- support --assets-dir PATH
- support --models-dir PATH
- support --image IMAGE
- support --mode standard|graph|graph-fusion
- support --dry-run

Run command examples must support:

A. Slim image + mounted assets:
docker run --gpus '"device=6"' \
  -p 8000:8000 \
  -v /path/models:/models:ro \
  -v /path/assets:/assets:ro \
  -e CONFIG_PATH=/app/configs/deploy.mounted_assets.yaml \
  leansearch-graph-runtime:<version>

B. Fat asset image + mounted models:
docker run --gpus '"device=6"' \
  -p 8000:8000 \
  -v /path/models:/models:ro \
  -e CONFIG_PATH=/app/configs/deploy.assets_in_image.yaml \
  leansearch-graph-assets:<version>

C. All-in image:
docker run --gpus '"device=6"' \
  -p 8000:8000 \
  leansearch-graph-allin:<version>

Save:
artifacts/docker_offline_asset_bundle/deploy_scripts_report.json

## Phase 7: Docker build and validation

Run if Docker is available.

Build:
1. runtime image
2. assets image if asset context is available
3. all-in image only if explicitly cheap and local model context is prepared; otherwise skip with documented reason

Run validation:
1. docker build runtime
2. docker run import smoke without assets
3. docker run config validation dry-run with mounted assets if available
4. docker run /health smoke if GPU and NVIDIA runtime are available
5. docker run /search graph_augment=false smoke
6. docker run /search graph_augment=true smoke

Do not run full benchmark by default.

Save:
artifacts/docker_offline_asset_bundle/docker_build_report.json
artifacts/docker_offline_asset_bundle/container_smoke_report.json

If Docker unavailable:
SKIPPED_DOCKER_DAEMON_UNAVAILABLE

If NVIDIA runtime unavailable:
SKIPPED_NVIDIA_CONTAINER_RUNTIME_UNAVAILABLE

## Phase 8: Answer deployment-design question

Create:
artifacts/docker_offline_asset_bundle/deployment_design_answer.md

Answer explicitly:
1. Should cuVS and graph artifact be packaged?
2. Which assets are in runtime image?
3. Which assets are in asset bundle?
4. Which assets are downloaded by one-click script?
5. Should models be inside image?
6. When to use slim vs fat vs all-in image?
7. Can two full servers run on one GPU?
8. Why one unified server per GPU is recommended.
9. How to run batch deployment on many one-GPU nodes.

Key expected answer:
- Yes, package graph artifact.
- Yes, package cuVS/JSONL in asset bundle or fat image for offline/batch deployment.
- Provide one-click download for public models and public corpus.
- Do not bake models into default runtime image.
- Optional all-in image can include models for fully offline deployments.
- Prefer one unified server per GPU, not two full servers sharing one GPU.

## Phase 9: Documentation

Update:
- docs/deployment.md
- docs/graph_standard.md
- docs/codex/graph_standard_progress.md
- README.md deployment pointer if appropriate

Documentation must include:
1. quickstart with one-click download
2. offline asset bundle deployment
3. slim image deployment
4. fat asset image deployment
5. all-in image warning
6. required GPU memory assumptions
7. config variables
8. volume mounts
9. smoke tests
10. troubleshooting
11. asset manifest and checksum verification
12. how to rebuild graph artifact if needed
13. how to update model/corpus versions

## Tests and verification

Add tests for:
- asset manifest creation on tiny fixture
- asset verification missing-file errors
- config validation
- Docker command dry-run generation
- deploy script dry-run
- graph artifact required only when graph_augment=true
- default semantic disabled
- default rank_fusion none

Run:
conda run -n mtgraph python -m unittest discover -s tests -v

Run:
conda run -n mtgraph python -m compileall src scripts tests

## Success criteria

Minimum success:
- asset manifest tooling
- download script
- package/verify scripts
- Docker runtime file
- deploy scripts dry-run
- docs
- tests pass

Strong success:
- runtime Docker image builds
- dependency audit passes
- import smoke passes

Excellent success:
- asset/fat image builds
- one-GPU container /health and /search smoke pass

## Stop conditions

Stop and summarize if:
1. Docker daemon unavailable.
2. NVIDIA container runtime unavailable.
3. package changes would be required.
4. asset paths missing.
5. model paths missing.
6. a large asset copy would exceed disk limits.
7. Docker build needs internet unexpectedly.
8. all phases complete.

## Final response requirements

Report:
1. whether cuVS and graph artifacts are packaged
2. asset bundle path
3. whether one-click download script exists
4. Docker image flavors created
5. dependency files
6. whether runtime dependencies are complete
7. whether large assets are excluded from runtime image
8. whether fat image includes cuVS/JSONL/graph
9. whether all-in image includes models, if built
10. deployment commands
11. smoke test status
12. answer to two full servers on one GPU
13. docs updated
14. tests run
15. remaining blockers
