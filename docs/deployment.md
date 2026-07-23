<!-- SPDX-License-Identifier: MIT -->
# LeanSearch v2 Docker Deployment

LeanSearch v2 deployment uses one unified FastAPI server per GPU. The same
`/search` endpoint serves standard mode and dep-only graph mode; requests or
configs choose `graph_augment=false` or `graph_augment=true`. Do not run two
full model servers on one GPU by default, because that duplicates the
Qwen3-Embedding-8B model, Qwen3-Reranker-8B model, cuVS resources, and graph
state.

## Image Flavors

| flavor | file | contains | default use |
| --- | --- | --- | --- |
| slim runtime | `Dockerfile.runtime` | code, configs, scripts, Python dependencies | normal deployment with mounted `/models` and `/assets` |
| fat asset image | `Dockerfile.assets` | runtime image plus cuVS, JSONL, dep-only graph under `/opt/leansearch/assets` | offline/batch deployment with mounted models |
| all-in image | `Dockerfile.allin` | fat image plus Qwen model weights under `/models` | explicit fully offline deployment only |

The normal Docker build never downloads models or corpora. Large assets are
excluded from the repository build context by `.dockerignore`. Fat/all-in
builds receive only explicitly named BuildKit contexts (`leansearch_assets`
and `leansearch_models`), so unrelated research artifacts cannot be copied by
accident.

## Hardware Requirement

Use one container and one unified server per physical GPU. An 80 GiB GPU is
recommended for the full Qwen3-Embedding-8B + Qwen3-Reranker-8B stack. A
40/48 GiB GPU may OOM because model weights, the cuVS index, reranking
activations, and CUDA allocator headroom coexist. The deployment defaults use
BF16 embedding weights, rerank microbatches of 8, one request at a time, and a
serialized queue, but these controls do not guarantee that a 40/48 GiB card
fits. Always pass the graph smoke before accepting a deployment.

## Asset Layout

Mounted or bundled assets use this layout:

```text
assets/
  cuvs/mathlib-v4.28.0-rc1/{metadata.pkl,texts.pkl,cuvs_index.bin}
  jsonl/mathlib-v4.28.0-rc1/lsv2-mathlib-v4.28.0-rc1.jsonl
  graph/jixia_merged_graph_dep_only/{nodes.json,edges.json,edge_stats.json,graph_adjacency.npz}
  manifest.json
  SHA256SUMS
```

Models are normally mounted separately:

```text
models/
  Qwen3-Embedding-8B/
  Qwen3-Reranker-8B/
```

## One-Click Asset Tools

Inspect public downloads without downloading:

```bash
scripts/deploy/download_and_package_assets.sh \
  --dry-run \
  --local-dir dist/assets/downloaded
```

The dry run lists:
- `Qwen/Qwen3-Embedding-8B`
- `Qwen/Qwen3-Reranker-8B`
- `FrenzyMath/lsv2-mathlib-v4.28.0-rc1-cuvs`
- `FrenzyMath/lsv2-mathlib-v4.28.0-rc1-jsonl`

For a one-command download and offline bundle build, run:

```bash
scripts/deploy/download_and_package_assets.sh \
  --local-dir dist/assets/downloaded \
  --output-root dist/assets \
  --verify \
  --package
```

This downloads the public Qwen models and official cuVS/JSONL corpus, verifies
and extracts the graph archive committed under `release-assets/`, and creates
the complete offline asset bundle. Use `--graph-dir <dir>` to replace the
bundled graph with a locally rebuilt artifact, or `--graph-url <url>
--graph-sha256 <sha>` to consume a graph from a GitHub Release.

Create a manifest and checksums for an existing bundle:

```bash
python scripts/assets/create_asset_manifest.py \
  --cuvs-dir dist/assets/leansearch_graph_assets_mathlib-v4.28.0-rc1/cuvs/mathlib-v4.28.0-rc1 \
  --jsonl dist/assets/leansearch_graph_assets_mathlib-v4.28.0-rc1/jsonl/mathlib-v4.28.0-rc1/lsv2-mathlib-v4.28.0-rc1.jsonl \
  --graph-dir dist/assets/leansearch_graph_assets_mathlib-v4.28.0-rc1/graph/jixia_merged_graph_dep_only \
  --bundle-root dist/assets/leansearch_graph_assets_mathlib-v4.28.0-rc1 \
  --output-dir dist/assets/leansearch_graph_assets_mathlib-v4.28.0-rc1
```

Verify a bundle:

```bash
python scripts/assets/verify_assets.py \
  --asset-root dist/assets/leansearch_graph_assets_mathlib-v4.28.0-rc1 \
  --manifest dist/assets/leansearch_graph_assets_mathlib-v4.28.0-rc1/manifest.json
```

Package local assets into a tarball:

```bash
scripts/assets/package_assets.sh \
  --cuvs-dir data/cuvs/mathlib-v4.28.0-rc1 \
  --jsonl data/jsonl/mathlib-v4.28.0-rc1/lsv2-mathlib-v4.28.0-rc1.jsonl \
  --graph-dir artifacts/graph_standard_real/jixia_merged_graph_dep_only
```

This writes `dist/assets/leansearch_graph_assets_mathlib-v4.28.0-rc1` and a
`.tar.zst` archive when `zstd` is available, otherwise `.tar.gz`.

## Build

Slim runtime:

```bash
scripts/deploy/build_runtime_image.sh --image leansearch-graph-runtime:latest
```

Fat asset image:

```bash
scripts/deploy/build_asset_image.sh \
  --runtime-image leansearch-graph-runtime:latest \
  --assets-dir /srv/leansearch/assets \
  --image leansearch-graph-assets:latest
```

All-in image, explicit warning flag required:

```bash
scripts/deploy/build_allin_image.sh \
  --asset-image leansearch-graph-assets:latest \
  --models-dir /srv/leansearch/models \
  --image leansearch-graph-allin:latest \
  --i-understand-this-bakes-models
```

Use `--dry-run` on any deploy script to print commands without running Docker.

## Run

Slim image with mounted assets:

```bash
scripts/deploy/run_graph_container.sh \
  --gpu 0 \
  --port 8000 \
  --assets-dir /srv/leansearch/assets \
  --models-dir /srv/leansearch/models \
  --image leansearch-graph-runtime:latest
```

Fat asset image with mounted models:

```bash
scripts/deploy/run_graph_container.sh \
  --gpu 0 \
  --port 8000 \
  --assets-in-image \
  --models-dir /srv/leansearch/models \
  --image leansearch-graph-assets:latest
```

All-in image:

```bash
scripts/deploy/run_graph_container.sh \
  --gpu 0 \
  --port 8000 \
  --all-in-image \
  --image leansearch-graph-allin:latest
```

Standard mode container:

```bash
scripts/deploy/run_standard_container.sh \
  --gpu 0 \
  --port 8000 \
  --assets-dir /srv/leansearch/assets \
  --models-dir /srv/leansearch/models \
  --image leansearch-graph-runtime:latest
```

Inside the container, the one exposed physical GPU appears as `cuda:0`.
Deployment configs set `device_policy: single_gpu`, so the embedding model and
reranker load once on that visible device.

`run_graph_container.sh` selects a config with `graph.graph_augment=true`.
Therefore a minimal `/search` body actually runs graph augmentation. An
explicit request field remains authoritative, so the same unified server can
serve a standard request with `"graph_augment": false`. The standard launch
script selects `deploy.standard.yaml` and requires mounted assets; fat/all-in
graph containers serve standard requests through the explicit request flag.

To use Compose with mounted assets, define portable host paths explicitly:

```bash
export LEANSEARCH_MODELS_DIR=/srv/leansearch/models
export LEANSEARCH_ASSETS_DIR=/srv/leansearch/assets
export LEANSEARCH_GPU=0
export LEANSEARCH_PORT=8000
docker compose -f docker-compose.runtime.yml up -d --build
```

For a fat asset image, `docker-compose.graph.yml` uses
`LEANSEARCH_ASSETS_DIR` as a named build context and mounts only the models.
Neither Compose file contains a developer-specific host path.

## Configs

| config | purpose |
| --- | --- |
| `configs/deploy.standard.yaml` | mounted assets, graph off |
| `configs/deploy.graph.yaml` | mounted assets, dep-only graph on, `rank_fusion=none` |
| `configs/deploy.graph_fusion_candidate.yaml` | mounted assets, experimental `qwen_ppr_zscore`, not default |
| `configs/deploy.mounted_assets.yaml` | mounted `/assets` + `/models`, graph on |
| `configs/deploy.assets_in_image.yaml` | `/opt/leansearch/assets` + mounted or baked `/models`, graph on |

Validate config without starting a server:

```bash
python -m leansearchv2.deploy validate-config \
  --config configs/deploy.graph.yaml \
  --no-require-existing-paths
```

Container startup performs strict validation and requires mounted paths to
exist before model loading begins.

## Smoke Tests

Health and search smoke:

```bash
scripts/deploy/smoke_container.sh --url http://127.0.0.1:8000 --mode graph
```

The graph smoke intentionally omits `graph_augment` from the request and then
requires graph metadata in the response. This verifies that graph mode is the
real container default rather than a smoke-only request override. Use
`--mode standard` for a standard container.

Stop a named container:

```bash
scripts/deploy/stop_container.sh --name leansearch-graph
```

## Runtime Defaults

Recommended graph mode:

```text
candidate_top_k_before_rerank = 50
graph artifact = jixia_merged_graph_dep_only
graph_expand_m = 200
final_top_k = 100
semantic kNN = disabled
rank_fusion = none
```

`Qwen_plus_PPR_zscore_0.005` is available only as an experimental config or
request-level option. It is disabled by default because the fixed-budget
bootstrap nDCG confidence intervals crossed zero.

## Troubleshooting

- Docker missing: install Docker and NVIDIA Container Toolkit, then rerun the
  build script.
- NVIDIA runtime missing: verify `docker run --gpus all nvidia/cuda:... nvidia-smi`.
- Model path missing: mount a directory containing `Qwen3-Embedding-8B` and
  `Qwen3-Reranker-8B` at `/models`.
- cuVS path missing: verify `metadata.pkl`, `texts.pkl`, and `cuvs_index.bin`.
- Graph path missing: verify `nodes.json`, `edges.json`, `edge_stats.json`, and
  `graph_adjacency.npz`.
- OOM: 80 GiB is recommended. On 40/48 GiB cards, try
  `--max-rerank-batch-size 1`, keep concurrency at one, and never run duplicate
  full servers. If the graph smoke still OOMs, the card is unsupported for
  this unquantized full-model deployment.
- Docker daemon unavailable or inaccessible: all build/run scripts support
  `--dry-run`; run the unit tests and shell/static validation, then perform the
  actual build and GPU smoke on the deployment host before claiming success.

## Updating Assets

To update model or corpus versions, download into a new asset directory, verify
checksums, update the deployment config paths, and record the new manifest.
Only rebuild the graph artifact when the underlying corpus/reference metadata
changes; do not rerun Jixia as part of normal Docker packaging.

## License and software inventory

The source distribution is multi-license; see `LICENSE_SCOPE.md`. Asset
bundles include repository notices plus upstream repository cards/license
files discovered beside downloaded models and corpora. The graph release also
contains its own artifact notice, Apache-2.0 text, and provenance record.

The runtime image generates an informational inventory at
`/app/THIRD_PARTY_PYTHON_PACKAGES.{json,md}`. To regenerate it manually:

```bash
python scripts/deploy/generate_license_inventory.py \
  --json-output THIRD_PARTY_PYTHON_PACKAGES.json \
  --markdown-output THIRD_PARTY_PYTHON_PACKAGES.md
```

Also preserve the base-image and operating-system notices described in
`docker/BASE_IMAGE_NOTICES.md`. An inventory is not a substitute for reviewing
and retaining each upstream license before redistributing a built image.

## Audit Artifacts

The offline deployment audit writes:

```text
artifacts/docker_offline_asset_bundle/summary.json
artifacts/docker_offline_asset_bundle/packaging_audit.json
artifacts/docker_offline_asset_bundle/asset_layout.json
artifacts/docker_offline_asset_bundle/asset_tooling_report.json
artifacts/docker_offline_asset_bundle/dependency_audit.json
artifacts/docker_offline_asset_bundle/docker_file_report.json
artifacts/docker_offline_asset_bundle/config_report.json
artifacts/docker_offline_asset_bundle/deploy_scripts_report.json
artifacts/docker_offline_asset_bundle/docker_build_report.json
artifacts/docker_offline_asset_bundle/container_smoke_report.json
artifacts/docker_offline_asset_bundle/deployment_design_answer.md
```
