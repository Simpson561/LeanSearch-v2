#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
set -euo pipefail

GPU="0"
PORT="8000"
ASSETS_DIR=""
MODELS_DIR=""
IMAGE="leansearch-graph-runtime:latest"
DRY_RUN=0
ASSETS_IN_IMAGE=0
ALL_IN_IMAGE=0
MODE="graph"
NAME="leansearch-graph"
DETACH=1
MAX_RERANK_BATCH_SIZE="8"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpu) GPU="$2"; shift 2 ;;
    --port) PORT="$2"; shift 2 ;;
    --assets-dir) ASSETS_DIR="$2"; shift 2 ;;
    --models-dir) MODELS_DIR="$2"; shift 2 ;;
    --image) IMAGE="$2"; shift 2 ;;
    --mode) MODE="$2"; shift 2 ;;
    --name) NAME="$2"; shift 2 ;;
    --max-rerank-batch-size) MAX_RERANK_BATCH_SIZE="$2"; shift 2 ;;
    --foreground) DETACH=0; shift ;;
    --assets-in-image) ASSETS_IN_IMAGE=1; shift ;;
    --all-in-image) ASSETS_IN_IMAGE=1; ALL_IN_IMAGE=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

case "$MODE" in
  standard|graph|graph-fusion) ;;
  *) echo "--mode must be standard, graph, or graph-fusion" >&2; exit 2 ;;
esac
if [[ "$MODE" == "standard" && "$ASSETS_IN_IMAGE" == "1" ]]; then
  echo "standard-default launch requires the runtime image with --assets-dir; use the graph unified server and send graph_augment=false for fat/all-in images" >&2
  exit 2
fi
if [[ "$MODE" == "graph-fusion" && "$ASSETS_IN_IMAGE" == "1" ]]; then
  echo "graph-fusion launch requires the runtime image with --assets-dir" >&2
  exit 2
fi
[[ "$PORT" =~ ^[0-9]+$ ]] || { echo "--port must be numeric" >&2; exit 2; }
[[ "$MAX_RERANK_BATCH_SIZE" =~ ^[1-9][0-9]*$ ]] || { echo "--max-rerank-batch-size must be positive" >&2; exit 2; }

if [[ "$ALL_IN_IMAGE" != "1" && -z "$MODELS_DIR" ]]; then
  echo "--models-dir is required unless --all-in-image is used" >&2
  exit 2
fi
if [[ "$ASSETS_IN_IMAGE" != "1" && -z "$ASSETS_DIR" ]]; then
  echo "--assets-dir is required unless --assets-in-image/--all-in-image is used" >&2
  exit 2
fi

if [[ -n "$MODELS_DIR" ]]; then MODELS_DIR="$(realpath -m -- "$MODELS_DIR")"; fi
if [[ -n "$ASSETS_DIR" ]]; then ASSETS_DIR="$(realpath -m -- "$ASSETS_DIR")"; fi
if [[ "$DRY_RUN" != "1" ]]; then
  if [[ "$ALL_IN_IMAGE" != "1" ]]; then
    [[ -d "$MODELS_DIR/Qwen3-Embedding-8B" ]] || { echo "embedding model missing under $MODELS_DIR" >&2; exit 2; }
    [[ -d "$MODELS_DIR/Qwen3-Reranker-8B" ]] || { echo "reranker model missing under $MODELS_DIR" >&2; exit 2; }
  fi
  if [[ "$ASSETS_IN_IMAGE" != "1" ]]; then
    [[ -d "$ASSETS_DIR/cuvs" && -d "$ASSETS_DIR/graph" ]] || { echo "asset bundle missing cuvs/ or graph/: $ASSETS_DIR" >&2; exit 2; }
  fi
fi

if [[ "$ASSETS_IN_IMAGE" == "1" ]]; then
  CONFIG_PATH="/app/configs/deploy.assets_in_image.yaml"
else
  CONFIG_PATH="/app/configs/deploy.mounted_assets.yaml"
fi
if [[ "$MODE" == "standard" ]]; then
  CONFIG_PATH="/app/configs/deploy.standard.yaml"
elif [[ "$MODE" == "graph-fusion" ]]; then
  CONFIG_PATH="/app/configs/deploy.graph_fusion_candidate.yaml"
fi

cmd=(docker run --rm --name "$NAME" --gpus "device=${GPU}" -p "${PORT}:8000")
if [[ "$DETACH" == "1" ]]; then cmd+=(-d); fi
cmd+=(
  -e "CONFIG_PATH=${CONFIG_PATH}"
  -e NUM_GPUS=1
  -e DEVICE_POLICY=single_gpu
  -e EMBEDDING_DTYPE=bfloat16
  -e "MAX_RERANK_BATCH_SIZE=${MAX_RERANK_BATCH_SIZE}"
  -e MAX_CONCURRENT_REQUESTS=1
  -e REQUEST_QUEUE_ENABLED=true
  -e RERANKER_REQUIRED=true
)
if [[ "$ALL_IN_IMAGE" != "1" ]]; then cmd+=(-v "${MODELS_DIR}:/models:ro"); fi
if [[ "$ASSETS_IN_IMAGE" != "1" ]]; then cmd+=(-v "${ASSETS_DIR}:/assets:ro"); fi
cmd+=("$IMAGE")

printf '+ %q ' "${cmd[@]}"
printf '\n'
if [[ "$DRY_RUN" != "1" ]]; then
  command -v docker >/dev/null 2>&1 || { echo "docker not found" >&2; exit 127; }
  "${cmd[@]}"
fi
