#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
set -euo pipefail

IMAGE="leansearch-graph-allin:latest"
ASSET_IMAGE="leansearch-graph-assets:latest"
MODELS_DIR=""
DRY_RUN=0
I_UNDERSTAND=0
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --image) IMAGE="$2"; shift 2 ;;
    --asset-image) ASSET_IMAGE="$2"; shift 2 ;;
    --models-dir) MODELS_DIR="$2"; shift 2 ;;
    --i-understand-this-bakes-models) I_UNDERSTAND=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

if [[ "$I_UNDERSTAND" != "1" ]]; then
  echo "Refusing all-in build without --i-understand-this-bakes-models" >&2
  exit 2
fi

if [[ -z "$MODELS_DIR" ]]; then
  echo "--models-dir is required (directory containing both Qwen model directories)" >&2
  exit 2
fi
MODELS_DIR="$(realpath -m -- "$MODELS_DIR")"
if [[ "$DRY_RUN" != "1" ]]; then
  [[ -d "$MODELS_DIR/Qwen3-Embedding-8B" ]] || { echo "embedding model missing under $MODELS_DIR" >&2; exit 2; }
  [[ -d "$MODELS_DIR/Qwen3-Reranker-8B" ]] || { echo "reranker model missing under $MODELS_DIR" >&2; exit 2; }
fi

cmd=(docker buildx build --load -t "$IMAGE" -f "${REPO_ROOT}/Dockerfile.allin" --build-arg "ASSET_IMAGE=${ASSET_IMAGE}" --build-context "leansearch_models=${MODELS_DIR}" "$REPO_ROOT")
printf '+ %q ' "${cmd[@]}"
printf '\n'
if [[ "$DRY_RUN" != "1" ]]; then
  command -v docker >/dev/null 2>&1 || { echo "docker not found" >&2; exit 127; }
  docker buildx version >/dev/null 2>&1 || { echo "docker buildx is required" >&2; exit 127; }
  "${cmd[@]}"
fi
