#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
set -euo pipefail

IMAGE="leansearch-graph-assets:latest"
RUNTIME_IMAGE="leansearch-graph-runtime:latest"
ASSETS_DIR=""
DRY_RUN=0
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --image) IMAGE="$2"; shift 2 ;;
    --runtime-image) RUNTIME_IMAGE="$2"; shift 2 ;;
    --assets-dir) ASSETS_DIR="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

if [[ -z "$ASSETS_DIR" ]]; then
  echo "--assets-dir is required (canonical bundle containing cuvs/, jsonl/, graph/)" >&2
  exit 2
fi
ASSETS_DIR="$(realpath -m -- "$ASSETS_DIR")"
if [[ "$DRY_RUN" != "1" ]]; then
  [[ -d "$ASSETS_DIR" ]] || { echo "asset directory not found: $ASSETS_DIR" >&2; exit 2; }
fi

cmd=(docker buildx build --load -t "$IMAGE" -f "${REPO_ROOT}/Dockerfile.assets" --build-arg "RUNTIME_IMAGE=${RUNTIME_IMAGE}" --build-context "leansearch_assets=${ASSETS_DIR}" "$REPO_ROOT")
printf '+ %q ' "${cmd[@]}"
printf '\n'
if [[ "$DRY_RUN" != "1" ]]; then
  command -v docker >/dev/null 2>&1 || { echo "docker not found" >&2; exit 127; }
  docker buildx version >/dev/null 2>&1 || { echo "docker buildx is required" >&2; exit 127; }
  "${cmd[@]}"
fi
