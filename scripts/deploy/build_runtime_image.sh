#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
set -euo pipefail

IMAGE="leansearch-graph-runtime:latest"
DRY_RUN=0
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"
CONTEXT="${REPO_ROOT}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --image) IMAGE="$2"; shift 2 ;;
    --context) CONTEXT="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

cmd=(docker buildx build --load -t "$IMAGE" -f "${REPO_ROOT}/Dockerfile.runtime" "$CONTEXT")
printf '+ %q ' "${cmd[@]}"
printf '\n'
if [[ "$DRY_RUN" != "1" ]]; then
  command -v docker >/dev/null 2>&1 || { echo "docker not found" >&2; exit 127; }
  docker buildx version >/dev/null 2>&1 || { echo "docker buildx is required" >&2; exit 127; }
  "${cmd[@]}"
fi
