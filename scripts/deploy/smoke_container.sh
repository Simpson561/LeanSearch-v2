#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
set -euo pipefail

URL="http://127.0.0.1:8000"
MODE="graph"
DRY_RUN=0
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "${SCRIPT_DIR}/../.." && pwd)"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --url) URL="$2"; shift 2 ;;
    --mode) MODE="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

case "$MODE" in standard|graph) ;; *) echo "--mode must be standard or graph" >&2; exit 2 ;; esac

smoke_cmd=("${PYTHON_BIN:-python3}" "${REPO_ROOT}/docker/smoke.py" --url "$URL" --mode "$MODE")
printf '+ %q ' "${smoke_cmd[@]}"
printf '\n'
if [[ "$DRY_RUN" != "1" ]]; then
  "${smoke_cmd[@]}"
fi
