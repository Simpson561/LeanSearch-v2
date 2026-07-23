#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
set -euo pipefail

NAME="leansearch-graph"
DRY_RUN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --name) NAME="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

cmd=(docker stop "$NAME")
printf '+ %q ' "${cmd[@]}"
printf '\n'
if [[ "$DRY_RUN" != "1" ]]; then
  command -v docker >/dev/null 2>&1 || { echo "docker not found" >&2; exit 127; }
  "${cmd[@]}"
fi
