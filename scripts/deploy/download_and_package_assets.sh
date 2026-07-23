#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

PYTHON_BIN="${PYTHON_BIN:-python}"
LOCAL_DIR="dist/assets/downloaded"
HF_CACHE_DIR=""
DRY_RUN=0
SKIP_MODELS=0
SKIP_CORPUS=0
VERIFY=0
PACKAGE=0
GRAPH_DIR=""
GRAPH_URL=""
GRAPH_SHA256=""
OUTPUT_ROOT="dist/assets"
BUNDLED_GRAPH_ARCHIVE="release-assets/jixia_merged_graph_dep_only_mathlib-v4.28.0-rc1.tar.zst"
BUNDLED_GRAPH_CHECKSUM="${BUNDLED_GRAPH_ARCHIVE}.sha256"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --local-dir) LOCAL_DIR="$2"; shift 2 ;;
    --hf-cache-dir) HF_CACHE_DIR="$2"; shift 2 ;;
    --graph-dir) GRAPH_DIR="$2"; shift 2 ;;
    --graph-url) GRAPH_URL="$2"; shift 2 ;;
    --graph-sha256) GRAPH_SHA256="$2"; shift 2 ;;
    --output-root) OUTPUT_ROOT="$2"; shift 2 ;;
    --package) PACKAGE=1; shift ;;
    --skip-models) SKIP_MODELS=1; shift ;;
    --skip-corpus) SKIP_CORPUS=1; shift ;;
    --verify) VERIFY=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

if [[ "$PACKAGE" == "1" && "$SKIP_CORPUS" == "1" ]]; then
  echo "--package cannot be used with --skip-corpus" >&2
  exit 2
fi
if [[ "$PACKAGE" == "1" && -n "$GRAPH_DIR" && -n "$GRAPH_URL" ]]; then
  echo "--graph-dir and --graph-url are mutually exclusive" >&2
  exit 2
fi
if [[ "$PACKAGE" == "1" && -z "$GRAPH_DIR" && -z "$GRAPH_URL" ]]; then
  if [[ ! -f "$BUNDLED_GRAPH_ARCHIVE" || ! -f "$BUNDLED_GRAPH_CHECKSUM" ]]; then
    echo "--package requires --graph-dir/--graph-url when the bundled graph release is absent" >&2
    exit 2
  fi
  GRAPH_DIR="${LOCAL_DIR}/graph/jixia_merged_graph_dep_only"
  GRAPH_SHA256="$(awk 'NR == 1 {print $1}' "$BUNDLED_GRAPH_CHECKSUM")"
  verify_graph_cmd=(sha256sum -c "$BUNDLED_GRAPH_CHECKSUM")
  unpack_graph_cmd=(
    bash scripts/assets/unpack_assets.sh
    --archive "$BUNDLED_GRAPH_ARCHIVE"
    --dest-dir "${LOCAL_DIR}/graph"
  )
  if [[ "$DRY_RUN" == "1" ]]; then unpack_graph_cmd+=(--dry-run); fi
  printf '+ %q ' "${verify_graph_cmd[@]}"
  printf '\n'
  printf '+ %q ' "${unpack_graph_cmd[@]}"
  printf '\n'
  if [[ "$DRY_RUN" != "1" ]]; then
    "${verify_graph_cmd[@]}"
    "${unpack_graph_cmd[@]}"
  fi
fi

cmd=("$PYTHON_BIN" scripts/assets/download_public_assets.py --local-dir "$LOCAL_DIR")
if [[ -n "$HF_CACHE_DIR" ]]; then cmd+=(--hf-cache-dir "$HF_CACHE_DIR"); fi
if [[ "$SKIP_MODELS" == "1" ]]; then cmd+=(--skip-models); fi
if [[ "$SKIP_CORPUS" == "1" ]]; then cmd+=(--skip-corpus); fi
if [[ "$VERIFY" == "1" ]]; then cmd+=(--verify); fi
if [[ -n "$GRAPH_URL" ]]; then cmd+=(--graph-url "$GRAPH_URL"); fi
if [[ -n "$GRAPH_URL" && -n "$GRAPH_SHA256" ]]; then cmd+=(--graph-sha256 "$GRAPH_SHA256"); fi
if [[ "$DRY_RUN" == "1" ]]; then cmd+=(--dry-run); fi

printf '+ %q ' "${cmd[@]}"
printf '\n'
"${cmd[@]}"

if [[ "$PACKAGE" == "1" ]]; then
  if [[ -z "$GRAPH_DIR" && -n "$GRAPH_URL" ]]; then
    GRAPH_DIR="${LOCAL_DIR}/graph/jixia_merged_graph_dep_only"
  fi
  package_cmd=(
    bash scripts/assets/package_assets.sh
    --output-root "$OUTPUT_ROOT"
    --cuvs-dir "${LOCAL_DIR}/cuvs/mathlib-v4.28.0-rc1"
    --jsonl "${LOCAL_DIR}/jsonl/mathlib-v4.28.0-rc1/lsv2-mathlib-v4.28.0-rc1.jsonl"
    --graph-dir "$GRAPH_DIR"
  )
  if [[ -n "$GRAPH_URL" ]]; then package_cmd+=(--graph-source-url "$GRAPH_URL"); fi
  if [[ -n "$GRAPH_SHA256" ]]; then package_cmd+=(--graph-archive-sha256 "$GRAPH_SHA256"); fi
  if [[ "$DRY_RUN" == "1" ]]; then package_cmd+=(--dry-run); fi
  printf '+ %q ' "${package_cmd[@]}"
  printf '\n'
  "${package_cmd[@]}"
fi
