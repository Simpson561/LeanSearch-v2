#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python}"
VERSION="mathlib-v4.28.0-rc1"
OUTPUT_ROOT="dist/assets"
CUVS_DIR=""
JSONL_PATH=""
GRAPH_DIR=""
MODELS_DIR=""
INCLUDE_MODELS=0
DRY_RUN=0
GRAPH_SOURCE_URL=""
GRAPH_LICENSE="Generated data; preserve Mathlib and Jixia Apache-2.0 attribution"
GRAPH_ARCHIVE_SHA256=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --version) VERSION="$2"; shift 2 ;;
    --output-root) OUTPUT_ROOT="$2"; shift 2 ;;
    --cuvs-dir) CUVS_DIR="$2"; shift 2 ;;
    --jsonl) JSONL_PATH="$2"; shift 2 ;;
    --graph-dir) GRAPH_DIR="$2"; shift 2 ;;
    --graph-source-url) GRAPH_SOURCE_URL="$2"; shift 2 ;;
    --graph-license) GRAPH_LICENSE="$2"; shift 2 ;;
    --graph-archive-sha256) GRAPH_ARCHIVE_SHA256="$2"; shift 2 ;;
    --models-dir) MODELS_DIR="$2"; shift 2 ;;
    --include-models) INCLUDE_MODELS=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

if [[ -z "$CUVS_DIR" || -z "$JSONL_PATH" || -z "$GRAPH_DIR" ]]; then
  echo "--cuvs-dir, --jsonl, and --graph-dir are required" >&2
  exit 2
fi

BUNDLE_DIR="${OUTPUT_ROOT}/leansearch_graph_assets_${VERSION}"
ARCHIVE_BASE="${OUTPUT_ROOT}/leansearch_graph_assets_${VERSION}"

copy_cmds=(
  "mkdir -p '${BUNDLE_DIR}/cuvs/${VERSION}' '${BUNDLE_DIR}/jsonl/${VERSION}' '${BUNDLE_DIR}/graph/jixia_merged_graph_dep_only' '${BUNDLE_DIR}/legal/project'"
  "cp -a '${CUVS_DIR}/.' '${BUNDLE_DIR}/cuvs/${VERSION}/'"
  "cp -a '${JSONL_PATH}' '${BUNDLE_DIR}/jsonl/${VERSION}/lsv2-${VERSION}.jsonl'"
  "cp -a '${GRAPH_DIR}/.' '${BUNDLE_DIR}/graph/jixia_merged_graph_dep_only/'"
  "cp -a LICENSE LICENSE-MIT LICENSE_SCOPE.md NOTICE THIRD_PARTY_NOTICES.md '${BUNDLE_DIR}/legal/project/'"
)

if [[ "$INCLUDE_MODELS" == "1" ]]; then
  if [[ -z "$MODELS_DIR" ]]; then
    echo "--include-models requires --models-dir" >&2
    exit 2
  fi
  copy_cmds+=(
    "mkdir -p '${BUNDLE_DIR}/models'"
    "cp -a '${MODELS_DIR}/Qwen3-Embedding-8B' '${BUNDLE_DIR}/models/'"
    "cp -a '${MODELS_DIR}/Qwen3-Reranker-8B' '${BUNDLE_DIR}/models/'"
  )
fi

for cmd in "${copy_cmds[@]}"; do
  echo "+ ${cmd}"
  if [[ "$DRY_RUN" != "1" ]]; then
    eval "$cmd"
  fi
done

metadata_cmds=(
  "$PYTHON_BIN scripts/assets/copy_upstream_metadata.py --source '${CUVS_DIR}' --destination '${BUNDLE_DIR}/legal/upstream/cuvs'"
  "$PYTHON_BIN scripts/assets/copy_upstream_metadata.py --source '$(dirname -- "${JSONL_PATH}")' --destination '${BUNDLE_DIR}/legal/upstream/jsonl'"
)
if [[ "$INCLUDE_MODELS" == "1" ]]; then
  metadata_cmds+=(
    "$PYTHON_BIN scripts/assets/copy_upstream_metadata.py --source '${MODELS_DIR}/Qwen3-Embedding-8B' --destination '${BUNDLE_DIR}/legal/upstream/Qwen3-Embedding-8B'"
    "$PYTHON_BIN scripts/assets/copy_upstream_metadata.py --source '${MODELS_DIR}/Qwen3-Reranker-8B' --destination '${BUNDLE_DIR}/legal/upstream/Qwen3-Reranker-8B'"
  )
fi
for cmd in "${metadata_cmds[@]}"; do
  echo "+ ${cmd}"
  if [[ "$DRY_RUN" != "1" ]]; then
    eval "$cmd"
  fi
done

manifest_cmd=(
  "$PYTHON_BIN" scripts/assets/create_asset_manifest.py
  --cuvs-dir "${BUNDLE_DIR}/cuvs/${VERSION}"
  --jsonl "${BUNDLE_DIR}/jsonl/${VERSION}/lsv2-${VERSION}.jsonl"
  --graph-dir "${BUNDLE_DIR}/graph/jixia_merged_graph_dep_only"
  --bundle-root "${BUNDLE_DIR}"
  --output-dir "${BUNDLE_DIR}"
  --version "${VERSION}"
  --graph-license "${GRAPH_LICENSE}"
)
if [[ -n "$GRAPH_SOURCE_URL" ]]; then
  manifest_cmd+=(--graph-source-url "$GRAPH_SOURCE_URL")
fi
if [[ -n "$GRAPH_ARCHIVE_SHA256" ]]; then
  manifest_cmd+=(--graph-archive-sha256 "$GRAPH_ARCHIVE_SHA256")
fi
if [[ "$INCLUDE_MODELS" == "1" ]]; then
  manifest_cmd+=(--model-dir "${BUNDLE_DIR}/models/Qwen3-Embedding-8B" --model-dir "${BUNDLE_DIR}/models/Qwen3-Reranker-8B")
fi
printf '+ %q ' "${manifest_cmd[@]}"
printf '\n'
if [[ "$DRY_RUN" != "1" ]]; then
  "${manifest_cmd[@]}"
  verify_cmd=(
    "$PYTHON_BIN" scripts/assets/verify_assets.py
    --asset-root "$BUNDLE_DIR"
    --manifest "$BUNDLE_DIR/manifest.json"
  )
  printf '+ %q ' "${verify_cmd[@]}"
  printf '\n'
  "${verify_cmd[@]}"
  if command -v zstd >/dev/null 2>&1; then
    tar -C "${OUTPUT_ROOT}" -I zstd -cf "${ARCHIVE_BASE}.tar.zst" "leansearch_graph_assets_${VERSION}"
    echo "${ARCHIVE_BASE}.tar.zst"
  else
    tar -C "${OUTPUT_ROOT}" -czf "${ARCHIVE_BASE}.tar.gz" "leansearch_graph_assets_${VERSION}"
    echo "${ARCHIVE_BASE}.tar.gz"
  fi
else
  printf '+ %q ' "$PYTHON_BIN" scripts/assets/verify_assets.py --asset-root "$BUNDLE_DIR" --manifest "$BUNDLE_DIR/manifest.json"
  printf '\n'
  echo "DRY_RUN: archive would be written to ${ARCHIVE_BASE}.tar.zst or ${ARCHIVE_BASE}.tar.gz"
fi
