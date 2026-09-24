#!/usr/bin/env bash
# Run one unified local standard/graph retrieval service on physical GPUs 2,3.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
RETRIEVAL_ENV="${RETRIEVAL_ENV:-/home/simpson561/.conda/envs/lean_graph_search}"

if [[ ! -x "${RETRIEVAL_ENV}/bin/python" ]]; then
  echo "retrieval environment is missing: ${RETRIEVAL_ENV}" >&2
  exit 2
fi

export CUDA_VISIBLE_DEVICES="${RETRIEVAL_GPUS:-2,3}"
export CONFIG_PATH="${CONFIG_PATH:-${REPO_DIR}/configs/minif2f.retrieval.local.yaml}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export PYTHONPATH="${REPO_DIR}/src${PYTHONPATH:+:${PYTHONPATH}}"
export HOST="${HOST:-127.0.0.1}"
export PORT="${PORT:-18002}"

cd "${REPO_DIR}"
exec "${RETRIEVAL_ENV}/bin/python" -m uvicorn leansearchv2.server:app \
  --host "${HOST}" --port "${PORT}"
