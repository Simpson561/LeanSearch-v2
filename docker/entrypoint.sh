#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
set -euo pipefail

export HOST="${HOST:-0.0.0.0}"
export PORT="${PORT:-8000}"
export CONFIG_PATH="${CONFIG_PATH:-/app/configs/deploy.graph.yaml}"
export NUM_GPUS="${NUM_GPUS:-1}"
export DEVICE_POLICY="${DEVICE_POLICY:-single_gpu}"

echo "LeanSearch v2 deployment startup"
echo "  CONFIG_PATH=${CONFIG_PATH}"
echo "  HOST=${HOST}"
echo "  PORT=${PORT}"
echo "  NUM_GPUS=${NUM_GPUS}"
echo "  DEVICE_POLICY=${DEVICE_POLICY}"

python3 -m leansearchv2.deploy validate-config --config "${CONFIG_PATH}"

exec python3 -m uvicorn leansearchv2.server:app --host "${HOST}" --port "${PORT}"
