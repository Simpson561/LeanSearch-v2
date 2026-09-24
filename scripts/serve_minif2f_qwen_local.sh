#!/usr/bin/env bash
# Run Qwen3.6-27B with native tool calls on physical GPUs 0,1.
set -euo pipefail

VLLM_ENV="${VLLM_ENV:-/home/simpson561/.conda/envs/lean_graph_search_vllm}"
MODEL_PATH="${QWEN_MODEL_PATH:-/data2/Simpson/models/Qwen3.6-27B}"

if [[ ! -x "${VLLM_ENV}/bin/vllm" ]]; then
  echo "vLLM environment is missing: ${VLLM_ENV}" >&2
  exit 2
fi
if [[ ! -d "${MODEL_PATH}" ]]; then
  echo "Qwen model directory is missing: ${MODEL_PATH}" >&2
  exit 2
fi

export CUDA_VISIBLE_DEVICES="${QWEN_GPUS:-0,1}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"

exec "${VLLM_ENV}/bin/vllm" serve "${MODEL_PATH}" \
  --host "${HOST:-127.0.0.1}" \
  --port "${PORT:-18001}" \
  --served-model-name "${SERVED_MODEL_NAME:-Qwen/Qwen3.6-27B}" \
  --tensor-parallel-size 2 \
  --model-impl vllm \
  --language-model-only \
  --dtype bfloat16 \
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION:-0.85}" \
  --max-model-len "${MAX_MODEL_LEN:-16384}" \
  --max-num-seqs "${MAX_NUM_SEQS:-8}" \
  --max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS:-8192}" \
  --enable-prefix-caching \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder \
  --reasoning-parser qwen3 \
  --generation-config vllm \
  --seed "${MODEL_SEED:-20260722}"
