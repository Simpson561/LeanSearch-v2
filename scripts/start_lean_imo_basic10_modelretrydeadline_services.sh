#!/usr/bin/env bash
set -euo pipefail

repo=/data2/Simpson/lean_graph_search/LeanSearch-v2
artifact="$repo/artifacts/lean_imo_basic10_qwen_tool_eval_pass32_fusionz005_bt32768_none_compact_timeout9112p5_mc7_modelretrydeadline_20260727"
tmp=/data2/Simpson/tmp/lean_imo_basic

mkdir -p "$artifact" "$tmp"
tmux kill-session -t lean-imo-gg 2>/dev/null || true

tmux new-session -d -s minif2f-retrieval \
  "cd '$repo' && exec env CUDA_VISIBLE_DEVICES=6,7 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TMPDIR='$tmp' CONFIG_PATH='$repo/configs/lean_imo_basic_retrieval_runtime.yaml' /data2/Simpson/envs/lean_graph_search/bin/python -m uvicorn leansearchv2.server:app --host 127.0.0.1 --port 18002 >> '$artifact/retrieval_startup.log' 2>&1"

tmux new-session -d -s minif2f-vllm \
  "cd '$repo' && exec env CUDA_VISIBLE_DEVICES=2,3 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TMPDIR='$tmp' /data2/Simpson/envs/lean_graph_search_vllm/bin/vllm serve /data2/Simpson/models/Qwen3.6-27B --host 127.0.0.1 --port 18001 --served-model-name Qwen/Qwen3.6-27B --tensor-parallel-size 2 --model-impl vllm --language-model-only --dtype bfloat16 --gpu-memory-utilization 0.88 --max-model-len 262144 --max-num-seqs 8 --max-num-batched-tokens 32768 --enable-prefix-caching --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3 --generation-config vllm --seed 20260723 >> '$artifact/vllm_startup.log' 2>&1"
