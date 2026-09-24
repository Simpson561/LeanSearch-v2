#!/usr/bin/env bash
set -euo pipefail

repo=/data2/Simpson/lean_graph_search/LeanSearch-v2
python=/data2/Simpson/envs/lean_graph_search/bin/python
driver="$repo/scripts/reproduce_lean_imo_basic_qwen_tool_eval.py"
dataset="$repo/data/lean_imo_bench/superhuman-96fa-basic-solutions-25"
artifacts="${LEAN_IMO_ARTIFACT_ROOT:-$repo/artifacts/lean_imo_basic_qwen_tool_eval_pass128_fusionz005_bt32768_20260725}"
pilot_protocol="${LEAN_IMO_PILOT_PROTOCOL:-$repo/configs/lean_imo_basic_qwen_tool_eval_timeout_pilot.yaml}"
frozen="$artifacts/frozen_test_config.json"
log="$artifacts/pipeline.log"

restore_gg() {
  status=$?
  trap - EXIT INT TERM
  tmux kill-session -t minif2f-vllm 2>/dev/null || true
  tmux kill-session -t minif2f-retrieval 2>/dev/null || true
  for _ in $(seq 1 60); do
    if ! ss -ltn '( sport = :18001 or sport = :18002 )' | grep -q LISTEN; then
      break
    fi
    sleep 1
  done
  tmux kill-session -t lean-imo-gg 2>/dev/null || true
  tmux new-session -d -s lean-imo-gg \
    "cd /data2/Simpson/GrabGPU && exec ./gg 70 168 2,3,6,7 0.5"
  exit "$status"
}
trap restore_gg EXIT INT TERM

mkdir -p "$artifacts"
mkdir -p /data2/Simpson/tmp/lean_imo_basic
cd "$repo"
export PYTHONUNBUFFERED=1
export TMPDIR=/data2/Simpson/tmp/lean_imo_basic

"$python" "$driver" run-pilot \
  --dataset-root "$dataset" \
  --artifact-root "$artifacts" \
  --protocol "$pilot_protocol" 2>&1 | tee -a "$log"

"$python" "$driver" decide-timeout \
  --dataset-root "$dataset" \
  --artifact-root "$artifacts" \
  --pilot-protocol "$pilot_protocol" 2>&1 | tee -a "$log"

"$python" "$driver" freeze \
  --dataset-root "$dataset" \
  --artifact-root "$artifacts" \
  --protocol "$artifacts/selected_protocol.json" 2>&1 | tee -a "$log"

"$python" "$driver" run-full \
  --dataset-root "$dataset" \
  --artifact-root "$artifacts" \
  --frozen-config "$frozen" 2>&1 | tee -a "$log"

"$python" "$driver" finalize \
  --dataset-root "$dataset" \
  --artifact-root "$artifacts" \
  --frozen-config "$frozen" 2>&1 | tee -a "$log"
