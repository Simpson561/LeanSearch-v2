#!/usr/bin/env bash
set -euo pipefail

repo=/data2/Simpson/lean_graph_search/LeanSearch-v2
python=/data2/Simpson/envs/lean_graph_search/bin/python
dataset="$repo/data/lean_imo_bench/superhuman-96fa-basic-solutions-25"
source_artifacts="$repo/artifacts/lean_imo_basic_qwen_tool_eval_pass128_fusionz005_bt32768_16k_compact_timeoutconfirm9112p5_20260726"
artifacts="$repo/artifacts/lean_imo_basic10_qwen_tool_eval_pass32_fusionz005_bt32768_none_compact_timeout9112p5_mc7_lateexceptiondeadline_20260727"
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

mkdir -p "$artifacts" /data2/Simpson/tmp/lean_imo_basic
cd "$repo"
export PYTHONUNBUFFERED=1
export TMPDIR=/data2/Simpson/tmp/lean_imo_basic

"$python" scripts/migrate_lean_imo_none_resume.py \
  --dataset-root "$dataset" \
  --source-artifact-root "$source_artifacts" \
  --target-artifact-root "$artifacts" \
  --target-frozen-config "$frozen" \
  --max-concurrency 7 2>&1 | tee -a "$log"

"$python" scripts/reproduce_lean_imo_basic_qwen_tool_eval.py run-full \
  --dataset-root "$dataset" \
  --artifact-root "$artifacts" \
  --frozen-config "$frozen" 2>&1 | tee -a "$log"

"$python" scripts/finalize_lean_imo_basic10_qwen_tool_eval.py \
  --dataset-root "$dataset" \
  --artifact-root "$artifacts" \
  --frozen-config "$frozen" 2>&1 | tee -a "$log"
