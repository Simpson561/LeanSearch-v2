#!/usr/bin/env bash
set -euo pipefail

# Phase-aware recovery driver for the frozen Basic10 pass@32 run.  In
# particular, do not rerun the migration after run-full has appended records to
# the target store: migrate_lean_imo_none_resume.py intentionally rejects those
# records as extras relative to its 425-row seed set.

repo=/data2/Simpson/lean_graph_search/LeanSearch-v2
python=/data2/Simpson/envs/lean_graph_search/bin/python
dataset="$repo/data/lean_imo_bench/superhuman-96fa-basic-solutions-25"
source_artifacts="$repo/artifacts/lean_imo_basic_qwen_tool_eval_pass128_fusionz005_bt32768_16k_compact_timeoutconfirm9112p5_20260726"
artifacts="$repo/artifacts/lean_imo_basic10_qwen_tool_eval_pass32_fusionz005_bt32768_none_compact_timeout9112p5_mc7_modelretrydeadline_20260727"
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

if pgrep -af '[r]un_lean_imo_basic10_pass32_none_modelretrydeadline_pipeline.sh' >/dev/null; then
  echo "The original Basic10 pipeline is still active; refusing a concurrent resume." >&2
  exit 1
fi
if pgrep -af '[r]eproduce_lean_imo_basic_qwen_tool_eval.py run-full' \
  | grep -Fq -- "--artifact-root $artifacts"; then
  echo "A run-full process for this Basic10 artifact is already active; refusing a concurrent resume." >&2
  exit 1
fi
trap restore_gg EXIT INT TERM

mkdir -p "$artifacts" /data2/Simpson/tmp/lean_imo_basic
cd "$repo"
export PYTHONUNBUFFERED=1
export TMPDIR=/data2/Simpson/tmp/lean_imo_basic

if ! curl -fsS http://127.0.0.1:18001/v1/models >/dev/null 2>&1 \
  || ! curl -fsS http://127.0.0.1:18002/health >/dev/null 2>&1; then
  tmux kill-session -t minif2f-vllm 2>/dev/null || true
  tmux kill-session -t minif2f-retrieval 2>/dev/null || true
  scripts/start_lean_imo_basic10_modelretrydeadline_services.sh
fi

for _ in $(seq 1 180); do
  if curl -fsS http://127.0.0.1:18001/v1/models >/dev/null 2>&1 \
    && curl -fsS http://127.0.0.1:18002/health >/dev/null 2>&1; then
    break
  fi
  sleep 10
done
curl -fsS http://127.0.0.1:18001/v1/models >/dev/null
curl -fsS http://127.0.0.1:18002/health >/dev/null

# A completed migration report proves that the 174 replays were merged with
# the 251 reusable records.  Once it exists, resume only run-full; rerunning the
# migration after run-full has made progress is deliberately unsafe.
if [ ! -f "$artifacts/migration_report.json" ]; then
  "$python" scripts/migrate_lean_imo_none_resume.py \
    --dataset-root "$dataset" \
    --source-artifact-root "$source_artifacts" \
    --target-artifact-root "$artifacts" \
    --target-frozen-config "$frozen" \
    --max-concurrency 7 2>&1 | tee -a "$log"
fi

"$python" scripts/reproduce_lean_imo_basic_qwen_tool_eval.py run-full \
  --dataset-root "$dataset" \
  --artifact-root "$artifacts" \
  --frozen-config "$frozen" 2>&1 | tee -a "$log"

"$python" scripts/finalize_lean_imo_basic10_qwen_tool_eval.py \
  --dataset-root "$dataset" \
  --artifact-root "$artifacts" \
  --frozen-config "$frozen" 2>&1 | tee -a "$log"
