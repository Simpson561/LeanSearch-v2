#!/usr/bin/env bash
set -euo pipefail

repo=/data2/Simpson/lean_graph_search/LeanSearch-v2
artifact="$repo/artifacts/lean_imo_basic10_qwen_tool_eval_pass32_fusionz005_bt32768_none_compact_timeout9112p5_mc7_modelretrydeadline_20260727"
trajectory="$artifact/stages/basic10_pass32/def674a708f753d8a33ddbe98e119a028701b40a792d0eca1190dd83bef2df51/trajectories.jsonl"
python_bin=/data2/Simpson/envs/lean_graph_search/bin/python

while tmux has-session -t lean-imo-basic 2>/dev/null; do
  counts=$(
    "$python_bin" - "$trajectory" <<'PY'
import json
import sys

from leansearchv2.minif2f_eval.artifacts import record_key

path = sys.argv[1]
rows = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
latest = {record_key(row): row for row in rows}
print(
    f"physical_lines={len(rows)} unique_keys={len(latest)} "
    f"infrastructure_errors={sum(row['status'] == 'infrastructure_error' for row in latest.values())} "
    f"successes={sum(bool(row.get('success')) for row in latest.values())} "
    f"timeouts={sum(bool(row.get('timed_out')) for row in latest.values())}"
)
PY
  )
  metrics=$(curl -fsS http://127.0.0.1:18001/metrics 2>/dev/null || true)
  running=$(printf '%s\n' "$metrics" | awk '/^vllm:num_requests_running/{print $2}')
  waiting=$(printf '%s\n' "$metrics" | awk '/^vllm:num_requests_waiting/{print $2}')
  kv=$(printf '%s\n' "$metrics" | awk '/^vllm:kv_cache_usage_perc/{print $2}')
  preemptions=$(printf '%s\n' "$metrics" | awk '/^vllm:num_preemptions_total/{print $2}')
  echo "BASIC10_MONITOR_V2 at=$(date +%F_%T_%Z) $counts running=${running:-na} waiting=${waiting:-na} kv=${kv:-na} preemptions=${preemptions:-na}" >> "$artifact/monitor.log"
  sleep 1800
done
