#!/usr/bin/env bash
set -euo pipefail

repo=/data2/Simpson/lean_graph_search/LeanSearch-v2
runtime="$repo/artifacts/runtime_dual_benchmark_failure_memory_paper_raw_32_8_20260828"
drain_file="$runtime/drain.requested"
old_runner=${1:?old runner PID is required}
old_launcher=${2:?old launcher PID is required}
proxy_pid=${3:?retriever load-balancer PID is required}

touch "$drain_file"
echo "PARALLELISM8_DRAIN_REQUESTED runner=$old_runner launcher=$old_launcher"

while kill -0 "$old_runner" 2>/dev/null; do
  sleep 30
done
while kill -0 "$old_launcher" 2>/dev/null; do
  sleep 5
done

if ! kill -0 "$proxy_pid" 2>/dev/null; then
  echo "PARALLELISM8_ABORT retriever_load_balancer_not_alive" >&2
  exit 1
fi

stamp=$(date '+%Y%m%dT%H%M%S%Z')
if [[ -f "$drain_file" ]]; then
  mv "$drain_file" "$runtime/drain.applied_parallelism8_$stamp"
fi

cd "$repo"
bash scripts/run_dual_benchmark_failure_memory_paper_raw_32_8_20260828.sh &
new_launcher=$!
echo "PARALLELISM8_START at=$stamp launcher=$new_launcher parallelism=8 endpoint=http://127.0.0.1:18005"

/home/simpson561/.conda/envs/lean_graph_search/bin/python scripts/monitor_dual_query31.py \
  --mpr-root artifacts/mathlibmpr_prop_gemini31pro_high_failure_memory_paper_raw_32_8_20260828 \
  --fate-root artifacts/fate_h_gemini31pro_high_failure_memory_paper_raw_32_8_20260828 \
  --runner-pid "$new_launcher" \
  --retriever-pid "$proxy_pid" \
  --state "$runtime/monitor_state_parallelism8.json" \
  --log "$runtime/monitor_parallelism8.log" \
  --start-seconds 90 \
  --max-seconds 1800 &
new_monitor=$!

set +e
wait "$new_launcher"
launcher_status=$?
wait "$new_monitor"
monitor_status=$?
set -e
echo "PARALLELISM8_EXIT launcher_status=$launcher_status monitor_status=$monitor_status"
exit "$launcher_status"
