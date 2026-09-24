#!/usr/bin/env bash
set -u

repo=/data2/Simpson/lean_graph_search/LeanSearch-v2
python_bin=/home/simpson561/.conda/envs/lean_graph_search/bin/python
config="$repo/configs/corrected_prompt_v2_gemini31pro_high_query32_20260908.yaml"
runtime="$repo/artifacts/runtime_corrected_prompt_v2_query32_20260908"

mkdir -p "$runtime"
cd "$repo" || exit 1
export LEANSEARCH_CONFIG="$config"
export CONFIG_PATH="$config"

if ! curl -fsS http://127.0.0.1:18005/health > "$runtime/memory_launch_balancer_health.json"; then
  echo "four-GPU retriever load balancer on port 18005 is unavailable" >&2
  exit 1
fi

benchmarks=(mathlibmpr_prop fate_h lean_imo_basic lean_imo_advanced)
runner_pids=()
for benchmark in "${benchmarks[@]}"; do
  output="$repo/artifacts/corrected_prompt_v2_${benchmark}_gemini31pro_high_query32_failure_memory_20260908"
  drain="$runtime/memory_${benchmark}.drain.requested"
  log="$runtime/memory_${benchmark}.log"
  rm -f "$drain"
  "$python_bin" scripts/reproduce_mathlibmpr_prop_gemini31pro_a2_table3.py \
    --benchmark "$benchmark" \
    --output "$output" \
    --modes none,standard,graph,reasoning_adaptive,graph_reasoning_adaptive \
    --url http://127.0.0.1:18005 \
    --parallelism 4 \
    --strict-integrity \
    --failure-memory \
    --drain-file "$drain" \
    --resume \
    --max-trajectory-retries 8 \
    --max-model-calls 63 \
    --max-query-calls 32 \
    --max-compiler-calls 32 \
    > "$log" 2>&1 &
  pid=$!
  runner_pids+=("$pid")
  printf '%s\n' "$pid" > "$runtime/memory_${benchmark}.pid"
done

printf '%s\n' "${runner_pids[@]}" > "$runtime/memory_runner_pids.txt"

status=0
for pid in "${runner_pids[@]}"; do
  if ! wait "$pid"; then
    status=1
  fi
done
exit "$status"
