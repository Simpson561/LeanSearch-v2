#!/usr/bin/env bash
set -u

repo=/data2/Simpson/lean_graph_search/LeanSearch-v2
python_bin=/home/simpson561/.conda/envs/lean_graph_search/bin/python
config="$repo/configs/corrected_prompt_v3_gemini31pro_high_32_31_20260908.yaml"
runtime="$repo/artifacts/runtime_corrected_prompt_v3_32_31_20260908"
replica_log="$runtime/retriever_gpu01.log"
balancer_log="$runtime/retriever_load_balancer.log"
replica_pid=""
balancer_pid=""
runner_pids=()
runner_parallelism=${RUNNER_PARALLELISM:-4}

mkdir -p "$runtime"
cd "$repo" || exit 1
export LEANSEARCH_CONFIG="$config"
export CONFIG_PATH="$config"

cleanup_services() {
  local pid
  for pid in "${runner_pids[@]}"; do
    if kill -0 "$pid" 2>/dev/null; then
      kill -TERM "$pid" 2>/dev/null || true
    fi
  done
  if [[ -n "$balancer_pid" ]] && kill -0 "$balancer_pid" 2>/dev/null; then
    kill -TERM "$balancer_pid" 2>/dev/null || true
  fi
  if [[ -n "$replica_pid" ]] && kill -0 "$replica_pid" 2>/dev/null; then
    kill -TERM "$replica_pid" 2>/dev/null || true
  fi
}
trap cleanup_services EXIT INT TERM

if ! curl -fsS http://127.0.0.1:18003/health > "$runtime/retriever_gpu23_health.json"; then
  echo "existing GPU 2-3 retriever on port 18003 is unavailable" >&2
  exit 1
fi

CUDA_VISIBLE_DEVICES=0,1 "$python_bin" -m uvicorn leansearchv2.server:app \
  --host 127.0.0.1 --port 18004 >> "$replica_log" 2>&1 &
replica_pid=$!
printf '%s\n' "$replica_pid" > "$runtime/retriever_gpu01.pid"

replica_ready=false
for _ in $(seq 1 120); do
  if ! kill -0 "$replica_pid" 2>/dev/null; then
    echo "GPU 0-1 retriever exited during startup" >&2
    tail -80 "$replica_log" >&2
    exit 1
  fi
  if curl -fsS http://127.0.0.1:18004/health > "$runtime/retriever_gpu01_health.json"; then
    replica_ready=true
    break
  fi
  sleep 5
done
if [[ "$replica_ready" != true ]]; then
  echo "GPU 0-1 retriever did not become healthy" >&2
  exit 1
fi

"$python_bin" scripts/retriever_load_balancer.py \
  --backend http://127.0.0.1:18003 \
  --backend http://127.0.0.1:18004 \
  --host 127.0.0.1 --port 18005 --timeout-s 650 \
  >> "$balancer_log" 2>&1 &
balancer_pid=$!
printf '%s\n' "$balancer_pid" > "$runtime/retriever_load_balancer.pid"

balancer_ready=false
for _ in $(seq 1 60); do
  if ! kill -0 "$balancer_pid" 2>/dev/null; then
    echo "retriever load balancer exited during startup" >&2
    tail -80 "$balancer_log" >&2
    exit 1
  fi
  if curl -fsS http://127.0.0.1:18005/health > "$runtime/retriever_load_balancer_health.json"; then
    balancer_ready=true
    break
  fi
  sleep 2
done
if [[ "$balancer_ready" != true ]]; then
  echo "retriever load balancer did not validate identical backends" >&2
  exit 1
fi

benchmarks=(mathlibmpr_prop fate_h lean_imo_basic lean_imo_advanced)
for memory in no_failure_memory failure_memory; do
  memory_args=()
  pid_prefix=""
  if [[ "$memory" == failure_memory ]]; then
    memory_args=(--failure-memory)
    pid_prefix="memory_"
  fi
  for benchmark in "${benchmarks[@]}"; do
    output="$repo/artifacts/corrected_prompt_v3_${benchmark}_gemini31pro_high_32_31_${memory}_20260908"
    drain="$runtime/${pid_prefix}${benchmark}.drain.requested"
    log="$runtime/${pid_prefix}${benchmark}.log"
    rm -f "$drain"
    "$python_bin" scripts/reproduce_mathlibmpr_prop_gemini31pro_a2_table3.py \
      --benchmark "$benchmark" \
      --output "$output" \
      --modes none,standard,graph,reasoning_adaptive,graph_reasoning_adaptive \
      --url http://127.0.0.1:18005 \
      --parallelism "$runner_parallelism" \
      --strict-integrity \
      "${memory_args[@]}" \
      --drain-file "$drain" \
      --resume \
      --max-trajectory-retries 8 \
      --max-model-calls 63 \
      --max-query-calls 31 \
      --max-compiler-calls 32 \
      >> "$log" 2>&1 &
    pid=$!
    runner_pids+=("$pid")
    printf '%s\n' "$pid" > "$runtime/${pid_prefix}${benchmark}.pid"
  done
done

printf '%s\n' "${runner_pids[@]}" > "$runtime/runner_pids.txt"

status=0
for pid in "${runner_pids[@]}"; do
  if ! wait "$pid"; then
    status=1
  fi
done
exit "$status"
