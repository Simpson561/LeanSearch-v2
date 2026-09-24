#!/usr/bin/env bash
set -u

repo=/data2/Simpson/lean_graph_search/LeanSearch-v2
python_bin=/home/simpson561/.conda/envs/lean_graph_search/bin/python
config="$repo/configs/corrected_prompt_v2_gemini31pro_high_query32_20260908.yaml"
runtime="$repo/artifacts/runtime_corrected_prompt_v2_query32_20260908"
replica_log="$runtime/retriever_gpu01_guardian.log"
balancer_log="$runtime/retriever_load_balancer_guardian.log"
owned_replica_pid=""
owned_balancer_pid=""

cd "$repo" || exit 1
export LEANSEARCH_CONFIG="$config"
export CONFIG_PATH="$config"

cleanup_owned_services() {
  if [[ -n "$owned_balancer_pid" ]] && kill -0 "$owned_balancer_pid" 2>/dev/null; then
    kill -TERM "$owned_balancer_pid" 2>/dev/null || true
  fi
  if [[ -n "$owned_replica_pid" ]] && kill -0 "$owned_replica_pid" 2>/dev/null; then
    kill -TERM "$owned_replica_pid" 2>/dev/null || true
  fi
}
trap cleanup_owned_services EXIT

any_runner_alive() {
  local pid_file pid
  for pid_file in \
    "$runtime/mathlibmpr_prop.pid" \
    "$runtime/fate_h.pid" \
    "$runtime/lean_imo_basic.pid" \
    "$runtime/lean_imo_advanced.pid" \
    "$runtime/memory_mathlibmpr_prop.pid" \
    "$runtime/memory_fate_h.pid" \
    "$runtime/memory_lean_imo_basic.pid" \
    "$runtime/memory_lean_imo_advanced.pid"; do
    [[ -s "$pid_file" ]] || continue
    read -r pid < "$pid_file"
    if [[ "$pid" =~ ^[0-9]+$ ]] && kill -0 "$pid" 2>/dev/null; then
      return 0
    fi
  done
  return 1
}

wait_for_health() {
  local url=$1
  local pid=$2
  local attempts=$3
  local delay=$4
  local i
  for i in $(seq 1 "$attempts"); do
    if ! kill -0 "$pid" 2>/dev/null; then
      return 1
    fi
    if curl -fsS "$url" >/dev/null 2>&1; then
      return 0
    fi
    sleep "$delay"
  done
  return 1
}

start_replica_if_absent() {
  local recorded_pid=""
  if [[ -s "$runtime/retriever_gpu01.pid" ]]; then
    read -r recorded_pid < "$runtime/retriever_gpu01.pid"
  fi
  if [[ "$recorded_pid" =~ ^[0-9]+$ ]] && kill -0 "$recorded_pid" 2>/dev/null; then
    return 0
  fi
  if curl -fsS http://127.0.0.1:18004/health >/dev/null 2>&1; then
    return 0
  fi

  CUDA_VISIBLE_DEVICES=0,1 "$python_bin" -m uvicorn leansearchv2.server:app \
    --host 127.0.0.1 --port 18004 >> "$replica_log" 2>&1 &
  owned_replica_pid=$!
  printf '%s\n' "$owned_replica_pid" > "$runtime/retriever_gpu01.pid"
  if ! wait_for_health http://127.0.0.1:18004/health "$owned_replica_pid" 120 5; then
    return 1
  fi
}

start_balancer_if_absent() {
  local recorded_pid=""
  if [[ -s "$runtime/retriever_load_balancer.pid" ]]; then
    read -r recorded_pid < "$runtime/retriever_load_balancer.pid"
  fi
  if [[ "$recorded_pid" =~ ^[0-9]+$ ]] && kill -0 "$recorded_pid" 2>/dev/null; then
    return 0
  fi
  if curl -fsS http://127.0.0.1:18005/health >/dev/null 2>&1; then
    return 0
  fi

  "$python_bin" scripts/retriever_load_balancer.py \
    --backend http://127.0.0.1:18003 \
    --backend http://127.0.0.1:18004 \
    --host 127.0.0.1 --port 18005 --timeout-s 650 \
    >> "$balancer_log" 2>&1 &
  owned_balancer_pid=$!
  printf '%s\n' "$owned_balancer_pid" > "$runtime/retriever_load_balancer.pid"
  if ! wait_for_health http://127.0.0.1:18005/health "$owned_balancer_pid" 60 2; then
    return 1
  fi
}

while any_runner_alive; do
  if ! curl -fsS http://127.0.0.1:18003/health >/dev/null 2>&1; then
    printf '%s original GPU 2-3 retriever unavailable\n' "$(date --iso-8601=seconds)" \
      >> "$runtime/service_guardian_events.log"
  fi
  if ! start_replica_if_absent; then
    printf '%s failed to restore GPU 0-1 retriever\n' "$(date --iso-8601=seconds)" \
      >> "$runtime/service_guardian_events.log"
  elif ! start_balancer_if_absent; then
    printf '%s failed to restore load balancer\n' "$(date --iso-8601=seconds)" \
      >> "$runtime/service_guardian_events.log"
  fi
  sleep 15
done
