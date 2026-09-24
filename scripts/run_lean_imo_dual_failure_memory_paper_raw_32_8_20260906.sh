#!/usr/bin/env bash
set -euo pipefail

repo=/data2/Simpson/lean_graph_search/LeanSearch-v2
python_bin=/home/simpson561/.conda/envs/lean_graph_search/bin/python
config="$repo/configs/dual_benchmark_gemini31pro_high_failure_memory_paper_raw_32_8_20260828.yaml"
runtime="$repo/artifacts/runtime_lean_imo_dual_failure_memory_paper_raw_32_8_20260906"
basic_output="$repo/artifacts/lean_imo_basic_gemini31pro_high_failure_memory_paper_raw_32_8_20260906"
advanced_output="$repo/artifacts/lean_imo_advanced_gemini31pro_high_failure_memory_paper_raw_32_8_20260906"
drain_file="$runtime/drain.requested"

mkdir -p "$runtime"
export LEANSEARCH_CONFIG="$config"
export CONFIG_PATH="$config"

cd "$repo"

"$python_bin" scripts/reproduce_mathlibmpr_prop_gemini31pro_a2_table3.py \
  --benchmark lean_imo_basic \
  --output "$basic_output" \
  --modes none,standard,graph,reasoning_adaptive,graph_reasoning_adaptive \
  --url http://127.0.0.1:18005 \
  --parallelism 8 \
  --failure-memory \
  --drain-file "$drain_file" \
  --resume \
  --max-trajectory-retries 8 \
  --max-model-calls 40 \
  --max-query-calls 8 \
  --max-compiler-calls 32 \
  2>&1 | tee -a "$runtime/basic.log"

if [[ -e "$drain_file" ]]; then
  exit 0
fi

"$python_bin" scripts/reproduce_mathlibmpr_prop_gemini31pro_a2_table3.py \
  --benchmark lean_imo_advanced \
  --output "$advanced_output" \
  --modes none,standard,graph,reasoning_adaptive,graph_reasoning_adaptive \
  --url http://127.0.0.1:18005 \
  --parallelism 8 \
  --failure-memory \
  --drain-file "$drain_file" \
  --resume \
  --max-trajectory-retries 8 \
  --max-model-calls 40 \
  --max-query-calls 8 \
  --max-compiler-calls 32 \
  2>&1 | tee -a "$runtime/advanced.log"
