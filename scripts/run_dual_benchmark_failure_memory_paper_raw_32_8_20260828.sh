#!/usr/bin/env bash
set -euo pipefail

repo=/data2/Simpson/lean_graph_search/LeanSearch-v2
python_bin=/home/simpson561/.conda/envs/lean_graph_search/bin/python
config="$repo/configs/dual_benchmark_gemini31pro_high_failure_memory_paper_raw_32_8_20260828.yaml"
runtime="$repo/artifacts/runtime_dual_benchmark_failure_memory_paper_raw_32_8_20260828"
mpr_output="$repo/artifacts/mathlibmpr_prop_gemini31pro_high_failure_memory_paper_raw_32_8_20260828"
fate_output="$repo/artifacts/fate_h_gemini31pro_high_failure_memory_paper_raw_32_8_20260828"
drain_file="$runtime/drain.requested"

mkdir -p "$runtime"
export LEANSEARCH_CONFIG="$config"
export CONFIG_PATH="$config"

cd "$repo"

"$python_bin" scripts/reproduce_mathlibmpr_prop_gemini31pro_a2_table3.py \
  --benchmark mathlibmpr_prop \
  --output "$mpr_output" \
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
  2>&1 | tee -a "$runtime/mathlibmpr_prop.log"

if [[ -e "$drain_file" ]]; then
  exit 0
fi

"$python_bin" scripts/reproduce_mathlibmpr_prop_gemini31pro_a2_table3.py \
  --benchmark fate_h \
  --output "$fate_output" \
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
  2>&1 | tee -a "$runtime/fate_h.log"
