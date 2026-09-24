#!/usr/bin/env bash
set -euo pipefail

repo=/data2/Simpson/lean_graph_search/LeanSearch-v2
python_bin=/home/simpson561/.conda/envs/lean_graph_search/bin/python
basic_no="$repo/artifacts/lean_imo_basic_gemini31pro_high_no_failure_memory_paper_raw_32_8_20260906"
basic_memory="$repo/artifacts/lean_imo_basic_gemini31pro_high_failure_memory_paper_raw_32_8_20260906"
advanced_no="$repo/artifacts/lean_imo_advanced_gemini31pro_high_no_failure_memory_paper_raw_32_8_20260906"
advanced_memory="$repo/artifacts/lean_imo_advanced_gemini31pro_high_failure_memory_paper_raw_32_8_20260906"
report="$repo/docs/lean_imo_gemini31pro_high_20_cell_final_report_20260906.md"

cd "$repo"

require_complete() {
  local root=$1
  local directory
  for directory in none standard graph reasoning_adaptive graph_reasoning_adaptive; do
    local file="$root/$directory/per_problem.jsonl"
    [[ -f "$file" ]] || { echo "missing $file" >&2; return 1; }
    [[ $(wc -l < "$file") -eq 30 ]] || {
      echo "incomplete $file" >&2
      return 1
    }
  done
}

run_audit() {
  local benchmark=$1
  local root=$2
  local memory=$3
  local args=(
    scripts/audit_fate_h_gemini31pro_table3.py
    --benchmark "$benchmark"
    --input "$root"
    --output "$root/final_lean_audit.json"
    --max-model-calls 40
    --max-query-calls 8
    --max-compiler-calls 32
  )
  if [[ "$memory" == true ]]; then
    args+=(--failure-memory)
  fi
  "$python_bin" "${args[@]}"
}

run_analysis_and_costs() {
  local benchmark=$1
  local root=$2
  "$python_bin" scripts/analyze_query31_five_cells.py \
    --benchmark "$benchmark" \
    --input "$root" \
    --output "$root/final_analysis.json" \
    --max-model-calls 40 \
    --max-query-calls 8 \
    --max-compiler-calls 32
  "$python_bin" scripts/export_fate_h_round_costs.py \
    --benchmark "$benchmark" \
    --input "$root" \
    --output-json "$root/round_costs.json" \
    --detail-csv "$root/per_problem_round_costs.csv" \
    --summary-csv "$root/aggregate_round_costs.csv"
}

require_complete "$basic_no"
require_complete "$basic_memory"
require_complete "$advanced_no"
require_complete "$advanced_memory"

run_audit lean_imo_basic "$basic_no" false
run_audit lean_imo_basic "$basic_memory" true
run_audit lean_imo_advanced "$advanced_no" false
run_audit lean_imo_advanced "$advanced_memory" true

run_analysis_and_costs lean_imo_basic "$basic_no"
run_analysis_and_costs lean_imo_basic "$basic_memory"
run_analysis_and_costs lean_imo_advanced "$advanced_no"
run_analysis_and_costs lean_imo_advanced "$advanced_memory"

"$python_bin" scripts/render_lean_imo_20_cell_report.py \
  --basic-no-memory-analysis "$basic_no/final_analysis.json" \
  --basic-no-memory-audit "$basic_no/final_lean_audit.json" \
  --basic-memory-analysis "$basic_memory/final_analysis.json" \
  --basic-memory-audit "$basic_memory/final_lean_audit.json" \
  --advanced-no-memory-analysis "$advanced_no/final_analysis.json" \
  --advanced-no-memory-audit "$advanced_no/final_lean_audit.json" \
  --advanced-memory-analysis "$advanced_memory/final_analysis.json" \
  --advanced-memory-audit "$advanced_memory/final_lean_audit.json" \
  --output "$report"

sha256sum \
  "$basic_no/final_analysis.json" "$basic_no/final_lean_audit.json" \
  "$basic_memory/final_analysis.json" "$basic_memory/final_lean_audit.json" \
  "$advanced_no/final_analysis.json" "$advanced_no/final_lean_audit.json" \
  "$advanced_memory/final_analysis.json" "$advanced_memory/final_lean_audit.json" \
  "$report"
