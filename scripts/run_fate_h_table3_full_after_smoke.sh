#!/usr/bin/env bash
set -euo pipefail

repo=/data2/Simpson/lean_graph_search/LeanSearch-v2
output="$repo/artifacts/fate_h_gemini31pro_high_a2_table3_20260819"
runtime="$repo/artifacts/runtime_fate_h_table3_20260819"
python_bin=/home/simpson561/.conda/envs/lean_graph_search/bin/python
export LEANSEARCH_CONFIG="$repo/configs/fate_h_gemini31pro_high_a2_table3_20260819.yaml"

while tmux has-session -t fateh_table3_smoke_graph_reasoning_exact_20260819 2>/dev/null; do
  sleep 30
done

cd "$repo"
"$python_bin" scripts/analyze_fate_h_gemini31pro_table3.py \
  --input "$output" \
  --output "$output/interim_analysis.json" \
  --allow-incomplete

"$python_bin" - <<'PY'
import json
from pathlib import Path

path = Path("artifacts/fate_h_gemini31pro_high_a2_table3_20260819/graph_reasoning_adaptive/per_problem.jsonl")
rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
if len(rows) != 1:
    raise SystemExit(f"expected one graph-reasoning smoke row, found {len(rows)}")
row = rows[0]
if row.get("id") != "Problem_14" or row.get("run_completed_normally") is not True or row.get("telemetry_valid") is not True:
    raise SystemExit("graph-reasoning smoke did not produce a normal telemetry-valid row")
PY

exec "$python_bin" scripts/reproduce_mathlibmpr_prop_gemini31pro_a2_table3.py \
  --benchmark fate_h \
  --output "$output" \
  --modes none,standard,graph,reasoning_adaptive,graph_reasoning_adaptive \
  --parallelism 3 \
  --resume \
  --max-trajectory-retries 3 \
  > "$runtime/full_run.log" 2>&1
