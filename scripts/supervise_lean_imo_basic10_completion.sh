#!/usr/bin/env bash
set -euo pipefail

# One-shot supervisor for the active Basic10 pass@32 run.  The current
# run-full job list was built before two PBBasic006 context-window failures
# were reclassified as terminal attempts, so their sample31 jobs can only be
# discovered by a fresh phase-safe resume after the current driver exits.

repo=/data2/Simpson/lean_graph_search/LeanSearch-v2
artifact="$repo/artifacts/lean_imo_basic10_qwen_tool_eval_pass32_fusionz005_bt32768_none_compact_timeout9112p5_mc7_modelretrydeadline_20260727"
trajectory="$artifact/stages/basic10_pass32/def674a708f753d8a33ddbe98e119a028701b40a792d0eca1190dd83bef2df51/trajectories.jsonl"
python_bin=/data2/Simpson/envs/lean_graph_search/bin/python
log="$artifact/completion_supervisor.log"
context_manifest="$artifact/context_window_terminal_reclassification_post_main.json"

echo "SUPERVISOR_START at=$(date --iso-8601=seconds)" >> "$log"

while tmux has-session -t lean-imo-basic 2>/dev/null \
  || pgrep -af '[r]eproduce_lean_imo_basic_qwen_tool_eval.py run-full' \
    | grep -Fq -- "--artifact-root $artifact"; do
  sleep 300
done

# The driver's EXIT trap may still be releasing listeners and restoring gg
# immediately after its tmux session disappears.
sleep 15

# A request that has already exceeded the model's fixed 262144-token context
# cannot succeed when replayed with the identical seed and history.  Apply the
# same append-only terminal classification used for the two earlier cases
# before deciding which groups still need a resume.
"$python_bin" scripts/repair_context_window_infrastructure_records.py \
  --trajectory-path "$trajectory" \
  --manifest-path "$context_manifest" \
  --apply >> "$log" 2>&1

if "$python_bin" - "$trajectory" <<'PY'
import json
import sys
from itertools import product
from pathlib import Path

path = Path(sys.argv[1])
rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
latest = {
    (row["problem_id"], row["system"], int(row["sample_index"])): row
    for row in rows
}
systems = (
    "compiler_only",
    "compiler_plus_standard_query",
    "compiler_plus_graph_query",
)
missing = []
for problem_id, system in product(
    (f"PBBasic{index:03d}" for index in range(1, 11)), systems
):
    group = [
        row
        for (pid, name, _), row in latest.items()
        if pid == problem_id and name == system
    ]
    solved = any(bool(row.get("success")) for row in group)
    sample31_complete = any(
        int(row["sample_index"]) == 31 and row.get("status") == "complete"
        for row in group
    )
    if not solved and not sample31_complete:
        missing.append((problem_id, system))

print(json.dumps({"complete_groups": 30 - len(missing), "missing_groups": missing}))
raise SystemExit(0 if not missing else 1)
PY
then
  echo "SUPERVISOR_NO_RESUME all_groups_complete at=$(date --iso-8601=seconds)" >> "$log"
  exit 0
fi

if tmux has-session -t lean-imo-basic 2>/dev/null; then
  echo "SUPERVISOR_ABORT replacement_session_already_exists at=$(date --iso-8601=seconds)" >> "$log"
  exit 0
fi

echo "SUPERVISOR_RESUME at=$(date --iso-8601=seconds)" >> "$log"
tmux new-session -d -s lean-imo-basic \
  "cd '$repo' && exec scripts/resume_lean_imo_basic10_pass32_none_modelretrydeadline.sh"
