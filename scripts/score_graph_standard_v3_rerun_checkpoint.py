#!/usr/bin/env python3
"""Score a Graph Standard rerun checkpoint against identical prior-v3 IDs."""

import argparse
import json
from pathlib import Path

import score_corrected_prompt_v3_checkpoint as previous


def rerun_root(benchmark: str, memory: bool) -> Path:
    suffix = "failure_memory" if memory else "no_failure_memory"
    return previous.ARTIFACTS / (
        f"corrected_prompt_v3_{benchmark}_gemini31pro_high_32_31_"
        f"{suffix}_graph_standard_rerun_20260918"
    )


def score(benchmark: str, memory: bool, boundary: int) -> dict:
    expected = previous.EXPECTED[benchmark]
    if boundary < 10 or boundary > expected or boundary % 10:
        raise ValueError("boundary must be a multiple of 10 within the cell")
    new_rows = previous._jsonl(rerun_root(benchmark, memory) / "graph/per_problem.jsonl")
    if len(new_rows) < boundary:
        raise ValueError(f"only {len(new_rows)} rows exist; need {boundary}")
    new_rows = new_rows[:boundary]
    ids = {str(row["id"]) for row in new_rows}
    if len(ids) != boundary:
        raise ValueError("rerun checkpoint contains duplicate IDs")
    old_rows = [
        row for row in previous._jsonl(previous._new_root(benchmark, memory) / "graph/per_problem.jsonl")
        if str(row["id"]) in ids
    ]
    if len(old_rows) != boundary:
        raise ValueError("prior-v3 cell lacks one or more checkpoint IDs")
    for rows in (new_rows, old_rows):
        if not all(row.get("run_completed_normally") and row.get("telemetry_valid") for row in rows):
            raise ValueError("checkpoint includes an incomplete or invalid-telemetry trajectory")
    return {
        "benchmark": benchmark,
        "memory": "on" if memory else "off",
        "n": boundary,
        "new_corrected": {str(k): len(previous._new_pass(new_rows, k)) for k in previous.KS},
        "prior_v3_corrected_same_ids": {
            str(k): len(previous._new_pass(old_rows, k)) for k in previous.KS
        },
        "new_cost_at_32_usd": previous._cost_at_k(new_rows, 32),
        "prior_v3_cost_at_32_usd": previous._cost_at_k(old_rows, 32),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", choices=previous.EXPECTED, required=True)
    parser.add_argument("--memory", choices=("off", "on"), required=True)
    parser.add_argument("--boundary", type=int, required=True)
    args = parser.parse_args()
    print(json.dumps(score(args.benchmark, args.memory == "on", args.boundary), indent=2))


if __name__ == "__main__":
    main()
