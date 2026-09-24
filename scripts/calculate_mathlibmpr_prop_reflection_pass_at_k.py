#!/usr/bin/env python3
"""Compute paper-style success after k reflection turns for the five MPR cells.

The paper runner makes an initial proof attempt at round 0 and then executes
reflection rounds 1..k.  Retrieval/query calls are interleaved before a proof
reflection but do not consume a reflection turn, so they are deliberately not
used by this metric.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from leansearchv2.prove.integrity import find_forbidden_keywords


ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"
KS = (8, 16, 32)
CELLS = {
    "no_retrieval": ARTIFACTS
    / "mathlibmpr_prop_gemini31pro_high_a2_table3_20260811/none",
    "leansearch_standard": ARTIFACTS
    / "mathlibmpr_prop_gemini31pro_high_a2_table3_20260811/standard",
    "graph_standard": ARTIFACTS
    / "mathlibmpr_prop_gemini31pro_high_a2_table3_20260811/graph",
    "leansearch_reasoning": ARTIFACTS
    / "mathlibmpr_prop_gemini31pro_high_a2_table3_paper_reasoning_lean_corrected_20260814/reasoning_adaptive",
    "graph_reasoning": ARTIFACTS
    / "mathlibmpr_prop_gemini31pro_high_a2_table3_paper_reasoning_graph_20260814/graph_reasoning_adaptive",
}


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _first_success_round(row: dict[str, Any]) -> int | None:
    successes = [
        int(attempt["round"])
        for attempt in row.get("attempts") or []
        if attempt.get("success") is True
    ]
    return min(successes) if successes else None


def _cell_metrics(path: Path, expected_ids: list[str]) -> dict[str, Any]:
    rows = _load_jsonl(path / "per_problem.jsonl")
    ids = [str(row.get("id")) for row in rows]
    if len(rows) != 50 or len(set(ids)) != 50 or set(ids) != set(expected_ids):
        raise RuntimeError(f"{path}: rows are not the exact 50-problem benchmark set")

    first_success: dict[str, int | None] = {}
    first_no_escape_success: dict[str, int | None] = {}
    for row in rows:
        problem_id = str(row["id"])
        attempts = list(row.get("attempts") or [])
        rounds = [int(attempt["round"]) for attempt in attempts]
        if rounds != list(range(len(attempts))):
            raise RuntimeError(f"{path}: non-contiguous proof rounds for {problem_id}")
        success_round = _first_success_round(row)
        if bool(success_round is not None) != bool(row.get("success")):
            raise RuntimeError(f"{path}: success status mismatch for {problem_id}")
        first_success[problem_id] = success_round
        valid_success_rounds = [
            int(attempt["round"])
            for attempt in attempts
            if attempt.get("success") is True
            and not find_forbidden_keywords(str(attempt.get("proof") or ""))
        ]
        first_no_escape_success[problem_id] = (
            min(valid_success_rounds) if valid_success_rounds else None
        )

    def at_k(first_success_map: dict[str, int | None]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        previous: set[str] = set()
        for k in KS:
            solved_ids = sorted(
                problem_id
                for problem_id, success_round in first_success_map.items()
                if success_round is not None and success_round <= k
            )
            solved_set = set(solved_ids)
            if not previous <= solved_set:
                raise RuntimeError(f"{path}: pass@k is not monotone at k={k}")
            previous = solved_set
            result[str(k)] = {
                "solved": len(solved_ids),
                "total": 50,
                "accuracy": len(solved_ids) / 50,
                "solved_ids": solved_ids,
            }
        return result

    pass_at_k = at_k(first_success)
    pass_at_k_no_escape = at_k(first_no_escape_success)

    mode = str(rows[0].get("retriever_mode"))
    has_dynamic_queries = mode in {
        "standard", "graph", "reasoning_adaptive", "graph_reasoning_adaptive"
    }
    cost_at_k: dict[str, Any] = {}
    for k in KS:
        proof_stage_cost = 0.0
        reasoning_cost = 0.0
        proof_calls = 0
        query_calls = 0
        for row in rows:
            attempts = list(row.get("attempts") or [])
            budget = row.get("budget") or {}
            row_query_calls = int(budget.get("query_calls", 0))
            row_model_calls = int(budget.get("model_calls", 0))
            if row_model_calls != len(attempts) + row_query_calls:
                raise RuntimeError(f"{path}: model-call accounting mismatch for {row['id']}")
            retained_proof_calls = min(len(attempts), k + 1)
            retained_query_calls = min(row_query_calls, k) if has_dynamic_queries else 0
            retained_model_calls = retained_proof_calls + retained_query_calls
            # Per-call usage snapshots were not serialized in these historical
            # runs.  Allocate each problem's observed proof-stage cost uniformly
            # over its normal logical model calls; the reasoning prefetch is a
            # fixed, separately recorded cost and is included in full.
            proof_stage_cost += float(row.get("proof_stage_api_cost_usd", 0.0)) * (
                retained_model_calls / row_model_calls
            )
            reasoning_cost += float(row.get("reasoning_api_cost_usd", 0.0))
            proof_calls += retained_proof_calls
            query_calls += retained_query_calls
        total_cost = proof_stage_cost + reasoning_cost
        corrected_solved = int(pass_at_k_no_escape[str(k)]["solved"])
        cost_at_k[str(k)] = {
            "proof_stage_cost_usd_estimate": proof_stage_cost,
            "reasoning_prefetch_cost_usd_exact": reasoning_cost,
            "total_cost_usd_estimate": total_cost,
            "cost_per_no_escape_success_usd_estimate": (
                total_cost / corrected_solved if corrected_solved else None
            ),
            "retained_proof_calls": proof_calls,
            "retained_query_calls": query_calls,
        }

    summary = json.loads((path / "summary.json").read_text(encoding="utf-8"))
    if pass_at_k["32"]["solved"] != int(summary.get("solved", -1)):
        raise RuntimeError(f"{path}: pass@32 does not reproduce the final raw score")
    if abs(cost_at_k["32"]["total_cost_usd_estimate"] - float(summary["total_api_cost_usd"])) > 1e-8:
        raise RuntimeError(f"{path}: pass@32 cost does not reproduce the final selected cost")
    return {
        "path": str(path),
        "pass_at_k": pass_at_k,
        "pass_at_k_no_escape": pass_at_k_no_escape,
        "first_success_reflection_round": first_success,
        "first_no_escape_success_reflection_round": first_no_escape_success,
        "cost_at_k": cost_at_k,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        default=str(
            ARTIFACTS
            / "mathlibmpr_prop_gemini31pro_high_a2_table3_final_20260815/reflection_pass_at_k.json"
        ),
    )
    args = parser.parse_args()
    expected_ids = [
        line.strip()
        for line in (ROOT / "benchmark/MathlibMPR_Prop_ids.txt").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    if len(expected_ids) != 50 or len(set(expected_ids)) != 50:
        raise RuntimeError("benchmark id list is not exactly 50 unique rows")

    cells = {label: _cell_metrics(path, expected_ids) for label, path in CELLS.items()}
    comparisons = {
        "graph_minus_leansearch_standard_pp": {
            str(k): 100
            * (
                cells["graph_standard"]["pass_at_k"][str(k)]["accuracy"]
                - cells["leansearch_standard"]["pass_at_k"][str(k)]["accuracy"]
            )
            for k in KS
        },
        "graph_minus_leansearch_reasoning_pp": {
            str(k): 100
            * (
                cells["graph_reasoning"]["pass_at_k"][str(k)]["accuracy"]
                - cells["leansearch_reasoning"]["pass_at_k"][str(k)]["accuracy"]
            )
            for k in KS
        },
        "graph_minus_leansearch_standard_no_escape_pp": {
            str(k): 100
            * (
                cells["graph_standard"]["pass_at_k_no_escape"][str(k)]["accuracy"]
                - cells["leansearch_standard"]["pass_at_k_no_escape"][str(k)]["accuracy"]
            )
            for k in KS
        },
        "graph_minus_leansearch_reasoning_no_escape_pp": {
            str(k): 100
            * (
                cells["graph_reasoning"]["pass_at_k_no_escape"][str(k)]["accuracy"]
                - cells["leansearch_reasoning"]["pass_at_k_no_escape"][str(k)]["accuracy"]
            )
            for k in KS
        },
    }
    report = {
        "schema_version": 1,
        "benchmark": "MathlibMPR-Prop",
        "n": 50,
        "validation": "paper_raw",
        "corrected_validation": "paper_raw plus exclusion of generated proof escape hatches",
        "k_values": list(KS),
        "cutoff_definition": (
            "success iff the first successful proof attempt has round <= k; "
            "round 0 is the initial proof and rounds 1..k are reflection turns"
        ),
        "retrieval_counted_in_k": False,
        "reasoning_prefetch_counted_in_k": False,
        "cost_method": {
            "scope": "selected normal trajectories only",
            "excluded": "discarded malformed-query runs and other auxiliary experiments",
            "k8_k16": (
                "estimate: per-problem proof-stage cost is prorated uniformly over its "
                "recorded normal logical model calls; reasoning prefetch cost is exact and fixed"
            ),
            "k32": "exact selected-trajectory cost",
        },
        "cells": cells,
        "comparisons": comparisons,
    }
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
