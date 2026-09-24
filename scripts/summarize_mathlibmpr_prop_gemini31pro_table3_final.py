#!/usr/bin/env python3
"""Build the final audited five-cell MathlibMPR-Prop Table-3 report.

This script is intentionally read-only with respect to experiment outputs.  It
checks the exact benchmark rows and A2 action budgets, rescans successful Lean
files for proof escape hatches, and links the previously generated independent
Lean recompilation audits into one machine-readable report.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from leansearchv2.prove.integrity import find_forbidden_keywords


ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"
EXPECTED_BUDGET = {
    "max_model_calls": 40,
    "max_query_calls": 8,
    "max_compiler_calls": 32,
}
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
RECOMPILE_AUDITS = {
    "completed_four": ARTIFACTS
    / "mathlibmpr_prop_gemini31pro_high_a2_table3_audit_20260815/completed_four_reverification_with_soundness.json",
    "graph_reasoning": ARTIFACTS
    / "mathlibmpr_prop_gemini31pro_high_a2_table3_audit_20260814/graph_reasoning_reverification.json",
}


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _wilson(successes: int, total: int, z: float = 1.959963984540054) -> list[float]:
    proportion = successes / total
    denominator = 1 + z * z / total
    center = (proportion + z * z / (2 * total)) / denominator
    half_width = z * math.sqrt(
        proportion * (1 - proportion) / total + z * z / (4 * total * total)
    ) / denominator
    return [center - half_width, center + half_width]


def _mcnemar_exact(left_only: int, right_only: int) -> float:
    discordant = left_only + right_only
    if discordant == 0:
        return 1.0
    tail = sum(math.comb(discordant, k) for k in range(min(left_only, right_only) + 1))
    return min(1.0, 2 * tail / (2**discordant))


def _audit_cell(label: str, path: Path, expected_ids: list[str]) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    summary = _load_json(path / "summary.json")
    rows = _load_jsonl(path / "per_problem.jsonl")
    by_id = {str(row["id"]): row for row in rows}
    errors: list[str] = []
    if len(rows) != 50 or len(by_id) != 50 or set(by_id) != set(expected_ids):
        errors.append("row ids do not equal the exact 50-problem benchmark set")
    if summary.get("complete") is not True or int(summary.get("target_n", -1)) != 50:
        errors.append("summary is not complete for target_n=50")

    dynamic_lengths: set[int] = set()
    escape_rows: list[dict[str, Any]] = []
    for problem_id, row in by_id.items():
        budget = row.get("budget") or {}
        for key, expected in EXPECTED_BUDGET.items():
            if int(budget.get(key, -1)) != expected:
                errors.append(f"{problem_id}: {key} != {expected}")
        for used, maximum in (
            ("model_calls", "max_model_calls"),
            ("query_calls", "max_query_calls"),
            ("compiler_calls", "max_compiler_calls"),
        ):
            if not 0 <= int(budget.get(used, -1)) <= int(budget.get(maximum, -1)):
                errors.append(f"{problem_id}: invalid {used} budget")
        if label == "no_retrieval" and int(budget.get("query_calls", -1)) != 0:
            errors.append(f"{problem_id}: no-retrieval used a query action")

        dynamic = [
            event
            for event in row.get("retrieval_trace") or []
            if event.get("source") in {"adaptive_standard_search", "adaptive_graph_search"}
        ]
        # The original three cells predate retrieval-trace serialization.  For
        # those rows the runner manifest and frozen call budget are the
        # available protocol evidence; adaptive reasoning rows have the newer
        # per-action trace and are checked exactly.
        trace_present = "retrieval_trace" in row
        if trace_present and label != "no_retrieval" and len(dynamic) != int(budget.get("query_calls", -1)):
            errors.append(f"{problem_id}: query-action/trace mismatch")
        for event in dynamic:
            query_count = len(event.get("dynamic_queries") or [])
            dynamic_lengths.add(query_count)
            if query_count != 5:
                errors.append(f"{problem_id}: dynamic query count is {query_count}, not 5")

        if label.endswith("reasoning"):
            reasoning = row.get("reasoning_trace") or {}
            if int(reasoning.get("branch_budget", -1)) != 2:
                errors.append(f"{problem_id}: reasoning branch budget is not 2")
            if not reasoning.get("entries"):
                errors.append(f"{problem_id}: reasoning prefetch has no entries")
            if any(reasoning.get("branch_errors") or []):
                errors.append(f"{problem_id}: reasoning branch error")

        if row.get("success") is True:
            forbidden = find_forbidden_keywords(str(row.get("final_proof") or ""))
            if forbidden:
                escape_rows.append({"problem_id": problem_id, "keywords": list(forbidden)})

    raw_solved = sum(row.get("success") is True for row in rows)
    no_escape_solved = raw_solved - len(escape_rows)
    if int(summary.get("solved", -1)) != raw_solved:
        errors.append("summary solved count does not match rows")
    result = {
        "path": str(path),
        "protocol_pass": not errors,
        "protocol_errors": errors,
        "n": len(rows),
        "raw_solved": raw_solved,
        "raw_accuracy": raw_solved / 50,
        "raw_wilson_95": _wilson(raw_solved, 50),
        "no_escape_solved": no_escape_solved,
        "no_escape_accuracy": no_escape_solved / 50,
        "no_escape_wilson_95": _wilson(no_escape_solved, 50),
        "escape_rows": escape_rows,
        "dynamic_query_lengths": sorted(dynamic_lengths),
        "dynamic_trace_serialized": all("retrieval_trace" in row for row in rows),
        "proof_stage_api_cost_usd": float(summary.get("proof_stage_api_cost_usd", 0)),
        "reasoning_api_cost_usd": float(summary.get("reasoning_api_cost_usd", 0)),
        "total_api_cost_usd": float(summary.get("total_api_cost_usd", 0)),
        "total_api_requests": int((summary.get("total_api_usage") or {}).get("requests", 0)),
    }
    return result, by_id


def _paired(left: dict[str, dict[str, Any]], right: dict[str, dict[str, Any]], no_escape: bool) -> dict[str, Any]:
    def success(row: dict[str, Any]) -> bool:
        return row.get("success") is True and (
            not no_escape or not find_forbidden_keywords(str(row.get("final_proof") or ""))
        )

    left_only = sorted(problem_id for problem_id in left if success(left[problem_id]) and not success(right[problem_id]))
    right_only = sorted(problem_id for problem_id in left if success(right[problem_id]) and not success(left[problem_id]))
    return {
        "left_only": left_only,
        "right_only": right_only,
        "mcnemar_exact_two_sided_p": _mcnemar_exact(len(left_only), len(right_only)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        default=str(
            ARTIFACTS
            / "mathlibmpr_prop_gemini31pro_high_a2_table3_final_20260815/final_report.json"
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

    cells: dict[str, Any] = {}
    row_maps: dict[str, dict[str, dict[str, Any]]] = {}
    for label, path in CELLS.items():
        cells[label], row_maps[label] = _audit_cell(label, path, expected_ids)

    recompilation: dict[str, Any] = {}
    for label, path in RECOMPILE_AUDITS.items():
        audit = _load_json(path)
        recompilation[label] = {
            "path": str(path),
            "all_successful_proofs_reverified": audit.get("all_successful_proofs_reverified") is True,
            "successful_records": int(audit.get("successful_records", 0)),
            "unique_problem_proof_pairs": int(audit.get("unique_problem_proof_pairs", 0)),
        }

    report = {
        "schema_version": 1,
        "benchmark": "MathlibMPR-Prop",
        "n": 50,
        "model": "gemini-3.1-pro-preview-customtools",
        "thinking_level": "HIGH",
        "temperature": None,
        "protocol": {
            "proof_stage_budget": EXPECTED_BUDGET,
            "queries_per_action": 5,
            "search_top_k_per_query": 50,
            "reasoning_separate_from_proof_budget": True,
            "reasoning_branch_budget": 2,
            "reasoning_filter_max_docs": 50,
            "reasoning_output_top_k": 100,
            "reasoning_big_loop": 3,
            "validation_primary": "paper_raw_compile_without_live_sorry",
            "validation_secondary": "exclude_generated_escape_hatch_keywords",
        },
        "all_protocol_checks_pass": all(cell["protocol_pass"] for cell in cells.values()),
        "all_recorded_successes_independently_recompiled": all(
            item["all_successful_proofs_reverified"] for item in recompilation.values()
        ),
        "cells": cells,
        "paired": {
            "standard_raw": _paired(row_maps["leansearch_standard"], row_maps["graph_standard"], False),
            "standard_no_escape": _paired(row_maps["leansearch_standard"], row_maps["graph_standard"], True),
            "reasoning_raw": _paired(row_maps["leansearch_reasoning"], row_maps["graph_reasoning"], False),
            "reasoning_no_escape": _paired(row_maps["leansearch_reasoning"], row_maps["graph_reasoning"], True),
        },
        "selected_cells_total_cost_usd": sum(cell["total_api_cost_usd"] for cell in cells.values()),
        "recompilation_evidence": recompilation,
        "notes": [
            "Primary scores retain the released paper-compatible raw verifier for comparability.",
            "No-escape scores remove successful files that introduce axiom-equivalent proof escape hatches.",
            "The selected-cell total excludes a discarded invalid-query Lean reasoning attempt costing $12.53317.",
        ],
    }
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
