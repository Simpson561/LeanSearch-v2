#!/usr/bin/env python3
"""Audit and independently recompile modified Table-3 experiment cells.

The experiment runner checkpoints paid calls incrementally.  This script is
deliberately separate from that runner: it consumes only completed artifacts,
checks the frozen A2/retrieval invariants, and recompiles every recorded
success in a fresh Lean REPL before a result is eligible for the final table.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
from typing import Any

from leansearchv2.prove import LeanInteractVerifier
from leansearchv2.prove.integrity import find_forbidden_keywords


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_IDS = ROOT / "benchmark" / "MathlibMPR_Prop_ids.txt"
EXPECTED_BUDGET = {
    "max_model_calls": 40,
    "max_query_calls": 8,
    "max_compiler_calls": 32,
}
ADAPTIVE_MODES = {"reasoning_adaptive", "graph_reasoning_adaptive"}
DYNAMIC_MODES = {"standard", "graph", *ADAPTIVE_MODES}


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not all(isinstance(row, dict) for row in rows):
        raise ValueError(f"expected JSON objects in {path}")
    return rows


def _expected_ids(path: Path) -> list[str]:
    return [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]


def _sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _parse_cell(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("--cell must be LABEL=PATH")
    label, raw_path = value.split("=", 1)
    label = label.strip()
    path = Path(raw_path).expanduser().resolve()
    if not label or not raw_path.strip():
        raise argparse.ArgumentTypeError("--cell must be LABEL=PATH")
    return label, path


def _final_attempt_matches(row: dict[str, Any]) -> bool:
    attempts = list(row.get("attempts") or [])
    if not attempts:
        return False
    successful = [attempt for attempt in attempts if attempt.get("success") is True]
    if row.get("success") is True:
        return bool(successful) and successful[-1].get("proof") == row.get("final_proof")
    return not successful


def _audit_cell(
    label: str,
    cell: Path,
    expected_ids: list[str],
) -> tuple[dict[str, Any], list[tuple[str, str, str]]]:
    summary = _read_json(cell / "summary.json")
    rows = _read_jsonl(cell / "per_problem.jsonl")
    ids = [str(row.get("id")) for row in rows]
    mode_values = {str(row.get("retriever_mode")) for row in rows}
    mode = str(summary.get("mode") or summary.get("retriever_mode") or "")
    if not mode and len(mode_values) == 1:
        mode = next(iter(mode_values))

    dynamic_query_lengths: list[int] = []
    observed_dynamic_traces = 0
    reasoning_entry_counts: list[int] = []
    branch_error_rows: list[str] = []
    forbidden_escape_hatch_rows: list[dict[str, Any]] = []
    protocol_errors: list[str] = []

    for row in rows:
        problem_id = str(row.get("id"))
        budget = row.get("budget") or {}
        for key, expected in EXPECTED_BUDGET.items():
            if int(budget.get(key, -1)) != expected:
                protocol_errors.append(
                    f"{problem_id}: {key}={budget.get(key)!r}, expected {expected}"
                )
        for used_key, max_key in (
            ("model_calls", "max_model_calls"),
            ("query_calls", "max_query_calls"),
            ("compiler_calls", "max_compiler_calls"),
        ):
            used = int(budget.get(used_key, -1))
            maximum = int(budget.get(max_key, -1))
            if used < 0 or maximum < 0 or used > maximum:
                protocol_errors.append(
                    f"{problem_id}: invalid budget {used_key}={used}/{maximum}"
                )

        if mode == "none" and int(budget.get("query_calls", -1)) != 0:
            protocol_errors.append(f"{problem_id}: no-retrieval row used query actions")

        trace = list(row.get("retrieval_trace") or [])
        dynamic = [
            event
            for event in trace
            if str(event.get("source"))
            in {"adaptive_standard_search", "adaptive_graph_search"}
        ]
        observed_dynamic_traces += len(dynamic)
        dynamic_query_lengths.extend(
            len(event.get("dynamic_queries") or []) for event in dynamic
        )
        if trace and mode in DYNAMIC_MODES:
            query_calls = int(budget.get("query_calls", -1))
            if len(dynamic) != query_calls:
                protocol_errors.append(
                    f"{problem_id}: {len(dynamic)} dynamic traces != {query_calls} query actions"
                )
        for event in dynamic:
            query_count = len(event.get("dynamic_queries") or [])
            if query_count != 5:
                protocol_errors.append(
                    f"{problem_id}: dynamic query action has {query_count}, expected 5"
                )

        if mode in ADAPTIVE_MODES:
            reasoning = row.get("reasoning_trace") or {}
            entries = list(reasoning.get("entries") or [])
            reasoning_entry_counts.append(len(entries))
            if int(reasoning.get("branch_budget", -1)) != 2:
                protocol_errors.append(
                    f"{problem_id}: branch_budget={reasoning.get('branch_budget')!r}, expected 2"
                )
            errors = [error for error in reasoning.get("branch_errors") or [] if error]
            if errors:
                branch_error_rows.append(problem_id)
            if not entries:
                protocol_errors.append(f"{problem_id}: empty initial reasoning entries")

        if not _final_attempt_matches(row):
            protocol_errors.append(f"{problem_id}: final proof/attempt status mismatch")

        if row.get("success") is True:
            forbidden = find_forbidden_keywords(str(row.get("final_proof") or ""))
            if forbidden:
                forbidden_escape_hatch_rows.append(
                    {"problem_id": problem_id, "keywords": list(forbidden)}
                )

    solved = sum(row.get("success") is True for row in rows)
    checks = {
        "summary_complete": summary.get("complete") is True,
        "exact_target_n": int(summary.get("target_n", -1)) == len(expected_ids),
        "exact_row_count": len(rows) == len(expected_ids),
        "unique_ids": len(ids) == len(set(ids)),
        "exact_expected_id_set": set(ids) == set(expected_ids),
        "all_rows_have_attempts": all(bool(row.get("attempts")) for row in rows),
        "summary_solved_matches_rows": int(summary.get("solved", -1)) == solved,
        "row_modes_consistent": len(mode_values) == 1 and mode_values == {mode},
        "no_protocol_errors": not protocol_errors,
        "no_reasoning_branch_errors": not branch_error_rows,
        "no_forbidden_escape_hatches_in_successes": not forbidden_escape_hatch_rows,
    }
    successes = [
        (label, str(row["id"]), str(row["final_proof"]))
        for row in rows
        if row.get("success") is True
    ]
    payload = {
        "label": label,
        "path": str(cell),
        "mode": mode,
        "n": len(rows),
        "solved": solved,
        "accuracy": solved / len(rows) if rows else 0.0,
        "total_api_cost_usd": float(summary.get("total_api_cost_usd", 0.0)),
        "dynamic_trace_events_observed": observed_dynamic_traces,
        "dynamic_query_lengths_observed": sorted(set(dynamic_query_lengths)),
        "reasoning_entry_count_min": min(reasoning_entry_counts)
        if reasoning_entry_counts
        else None,
        "reasoning_entry_count_max": max(reasoning_entry_counts)
        if reasoning_entry_counts
        else None,
        "branch_error_rows": branch_error_rows,
        "forbidden_escape_hatch_rows": forbidden_escape_hatch_rows,
        "protocol_errors": protocol_errors,
        "checks": checks,
    }
    return payload, successes


async def _run(args: argparse.Namespace) -> None:
    expected_ids = _expected_ids(Path(args.ids).resolve())
    if len(expected_ids) != 50 or len(expected_ids) != len(set(expected_ids)):
        raise ValueError("expected exactly 50 unique MathlibMPR-Prop ids")

    cell_payloads: list[dict[str, Any]] = []
    successful_proofs: list[tuple[str, str, str]] = []
    labels: set[str] = set()
    for label, cell in args.cell:
        if label in labels:
            raise ValueError(f"duplicate cell label: {label}")
        labels.add(label)
        payload, successes = _audit_cell(label, cell, expected_ids)
        cell_payloads.append(payload)
        successful_proofs.extend(successes)

    # Cache identical (problem, proof) pairs across systems while preserving a
    # result row for every successful record in the final audit artifact.
    unique: dict[tuple[str, str], list[str]] = {}
    for label, problem_id, proof in successful_proofs:
        unique.setdefault((problem_id, proof), []).append(label)

    verifier = LeanInteractVerifier(
        project_dir=str(Path(args.lean_project_dir).resolve()),
        lean_version="v4.28.0-rc1",
        auto_build_project=False,
    )
    rechecks: dict[tuple[str, str], dict[str, Any]] = {}
    try:
        prewarm = await verifier.verify(
            "import Mathlib\nexample : True := by\n  trivial",
            timeout_s=args.timeout_s,
        )
        if not prewarm.success:
            raise RuntimeError(f"Lean REPL prewarm failed: {prewarm.error_msg}")
        for index, ((problem_id, proof), proof_labels) in enumerate(unique.items(), start=1):
            result = await verifier.verify(proof, timeout_s=args.timeout_s)
            rechecks[(problem_id, proof)] = {
                "problem_id": problem_id,
                "labels": sorted(proof_labels),
                "proof_sha256": _sha256_text(proof),
                "success": result.success,
                "complete": result.complete,
                "has_sorry": result.has_sorry,
                "error": result.error_msg,
            }
            if index % 10 == 0 or index == len(unique):
                print(f"REVERIFY {index}/{len(unique)}", flush=True)
    finally:
        await verifier.close()

    record_rechecks = []
    for label, problem_id, proof in successful_proofs:
        result = rechecks[(problem_id, proof)]
        record_rechecks.append(
            {
                "label": label,
                "problem_id": problem_id,
                "proof_sha256": result["proof_sha256"],
                "success": result["success"],
                "complete": result["complete"],
                "has_sorry": result["has_sorry"],
                "error": result["error"],
            }
        )

    all_cell_checks = all(
        all(cell["checks"].values()) for cell in cell_payloads
    )
    all_rechecks_pass = all(
        row["success"] is True
        and row["complete"] is True
        and row["has_sorry"] is False
        for row in record_rechecks
    )
    output_payload = {
        "schema_version": 1,
        "status": "PASS" if all_cell_checks and all_rechecks_pass else "FAIL",
        "expected_problem_count": len(expected_ids),
        "cells": cell_payloads,
        "successful_records": len(successful_proofs),
        "unique_problem_proof_pairs": len(unique),
        "all_cell_checks_pass": all_cell_checks,
        "all_successful_proofs_reverified": all_rechecks_pass,
        "rechecks": sorted(
            record_rechecks, key=lambda row: (row["label"], row["problem_id"])
        ),
    }
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(output_payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, output)
    print(
        json.dumps(
            {
                "status": output_payload["status"],
                "cells": [
                    {
                        "label": cell["label"],
                        "solved": cell["solved"],
                        "n": cell["n"],
                    }
                    for cell in cell_payloads
                ],
                "successful_records": len(successful_proofs),
                "unique_rechecks": len(unique),
                "output": str(output),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cell",
        action="append",
        type=_parse_cell,
        required=True,
        metavar="LABEL=PATH",
        help="completed cell directory containing summary.json and per_problem.jsonl",
    )
    parser.add_argument("--ids", default=str(DEFAULT_IDS))
    parser.add_argument(
        "--lean-project-dir", default=str(ROOT / "external" / "Mathlib4")
    )
    parser.add_argument("--timeout-s", type=float, default=600.0)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    asyncio.run(_run(args))


if __name__ == "__main__":
    main()
