#!/usr/bin/env python3
"""Independently audit and recompile a completed five-cell prove run.

This is intentionally separate from the paid experiment runner.  A recorded
success is eligible for the corrected table only when the immutable FATE-H
statement is preserved, no proof escape hatch is introduced, and a fresh Lean
REPL recompiles the complete candidate without ``sorry``.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
from typing import Any

from leansearchv2.imo_eval import load_imo_leanproofbench
from leansearchv2.prove import LeanInteractVerifier, split_sorry_proof_hole
from leansearchv2.prove.integrity import (
    find_forbidden_keywords,
    validate_proof_integrity,
)
from leansearchv2.prove.telemetry import USAGE_KEYS


ROOT = Path(__file__).resolve().parents[1]
CELL_DIRS = {
    "no_retrieval": "none",
    "leansearch_standard": "standard",
    "graph_standard": "graph",
    "leansearch_reasoning": "reasoning_adaptive",
    "graph_reasoning": "graph_reasoning_adaptive",
}
ADAPTIVE_MODES = {"reasoning_adaptive", "graph_reasoning_adaptive"}
DYNAMIC_MODES = {"standard", "graph", *ADAPTIVE_MODES}


def _json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _jsonl(path: Path) -> list[dict[str, Any]]:
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not all(isinstance(row, dict) for row in rows):
        raise ValueError(f"expected JSON objects: {path}")
    return rows


def _benchmark_contracts(
    benchmark: str,
) -> tuple[str, int, dict[str, tuple[str, str]]]:
    contracts: dict[str, tuple[str, str]] = {}
    if benchmark == "fate_h":
        rows = _jsonl(ROOT / "benchmark/FATE-H.jsonl")
        for index, row in enumerate(rows):
            problem_id = str(
                row.get("name") or row.get("problem_id") or f"row_{index}"
            )
            prefix = (
                str(row.get("header") or "") + str(row["formal_statement"])
            ).strip()
            if problem_id in contracts:
                raise ValueError(f"duplicate FATE-H id: {problem_id}")
            contracts[problem_id] = (prefix, "")
        label, expected_n = "FATE-H", 100
    elif benchmark in {"lean_imo_basic", "lean_imo_advanced"}:
        subset = benchmark.removeprefix("lean_imo_")
        rows = load_imo_leanproofbench(
            ROOT / "external/superhuman/imobench/lean_proof_bench.csv",
            subset=subset,
        )
        for row in rows:
            full_source = (
                f"{row.header.rstrip()}\n\n{row.formal_statement.strip()}"
                if row.header.strip()
                else row.formal_statement.strip()
            )
            contract = split_sorry_proof_hole(full_source)
            contracts[row.problem_id] = (contract.prefix, contract.suffix)
        label, expected_n = f"Lean-IMO-Bench {subset.title()}", 30
    else:
        ids = [
            line.strip()
            for line in (ROOT / "benchmark/MathlibMPR_Prop_ids.txt")
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        ]
        rows = {
            str(row["id"]): row
            for row in json.loads(
                (ROOT / "benchmark/MathlibMPR.json").read_text(encoding="utf-8")
            )
        }
        for problem_id in ids:
            contract = split_sorry_proof_hole(
                str(rows[problem_id]["formal_statement"])
            )
            contracts[problem_id] = (contract.prefix, contract.suffix)
        label, expected_n = "MathlibMPR-Prop", 50
    if len(contracts) != expected_n:
        raise ValueError(f"expected {expected_n} {label} problems, found {len(contracts)}")
    return label, expected_n, contracts


def _usage_sum(events: list[dict[str, Any]]) -> dict[str, int]:
    return {
        key: sum(int((event.get("usage_delta") or {}).get(key, 0)) for event in events)
        for key in USAGE_KEYS
    }


def _zero_usage(event: dict[str, Any]) -> bool:
    usage = event.get("usage_delta") or {}
    return all(int(usage.get(key, 0)) == 0 for key in USAGE_KEYS)


def _sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _audit_cell(
    label: str,
    path: Path,
    contracts: dict[str, tuple[str, str]],
    expected_n: int,
    expected_budget: dict[str, int],
    failure_memory_expected: bool,
) -> tuple[dict[str, Any], list[tuple[str, str, str]]]:
    summary = _json(path / "summary.json")
    rows = _jsonl(path / "per_problem.jsonl")
    errors: list[str] = []
    ids = [str(row.get("id")) for row in rows]
    modes = {str(row.get("retriever_mode")) for row in rows}
    mode = next(iter(modes)) if len(modes) == 1 else ""
    all_event_ids: set[str] = set()
    successful: list[tuple[str, str, str]] = []

    if len(rows) != expected_n:
        errors.append(f"expected {expected_n} rows, found {len(rows)}")
    if len(ids) != len(set(ids)) or set(ids) != set(contracts):
        errors.append(f"problem ids are not the exact {expected_n} benchmark ids")
    if len(modes) != 1:
        errors.append(f"mixed row modes: {sorted(modes)}")

    for row in rows:
        problem_id = str(row.get("id"))
        if problem_id not in contracts:
            continue
        if row.get("run_completed_normally") is not True:
            errors.append(f"{problem_id}: selected trajectory did not complete normally")
        if row.get("telemetry_valid") is not True:
            errors.append(f"{problem_id}: selected trajectory telemetry is invalid")

        budget = row.get("budget") or {}
        for key, expected in expected_budget.items():
            if int(budget.get(key, -1)) != expected:
                errors.append(f"{problem_id}: {key}={budget.get(key)!r}, expected {expected}")
        for used_key, max_key in (
            ("model_calls", "max_model_calls"),
            ("query_calls", "max_query_calls"),
            ("compiler_calls", "max_compiler_calls"),
        ):
            used = int(budget.get(used_key, -1))
            maximum = int(budget.get(max_key, -1))
            if used < 0 or maximum < 0 or used > maximum:
                errors.append(f"{problem_id}: invalid {used_key}={used}/{maximum}")
        if mode == "none" and int(budget.get("query_calls", -1)) != 0:
            errors.append(f"{problem_id}: no-retrieval trajectory used retrieval")

        attempts = list(row.get("attempts") or [])
        rounds = [int(attempt.get("round", -1)) for attempt in attempts]
        if not attempts or rounds != list(range(len(attempts))):
            errors.append(f"{problem_id}: attempts are empty or non-contiguous")
        compiler_calls = int(budget.get("compiler_calls", -1))
        if compiler_calls != len(attempts):
            errors.append(
                f"{problem_id}: compiler_calls={compiler_calls}, attempts={len(attempts)}"
            )
        query_calls = int(budget.get("query_calls", -1))
        memory = row.get("failure_memory") or {}
        memory_events = list(row.get("failure_memory_events") or [])
        blocked_events = [
            event
            for event in memory_events
            if event.get("type") == "failure_memory_action_blocked"
        ]
        if failure_memory_expected:
            if memory.get("single_trajectory") is not True:
                errors.append(f"{problem_id}: missing single-trajectory failure memory")
            if int(memory.get("prevented_repeated_actions", -1)) != len(blocked_events):
                errors.append(f"{problem_id}: blocked-action memory/event mismatch")
            if int(memory.get("failure_state_observations", -1)) != sum(
                event.get("type") == "failure_memory_observation"
                for event in memory_events
            ):
                errors.append(f"{problem_id}: failure-observation memory/event mismatch")
            if int(memory.get("duplicate_queries_suppressed", -1)) != sum(
                int(event.get("count", 0))
                for event in memory_events
                if event.get("type") == "duplicate_query_suppressed"
            ):
                errors.append(f"{problem_id}: duplicate-query memory/event mismatch")
        elif memory or memory_events:
            errors.append(f"{problem_id}: unexpected failure-memory state")
        if mode not in DYNAMIC_MODES and query_calls != 0:
            errors.append(f"{problem_id}: non-dynamic mode used query actions")
        if query_calls < 0 or query_calls > expected_budget["max_query_calls"]:
            errors.append(f"{problem_id}: invalid query-call count")
        expected_model_calls = len(attempts) + query_calls + len(blocked_events)
        if int(budget.get("model_calls", -1)) != expected_model_calls:
            errors.append(
                f"{problem_id}: model calls do not equal compiler candidates + "
                "query actions + memory-blocked exact candidates"
            )
        successes = [attempt for attempt in attempts if attempt.get("success") is True]
        if bool(successes) != (row.get("success") is True):
            errors.append(f"{problem_id}: row/attempt success mismatch")
        if successes and successes[-1].get("proof") != row.get("final_proof"):
            errors.append(f"{problem_id}: final proof is not the successful attempt")

        for attempt in attempts:
            proof = str(attempt.get("proof") or "")
            integrity = validate_proof_integrity(proof, *contracts[problem_id])
            if bool(attempt.get("integrity_valid")) != integrity.valid:
                errors.append(f"{problem_id}: stored/recomputed attempt integrity mismatch")
        if row.get("success") is True:
            proof = str(row.get("final_proof") or "")
            integrity = validate_proof_integrity(proof, *contracts[problem_id])
            if bool(row.get("statement_prefix_valid")) != integrity.statement_prefix_valid:
                errors.append(f"{problem_id}: stored/recomputed prefix validity mismatch")
            if bool(row.get("statement_suffix_valid")) != integrity.statement_suffix_valid:
                errors.append(f"{problem_id}: stored/recomputed suffix validity mismatch")
            if bool(row.get("proof_integrity_valid")) != integrity.valid:
                errors.append(f"{problem_id}: stored/recomputed proof integrity mismatch")
            successful.append((label, problem_id, proof))

        dynamic = [
            event
            for event in row.get("retrieval_trace") or []
            if str(event.get("source"))
            in {"adaptive_standard_search", "adaptive_graph_search"}
        ]
        if mode in DYNAMIC_MODES and len(dynamic) != int(budget.get("query_calls", -1)):
            errors.append(f"{problem_id}: retrieval trace/query budget mismatch")
        if any(len(event.get("dynamic_queries") or []) != 5 for event in dynamic):
            errors.append(f"{problem_id}: a dynamic retrieval action did not contain 5 queries")
        if [int(event.get("round", -1)) for event in dynamic] != list(
            range(1, query_calls + 1)
        ):
            errors.append(f"{problem_id}: dynamic query rounds are not contiguous")
        if mode in ADAPTIVE_MODES:
            reasoning = row.get("reasoning_trace") or {}
            if int(reasoning.get("branch_budget", -1)) != 2:
                errors.append(f"{problem_id}: reasoning branch budget is not 2")
            if any(reasoning.get("branch_errors") or []):
                errors.append(f"{problem_id}: reasoning prefetch branch error")

        trajectory_id = str(row.get("usage_trajectory_id") or "")
        events = list(row.get("api_call_events") or [])
        if not trajectory_id or not events:
            errors.append(f"{problem_id}: missing trajectory id or API events")
        if any(str(event.get("trajectory_id")) != trajectory_id for event in events):
            errors.append(f"{problem_id}: mixed trajectory ids in API events")
        event_ids = [str(event.get("event_id") or "") for event in events]
        if (
            any(not event_id for event_id in event_ids)
            or len(event_ids) != len(set(event_ids))
            or bool(all_event_ids.intersection(event_ids))
        ):
            errors.append(f"{problem_id}: missing or duplicate API event ids")
        all_event_ids.update(event_ids)
        for event in events:
            status = str(event.get("status"))
            if status not in {"ok", "cancelled"}:
                errors.append(f"{problem_id}: provider event status {status}")
            if status == "cancelled" and not _zero_usage(event):
                errors.append(f"{problem_id}: cancelled event has nonzero usage")
        proof_events = [event for event in events if event.get("phase") == "proof_stage"]
        reasoning_events = [
            event for event in events if event.get("phase") == "reasoning_prefetch"
        ]
        if _usage_sum(proof_events) != (row.get("proof_stage_api_usage") or {}):
            errors.append(f"{problem_id}: proof usage/event mismatch")
        if _usage_sum(reasoning_events) != (row.get("reasoning_api_usage") or {}):
            errors.append(f"{problem_id}: reasoning usage/event mismatch")
        event_cost = sum(float(event.get("cost_usd", 0.0)) for event in events)
        if abs(event_cost - float(row.get("total_api_cost_usd", 0.0))) > 1e-8:
            errors.append(f"{problem_id}: cost/event mismatch")
        prover_rounds = sorted(
            int(event["proof_round"])
            for event in proof_events
            if event.get("role") == "prover" and event.get("status") == "ok"
        )
        blocked_rounds = sorted(
            int(event.get("round", -1)) for event in blocked_events
        )
        if prover_rounds != sorted(rounds + blocked_rounds):
            errors.append(f"{problem_id}: prover event rounds do not match attempts")

    solved = sum(row.get("success") is True for row in rows)
    if summary.get("complete") is not True:
        errors.append("summary is not complete")
    if int(summary.get("target_n", -1)) != expected_n:
        errors.append(
            f"summary target_n={summary.get('target_n')!r}, expected {expected_n}"
        )
    if int(summary.get("solved", -1)) != solved:
        errors.append("summary solved count does not match rows")
    return (
        {
            "label": label,
            "path": str(path),
            "mode": mode,
            "n": len(rows),
            "solved_raw": solved,
            "total_api_cost_usd": sum(
                float(row.get("total_api_cost_usd", 0.0)) for row in rows
            ),
            "audit_pass": not errors,
            "audit_errors": errors,
        },
        successful,
    )


async def _run(args: argparse.Namespace) -> None:
    root = Path(args.input).resolve()
    benchmark_label, expected_n, contracts = _benchmark_contracts(args.benchmark)
    expected_budget = {
        "max_model_calls": args.max_model_calls,
        "max_query_calls": args.max_query_calls,
        "max_compiler_calls": args.max_compiler_calls,
    }
    cells: list[dict[str, Any]] = []
    records: list[tuple[str, str, str]] = []
    for label, directory in CELL_DIRS.items():
        payload, successes = _audit_cell(
            label,
            root / directory,
            contracts,
            expected_n,
            expected_budget,
            args.failure_memory,
        )
        cells.append(payload)
        records.extend(successes)

    unique: dict[tuple[str, str], list[str]] = {}
    for label, problem_id, proof in records:
        unique.setdefault((problem_id, proof), []).append(label)

    verifier = LeanInteractVerifier(
        project_dir=str(Path(args.lean_project_dir).resolve()),
        lean_version="v4.28.0-rc1",
        auto_build_project=False,
    )
    rechecked: dict[tuple[str, str], dict[str, Any]] = {}
    try:
        prewarm = await verifier.verify(
            "import Mathlib\nexample : True := by\n  trivial", timeout_s=args.timeout_s
        )
        if not prewarm.success or not prewarm.complete or prewarm.has_sorry:
            raise RuntimeError(f"Lean REPL prewarm failed: {prewarm.error_msg}")
        for index, ((problem_id, proof), labels) in enumerate(unique.items(), start=1):
            result = await verifier.verify(proof, timeout_s=args.timeout_s)
            integrity = validate_proof_integrity(proof, *contracts[problem_id])
            rechecked[(problem_id, proof)] = {
                "problem_id": problem_id,
                "labels": sorted(labels),
                "proof_sha256": _sha256(proof),
                "compiler_success": result.success,
                "compiler_complete": result.complete,
                "compiler_has_sorry": result.has_sorry,
                "compiler_error": result.error_msg,
                "immutable_prefix_valid": integrity.statement_prefix_valid,
                "immutable_suffix_valid": integrity.statement_suffix_valid,
                "proof_integrity_valid": integrity.valid,
                "forbidden_keywords": list(find_forbidden_keywords(proof)),
            }
            if index % 10 == 0 or index == len(unique):
                print(f"REVERIFY {index}/{len(unique)}", flush=True)
    finally:
        await verifier.close()

    rechecks = []
    for label, problem_id, proof in records:
        check = rechecked[(problem_id, proof)]
        integrity_eligible = (
            check["immutable_prefix_valid"] is True
            and check["immutable_suffix_valid"] is True
            and check["proof_integrity_valid"] is True
            and not check["forbidden_keywords"]
        )
        corrected_valid = (
            check["compiler_success"] is True
            and check["compiler_complete"] is True
            and check["compiler_has_sorry"] is False
            and integrity_eligible
        )
        rechecks.append({
            "label": label,
            **check,
            "integrity_eligible": integrity_eligible,
            "corrected_valid": corrected_valid,
        })

    unexpected_recheck_failures = [
        row
        for row in rechecks
        if row["integrity_eligible"] is True and row["corrected_valid"] is not True
    ]
    corrected_records = sum(row["corrected_valid"] is True for row in rechecks)
    excluded_raw_successes = len(rechecks) - corrected_records

    payload = {
        "schema_version": 1,
        "benchmark": benchmark_label,
        "expected_problem_count": expected_n,
        "expected_budget": expected_budget,
        "status": "PASS"
        if all(cell["audit_pass"] for cell in cells)
        and not unexpected_recheck_failures
        else "FAIL",
        "corrected_definition": (
            "fresh Lean recompile, complete proof without sorry, exact immutable proof "
            "prefix and suffix, and no forbidden proof escape hatch"
        ),
        "cells": cells,
        "successful_records": len(records),
        "corrected_records": corrected_records,
        "excluded_raw_successes": excluded_raw_successes,
        "unexpected_recheck_failures": len(unexpected_recheck_failures),
        "unique_problem_proof_pairs": len(unique),
        "rechecks": sorted(rechecks, key=lambda row: (row["label"], row["problem_id"])),
    }
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(temporary, output)
    print(
        json.dumps(
            {
                "status": payload["status"],
                "cells": [
                    {"label": cell["label"], "n": cell["n"], "solved": cell["solved_raw"]}
                    for cell in cells
                ],
                "successful_records": len(records),
                "corrected_records": corrected_records,
                "excluded_raw_successes": excluded_raw_successes,
                "unexpected_recheck_failures": len(unexpected_recheck_failures),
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
        "--benchmark",
        choices=(
            "mathlibmpr_prop", "fate_h", "lean_imo_basic", "lean_imo_advanced",
        ),
        default="fate_h",
    )
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--lean-project-dir", default=str(ROOT / "external" / "Mathlib4")
    )
    parser.add_argument("--timeout-s", type=float, default=600.0)
    parser.add_argument("--max-model-calls", type=int, default=40)
    parser.add_argument("--max-query-calls", type=int, default=8)
    parser.add_argument("--max-compiler-calls", type=int, default=32)
    parser.add_argument("--failure-memory", action="store_true")
    asyncio.run(_run(parser.parse_args()))


if __name__ == "__main__":
    main()
