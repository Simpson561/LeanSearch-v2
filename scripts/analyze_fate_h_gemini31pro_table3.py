#!/usr/bin/env python3
"""Audit FATE-H selected trajectories and compute exact reflection-cutoff cost."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from typing import Any

from leansearchv2.prove.integrity import find_forbidden_keywords
from leansearchv2.prove.telemetry import USAGE_KEYS, usage_cost_usd


ROOT = Path(__file__).resolve().parents[1]
KS = (8, 16, 32)
CELL_DIRS = {
    "no_retrieval": "none",
    "leansearch_standard": "standard",
    "graph_standard": "graph",
    "leansearch_reasoning": "reasoning_adaptive",
    "graph_reasoning": "graph_reasoning_adaptive",
}


def _jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _sum_usage(items: list[dict[str, int]]) -> dict[str, int]:
    return {key: sum(int(item.get(key, 0)) for item in items) for key in USAGE_KEYS}


def _zero_usage(value: dict[str, Any]) -> bool:
    return all(int(value.get(key, 0)) == 0 for key in USAGE_KEYS)


def _client_key(event: dict[str, Any]) -> tuple[Any, ...]:
    """Identify the underlying LLM client represented by an event.

    Proof query/prover wrappers share one client.  Reasoning creates one client
    per branch and role.  This distinction is needed to reconstruct discarded
    legacy trajectories whose concurrent snapshot deltas were invalid.
    """

    if event.get("phase") == "proof_stage":
        return ("proof_stage_shared_client",)
    return (
        event.get("phase"),
        event.get("branch_index"),
        event.get("role"),
    )


def _reconstruct_client_aggregate_usage(events: list[dict[str, Any]]) -> dict[str, int]:
    """Recover aggregate response usage without summing overlapping snapshots.

    Each event stores the underlying client's cumulative ``usage_after``.  The
    componentwise maximum within a client is therefore its aggregate usage at
    the end of the recorded trajectory.  Summing those maxima across distinct
    clients is valid for both current telemetry and the discarded smoke runs
    produced before task-local usage observers were introduced.
    """

    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for event in events:
        grouped[_client_key(event)].append(event)
    return {
        key: sum(
            max(int((event.get("usage_after") or {}).get(key, 0)) for event in group)
            for group in grouped.values()
        )
        for key in USAGE_KEYS
    }


def _success_round(row: dict[str, Any], *, no_escape: bool) -> int | None:
    candidates = []
    for attempt in row.get("attempts") or []:
        if attempt.get("success") is not True:
            continue
        if no_escape:
            # FATE-H's corrected protocol is stricter than merely compiling:
            # the immutable benchmark prefix must survive and the generated
            # proof body must not introduce an escape hatch.  The runner stores
            # the combined result per attempt; recomputing forbidden keywords
            # here is an additional consistency guard.
            if attempt.get("integrity_valid") is not True:
                continue
            if find_forbidden_keywords(str(attempt.get("proof") or "")):
                continue
        candidates.append(int(attempt["round"]))
    return min(candidates) if candidates else None


def _audit_cell(path: Path, expected_ids: set[str], require_complete: bool) -> dict[str, Any]:
    rows = _jsonl(path / "per_problem.jsonl")
    errors: list[str] = []
    ids = [str(row.get("id")) for row in rows]
    if len(ids) != len(set(ids)) or not set(ids) <= expected_ids:
        errors.append("duplicate or unknown problem ids")
    if require_complete and set(ids) != expected_ids:
        errors.append(f"expected 100 exact ids, found {len(ids)}")

    selected_event_ids: set[str] = set()
    selected_trajectory_ids: set[str] = set()
    for row in rows:
        problem_id = str(row["id"])
        if row.get("run_completed_normally") is not True or row.get("telemetry_valid") is not True:
            errors.append(f"{problem_id}: selected row is not a normal telemetry-valid trajectory")
        trajectory_id = str(row.get("usage_trajectory_id") or "")
        selected_trajectory_ids.add(trajectory_id)
        events = list(row.get("api_call_events") or [])
        if not events:
            errors.append(f"{problem_id}: no per-call events")
        if any(str(event.get("trajectory_id")) != trajectory_id for event in events):
            errors.append(f"{problem_id}: mixed trajectory ids")
        event_ids = [str(event.get("event_id")) for event in events]
        if len(event_ids) != len(set(event_ids)) or selected_event_ids.intersection(event_ids):
            errors.append(f"{problem_id}: duplicate event ids")
        selected_event_ids.update(event_ids)
        for event in events:
            status = str(event.get("status"))
            if status not in {"ok", "cancelled"}:
                errors.append(f"{problem_id}: non-normal event status {status}")
            if status == "cancelled" and not _zero_usage(event.get("usage_delta") or {}):
                errors.append(f"{problem_id}: cancelled event has nonzero usage")

        proof_events = [event for event in events if event.get("phase") == "proof_stage"]
        reasoning_events = [event for event in events if event.get("phase") == "reasoning_prefetch"]
        proof_usage = _sum_usage([event.get("usage_delta") or {} for event in proof_events])
        reasoning_usage = _sum_usage([event.get("usage_delta") or {} for event in reasoning_events])
        if proof_usage != (row.get("proof_stage_api_usage") or {}):
            errors.append(f"{problem_id}: proof usage mismatch")
        if reasoning_usage != (row.get("reasoning_api_usage") or {}):
            errors.append(f"{problem_id}: reasoning usage mismatch")
        event_cost = sum(float(event.get("cost_usd", 0.0)) for event in events)
        if abs(event_cost - float(row.get("total_api_cost_usd", 0.0))) > 1e-8:
            errors.append(f"{problem_id}: event cost mismatch")

        attempts = list(row.get("attempts") or [])
        rounds = [int(attempt["round"]) for attempt in attempts]
        if rounds != list(range(len(attempts))):
            errors.append(f"{problem_id}: non-contiguous proof attempts")
        blocked_events = [
            event
            for event in row.get("failure_memory_events") or []
            if event.get("type") == "failure_memory_action_blocked"
        ]
        blocked_rounds = sorted(int(event["round"]) for event in blocked_events)
        prevented = int(
            (row.get("failure_memory") or {}).get("prevented_repeated_actions", 0)
        )
        if prevented != len(blocked_events):
            errors.append(
                f"{problem_id}: Failure Memory prevented-action count does not "
                "match blocked-event records"
            )
        prover_rounds = sorted(
            int(event["proof_round"])
            for event in proof_events
            if event.get("role") == "prover" and event.get("status") == "ok"
        )
        # A normal prover response is either compiled and recorded in
        # ``attempts`` or intercepted by Failure Memory as an exact known
        # failure.  Intercepted responses intentionally do not consume the
        # compiler budget and therefore have no attempt row.  Audit the exact
        # multiset against the durable blocked-action records instead of
        # assuming a one-to-one prover/compiler relationship.
        expected_prover_rounds = sorted(rounds + blocked_rounds)
        if prover_rounds != expected_prover_rounds:
            errors.append(
                f"{problem_id}: prover-event rounds do not match compiler "
                "attempts plus Failure Memory blocked actions"
            )

    pass_at_k: dict[str, Any] = {}
    pass_at_k_no_escape: dict[str, Any] = {}
    cost_at_k: dict[str, Any] = {}
    for k in KS:
        raw_ids = sorted(
            str(row["id"])
            for row in rows
            if (_success_round(row, no_escape=False) is not None)
            and int(_success_round(row, no_escape=False)) <= k  # type: ignore[arg-type]
        )
        corrected_ids = sorted(
            str(row["id"])
            for row in rows
            if (_success_round(row, no_escape=True) is not None)
            and int(_success_round(row, no_escape=True)) <= k  # type: ignore[arg-type]
        )
        retained_events = [
            event
            for row in rows
            for event in row.get("api_call_events") or []
            if event.get("phase") == "reasoning_prefetch"
            or (
                event.get("phase") == "proof_stage"
                and event.get("proof_round") is not None
                and int(event["proof_round"]) <= k
            )
        ]
        total_cost = sum(float(event.get("cost_usd", 0.0)) for event in retained_events)
        pass_at_k[str(k)] = {"solved": len(raw_ids), "accuracy": len(raw_ids) / max(len(rows), 1), "solved_ids": raw_ids}
        pass_at_k_no_escape[str(k)] = {"solved": len(corrected_ids), "accuracy": len(corrected_ids) / max(len(rows), 1), "solved_ids": corrected_ids}
        cost_at_k[str(k)] = {
            "total_api_cost_usd": total_cost,
            "api_requests": sum(int((event.get("usage_delta") or {}).get("requests", 0)) for event in retained_events),
            "cost_per_no_escape_success_usd": total_cost / len(corrected_ids) if corrected_ids else None,
        }

    total_cost = sum(float(row.get("total_api_cost_usd", 0.0)) for row in rows)
    if rows and abs(cost_at_k["32"]["total_api_cost_usd"] - total_cost) > 1e-8:
        errors.append("pass@32 event cost does not reproduce selected total cost")
    return {
        "path": str(path),
        "n": len(rows),
        "audit_pass": not errors,
        "audit_errors": errors,
        "pass_at_k": pass_at_k,
        "pass_at_k_no_escape": pass_at_k_no_escape,
        "cost_at_k": cost_at_k,
        "selected_total_api_cost_usd": total_cost,
        "selected_event_ids": sorted(selected_event_ids),
        "selected_trajectory_ids": sorted(selected_trajectory_ids),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--allow-incomplete", action="store_true")
    args = parser.parse_args()
    root = Path(args.input).resolve()
    benchmark_rows = _jsonl(ROOT / "benchmark/FATE-H.jsonl")
    expected_ids = {str(row.get("name") or row.get("problem_id")) for row in benchmark_rows}
    if len(expected_ids) != 100:
        raise RuntimeError("FATE-H does not contain exactly 100 unique ids")

    cells = {
        label: _audit_cell(root / directory, expected_ids, not args.allow_incomplete)
        for label, directory in CELL_DIRS.items()
    }
    global_events = _jsonl(root / "api_call_events.jsonl")
    selected_event_ids = {
        event_id for cell in cells.values() for event_id in cell["selected_event_ids"]
    }
    unselected_events = [
        event for event in global_events if str(event.get("event_id")) not in selected_event_ids
    ]
    unselected_by_trajectory: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for event in unselected_events:
        unselected_by_trajectory[str(event.get("trajectory_id") or "")].append(event)
    unselected_reconstructed_usage = _sum_usage(
        [_reconstruct_client_aggregate_usage(events) for events in unselected_by_trajectory.values()]
    )
    unselected_reconstructed_cost = usage_cost_usd(unselected_reconstructed_usage)
    unselected_event_cost_sum = sum(
        float(event.get("cost_usd", 0.0)) for event in unselected_events
    )
    report = {
        "schema_version": 1,
        "benchmark": "FATE-H",
        "expected_n": 100,
        "complete": all(cell["n"] == 100 for cell in cells.values()),
        "audit_pass": all(cell["audit_pass"] for cell in cells.values()),
        "cutoff_definition": "round 0 initial proof plus reflection rounds 1..k; retrieval does not consume k",
        "corrected_definition": (
            "paper compiler-success plus exact immutable FATE-H statement prefix "
            "and exclusion of generated proof escape hatches"
        ),
        "cost_definition": "exact response-reported per-call usage retained through proof_round <= k; fixed reasoning prefetch included",
        "cells": cells,
        "global_cost_ledger": {
            "events": len(global_events),
            "selected_normal_events": len(selected_event_ids),
            "unselected_or_incomplete_events": len(unselected_events),
            "selected_normal_cost_usd": sum(cell["selected_total_api_cost_usd"] for cell in cells.values()),
            "unselected_or_incomplete_trajectories": len(unselected_by_trajectory),
            "unselected_or_incomplete_usage_reconstructed": unselected_reconstructed_usage,
            "unselected_or_incomplete_cost_usd": unselected_reconstructed_cost,
            "unselected_event_cost_sum_usd_untrusted": unselected_event_cost_sum,
            "unselected_cost_method": (
                "componentwise maximum cumulative usage_after per underlying client, "
                "then sum across clients; avoids legacy concurrent-snapshot double counting"
            ),
        },
    }
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "complete": report["complete"],
        "audit_pass": report["audit_pass"],
        "n": {label: cell["n"] for label, cell in cells.items()},
        "output": str(output),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
