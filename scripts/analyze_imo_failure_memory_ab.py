#!/usr/bin/env python3
"""Audit and compare frozen IMO Basic30 A versus A2 failure memory."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml

from analyze_imo_free_multiroute_ab import (
    _arm_payload,
    _map,
    _normalized_config,
    _paired_bootstrap,
    _read_json,
    _read_jsonl,
    _validity,
)
from audit_imo_compile_trajectories import audit


_FORBIDDEN_ROUTE_EVENTS = {
    "free_route_switch",
    "free_route_fork",
    "free_all_routes_stagnant",
    "free_multiroute_summary",
    "structured_repair_feedback",
    "structured_route_switch",
    "structured_routes_exhausted",
}


def _summary(record: dict[str, Any]) -> dict[str, Any] | None:
    values = [
        event
        for event in record.get("events") or []
        if isinstance(event, dict)
        and event.get("type") == "free_failure_memory_summary"
    ]
    return values[0] if len(values) == 1 else None


def _success_event(record: dict[str, Any]) -> dict[str, Any] | None:
    values = [
        event
        for event in record.get("events") or []
        if isinstance(event, dict)
        and event.get("type") == "failure_memory_success"
    ]
    return values[0] if len(values) == 1 else None


def _stops_immediately_after_success(record: dict[str, Any]) -> bool:
    events = record.get("events") or []
    success_index = next(
        (
            index
            for index, event in enumerate(events)
            if isinstance(event, dict)
            and event.get("type") == "compiler"
            and (event.get("result") or {}).get("success") is True
        ),
        None,
    )
    if success_index is None:
        return not bool(record.get("success"))
    return not any(
        isinstance(event, dict)
        and event.get("type") in {"model", "compiler", "query"}
        for event in events[success_index + 1 :]
    )


def _a2_memory_statistics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    per_problem: list[dict[str, Any]] = []
    for row in sorted(rows, key=lambda item: str(item["problem_id"])):
        summary = _summary(row)
        if summary is None:
            continue
        success = _success_event(row)
        per_problem.append(
            {
                "problem_id": row["problem_id"],
                "success": bool(row.get("success")),
                "unique_failure_states": int(
                    summary.get("unique_failure_states", 0)
                ),
                "failure_state_observations": int(
                    summary.get("failure_state_observations", 0)
                ),
                "repeated_state_observations": int(
                    summary.get("repeated_state_observations", 0)
                ),
                "dead_end_prompts": int(summary.get("dead_end_prompts", 0)),
                "prevented_repeated_actions": int(
                    summary.get("prevented_repeated_actions", 0)
                ),
                "duplicate_queries_suppressed": int(
                    summary.get("duplicate_queries_suppressed", 0)
                ),
                "success_after_dead_end_prompt": bool(
                    success and success.get("after_dead_end_prompt")
                ),
                "changed_action_after_dead_end": bool(
                    success and success.get("changed_action_after_dead_end")
                ),
            }
        )
    return {
        "prevented_repeated_actions": sum(
            row["prevented_repeated_actions"] for row in per_problem
        ),
        "duplicate_queries_suppressed": sum(
            row["duplicate_queries_suppressed"] for row in per_problem
        ),
        "dead_end_prompts": sum(row["dead_end_prompts"] for row in per_problem),
        "repeated_state_observations": sum(
            row["repeated_state_observations"] for row in per_problem
        ),
        "successes_after_dead_end_prompt": [
            row["problem_id"]
            for row in per_problem
            if row["success_after_dead_end_prompt"]
        ],
        "successes_after_dead_end_changed_action": [
            row["problem_id"]
            for row in per_problem
            if row["success_after_dead_end_prompt"]
            and row["changed_action_after_dead_end"]
        ],
        "per_problem": per_problem,
    }


def _a2_validity(rows: list[dict[str, Any]]) -> dict[str, Any]:
    summaries = [_summary(row) for row in rows]
    observations = [
        event
        for row in rows
        for event in row.get("events") or []
        if isinstance(event, dict)
        and event.get("type") == "failure_memory_observation"
    ]
    required_state_keys = {
        "primary_error_category",
        "normalized_error",
        "unresolved_goals",
        "key_local_context",
        "failed_tactic",
        "failed_declarations",
        "related_code_snippet",
        "state_fingerprint",
    }
    checks = {
        "one_memory_summary_per_problem": all(item is not None for item in summaries),
        "single_trajectory_declared": all(
            item is not None and item.get("single_trajectory") is True
            for item in summaries
        ),
        "no_route_or_structured_events": all(
            not isinstance(event, dict)
            or event.get("type") not in _FORBIDDEN_ROUTE_EVENTS
            for row in rows
            for event in row.get("events") or []
        ),
        "formal_failure_material_complete": bool(observations)
        and all(
            required_state_keys <= set(event.get("state") or {})
            and isinstance((event.get("state") or {}).get("unresolved_goals"), list)
            and isinstance(
                (event.get("state") or {}).get("key_local_context"), list
            )
            and isinstance(
                (event.get("state") or {}).get("related_code_snippet"), list
            )
            and isinstance(event.get("modification"), dict)
            for event in observations
        ),
        "best_and_latest_feedback_saved": all(
            item is not None
            and (
                int(item.get("failure_state_observations", 0)) == 0
                or (
                    isinstance(item.get("best_proof"), str)
                    and isinstance(item.get("best_snapshot"), dict)
                    and isinstance(item.get("latest_compiler_feedback"), dict)
                )
            )
            for item in summaries
        ),
        "success_stops_immediately": all(
            _stops_immediately_after_success(row) for row in rows
        ),
    }
    return {"pass": all(checks.values()), "checks": checks}


def analyze(
    *,
    a_dir: Path,
    a2_dir: Path,
    resamples: int,
    seed: int,
) -> dict[str, Any]:
    a_rows = _read_jsonl(a_dir / "per_problem.jsonl")
    a2_rows = _read_jsonl(a2_dir / "per_problem.jsonl")
    a_summary = _read_json(a_dir / "summary.json")
    a2_summary = _read_json(a2_dir / "summary.json")
    a_config = yaml.safe_load(
        (a_dir / "config.snapshot.yaml").read_text(encoding="utf-8")
    )
    a2_config = yaml.safe_load(
        (a2_dir / "config.snapshot.yaml").read_text(encoding="utf-8")
    )
    a_map = _map(a_rows)
    a2_map = _map(a2_rows)
    if set(a_map) != set(a2_map):
        raise ValueError("A/A2 problem ID sets differ")
    ids = sorted(a_map)
    a_audit = audit(a_rows, source=a_dir / "per_problem.jsonl")
    a2_audit = audit(a2_rows, source=a2_dir / "per_problem.jsonl")
    a_payload = _arm_payload(a_rows, a_summary, a_audit)
    a2_payload = _arm_payload(a2_rows, a2_summary, a2_audit)
    a2_payload["failure_memory_statistics"] = _a2_memory_statistics(a2_rows)
    a_solved = set(a_payload["solved_problem_ids"])
    a2_solved = set(a2_payload["solved_problem_ids"])
    a_audit_map = {str(row["problem_id"]): row for row in a_audit["per_problem"]}
    a2_audit_map = {
        str(row["problem_id"]): row for row in a2_audit["per_problem"]
    }
    memory_map = {
        str(row["problem_id"]): row
        for row in a2_payload["failure_memory_statistics"]["per_problem"]
    }
    per_problem = []
    for problem_id in ids:
        left = a_audit_map[problem_id]
        right = a2_audit_map[problem_id]
        per_problem.append(
            {
                "problem_id": problem_id,
                "A_success": left["success"],
                "A2_success": right["success"],
                "A_first_success_model_call": left["first_success_model_call"],
                "A2_first_success_model_call": right["first_success_model_call"],
                "A_first_success_compiler_call": left[
                    "first_success_compiler_call"
                ],
                "A2_first_success_compiler_call": right[
                    "first_success_compiler_call"
                ],
                "A_terminal_model_calls": left["model_calls"],
                "A2_terminal_model_calls": right["model_calls"],
                "A_terminal_compiler_calls": left["compiler_calls"],
                "A2_terminal_compiler_calls": right["compiler_calls"],
                "A_query_calls": int(a_map[problem_id].get("query_calls", 0)),
                "A2_query_calls": int(a2_map[problem_id].get("query_calls", 0)),
                "A_cost_usd": a_payload["per_problem_cost_usd"][problem_id],
                "A2_cost_usd": a2_payload["per_problem_cost_usd"][problem_id],
                **memory_map[problem_id],
            }
        )
    bootstraps = {
        "solved_rate_delta": _paired_bootstrap(
            [float(a_audit_map[item]["success"]) for item in ids],
            [float(a2_audit_map[item]["success"]) for item in ids],
            resamples=resamples,
            seed=seed,
        ),
        "terminal_model_call_delta": _paired_bootstrap(
            [float(a_map[item]["model_calls"]) for item in ids],
            [float(a2_map[item]["model_calls"]) for item in ids],
            resamples=resamples,
            seed=seed + 1,
        ),
        "terminal_compiler_call_delta": _paired_bootstrap(
            [float(a_map[item]["compiler_calls"]) for item in ids],
            [float(a2_map[item]["compiler_calls"]) for item in ids],
            resamples=resamples,
            seed=seed + 2,
        ),
        "cost_delta_usd": _paired_bootstrap(
            [a_payload["per_problem_cost_usd"][item] for item in ids],
            [a2_payload["per_problem_cost_usd"][item] for item in ids],
            resamples=resamples,
            seed=seed + 3,
        ),
    }
    reductions = {
        "repeated_error_ratio": 1
        - a2_payload["repeated_error_ratio"]
        / max(a_payload["repeated_error_ratio"], 1e-12),
        "model_calls": 1
        - a2_payload["totals"]["model_calls"]
        / max(a_payload["totals"]["model_calls"], 1),
        "compiler_calls": 1
        - a2_payload["totals"]["compiler_calls"]
        / max(a_payload["totals"]["compiler_calls"], 1),
        "reference_cost": 1
        - a2_payload["reference_cost_usd"]
        / max(a_payload["reference_cost_usd"], 1e-12),
    }
    accuracy_gate = (
        a2_payload["solved"] >= 13
        and a2_payload["reference_cost_usd"] <= a_payload["reference_cost_usd"]
    )
    efficiency_gate = a2_payload["solved"] >= 12 and any(
        value >= 0.20 for value in reductions.values()
    )
    matched = _normalized_config(a_config) == _normalized_config(a2_config)
    validity = {
        "A": _validity(
            a_rows,
            a_summary,
            expected_mode="free",
            require_route_audit=False,
        ),
        "A2": _validity(
            a2_rows,
            a2_summary,
            expected_mode="free_failure_memory",
            require_route_audit=False,
        ),
        "A2_failure_memory": _a2_validity(a2_rows),
        "matched_non_strategy_config": matched,
    }
    validity_pass = (
        validity["A"]["pass"]
        and validity["A2"]["pass"]
        and validity["A2_failure_memory"]["pass"]
        and matched
    )
    return {
        "schema_version": 1,
        "status": "PASS" if validity_pass else "AUDIT_FAILED",
        "n": len(ids),
        "arms": {"A_free": a_payload, "A2_failure_memory": a2_payload},
        "paired": {
            "A2_minus_A_solved": a2_payload["solved"] - a_payload["solved"],
            "A_only_successes": sorted(a_solved - a2_solved),
            "A2_only_successes": sorted(a2_solved - a_solved),
            "shared_successes": sorted(a_solved & a2_solved),
            "per_problem": per_problem,
            "repeated_error_ratio_delta": a2_payload["repeated_error_ratio"]
            - a_payload["repeated_error_ratio"],
            **bootstraps,
        },
        "gate": {
            "accuracy_and_cost_gate_pass": accuracy_gate,
            "efficiency_gate_pass": efficiency_gate,
            "relative_reductions": reductions,
            "acceptance_pass": validity_pass and (accuracy_gate or efficiency_gate),
        },
        "validity": validity,
        "source": {"A_dir": str(a_dir), "A2_dir": str(a2_dir)},
    }


def _render(result: dict[str, Any]) -> str:
    a = result["arms"]["A_free"]
    a2 = result["arms"]["A2_failure_memory"]
    memory = a2["failure_memory_statistics"]
    lines = [
        "# Gemini 3.1 Pro A versus A2 problem-level failure memory",
        "",
        f"Validity: **{result['status']}**",
        "",
        "| Arm | solved | solve@8 | solve@16 | solve@32 | model | compiler | query | cost | cost/success |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| A free | {a['solved']} | {a['solve_at']['8']} | {a['solve_at']['16']} | {a['solve_at']['32']} | {a['totals']['model_calls']} | {a['totals']['compiler_calls']} | {a['totals']['query_calls']} | ${a['reference_cost_usd']:.2f} | ${a['reference_cost_per_success_usd']:.2f} |",
        f"| A2 memory | {a2['solved']} | {a2['solve_at']['8']} | {a2['solve_at']['16']} | {a2['solve_at']['32']} | {a2['totals']['model_calls']} | {a2['totals']['compiler_calls']} | {a2['totals']['query_calls']} | ${a2['reference_cost_usd']:.2f} | ${a2['reference_cost_per_success_usd']:.2f} |",
        "",
        f"A2-only: {', '.join(result['paired']['A2_only_successes']) or 'none'}",
        "",
        f"A-only: {', '.join(result['paired']['A_only_successes']) or 'none'}",
        "",
        f"Prevented repeated actions: {memory['prevented_repeated_actions']}",
        "",
        "Successes after a dead-end prompt and changed action: "
        + (", ".join(memory["successes_after_dead_end_changed_action"]) or "none"),
        "",
        f"Acceptance: **{result['gate']['acceptance_pass']}**",
        "",
        "## Per-problem success and memory",
        "",
        "| Problem | A first model/compiler | A2 first model/compiler | A2 cost | repeated states | blocked actions | dead-end prompts |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in result["paired"]["per_problem"]:
        left = (
            f"{row['A_first_success_model_call']}/{row['A_first_success_compiler_call']}"
            if row["A_success"]
            else "—"
        )
        right = (
            f"{row['A2_first_success_model_call']}/{row['A2_first_success_compiler_call']}"
            if row["A2_success"]
            else "—"
        )
        lines.append(
            f"| {row['problem_id']} | {left} | {right} | "
            f"${row['A2_cost_usd']:.3f} | {row['repeated_state_observations']} | "
            f"{row['prevented_repeated_actions']} | {row['dead_end_prompts']} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--a-dir", required=True)
    parser.add_argument("--a2-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--resamples", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=20260808)
    args = parser.parse_args()
    result = analyze(
        a_dir=Path(args.a_dir).resolve(),
        a2_dir=Path(args.a2_dir).resolve(),
        resamples=args.resamples,
        seed=args.seed,
    )
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    (output / "comparison.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (output / "comparison.md").write_text(_render(result), encoding="utf-8")
    print(
        json.dumps(
            {
                "status": result["status"],
                "A_solved": result["arms"]["A_free"]["solved"],
                "A2_solved": result["arms"]["A2_failure_memory"]["solved"],
                "gate": result["gate"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
