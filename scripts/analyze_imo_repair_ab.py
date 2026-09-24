#!/usr/bin/env python3
"""Audit and compare the preregistered free-vs-structured IMO repair A/B."""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import statistics
from pathlib import Path
from typing import Any

import yaml

from audit_imo_compile_trajectories import _compile_attempts, audit


KS = (8, 16, 32)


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
        raise ValueError(f"expected JSON objects: {path}")
    return rows


def _percentile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    position = probability * (len(ordered) - 1)
    low = math.floor(position)
    high = math.ceil(position)
    if low == high:
        return ordered[low]
    fraction = position - low
    return ordered[low] * (1 - fraction) + ordered[high] * fraction


def _paired_bootstrap(
    left: list[float],
    right: list[float],
    *,
    resamples: int,
    seed: int,
) -> dict[str, Any]:
    if not left or len(left) != len(right):
        raise ValueError("paired bootstrap requires equal non-empty vectors")
    deltas = [right[index] - left[index] for index in range(len(left))]
    generator = random.Random(seed)
    draws = [
        statistics.fmean(deltas[generator.randrange(len(deltas))] for _ in deltas)
        for _ in range(resamples)
    ]
    return {
        "direction": "structured_minus_free",
        "observed_mean_delta": statistics.fmean(deltas),
        "ci_95": [_percentile(draws, 0.025), _percentile(draws, 0.975)],
        "resamples": resamples,
        "seed": seed,
    }


def _solve_at(audit_payload: dict[str, Any], k: int) -> int:
    return sum(
        row["first_success_model_call"] is not None
        and int(row["first_success_model_call"]) <= k
        for row in audit_payload["per_problem"]
    )


def _record_map(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    result = {str(row.get("problem_id")): row for row in rows}
    if len(result) != len(rows):
        raise ValueError("duplicate problem IDs")
    return result


def _audit_map(payload: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(row["problem_id"]): row for row in payload["per_problem"]}


def _normalized_config(config: dict[str, Any]) -> dict[str, Any]:
    normalized = copy.deepcopy(config)
    experiment = normalized.get("experiment") or {}
    experiment.pop("arm", None)
    experiment.pop("output_dir", None)
    protocol = normalized.get("protocol") or {}
    protocol.pop("prompt_template", None)
    protocol.pop("repair_strategy", None)
    return normalized


def _successful_compiler_result(record: dict[str, Any]) -> dict[str, Any] | None:
    for event in record.get("events") or []:
        if not isinstance(event, dict) or event.get("type") != "compiler":
            continue
        result = event.get("result") or {}
        if (
            result.get("success") is True
            and result.get("complete") is True
            and result.get("has_sorry") is False
            and result.get("rejected") is False
            and result.get("failure_kind") == "none"
        ):
            return result
    return None


def _validity(
    *,
    rows: list[dict[str, Any]],
    summary: dict[str, Any],
    expected_mode: str,
) -> dict[str, Any]:
    ids = [str(row.get("problem_id")) for row in rows]
    model_events = [
        event
        for row in rows
        for event in row.get("events") or []
        if isinstance(event, dict) and event.get("type") == "model"
    ]
    query_events = [
        event
        for row in rows
        for event in row.get("events") or []
        if isinstance(event, dict) and event.get("type") == "query"
    ]
    success_rows = [row for row in rows if row.get("success") is True]
    checks = {
        "n_is_30": len(rows) == 30,
        "unique_ids": len(ids) == len(set(ids)),
        "basic_only": all(value.startswith("PB-Basic-") for value in ids),
        "summary_complete": summary.get("complete") is True,
        "no_infrastructure_errors": all(
            row.get("status") != "infrastructure_error" for row in rows
        ),
        "all_successes_have_audited_compiler_event": all(
            _successful_compiler_result(row) is not None for row in success_rows
        ),
        "record_success_matches_compiler_evidence": all(
            bool(row.get("success"))
            == (_successful_compiler_result(row) is not None)
            for row in rows
        ),
        "all_model_calls_within_32": all(
            int(row.get("model_calls", 0)) <= 32 for row in rows
        ),
        "all_compiler_calls_within_32": all(
            int(row.get("compiler_calls", 0)) <= 32 for row in rows
        ),
        "all_query_calls_within_8": all(
            int(row.get("query_calls", 0)) <= 8 for row in rows
        ),
        "all_model_events_high": bool(model_events)
        and all((event.get("sampling") or {}).get("thinking_level") == "HIGH" for event in model_events),
        "all_model_events_max_tokens_65536": bool(model_events)
        and all((event.get("sampling") or {}).get("max_tokens") == 65536 for event in model_events),
        "all_model_events_temperature_omitted": bool(model_events)
        and all((event.get("sampling") or {}).get("temperature") is None for event in model_events),
        "web_search_disabled_and_unused": bool(model_events)
        and all(
            (event.get("provider_metadata") or {}).get("google_search_enabled") is False
            and not (event.get("provider_metadata") or {}).get("google_search_queries")
            for event in model_events
        ),
        "all_successful_queries_within_top50": all(
            len((event.get("result") or {}).get("results") or []) <= 50
            for event in query_events
            if not (event.get("result") or {}).get("error")
        ),
        "config_hash_matches_summary": all(
            row.get("config_hash") == summary.get("protocol_hash") for row in rows
        ),
        "repair_mode_matches": (summary.get("repair_strategy") or {}).get("mode")
        == expected_mode,
    }
    return {
        "pass": all(checks.values()),
        "checks": checks,
        "model_events": len(model_events),
        "query_events": len(query_events),
        "successes": len(success_rows),
    }


def _route_statistics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    switches = [
        event
        for row in rows
        for event in row.get("events") or []
        if isinstance(event, dict) and event.get("type") == "structured_route_switch"
    ]
    exhausted = [
        str(row.get("problem_id"))
        for row in rows
        if any(
            isinstance(event, dict) and event.get("type") == "structured_routes_exhausted"
            for event in row.get("events") or []
        )
    ]
    feedback = [
        event
        for row in rows
        for event in row.get("events") or []
        if isinstance(event, dict) and event.get("type") == "structured_repair_feedback"
    ]
    within_route_edits: dict[str, int] = {}
    edits_by_action: dict[str, dict[str, int]] = {}
    within_route_repeated = 0
    for event in feedback:
        item = event.get("feedback") or {}
        action = str(item.get("action") or "unknown")
        edit = item.get("proof_edit_from_previous") or {}
        kind = str(edit.get("kind") or "unknown")
        if kind != "initial":
            within_route_edits[kind] = within_route_edits.get(kind, 0) + 1
            by_action = edits_by_action.setdefault(action, {})
            by_action[kind] = by_action.get(kind, 0) + 1
        within_route_repeated += int(item.get("same_error_repeat_count", 0) > 1)
    return {
        "feedback_events": len(feedback),
        "route_switches": len(switches),
        "problems_with_route_switch": sorted(
            {
                str(row.get("problem_id"))
                for row in rows
                if any(
                    isinstance(event, dict)
                    and event.get("type") == "structured_route_switch"
                    for event in row.get("events") or []
                )
            }
        ),
        "routes_exhausted_problem_ids": sorted(exhausted),
        "feedback_action_counts": {
            action: sum(
                (event.get("feedback") or {}).get("action") == action
                for event in feedback
            )
            for action in ("local_patch", "switch_route", "stop_routes_exhausted")
        },
        "within_route_proof_edit_counts": within_route_edits,
        "within_route_proof_edit_counts_by_feedback_action": edits_by_action,
        "within_route_repeated_error_occurrences": within_route_repeated,
        "within_route_repeated_error_ratio_over_failed_compiles": (
            within_route_repeated / len(feedback) if feedback else 0.0
        ),
        "interpretation_note": (
            "The global audit compares consecutive proof submissions across route "
            "resets; within-route counts use host feedback state and therefore do "
            "not label a deliberate route switch as an accidental full rewrite."
        ),
    }


def _repair_cases(
    structured_rows: list[dict[str, Any]],
    structured_audit: dict[str, Any],
) -> list[dict[str, Any]]:
    audit_rows = _audit_map(structured_audit)
    cases: list[dict[str, Any]] = []
    for record in sorted(structured_rows, key=lambda row: row["problem_id"]):
        problem_id = str(record["problem_id"])
        if not record.get("success") or not audit_rows[problem_id]["repaired_after_failure"]:
            continue
        attempts = _compile_attempts(record)
        success_index = next(
            index for index, attempt in enumerate(attempts) if attempt["success"]
        )
        if success_index == 0:
            continue
        previous = attempts[success_index - 1]
        success = attempts[success_index]
        switches = sum(
            event.get("type") == "structured_route_switch"
            for event in record.get("events") or []
            if isinstance(event, dict)
        )
        cases.append(
            {
                "problem_id": problem_id,
                "first_success_model_call": success["model_call"],
                "first_success_compiler_call": success["compiler_call"],
                "route_switches_before_success": switches,
                "last_failure_category": previous["primary_error_category"],
                "last_failure_normalized_error": previous["normalized_error"],
                "successful_edit_kind": success["proof_edit"]["kind"],
                "successful_edit": success["proof_edit"],
                "previous_failed_proof": previous["proof"],
                "successful_proof": success["proof"],
            }
        )
    return cases


def _render_markdown(result: dict[str, Any]) -> str:
    free = result["arms"]["free"]
    structured = result["arms"]["structured"]
    lines = [
        "# Gemini 3.1 Pro structured compile repair A/B",
        "",
        f"Status: **{result['status']}**",
        "",
        "## Main score",
        "",
        "| Arm | Solved | solve@8 | solve@16 | solve@32 | Model calls | Compiler calls | Query calls | Reference cost |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| A free | {free['solved']} | {free['solve_at']['8']} | {free['solve_at']['16']} | {free['solve_at']['32']} | {free['totals']['model_calls']} | {free['totals']['compiler_calls']} | {free['totals']['query_calls']} | ${free['reference_cost_usd']:.2f} |",
        f"| B structured | {structured['solved']} | {structured['solve_at']['8']} | {structured['solve_at']['16']} | {structured['solve_at']['32']} | {structured['totals']['model_calls']} | {structured['totals']['compiler_calls']} | {structured['totals']['query_calls']} | ${structured['reference_cost_usd']:.2f} |",
        "",
        f"B-only successes: {', '.join(result['paired']['structured_only_successes']) or 'none'}",
        "",
        f"A-only successes: {', '.join(result['paired']['free_only_successes']) or 'none'}",
        "",
        "## Repair behavior",
        "",
        "| Arm | Failed compiles | Repeated errors | Repeated-error ratio | Local patch | Revision | Full rewrite |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label, arm in (("A free", free), ("B structured", structured)):
        lines.append(
            f"| {label} | {arm['totals']['failed_compiles']} | "
            f"{arm['totals']['repeated_error_occurrences']} | "
            f"{arm['repeated_error_ratio']:.2%} | "
            f"{arm['proof_edit_counts'].get('local_patch', 0)} | "
            f"{arm['proof_edit_counts'].get('substantial_revision', 0)} | "
            f"{arm['proof_edit_counts'].get('full_rewrite', 0)} |"
        )
    lines.extend(
        [
            "",
            "## First success calls",
            "",
            "| Problem | A model/compiler | B model/compiler |",
            "|---|---:|---:|",
        ]
    )
    for row in result["paired"]["per_problem"]:
        if row["free_first_success_model_call"] is None and row["structured_first_success_model_call"] is None:
            continue
        left = (
            f"{row['free_first_success_model_call']}/{row['free_first_success_compiler_call']}"
            if row["free_first_success_model_call"] is not None
            else "—"
        )
        right = (
            f"{row['structured_first_success_model_call']}/{row['structured_first_success_compiler_call']}"
            if row["structured_first_success_model_call"] is not None
            else "—"
        )
        lines.append(f"| {row['problem_id']} | {left} | {right} |")
    lines.extend(
        [
            "",
            "## Gate",
            "",
            f"- Accuracy gate: {result['gate']['accuracy_gate_pass']}.",
            f"- Efficiency gate: {result['gate']['efficiency_gate_pass']}.",
            f"- Overall acceptance: **{result['gate']['acceptance_pass']}**.",
            "",
            "## Validity",
            "",
            f"- A audit: {result['validity']['free']['pass']}",
            f"- B audit: {result['validity']['structured']['pass']}",
            f"- Matched non-strategy config: {result['validity']['matched_non_strategy_config']}",
            "- Independent kernel recheck is reported separately in `kernel_recheck.json`.",
            "",
        ]
    )
    return "\n".join(lines)


def analyze(
    *,
    free_dir: Path,
    structured_dir: Path,
    resamples: int,
    seed: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    free_records_path = free_dir / "per_problem.jsonl"
    structured_records_path = structured_dir / "per_problem.jsonl"
    free_rows = _read_jsonl(free_records_path)
    structured_rows = _read_jsonl(structured_records_path)
    free_summary = _read_json(free_dir / "summary.json")
    structured_summary = _read_json(structured_dir / "summary.json")
    free_config = yaml.safe_load((free_dir / "config.snapshot.yaml").read_text(encoding="utf-8"))
    structured_config = yaml.safe_load(
        (structured_dir / "config.snapshot.yaml").read_text(encoding="utf-8")
    )
    if _normalized_config(free_config) != _normalized_config(structured_config):
        matched_non_strategy_config = False
    else:
        matched_non_strategy_config = True
    free_map = _record_map(free_rows)
    structured_map = _record_map(structured_rows)
    if set(free_map) != set(structured_map):
        raise ValueError("A/B problem ID sets differ")
    ids = sorted(free_map)
    free_audit = audit(free_rows, source=free_records_path)
    structured_audit = audit(structured_rows, source=structured_records_path)
    free_audit_map = _audit_map(free_audit)
    structured_audit_map = _audit_map(structured_audit)

    per_problem = []
    for problem_id in ids:
        left = free_audit_map[problem_id]
        right = structured_audit_map[problem_id]
        per_problem.append(
            {
                "problem_id": problem_id,
                "free_success": left["success"],
                "structured_success": right["success"],
                "free_first_success_model_call": left["first_success_model_call"],
                "structured_first_success_model_call": right["first_success_model_call"],
                "free_first_success_compiler_call": left["first_success_compiler_call"],
                "structured_first_success_compiler_call": right["first_success_compiler_call"],
                "free_terminal_model_calls": left["model_calls"],
                "structured_terminal_model_calls": right["model_calls"],
                "free_terminal_compiler_calls": left["compiler_calls"],
                "structured_terminal_compiler_calls": right["compiler_calls"],
            }
        )

    free_solved = {problem_id for problem_id in ids if free_map[problem_id]["success"]}
    structured_solved = {
        problem_id for problem_id in ids if structured_map[problem_id]["success"]
    }
    model_efficiency = _paired_bootstrap(
        [float(free_map[value]["model_calls"]) for value in ids],
        [float(structured_map[value]["model_calls"]) for value in ids],
        resamples=resamples,
        seed=seed,
    )
    compiler_efficiency = _paired_bootstrap(
        [float(free_map[value]["compiler_calls"]) for value in ids],
        [float(structured_map[value]["compiler_calls"]) for value in ids],
        resamples=resamples,
        seed=seed + 1,
    )
    equal_solved = len(free_solved) == len(structured_solved)
    efficiency_supported = (
        model_efficiency["ci_95"][1] < 0
        or compiler_efficiency["ci_95"][1] < 0
    )
    accuracy_gate = len(structured_solved) - len(free_solved) >= 2
    efficiency_gate = equal_solved and efficiency_supported
    validity = {
        "free": _validity(
            rows=free_rows, summary=free_summary, expected_mode="free"
        ),
        "structured": _validity(
            rows=structured_rows,
            summary=structured_summary,
            expected_mode="structured",
        ),
        "matched_non_strategy_config": matched_non_strategy_config,
    }
    validity_pass = (
        validity["free"]["pass"]
        and validity["structured"]["pass"]
        and matched_non_strategy_config
    )
    repair_cases = _repair_cases(structured_rows, structured_audit)
    result = {
        "schema_version": 1,
        "status": "PASS" if validity_pass else "AUDIT_FAILED",
        "n": len(ids),
        "arms": {
            "free": {
                "solved": len(free_solved),
                "solved_problem_ids": sorted(free_solved),
                "solve_at": {str(k): _solve_at(free_audit, k) for k in KS},
                "totals": free_audit["totals"],
                "repeated_error_ratio": free_audit[
                    "repeated_error_ratio_over_failed_compiles"
                ],
                "proof_edit_counts": free_audit["proof_edit_counts"],
                "primary_error_counts": free_audit["primary_error_counts"],
                "reference_cost_usd": float(free_summary["api_cost_usd"]),
            },
            "structured": {
                "solved": len(structured_solved),
                "solved_problem_ids": sorted(structured_solved),
                "solve_at": {str(k): _solve_at(structured_audit, k) for k in KS},
                "totals": structured_audit["totals"],
                "repeated_error_ratio": structured_audit[
                    "repeated_error_ratio_over_failed_compiles"
                ],
                "proof_edit_counts": structured_audit["proof_edit_counts"],
                "primary_error_counts": structured_audit["primary_error_counts"],
                "reference_cost_usd": float(structured_summary["api_cost_usd"]),
                "route_statistics": _route_statistics(structured_rows),
            },
        },
        "paired": {
            "structured_minus_free_solved": len(structured_solved) - len(free_solved),
            "structured_only_successes": sorted(structured_solved - free_solved),
            "free_only_successes": sorted(free_solved - structured_solved),
            "shared_successes": sorted(free_solved & structured_solved),
            "per_problem": per_problem,
            "terminal_model_call_delta": model_efficiency,
            "terminal_compiler_call_delta": compiler_efficiency,
            "repeated_error_ratio_delta": structured_audit[
                "repeated_error_ratio_over_failed_compiles"
            ]
            - free_audit["repeated_error_ratio_over_failed_compiles"],
        },
        "gate": {
            "accuracy_gate_pass": accuracy_gate,
            "efficiency_gate_pass": efficiency_gate,
            "acceptance_pass": validity_pass and (accuracy_gate or efficiency_gate),
            "efficiency_definition": (
                "equal solved count and upper endpoint of paired 95% bootstrap CI "
                "below zero for terminal model or compiler calls across all 30 problems"
            ),
        },
        "validity": validity,
        "repair_case_count": len(repair_cases),
        "source": {
            "free_dir": str(free_dir),
            "structured_dir": str(structured_dir),
        },
    }
    return result, repair_cases


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--free-dir", required=True)
    parser.add_argument("--structured-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--resamples", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=20260807)
    args = parser.parse_args()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    result, cases = analyze(
        free_dir=Path(args.free_dir).resolve(),
        structured_dir=Path(args.structured_dir).resolve(),
        resamples=args.resamples,
        seed=args.seed,
    )
    (output_dir / "comparison.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (output_dir / "comparison.md").write_text(
        _render_markdown(result), encoding="utf-8"
    )
    (output_dir / "local_repair_cases.json").write_text(
        json.dumps(cases, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "status": result["status"],
        "free_solved": result["arms"]["free"]["solved"],
        "structured_solved": result["arms"]["structured"]["solved"],
        "gate": result["gate"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
