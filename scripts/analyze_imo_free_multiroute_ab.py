#!/usr/bin/env python3
"""Audit and compare the frozen IMO Basic30 A versus A1 experiment."""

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

from audit_imo_compile_trajectories import audit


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


def _map(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    result = {str(row.get("problem_id")): row for row in rows}
    if len(result) != len(rows):
        raise ValueError("duplicate problem IDs")
    return result


def _audit_map(payload: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(row["problem_id"]): row for row in payload["per_problem"]}


def _normalized_config(config: dict[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(config)
    experiment = result.get("experiment") or {}
    experiment.pop("arm", None)
    experiment.pop("output_dir", None)
    protocol = result.get("protocol") or {}
    protocol.pop("prompt_template", None)
    protocol.pop("repair_strategy", None)
    return result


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
    baseline: list[float],
    a1: list[float],
    *,
    resamples: int,
    seed: int,
) -> dict[str, Any]:
    if not baseline or len(baseline) != len(a1):
        raise ValueError("paired bootstrap requires equal non-empty vectors")
    deltas = [right - left for left, right in zip(baseline, a1, strict=True)]
    generator = random.Random(seed)
    draws = [
        statistics.fmean(deltas[generator.randrange(len(deltas))] for _ in deltas)
        for _ in range(resamples)
    ]
    return {
        "direction": "A1_minus_A",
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


def _route_summary(record: dict[str, Any]) -> dict[str, Any] | None:
    events = [
        event
        for event in record.get("events") or []
        if isinstance(event, dict) and event.get("type") == "free_multiroute_summary"
    ]
    return events[0] if len(events) == 1 else None


def _validity(
    rows: list[dict[str, Any]],
    summary: dict[str, Any],
    *,
    expected_mode: str,
    require_route_audit: bool,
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
    route_summaries = [_route_summary(row) for row in rows]
    checks = {
        "n_is_30": len(rows) == 30,
        "unique_ids": len(ids) == len(set(ids)),
        "basic_only": all(value.startswith("PB-Basic-") for value in ids),
        "summary_complete": summary.get("complete") is True,
        "no_infrastructure_errors": all(
            row.get("status") != "infrastructure_error" for row in rows
        ),
        "success_matches_compiler_evidence": all(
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
        and all(
            (event.get("sampling") or {}).get("thinking_level") == "HIGH"
            for event in model_events
        ),
        "all_model_events_max_tokens_65536": bool(model_events)
        and all(
            (event.get("sampling") or {}).get("max_tokens") == 65536
            for event in model_events
        ),
        "all_model_events_temperature_omitted": bool(model_events)
        and all(
            (event.get("sampling") or {}).get("temperature") is None
            for event in model_events
        ),
        "web_search_disabled_and_unused": bool(model_events)
        and all(
            (event.get("provider_metadata") or {}).get("google_search_enabled")
            is False
            and not (event.get("provider_metadata") or {}).get(
                "google_search_queries"
            )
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
    if require_route_audit:
        checks.update(
            {
                "one_route_summary_per_problem": all(
                    item is not None for item in route_summaries
                ),
                "four_initial_routes_requested": all(
                    item is not None and item.get("initial_routes_requested") == 4
                    for item in route_summaries
                ),
                "four_initial_routes_completed": all(
                    item is not None and item.get("initial_routes_completed") == 4
                    for item in route_summaries
                ),
                "route_state_is_auditable": all(
                    item is not None
                    and all(
                        isinstance(route.get("current_snapshot"), dict)
                        and isinstance(route.get("best_snapshot"), dict)
                        and isinstance(route.get("query_history"), list)
                        and isinstance(route.get("remaining_budget"), dict)
                        for route in item.get("routes") or []
                    )
                    for item in route_summaries
                ),
                "structured_B_events_absent": all(
                    event.get("type")
                    not in {
                        "structured_repair_feedback",
                        "structured_route_switch",
                        "structured_routes_exhausted",
                    }
                    for row in rows
                    for event in row.get("events") or []
                    if isinstance(event, dict)
                ),
            }
        )
    return {
        "pass": all(checks.values()),
        "checks": checks,
        "model_events": len(model_events),
        "query_events": len(query_events),
        "successes": len(success_rows),
    }


def _record_cost(record: dict[str, Any], summary: dict[str, Any]) -> float:
    usage = record.get("token_usage") or {}
    input_tokens = int(usage.get("input_tokens", 0))
    output_tokens = int(usage.get("output_tokens", 0))
    cached_tokens = int(usage.get("cache_read_input_tokens", 0))
    input_price = float(summary["api_pricing_usd_per_mtok"]["input"])
    output_price = float(summary["api_pricing_usd_per_mtok"]["output"])
    uncached = max(input_tokens - cached_tokens, 0)
    return (
        uncached * input_price
        + cached_tokens * input_price * 0.1
        + output_tokens * output_price
    ) / 1_000_000


def _a1_route_statistics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    per_problem: list[dict[str, Any]] = []
    within_route_failed = 0
    within_route_repeated = 0
    for row in sorted(rows, key=lambda item: str(item["problem_id"])):
        summary = _route_summary(row)
        if summary is None:
            continue
        failed_feedback = [
            ((event.get("result") or {}).get("free_multiroute_feedback") or {})
            for event in row.get("events") or []
            if isinstance(event, dict)
            and event.get("type") == "compiler"
            and not (event.get("result") or {}).get("success")
        ]
        within_route_failed += len(failed_feedback)
        within_route_repeated += sum(
            int(item.get("same_error_repeat_count", 0)) > 1
            and not (item.get("formal_progress") or {}).get("made_progress", False)
            for item in failed_feedback
        )
        switch_targets = {
            int(event["to_route_id"])
            for event in row.get("events") or []
            if isinstance(event, dict)
            and event.get("type") in {"free_route_switch", "free_route_fork"}
            and event.get("to_route_id") is not None
        }
        winning_route_id = summary.get("winning_route_id")
        per_problem.append(
            {
                "problem_id": row["problem_id"],
                "success": bool(row.get("success")),
                "routes_explored": int(summary.get("routes_explored", 0)),
                "materially_distinct_routes": int(
                    summary.get("materially_distinct_routes", 0)
                ),
                "post_initial_route_switches": int(
                    summary.get("post_initial_route_switches", 0)
                ),
                "winning_route_id": winning_route_id,
                "success_after_scheduler_switch": bool(
                    summary.get("success_after_scheduler_switch", False)
                ),
                "success_on_route_reached_after_switch": bool(
                    row.get("success")
                    and winning_route_id is not None
                    and int(winning_route_id) in switch_targets
                ),
                "duplicate_queries_suppressed": int(
                    summary.get("duplicate_queries_suppressed", 0)
                ),
            }
        )
    return {
        "post_initial_route_switches": sum(
            item["post_initial_route_switches"] for item in per_problem
        ),
        "successes_after_scheduler_switch": sorted(
            str(item["problem_id"])
            for item in per_problem
            if item["success_after_scheduler_switch"]
        ),
        "successes_on_route_reached_after_switch": sorted(
            str(item["problem_id"])
            for item in per_problem
            if item["success_on_route_reached_after_switch"]
        ),
        "duplicate_queries_suppressed": sum(
            item["duplicate_queries_suppressed"] for item in per_problem
        ),
        "within_route_repeated_error_occurrences": within_route_repeated,
        "within_route_failed_compiles": within_route_failed,
        "within_route_repeated_error_ratio": (
            within_route_repeated / within_route_failed
            if within_route_failed
            else 0.0
        ),
        "mean_routes_explored": statistics.fmean(
            item["routes_explored"] for item in per_problem
        ),
        "mean_materially_distinct_routes": statistics.fmean(
            item["materially_distinct_routes"] for item in per_problem
        ),
        "per_problem": per_problem,
    }


def _arm_payload(
    rows: list[dict[str, Any]],
    summary: dict[str, Any],
    audit_payload: dict[str, Any],
) -> dict[str, Any]:
    solved = sorted(str(row["problem_id"]) for row in rows if row.get("success"))
    costs = {str(row["problem_id"]): _record_cost(row, summary) for row in rows}
    return {
        "solved": len(solved),
        "solved_problem_ids": solved,
        "solve_at": {str(k): _solve_at(audit_payload, k) for k in KS},
        "totals": audit_payload["totals"],
        "repeated_error_ratio": audit_payload[
            "repeated_error_ratio_over_failed_compiles"
        ],
        "proof_edit_counts": audit_payload["proof_edit_counts"],
        "reference_cost_usd": float(summary["api_cost_usd"]),
        "reference_cost_per_success_usd": (
            float(summary["api_cost_usd"]) / len(solved) if solved else None
        ),
        "per_problem_cost_usd": costs,
        "successful_problem_cost_usd": {
            problem_id: costs[problem_id] for problem_id in solved
        },
    }


def analyze(
    *,
    a_dir: Path,
    a1_dir: Path,
    resamples: int,
    seed: int,
) -> dict[str, Any]:
    a_rows = _read_jsonl(a_dir / "per_problem.jsonl")
    a1_rows = _read_jsonl(a1_dir / "per_problem.jsonl")
    a_summary = _read_json(a_dir / "summary.json")
    a1_summary = _read_json(a1_dir / "summary.json")
    a_config = yaml.safe_load((a_dir / "config.snapshot.yaml").read_text(encoding="utf-8"))
    a1_config = yaml.safe_load((a1_dir / "config.snapshot.yaml").read_text(encoding="utf-8"))
    a_map = _map(a_rows)
    a1_map = _map(a1_rows)
    if set(a_map) != set(a1_map):
        raise ValueError("A/A1 problem ID sets differ")
    ids = sorted(a_map)
    a_audit = audit(a_rows, source=a_dir / "per_problem.jsonl")
    a1_audit = audit(a1_rows, source=a1_dir / "per_problem.jsonl")
    a_audit_map = _audit_map(a_audit)
    a1_audit_map = _audit_map(a1_audit)
    a_payload = _arm_payload(a_rows, a_summary, a_audit)
    a1_payload = _arm_payload(a1_rows, a1_summary, a1_audit)
    a1_payload["route_statistics"] = _a1_route_statistics(a1_rows)
    a_solved = set(a_payload["solved_problem_ids"])
    a1_solved = set(a1_payload["solved_problem_ids"])
    per_problem = []
    for problem_id in ids:
        left = a_audit_map[problem_id]
        right = a1_audit_map[problem_id]
        route = next(
            item
            for item in a1_payload["route_statistics"]["per_problem"]
            if item["problem_id"] == problem_id
        )
        per_problem.append(
            {
                "problem_id": problem_id,
                "A_success": left["success"],
                "A1_success": right["success"],
                "A_first_success_model_call": left["first_success_model_call"],
                "A1_first_success_model_call": right["first_success_model_call"],
                "A_first_success_compiler_call": left[
                    "first_success_compiler_call"
                ],
                "A1_first_success_compiler_call": right[
                    "first_success_compiler_call"
                ],
                "A_terminal_model_calls": left["model_calls"],
                "A1_terminal_model_calls": right["model_calls"],
                "A_terminal_compiler_calls": left["compiler_calls"],
                "A1_terminal_compiler_calls": right["compiler_calls"],
                "A_query_calls": int(a_map[problem_id].get("query_calls", 0)),
                "A1_query_calls": int(a1_map[problem_id].get("query_calls", 0)),
                "A_cost_usd": a_payload["per_problem_cost_usd"][problem_id],
                "A1_cost_usd": a1_payload["per_problem_cost_usd"][problem_id],
                **{key: route[key] for key in route if key != "problem_id"},
            }
        )
    call_bootstrap = _paired_bootstrap(
        [float(a_map[problem_id]["model_calls"]) for problem_id in ids],
        [float(a1_map[problem_id]["model_calls"]) for problem_id in ids],
        resamples=resamples,
        seed=seed,
    )
    compiler_bootstrap = _paired_bootstrap(
        [float(a_map[problem_id]["compiler_calls"]) for problem_id in ids],
        [float(a1_map[problem_id]["compiler_calls"]) for problem_id in ids],
        resamples=resamples,
        seed=seed + 1,
    )
    cost_bootstrap = _paired_bootstrap(
        [a_payload["per_problem_cost_usd"][problem_id] for problem_id in ids],
        [a1_payload["per_problem_cost_usd"][problem_id] for problem_id in ids],
        resamples=resamples,
        seed=seed + 2,
    )
    solved_rate_bootstrap = _paired_bootstrap(
        [float(a_audit_map[problem_id]["success"]) for problem_id in ids],
        [float(a1_audit_map[problem_id]["success"]) for problem_id in ids],
        resamples=resamples,
        seed=seed + 3,
    )
    reductions = {
        "model_calls": 1
        - a1_payload["totals"]["model_calls"]
        / max(a_payload["totals"]["model_calls"], 1),
        "compiler_calls": 1
        - a1_payload["totals"]["compiler_calls"]
        / max(a_payload["totals"]["compiler_calls"], 1),
        "reference_cost": 1
        - a1_payload["reference_cost_usd"]
        / max(a_payload["reference_cost_usd"], 1e-12),
    }
    accuracy_gate = a1_payload["solved"] >= 14
    efficiency_gate = a1_payload["solved"] >= 12 and any(
        value >= 0.20 for value in reductions.values()
    )
    matched = _normalized_config(a_config) == _normalized_config(a1_config)
    validity = {
        "A": _validity(
            a_rows, a_summary, expected_mode="free", require_route_audit=False
        ),
        "A1": _validity(
            a1_rows,
            a1_summary,
            expected_mode="free_multiroute",
            require_route_audit=True,
        ),
        "matched_non_strategy_config": matched,
    }
    validity_pass = validity["A"]["pass"] and validity["A1"]["pass"] and matched
    return {
        "schema_version": 1,
        "status": "PASS" if validity_pass else "AUDIT_FAILED",
        "n": len(ids),
        "arms": {"A_free": a_payload, "A1_free_multiroute": a1_payload},
        "paired": {
            "A1_minus_A_solved": a1_payload["solved"] - a_payload["solved"],
            "A_only_successes": sorted(a_solved - a1_solved),
            "A1_only_successes": sorted(a1_solved - a_solved),
            "shared_successes": sorted(a_solved & a1_solved),
            "per_problem": per_problem,
            "terminal_model_call_delta": call_bootstrap,
            "terminal_compiler_call_delta": compiler_bootstrap,
            "cost_delta_usd": cost_bootstrap,
            "solved_rate_delta": solved_rate_bootstrap,
            "repeated_error_ratio_delta": a1_payload["repeated_error_ratio"]
            - a_payload["repeated_error_ratio"],
        },
        "gate": {
            "accuracy_gate_pass": accuracy_gate,
            "efficiency_gate_pass": efficiency_gate,
            "relative_reductions": reductions,
            "acceptance_pass": validity_pass and (accuracy_gate or efficiency_gate),
        },
        "validity": validity,
        "source": {"A_dir": str(a_dir), "A1_dir": str(a1_dir)},
    }


def _render(result: dict[str, Any]) -> str:
    a = result["arms"]["A_free"]
    a1 = result["arms"]["A1_free_multiroute"]
    lines = [
        "# Gemini 3.1 Pro A versus A1 free multi-route search",
        "",
        f"Validity: **{result['status']}**",
        "",
        "| Arm | solved | solve@8 | solve@16 | solve@32 | model | compiler | query | cost |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| A free | {a['solved']} | {a['solve_at']['8']} | {a['solve_at']['16']} | {a['solve_at']['32']} | {a['totals']['model_calls']} | {a['totals']['compiler_calls']} | {a['totals']['query_calls']} | ${a['reference_cost_usd']:.2f} |",
        f"| A1 multi-route | {a1['solved']} | {a1['solve_at']['8']} | {a1['solve_at']['16']} | {a1['solve_at']['32']} | {a1['totals']['model_calls']} | {a1['totals']['compiler_calls']} | {a1['totals']['query_calls']} | ${a1['reference_cost_usd']:.2f} |",
        "",
        f"A1-only: {', '.join(result['paired']['A1_only_successes']) or 'none'}",
        "",
        f"A-only: {', '.join(result['paired']['A_only_successes']) or 'none'}",
        "",
        f"Acceptance: **{result['gate']['acceptance_pass']}**",
        "",
        "## Per-problem success and A1 routes",
        "",
        "| Problem | A model/compiler | A1 model/compiler | A1 cost | routes/distinct | switches |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in result["paired"]["per_problem"]:
        if not row["A_success"] and not row["A1_success"]:
            continue
        left = (
            f"{row['A_first_success_model_call']}/{row['A_first_success_compiler_call']}"
            if row["A_success"]
            else "—"
        )
        right = (
            f"{row['A1_first_success_model_call']}/{row['A1_first_success_compiler_call']}"
            if row["A1_success"]
            else "—"
        )
        lines.append(
            f"| {row['problem_id']} | {left} | {right} | "
            f"${row['A1_cost_usd']:.3f} | {row['routes_explored']}/"
            f"{row['materially_distinct_routes']} | "
            f"{row['post_initial_route_switches']} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--a-dir", required=True)
    parser.add_argument("--a1-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--resamples", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=20260808)
    args = parser.parse_args()
    result = analyze(
        a_dir=Path(args.a_dir).resolve(),
        a1_dir=Path(args.a1_dir).resolve(),
        resamples=args.resamples,
        seed=args.seed,
    )
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    (output / "comparison.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (output / "comparison.md").write_text(_render(result), encoding="utf-8")
    print(
        json.dumps(
            {
                "status": result["status"],
                "A_solved": result["arms"]["A_free"]["solved"],
                "A1_solved": result["arms"]["A1_free_multiroute"]["solved"],
                "gate": result["gate"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
