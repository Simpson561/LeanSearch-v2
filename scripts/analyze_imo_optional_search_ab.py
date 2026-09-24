#!/usr/bin/env python3
"""Audit the preregistered Advanced A2 current versus gap-only prompt A/B."""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
from collections import Counter
from pathlib import Path
from typing import Any

import yaml

from analyze_imo_a2_three_systems import (
    _exact_mcnemar,
    _paired_bootstrap,
    _read_json,
    _read_jsonl,
    _record_cost,
    _wilson_interval,
)
from audit_imo_compile_trajectories import audit
from leansearchv2.imo_eval.compile_repair import classify_proof_edit
from leansearchv2.minif2f_eval.artifacts import canonical_json_hash
from leansearchv2.minif2f_eval.schema import ProtocolConfig


KS = (8, 16, 32)
LABELS = ("A2-current", "A2-optional-search")
SUBSTANTIVE_MIN_CHARS = 256
SUBSTANTIVE_MIN_NONEMPTY_LINES = 4
FORBIDDEN_EVENTS = {
    "free_route_switch",
    "free_route_fork",
    "free_all_routes_stagnant",
    "free_multiroute_summary",
    "structured_repair_feedback",
    "structured_route_switch",
    "structured_routes_exhausted",
    "graph_expand",
}


def _arguments(call: dict[str, Any]) -> dict[str, Any]:
    raw = (call.get("function") or {}).get("arguments")
    if isinstance(raw, dict):
        return raw
    try:
        value = json.loads(raw or "{}")
    except (TypeError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def is_substantive_proof(value: Any) -> bool:
    if not isinstance(value, str) or not value.startswith("by"):
        return False
    nonempty = sum(bool(line.strip()) for line in value.splitlines())
    return len(value) >= SUBSTANTIVE_MIN_CHARS and nonempty >= SUBSTANTIVE_MIN_NONEMPTY_LINES


def _tool_actions(record: dict[str, Any]) -> list[dict[str, Any]]:
    actions: list[dict[str, Any]] = []
    model_round = 0
    action_index = 0
    for event in record.get("events") or []:
        if not isinstance(event, dict) or event.get("type") != "model":
            continue
        model_round += 1
        for position, call in enumerate(event.get("tool_calls") or [], 1):
            if not isinstance(call, dict):
                continue
            function = call.get("function") or {}
            name = function.get("name")
            values = _arguments(call)
            action_index += 1
            action = {
                "action_index": action_index,
                "model_round": model_round,
                "position_in_completion": position,
                "name": name,
            }
            if name == "compile_lean":
                action["proof"] = values.get("proof")
                action["substantive_proof"] = is_substantive_proof(values.get("proof"))
            elif name == "search_mathlib":
                action["query"] = values.get("query")
            actions.append(action)
    return actions


def _trajectory_metrics(record: dict[str, Any]) -> dict[str, Any]:
    actions = _tool_actions(record)
    queries = [item for item in actions if item["name"] == "search_mathlib"]
    substantive = [
        item
        for item in actions
        if item["name"] == "compile_lean" and item.get("substantive_proof") is True
    ]
    assessments: list[dict[str, Any]] = []
    for index, query in enumerate(queries):
        next_query_index = (
            queries[index + 1]["action_index"] if index + 1 < len(queries) else math.inf
        )
        before = [
            item for item in substantive if item["action_index"] < query["action_index"]
        ]
        after = [
            item
            for item in substantive
            if query["action_index"] < item["action_index"] < next_query_index
        ]
        previous = before[-1] if before else None
        following = after[0] if after else None
        if previous is None or following is None:
            edit = None
            changed = None
        else:
            edit = classify_proof_edit(str(previous["proof"]), str(following["proof"]))
            changed = edit["kind"] in {"substantial_revision", "full_rewrite"}
        assessments.append(
            {
                "query_number": index + 1,
                "query": query.get("query"),
                "query_model_round": query["model_round"],
                "before_proof_model_round": previous["model_round"] if previous else None,
                "after_proof_model_round": following["model_round"] if following else None,
                "edit": edit,
                "route_changed": changed,
            }
        )
    assessable = [item for item in assessments if item["route_changed"] is not None]
    normalized_problem_id = re.sub(r"[^a-z0-9]", "", str(record.get("problem_id", "")).lower())
    benchmark_id_like_queries = [
        {
            "model_round": item["model_round"],
            "query": item.get("query"),
        }
        for item in queries
        if normalized_problem_id
        and normalized_problem_id
        in re.sub(r"[^a-z0-9]", "", str(item.get("query") or "").lower())
    ]
    return {
        "first_query_model_round": queries[0]["model_round"] if queries else None,
        "first_substantive_proof_model_round": substantive[0]["model_round"] if substantive else None,
        "model_selected_query_actions": len(queries),
        "substantive_proof_submissions": len(substantive),
        "query_route_assessments": assessments,
        "assessable_queries": len(assessable),
        "route_change_queries": sum(bool(item["route_changed"]) for item in assessable),
        "any_assessable_query_changed_route": (
            any(bool(item["route_changed"]) for item in assessable) if assessable else None
        ),
        "benchmark_id_like_queries": benchmark_id_like_queries,
    }


def _round_summary(values: list[int | None]) -> dict[str, Any]:
    observed = [int(value) for value in values if value is not None]
    return {
        "n": len(values),
        "observed": len(observed),
        "missing": len(values) - len(observed),
        "median": statistics.median(observed) if observed else None,
        "mean": statistics.fmean(observed) if observed else None,
        "min": min(observed) if observed else None,
        "max": max(observed) if observed else None,
        "histogram": dict(sorted(Counter(str(value) for value in observed).items(), key=lambda x: int(x[0]))),
    }


def _row_map(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    result = {str(row["problem_id"]): row for row in rows}
    if len(result) != len(rows):
        raise ValueError("duplicate problem IDs")
    return result


def _audit_map(payload: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(row["problem_id"]): row for row in payload["per_problem"]}


def _memory_summary(record: dict[str, Any]) -> dict[str, Any] | None:
    values = [
        event
        for event in record.get("events") or []
        if isinstance(event, dict) and event.get("type") == "free_failure_memory_summary"
    ]
    return values[0] if len(values) == 1 else None


def _normalized_config(config: dict[str, Any]) -> dict[str, Any]:
    value = json.loads(json.dumps(config))
    value["experiment"].pop("arm", None)
    value["experiment"].pop("output_dir", None)
    value["protocol"].pop("prompt_template", None)
    value["protocol"]["model"].pop("initial_search_policy", None)
    return value


def _kernel_success_map(payload: dict[str, Any] | None, label: str) -> dict[str, bool]:
    if payload is None:
        return {}
    return {
        str(row["problem_id"]): bool(row.get("success"))
        for row in payload.get("results") or []
        if row.get("arm") == label
    }


def _arm_payload(
    *,
    label: str,
    rows: list[dict[str, Any]],
    summary: dict[str, Any],
    audit_payload: dict[str, Any],
    kernel_payload: dict[str, Any] | None,
) -> dict[str, Any]:
    row_map = _row_map(rows)
    audited = _audit_map(audit_payload)
    kernel = _kernel_success_map(kernel_payload, label)
    trajectories = {problem_id: _trajectory_metrics(row) for problem_id, row in row_map.items()}
    solved_ids = sorted(
        problem_id
        for problem_id, row in row_map.items()
        if row.get("success") is True and (not kernel or kernel.get(problem_id) is True)
    )
    costs = {problem_id: _record_cost(row, summary) for problem_id, row in row_map.items()}
    query_assessments = [
        assessment
        for item in trajectories.values()
        for assessment in item["query_route_assessments"]
    ]
    assessable = [item for item in query_assessments if item["route_changed"] is not None]
    return {
        "n": len(rows),
        "solved": len(solved_ids),
        "accuracy": len(solved_ids) / max(len(rows), 1),
        "wilson_95": _wilson_interval(len(solved_ids), len(rows)),
        "solved_problem_ids": solved_ids,
        "solve_at": {
            str(k): sum(
                problem_id in solved_ids
                and audited[problem_id]["first_success_model_call"] is not None
                and int(audited[problem_id]["first_success_model_call"]) <= k
                for problem_id in row_map
            )
            for k in KS
        },
        "totals": {
            "model_calls": sum(int(row.get("model_calls", 0)) for row in rows),
            "compiler_calls": sum(int(row.get("compiler_calls", 0)) for row in rows),
            "backend_query_calls": sum(int(row.get("query_calls", 0)) for row in rows),
            "model_selected_query_actions": sum(
                item["model_selected_query_actions"] for item in trajectories.values()
            ),
        },
        "reference_cost_usd": float(summary["api_cost_usd"]),
        "avg_reference_cost_per_problem_usd": float(summary["avg_api_cost_per_problem_usd"]),
        "per_problem_cost_usd": costs,
        "first_query_model_round": _round_summary(
            [item["first_query_model_round"] for item in trajectories.values()]
        ),
        "first_substantive_proof_model_round": _round_summary(
            [item["first_substantive_proof_model_round"] for item in trajectories.values()]
        ),
        "query_route_change": {
            "all_query_actions": len(query_assessments),
            "assessable": len(assessable),
            "not_assessable": len(query_assessments) - len(assessable),
            "route_changed": sum(bool(item["route_changed"]) for item in assessable),
            "route_unchanged": sum(item["route_changed"] is False for item in assessable),
            "problems_with_assessable_route_change": sorted(
                problem_id
                for problem_id, item in trajectories.items()
                if item["any_assessable_query_changed_route"] is True
            ),
        },
        "benchmark_query_policy": {
            "id_like_query_count": sum(
                len(item["benchmark_id_like_queries"]) for item in trajectories.values()
            ),
            "problem_ids": sorted(
                problem_id
                for problem_id, item in trajectories.items()
                if item["benchmark_id_like_queries"]
            ),
        },
        "per_problem_trajectory": trajectories,
    }


def _validity(
    *,
    label: str,
    rows: list[dict[str, Any]],
    summary: dict[str, Any],
    config: dict[str, Any],
) -> dict[str, Any]:
    expected_policy = "legacy" if label == "A2-current" else "optional_gap_only"
    ids = [str(row.get("problem_id")) for row in rows]
    events = [
        event
        for row in rows
        for event in row.get("events") or []
        if isinstance(event, dict)
    ]
    model_events = [event for event in events if event.get("type") == "model"]
    query_events = [event for event in events if event.get("type") == "query"]
    policy_events = [event for event in events if event.get("type") == "initial_search_policy"]
    memory = [_memory_summary(row) for row in rows]
    protocol = ProtocolConfig.from_dict(config["protocol"])
    checks = {
        "n_is_30": len(rows) == 30,
        "unique_advanced_ids": len(ids) == len(set(ids)) == 30
        and all(value.startswith("PB-Advanced-") for value in ids),
        "summary_complete": summary.get("complete") is True and summary.get("n") == 30,
        "no_infrastructure_errors": all(row.get("status") != "infrastructure_error" for row in rows),
        "budgets_respected": all(
            int(row.get("model_calls", 0)) <= 32
            and int(row.get("compiler_calls", 0)) <= 32
            and int(row.get("query_calls", 0)) <= 8
            for row in rows
        ),
        "configured_policy": config["protocol"]["model"].get("initial_search_policy") == expected_policy,
        "policy_event_behavior": (
            not policy_events
            if expected_policy == "legacy"
            else len(policy_events) == len(rows)
            and all(event.get("policy") == expected_policy for event in policy_events)
        ),
        "high_64k_default_temperature": bool(model_events)
        and all(
            (event.get("sampling") or {}).get("thinking_level") == "HIGH"
            and (event.get("sampling") or {}).get("max_tokens") == 65536
            and (event.get("sampling") or {}).get("temperature") is None
            for event in model_events
        ),
        "web_search_disabled_and_unused": bool(model_events)
        and all(
            (event.get("provider_metadata") or {}).get("google_search_enabled") is False
            and not (event.get("provider_metadata") or {}).get("google_search_queries")
            for event in model_events
        ),
        "successful_queries_are_full_top50": bool(query_events)
        and all(
            len((event.get("result") or {}).get("results") or []) == 50
            for event in query_events
            if not (event.get("result") or {}).get("error")
        ),
        "single_trajectory_failure_memory": all(
            item is not None and item.get("single_trajectory") is True for item in memory
        ),
        "no_forbidden_route_or_expand_events": all(
            event.get("type") not in FORBIDDEN_EVENTS for event in events
        ),
        "record_protocol_hash": all(
            row.get("config_hash") == summary.get("protocol_hash") for row in rows
        )
        and summary.get("protocol_hash") == canonical_json_hash(protocol.to_dict()),
        "retrieval_frozen": summary.get("retrieval", {}).get("candidate_top_k_before_rerank") == 50
        and summary.get("retrieval", {}).get("graph_expand_m") == 200
        and summary.get("retrieval", {}).get("rank_fusion") == "qwen_ppr_zscore"
        and config["protocol"].get("query_top_k") == 50,
    }
    return {"pass": all(checks.values()), "checks": checks}


def analyze(
    *,
    current_dir: Path,
    optional_dir: Path,
    kernel_recheck: Path | None,
    resamples: int,
    seed: int,
) -> dict[str, Any]:
    directories = {"A2-current": current_dir, "A2-optional-search": optional_dir}
    loaded: dict[str, dict[str, Any]] = {}
    for label, directory in directories.items():
        rows = _read_jsonl(directory / "per_problem.jsonl")
        loaded[label] = {
            "rows": rows,
            "summary": _read_json(directory / "summary.json"),
            "config": yaml.safe_load((directory / "config.snapshot.yaml").read_text(encoding="utf-8")),
            "audit": audit(rows, source=directory / "per_problem.jsonl"),
        }
    id_sets = {label: set(_row_map(value["rows"])) for label, value in loaded.items()}
    if len({frozenset(value) for value in id_sets.values()}) != 1:
        raise ValueError("problem ID sets differ")
    ids = sorted(next(iter(id_sets.values())))
    kernel_payload = _read_json(kernel_recheck) if kernel_recheck is not None else None
    arms = {
        label: _arm_payload(
            label=label,
            rows=value["rows"],
            summary=value["summary"],
            audit_payload=value["audit"],
            kernel_payload=kernel_payload,
        )
        for label, value in loaded.items()
    }
    current_set = set(arms["A2-current"]["solved_problem_ids"])
    optional_set = set(arms["A2-optional-search"]["solved_problem_ids"])
    current_only = sorted(current_set - optional_set)
    optional_only = sorted(optional_set - current_set)
    maps = {label: _row_map(value["rows"]) for label, value in loaded.items()}
    paired = {
        "direction": "A2-optional-search_minus_A2-current",
        "solved_delta": len(optional_set) - len(current_set),
        "accuracy_delta": (len(optional_set) - len(current_set)) / len(ids),
        "optional_only_successes": optional_only,
        "current_only_successes": current_only,
        "shared_successes": sorted(current_set & optional_set),
        "exact_mcnemar_p_two_sided": _exact_mcnemar(len(optional_only), len(current_only)),
        "accuracy_delta_paired_bootstrap": _paired_bootstrap(
            [float(problem_id in optional_set) for problem_id in ids],
            [float(problem_id in current_set) for problem_id in ids],
            resamples=resamples,
            seed=seed,
        ),
        "model_call_delta_paired_bootstrap": _paired_bootstrap(
            [float(maps["A2-optional-search"][problem_id]["model_calls"]) for problem_id in ids],
            [float(maps["A2-current"][problem_id]["model_calls"]) for problem_id in ids],
            resamples=resamples,
            seed=seed + 1,
        ),
        "compiler_call_delta_paired_bootstrap": _paired_bootstrap(
            [float(maps["A2-optional-search"][problem_id]["compiler_calls"]) for problem_id in ids],
            [float(maps["A2-current"][problem_id]["compiler_calls"]) for problem_id in ids],
            resamples=resamples,
            seed=seed + 2,
        ),
        "backend_query_call_delta_paired_bootstrap": _paired_bootstrap(
            [float(maps["A2-optional-search"][problem_id]["query_calls"]) for problem_id in ids],
            [float(maps["A2-current"][problem_id]["query_calls"]) for problem_id in ids],
            resamples=resamples,
            seed=seed + 3,
        ),
        "cost_delta_usd_paired_bootstrap": _paired_bootstrap(
            [arms["A2-optional-search"]["per_problem_cost_usd"][problem_id] for problem_id in ids],
            [arms["A2-current"]["per_problem_cost_usd"][problem_id] for problem_id in ids],
            resamples=resamples,
            seed=seed + 4,
        ),
    }
    validity = {
        label: _validity(
            label=label,
            rows=value["rows"],
            summary=value["summary"],
            config=value["config"],
        )
        for label, value in loaded.items()
    }
    validity["matched_except_gap_only_prompt"] = (
        _normalized_config(loaded["A2-current"]["config"])
        == _normalized_config(loaded["A2-optional-search"]["config"])
    )
    kernel_ok = bool(kernel_payload and kernel_payload.get("status") == "PASS")
    validity_pass = all(
        item["pass"] if isinstance(item, dict) else bool(item) for item in validity.values()
    )
    per_problem = []
    for problem_id in ids:
        item: dict[str, Any] = {"problem_id": problem_id}
        for label in LABELS:
            audited = _audit_map(loaded[label]["audit"])[problem_id]
            trajectory = arms[label]["per_problem_trajectory"][problem_id]
            item[label] = {
                "success": problem_id in set(arms[label]["solved_problem_ids"]),
                "first_success_model_round": audited["first_success_model_call"],
                "first_query_model_round": trajectory["first_query_model_round"],
                "first_substantive_proof_model_round": trajectory["first_substantive_proof_model_round"],
                "query_route_assessments": trajectory["query_route_assessments"],
                "model_calls": maps[label][problem_id]["model_calls"],
                "compiler_calls": maps[label][problem_id]["compiler_calls"],
                "backend_query_calls": maps[label][problem_id]["query_calls"],
                "cost_usd": arms[label]["per_problem_cost_usd"][problem_id],
            }
        per_problem.append(item)
    return {
        "schema_version": 1,
        "status": (
            "PASS" if validity_pass and kernel_ok else
            "VALID_PRE_KERNEL_RECHECK" if validity_pass and kernel_payload is None else
            "AUDIT_FAILED"
        ),
        "n": len(ids),
        "substantive_proof_definition": {
            "min_chars": SUBSTANTIVE_MIN_CHARS,
            "min_nonempty_lines": SUBSTANTIVE_MIN_NONEMPTY_LINES,
            "must_start_with": "by",
        },
        "arms": arms,
        "paired": paired,
        "acceptance": {
            "compiler_only_unique_reference": ["PB-Advanced-013", "PB-Advanced-017"],
            "stage_1_strict_majority_pass": {
                "PB-Advanced-013", "PB-Advanced-017"
            }.issubset(optional_set),
            "PB-Advanced-001_retained_by_optional": "PB-Advanced-001" in optional_set,
        },
        "kernel_recheck": str(kernel_recheck) if kernel_recheck else None,
        "validity": validity,
        "per_problem": per_problem,
        "sources": {label: str(directory) for label, directory in directories.items()},
    }


def _render(result: dict[str, Any]) -> str:
    lines = [
        "# Advanced A2 current vs gap-only prompt",
        "",
        f"Audit status: **{result['status']}**",
        "",
        "| System | solved | solve@8 | solve@16 | solve@32 | model | compiler | backend query | cost |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label in LABELS:
        arm = result["arms"][label]
        totals = arm["totals"]
        lines.append(
            f"| {label} | {arm['solved']}/{arm['n']} | {arm['solve_at']['8']} | "
            f"{arm['solve_at']['16']} | {arm['solve_at']['32']} | "
            f"{totals['model_calls']} | {totals['compiler_calls']} | "
            f"{totals['backend_query_calls']} | ${arm['reference_cost_usd']:.3f} |"
        )
    pair = result["paired"]
    ci = pair["accuracy_delta_paired_bootstrap"]["ci_95"]
    lines.extend(
        [
            "",
            "## Paired comparison",
            "",
            f"- Optional minus current: {pair['solved_delta']:+d}/30; paired bootstrap 95% CI "
            f"[{ci[0]:+.4f}, {ci[1]:+.4f}]; exact McNemar p={pair['exact_mcnemar_p_two_sided']:.6g}.",
            f"- Optional-only: {', '.join(pair['optional_only_successes']) or 'none'}.",
            f"- Current-only: {', '.join(pair['current_only_successes']) or 'none'}.",
            "",
            "## Timing diagnostics",
            "",
        ]
    )
    for label in LABELS:
        arm = result["arms"][label]
        lines.append(
            f"- {label}: first query median={arm['first_query_model_round']['median']}; "
            f"first substantive proof median={arm['first_substantive_proof_model_round']['median']}; "
            f"assessable route changes={arm['query_route_change']['route_changed']}/"
            f"{arm['query_route_change']['assessable']}."
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--current-dir", required=True)
    parser.add_argument("--optional-dir", required=True)
    parser.add_argument("--kernel-recheck")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--resamples", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20260807)
    args = parser.parse_args()
    result = analyze(
        current_dir=Path(args.current_dir).resolve(),
        optional_dir=Path(args.optional_dir).resolve(),
        kernel_recheck=Path(args.kernel_recheck).resolve() if args.kernel_recheck else None,
        resamples=args.resamples,
        seed=args.seed,
    )
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    (output / "comparison.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (output / "comparison.md").write_text(_render(result), encoding="utf-8")
    print(json.dumps({
        "status": result["status"],
        "solved": {label: result["arms"][label]["solved"] for label in LABELS},
        "paired": result["paired"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
