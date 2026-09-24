#!/usr/bin/env python3
"""Audit Advanced A2 optional-search budget separation and equal-total control."""

from __future__ import annotations

import argparse
import copy
import json
import statistics
from pathlib import Path
from typing import Any

import yaml

from analyze_imo_a2_three_systems import (
    _exact_mcnemar,
    _paired_bootstrap,
    _read_json,
    _read_jsonl,
    _record_cost,
)
from analyze_imo_optional_search_ab import _trajectory_metrics
from leansearchv2.minif2f_eval.artifacts import canonical_json_hash
from leansearchv2.minif2f_eval.schema import ProtocolConfig


LABELS = (
    "A2-optional-search",
    "A2-optional-separate",
    "A2-optional-40",
)
STAGE2_LABELS = ("A2-optional-separate", "A2-optional-40")
TOTAL_KS = (8, 16, 32, 40)
PROOF_KS = (8, 16, 32)
SUMMARY_EVENT = "stage2_budget_context_summary"
SUMMARY_KEYS = {
    "tool_name",
    "result_id",
    "query",
    "adopted_declarations",
    "failed_declarations",
    "context_compacted",
    "compaction_note",
}


def _row_map(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    result = {str(row["problem_id"]): row for row in rows}
    if len(result) != len(rows):
        raise ValueError("duplicate problem IDs")
    return result


def _kernel_map(payload: dict[str, Any], label: str) -> dict[str, bool]:
    return {
        str(row["problem_id"]): bool(row.get("success"))
        for row in payload.get("results") or []
        if row.get("arm") == label
    }


def _stage2_summary(record: dict[str, Any]) -> dict[str, Any] | None:
    values = [
        event
        for event in record.get("events") or []
        if isinstance(event, dict) and event.get("type") == SUMMARY_EVENT
    ]
    return values[0] if len(values) == 1 else None


def _first_success_rounds(record: dict[str, Any]) -> tuple[int | None, int | None]:
    total_round = 0
    proof_round: int | None = None
    for event in record.get("events") or []:
        if not isinstance(event, dict):
            continue
        if event.get("type") == "model":
            total_round += 1
            value = event.get("proof_model_call_index")
            proof_round = int(value) if type(value) is int else None
        elif event.get("type") == "compiler":
            result = event.get("result") or {}
            if (
                result.get("success") is True
                and result.get("complete") is True
                and result.get("has_sorry") is False
                and result.get("rejected") is False
                and result.get("failure_kind") == "none"
            ):
                return total_round, proof_round
    return None, None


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
    }


def _arm(
    *,
    label: str,
    rows: list[dict[str, Any]],
    summary: dict[str, Any],
    kernel: dict[str, bool],
) -> dict[str, Any]:
    trajectories = {str(row["problem_id"]): _trajectory_metrics(row) for row in rows}
    successes = {
        str(row["problem_id"])
        for row in rows
        if row.get("success") is True and kernel.get(str(row["problem_id"])) is True
    }
    rounds = {
        str(row["problem_id"]): _first_success_rounds(row) for row in rows
    }
    costs = {
        str(row["problem_id"]): _record_cost(row, summary) for row in rows
    }
    stage2 = [_stage2_summary(row) for row in rows]
    assessments = [
        assessment
        for metrics in trajectories.values()
        for assessment in metrics["query_route_assessments"]
    ]
    assessable = [item for item in assessments if item["route_changed"] is not None]
    return {
        "n": len(rows),
        "solved": len(successes),
        "accuracy": len(successes) / max(len(rows), 1),
        "solved_problem_ids": sorted(successes),
        "solve_at_total_model": {
            str(k): sum(
                problem_id in successes
                and rounds[problem_id][0] is not None
                and int(rounds[problem_id][0]) <= k
                for problem_id in rounds
            )
            for k in TOTAL_KS
        },
        "solve_at_proof_model": (
            {
                str(k): sum(
                    problem_id in successes
                    and rounds[problem_id][1] is not None
                    and int(rounds[problem_id][1]) <= k
                    for problem_id in rounds
                )
                for k in PROOF_KS
            }
            if label in STAGE2_LABELS
            else None
        ),
        "totals": {
            "model_calls": sum(int(row.get("model_calls", 0)) for row in rows),
            "proof_model_calls": (
                sum(int(item.get("proof_model_calls", 0)) for item in stage2 if item)
                if label in STAGE2_LABELS
                else None
            ),
            "compiler_calls": sum(int(row.get("compiler_calls", 0)) for row in rows),
            "backend_query_calls": sum(int(row.get("query_calls", 0)) for row in rows),
            "model_selected_query_actions": sum(
                item["model_selected_query_actions"] for item in trajectories.values()
            ),
            "view_search_results_calls": (
                sum(
                    int(item.get("view_search_results_calls", 0))
                    for item in stage2
                    if item
                )
                if label in STAGE2_LABELS
                else None
            ),
        },
        "reference_cost_usd": float(summary["api_cost_usd"]),
        "avg_reference_cost_per_problem_usd": float(
            summary["avg_api_cost_per_problem_usd"]
        ),
        "per_problem_cost_usd": costs,
        "first_query_model_round": _round_summary(
            [item["first_query_model_round"] for item in trajectories.values()]
        ),
        "first_substantive_proof_model_round": _round_summary(
            [
                item["first_substantive_proof_model_round"]
                for item in trajectories.values()
            ]
        ),
        "query_route_change": {
            "all_query_actions": len(assessments),
            "assessable": len(assessable),
            "not_assessable": len(assessments) - len(assessable),
            "route_changed": sum(bool(item["route_changed"]) for item in assessable),
            "route_unchanged": sum(item["route_changed"] is False for item in assessable),
        },
        "per_problem_success_rounds": rounds,
    }


def _normalized_stage2_config(config: dict[str, Any]) -> dict[str, Any]:
    value = copy.deepcopy(config)
    value["experiment"].pop("arm", None)
    value["experiment"].pop("output_dir", None)
    value["protocol"].pop("prompt_template", None)
    value["protocol"].pop("max_proof_model_calls_per_attempt", None)
    return value


def _stage2_validity(
    *,
    label: str,
    rows: list[dict[str, Any]],
    summary: dict[str, Any],
    config: dict[str, Any],
) -> dict[str, Any]:
    protocol = ProtocolConfig.from_dict(config["protocol"])
    ids = [str(row.get("problem_id")) for row in rows]
    events = [
        event
        for row in rows
        for event in row.get("events") or []
        if isinstance(event, dict)
    ]
    model_events = [event for event in events if event.get("type") == "model"]
    query_events = [event for event in events if event.get("type") == "query"]
    stored_events = [
        event for event in events if event.get("type") == "indexed_search_result_stored"
    ]
    updates = [
        event for event in events if event.get("type") == "indexed_retrieval_context_update"
    ]
    compact_updates = [
        event for event in updates if event.get("representation") == "indexed_summary"
    ]
    view_events = [event for event in events if event.get("type") == "view_search_results"]
    stage2 = [_stage2_summary(row) for row in rows]
    expected_proof_limit = 32 if label == "A2-optional-separate" else None
    per_record_accounting = []
    for row, item in zip(rows, stage2):
        models = [
            event
            for event in row.get("events") or []
            if isinstance(event, dict) and event.get("type") == "model"
        ]
        proof_events = [
            event for event in models if event.get("model_call_class") == "proof_repair"
        ]
        retrieval_events = [
            event for event in models if event.get("model_call_class") == "retrieval_only"
        ]
        indices = [event.get("proof_model_call_index") for event in proof_events]
        per_record_accounting.append(
            item is not None
            and len(models) == int(row.get("model_calls", 0))
            and len(proof_events) + len(retrieval_events) == len(models)
            and indices == list(range(1, len(proof_events) + 1))
            and int(item.get("proof_model_calls", -1)) == len(proof_events)
            and int(item.get("model_calls", -1)) == len(models)
        )
    checks = {
        "n_is_30": len(rows) == 30,
        "unique_advanced_ids": len(ids) == len(set(ids)) == 30
        and all(value.startswith("PB-Advanced-") for value in ids),
        "summary_complete": summary.get("complete") is True and summary.get("n") == 30,
        "no_infrastructure_errors": all(row.get("status") != "infrastructure_error" for row in rows),
        "budgets_respected": all(
            int(row.get("model_calls", 0)) <= 40
            and int(row.get("compiler_calls", 0)) <= 32
            and int(row.get("query_calls", 0)) <= 8
            for row in rows
        ),
        "proof_budget_respected": all(
            item is not None
            and (
                expected_proof_limit is None
                or int(item.get("proof_model_calls", 0)) <= expected_proof_limit
            )
            for item in stage2
        ),
        "configured_budgets": protocol.max_model_calls_per_attempt == 40
        and protocol.max_compiler_calls_per_attempt == 32
        and protocol.max_query_calls_per_attempt == 8
        and protocol.max_proof_model_calls_per_attempt == expected_proof_limit,
        "optional_gap_only": protocol.model.get("initial_search_policy")
        == "optional_gap_only",
        "indexed_context_configured": protocol.model.get("retrieval_context_policy")
        == "indexed_adopted_failed",
        "model_accounting_exact": all(per_record_accounting),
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
        "successful_backend_queries_are_top50": bool(query_events)
        and all(
            len((event.get("result") or {}).get("results") or []) == 50
            for event in query_events
            if not (event.get("result") or {}).get("error")
        ),
        "stored_search_sets_are_full_numbered_top50": bool(stored_events)
        and all(
            event.get("result_count") == 50
            and [row.get("number") for row in (event.get("payload") or {}).get("results") or []]
            == list(range(1, 51))
            for event in stored_events
        ),
        "historical_summaries_are_minimal": bool(compact_updates)
        and all(
            set((event.get("payload") or {}).keys()) == SUMMARY_KEYS
            and (event.get("payload") or {}).get("context_compacted") is True
            and "results" not in (event.get("payload") or {})
            for event in compact_updates
        ),
        "views_are_stored_result_subsets": all(
            (event.get("result") or {}).get("success") is True
            and (event.get("result") or {}).get("result_id")
            == (event.get("arguments") or {}).get("result_id")
            and [row.get("number") for row in (event.get("result") or {}).get("results") or []]
            == (event.get("arguments") or {}).get("numbers")
            for event in view_events
        ),
        "legacy_context_compaction_unused": all(
            event.get("type") != "context_compaction" for event in events
        ),
        "single_trajectory_failure_memory": all(
            sum(event.get("type") == "free_failure_memory_summary" for event in row.get("events") or [])
            == 1
            for row in rows
        ),
        "no_graph_expand": all(event.get("type") != "graph_expand" for event in events),
        "record_protocol_hash": all(
            row.get("config_hash") == summary.get("protocol_hash") for row in rows
        )
        and summary.get("protocol_hash") == canonical_json_hash(protocol.to_dict()),
        "retrieval_frozen": summary.get("retrieval", {}).get("candidate_top_k_before_rerank") == 50
        and summary.get("retrieval", {}).get("graph_expand_m") == 200
        and summary.get("retrieval", {}).get("rank_fusion") == "qwen_ppr_zscore"
        and protocol.query_top_k == 50,
    }
    return {"pass": all(checks.values()), "checks": checks}


def _paired(
    *,
    left_label: str,
    right_label: str,
    arms: dict[str, dict[str, Any]],
    rows: dict[str, dict[str, dict[str, Any]]],
    ids: list[str],
    resamples: int,
    seed: int,
) -> dict[str, Any]:
    left = set(arms[left_label]["solved_problem_ids"])
    right = set(arms[right_label]["solved_problem_ids"])
    left_only = sorted(left - right)
    right_only = sorted(right - left)
    return {
        "direction": f"{left_label}_minus_{right_label}",
        "solved_delta": len(left) - len(right),
        "accuracy_delta": (len(left) - len(right)) / len(ids),
        "left_only_successes": left_only,
        "right_only_successes": right_only,
        "shared_successes": sorted(left & right),
        "exact_mcnemar_p_two_sided": _exact_mcnemar(len(left_only), len(right_only)),
        "accuracy_delta_paired_bootstrap": _paired_bootstrap(
            [float(problem_id in left) for problem_id in ids],
            [float(problem_id in right) for problem_id in ids],
            resamples=resamples,
            seed=seed,
        ),
        "model_call_delta_paired_bootstrap": _paired_bootstrap(
            [float(rows[left_label][problem_id]["model_calls"]) for problem_id in ids],
            [float(rows[right_label][problem_id]["model_calls"]) for problem_id in ids],
            resamples=resamples,
            seed=seed + 1,
        ),
        "cost_delta_usd_paired_bootstrap": _paired_bootstrap(
            [arms[left_label]["per_problem_cost_usd"][problem_id] for problem_id in ids],
            [arms[right_label]["per_problem_cost_usd"][problem_id] for problem_id in ids],
            resamples=resamples,
            seed=seed + 2,
        ),
    }


def analyze(args: argparse.Namespace) -> dict[str, Any]:
    directories = {
        "A2-optional-search": Path(args.stage1_dir).resolve(),
        "A2-optional-separate": Path(args.separate_dir).resolve(),
        "A2-optional-40": Path(args.control_dir).resolve(),
    }
    loaded: dict[str, dict[str, Any]] = {}
    for label, directory in directories.items():
        loaded[label] = {
            "rows": _read_jsonl(directory / "per_problem.jsonl"),
            "summary": _read_json(directory / "summary.json"),
            "config": yaml.safe_load(
                (directory / "config.snapshot.yaml").read_text(encoding="utf-8")
            ),
        }
    id_sets = {label: set(_row_map(value["rows"])) for label, value in loaded.items()}
    if len({frozenset(value) for value in id_sets.values()}) != 1:
        raise ValueError("problem ID sets differ")
    ids = sorted(next(iter(id_sets.values())))
    stage1_kernel = _read_json(Path(args.stage1_kernel))
    stage2_kernel = _read_json(Path(args.stage2_kernel))
    kernels = {
        "A2-optional-search": _kernel_map(stage1_kernel, "A2-optional-search"),
        "A2-optional-separate": _kernel_map(stage2_kernel, "A2-optional-separate"),
        "A2-optional-40": _kernel_map(stage2_kernel, "A2-optional-40"),
    }
    arms = {
        label: _arm(
            label=label,
            rows=value["rows"],
            summary=value["summary"],
            kernel=kernels[label],
        )
        for label, value in loaded.items()
    }
    rows = {label: _row_map(value["rows"]) for label, value in loaded.items()}
    comparisons = {
        "separate_minus_optional_search": _paired(
            left_label="A2-optional-separate",
            right_label="A2-optional-search",
            arms=arms,
            rows=rows,
            ids=ids,
            resamples=args.resamples,
            seed=args.seed,
        ),
        "separate_minus_optional_40": _paired(
            left_label="A2-optional-separate",
            right_label="A2-optional-40",
            arms=arms,
            rows=rows,
            ids=ids,
            resamples=args.resamples,
            seed=args.seed + 10,
        ),
    }
    validity = {
        label: _stage2_validity(
            label=label,
            rows=loaded[label]["rows"],
            summary=loaded[label]["summary"],
            config=loaded[label]["config"],
        )
        for label in STAGE2_LABELS
    }
    validity["matched_except_reserved_proof_budget"] = (
        _normalized_stage2_config(loaded["A2-optional-separate"]["config"])
        == _normalized_stage2_config(loaded["A2-optional-40"]["config"])
    )
    kernel_ok = (
        stage1_kernel.get("status") == "PASS"
        and stage2_kernel.get("status") == "PASS"
    )
    validity_ok = all(
        item["pass"] if isinstance(item, dict) else bool(item)
        for item in validity.values()
    )
    separate_solved = set(arms["A2-optional-separate"]["solved_problem_ids"])
    control_solved = set(arms["A2-optional-40"]["solved_problem_ids"])
    return {
        "schema_version": 1,
        "status": "PASS" if kernel_ok and validity_ok else "AUDIT_FAILED",
        "n": len(ids),
        "arms": arms,
        "comparisons": comparisons,
        "acceptance": {
            "optional_separate_at_least_one_more_than_optional_40": (
                len(separate_solved) >= len(control_solved) + 1
            ),
            "PB-Advanced-001": {
                label: "PB-Advanced-001" in set(arm["solved_problem_ids"])
                for label, arm in arms.items()
            },
        },
        "validity": validity,
        "kernel_rechecks": {
            "stage1": str(Path(args.stage1_kernel).resolve()),
            "stage2": str(Path(args.stage2_kernel).resolve()),
        },
        "sources": {label: str(directory) for label, directory in directories.items()},
    }


def _render(result: dict[str, Any]) -> str:
    lines = [
        "# Advanced A2 optional budget separation",
        "",
        f"Audit status: **{result['status']}**",
        "",
        "| System | solved | total solve@8 | @16 | @32 | @40 | model | proof model | compiler | backend query | view | cost |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label in LABELS:
        arm = result["arms"][label]
        solve = arm["solve_at_total_model"]
        totals = arm["totals"]
        lines.append(
            f"| {label} | {arm['solved']}/{arm['n']} | {solve['8']} | {solve['16']} | "
            f"{solve['32']} | {solve['40']} | {totals['model_calls']} | "
            f"{totals['proof_model_calls'] if totals['proof_model_calls'] is not None else 'n/a'} | "
            f"{totals['compiler_calls']} | {totals['backend_query_calls']} | "
            f"{totals['view_search_results_calls'] if totals['view_search_results_calls'] is not None else 'n/a'} | "
            f"${arm['reference_cost_usd']:.3f} |"
        )
    lines.extend(["", "## Comparisons", ""])
    for name, comparison in result["comparisons"].items():
        ci = comparison["accuracy_delta_paired_bootstrap"]["ci_95"]
        lines.append(
            f"- {name}: {comparison['solved_delta']:+d}/30, 95% CI "
            f"[{ci[0]:+.4f}, {ci[1]:+.4f}], McNemar "
            f"p={comparison['exact_mcnemar_p_two_sided']:.4g}."
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage1-dir", required=True)
    parser.add_argument("--separate-dir", required=True)
    parser.add_argument("--control-dir", required=True)
    parser.add_argument("--stage1-kernel", required=True)
    parser.add_argument("--stage2-kernel", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--resamples", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20260807)
    args = parser.parse_args()
    result = analyze(args)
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
                "solved": {
                    label: result["arms"][label]["solved"] for label in LABELS
                },
                "acceptance": result["acceptance"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
