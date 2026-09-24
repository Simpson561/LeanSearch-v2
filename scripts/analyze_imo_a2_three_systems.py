#!/usr/bin/env python3
"""Audit and compare Graph, LeanSearch, and compiler-only IMO A2 runs."""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
from pathlib import Path
from typing import Any

import yaml

from audit_imo_compile_trajectories import audit


KS = (8, 16, 32)
LABELS = ("Graph Search", "LeanSearch", "Compiler-only")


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


def _row_map(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    result = {str(row["problem_id"]): row for row in rows}
    if len(result) != len(rows):
        raise ValueError("duplicate problem IDs")
    return result


def _audit_map(payload: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {str(row["problem_id"]): row for row in payload["per_problem"]}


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
    deltas = [a - b for a, b in zip(left, right, strict=True)]
    generator = random.Random(seed)
    draws = [
        statistics.fmean(deltas[generator.randrange(len(deltas))] for _ in deltas)
        for _ in range(resamples)
    ]
    return {
        "observed_mean_delta": statistics.fmean(deltas),
        "ci_95": [_percentile(draws, 0.025), _percentile(draws, 0.975)],
        "resamples": resamples,
        "seed": seed,
    }


def _wilson_interval(successes: int, n: int, z: float = 1.959963984540054) -> list[float]:
    if n <= 0:
        raise ValueError("Wilson interval requires n > 0")
    p = successes / n
    denominator = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denominator
    margin = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return [max(0.0, center - margin), min(1.0, center + margin)]


def _exact_mcnemar(left_only: int, right_only: int) -> float:
    discordant = left_only + right_only
    if discordant == 0:
        return 1.0
    tail = sum(
        math.comb(discordant, value) for value in range(min(left_only, right_only) + 1)
    ) / (2**discordant)
    return min(1.0, 2 * tail)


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


def _record_cost(record: dict[str, Any], summary: dict[str, Any]) -> float:
    usage = record.get("token_usage") or {}
    input_tokens = int(usage.get("input_tokens", 0))
    output_tokens = int(usage.get("output_tokens", 0))
    cached_tokens = int(usage.get("cache_read_input_tokens", 0))
    prices = summary["api_pricing_usd_per_mtok"]
    uncached = max(input_tokens - cached_tokens, 0)
    return (
        uncached * float(prices["input"])
        + cached_tokens * float(prices["input"]) * 0.1
        + output_tokens * float(prices["output"])
    ) / 1_000_000


def _solve_at(audit_payload: dict[str, Any], k: int) -> int:
    return sum(
        row["first_success_model_call"] is not None
        and int(row["first_success_model_call"]) <= k
        for row in audit_payload["per_problem"]
    )


def _common_protocol_projection(config: dict[str, Any]) -> dict[str, Any]:
    experiment = config["experiment"]
    protocol = config["protocol"]
    return {
        "dataset": config["dataset"],
        "limit": experiment["limit"],
        "offset": experiment["offset"],
        "parallelism": experiment["parallelism"],
        "prices": [experiment["input_cost_per_mtok"], experiment["output_cost_per_mtok"]],
        "model": protocol["model"],
        "compiler": protocol["compiler"],
        "prompt_template": protocol["prompt_template"],
        "max_model_calls": protocol["max_model_calls_per_attempt"],
        "max_compiler_calls": protocol["max_compiler_calls_per_attempt"],
        "repair_strategy": protocol["repair_strategy"],
        "query_top_k": protocol["query_top_k"],
        "compiler_timeout_s": protocol["compiler_timeout_s"],
        "attempt_timeout_s": protocol["attempt_timeout_s"],
        "temperature": protocol["temperature"],
        "top_p": protocol["top_p"],
        "max_tokens": protocol["max_tokens"],
        "sampling_top_k": protocol["sampling_top_k"],
        "base_seed": protocol["base_seed"],
        "infrastructure_retries": protocol["infrastructure_retries"],
    }


def _validity(
    rows: list[dict[str, Any]],
    summary: dict[str, Any],
    config: dict[str, Any],
    *,
    label: str,
    subset: str,
) -> dict[str, Any]:
    ids = [str(row.get("problem_id")) for row in rows]
    events = [
        event
        for row in rows
        for event in row.get("events") or []
        if isinstance(event, dict)
    ]
    model_events = [event for event in events if event.get("type") == "model"]
    query_events = [event for event in events if event.get("type") == "query"]
    compiler_only = label == "Compiler-only"
    expected_queries = 0 if compiler_only else 8
    checks = {
        "n_is_30": len(rows) == 30,
        "unique_ids": len(ids) == len(set(ids)),
        "selected_subset_only": all(
            value.startswith(f"PB-{subset.capitalize()}-") for value in ids
        ),
        "record_stage_and_split_match": all(
            row.get("stage") == f"imo_{subset}" and row.get("split") == subset
            for row in rows
        ),
        "summary_complete": summary.get("complete") is True,
        "no_infrastructure_errors": all(
            row.get("status") != "infrastructure_error" for row in rows
        ),
        "success_matches_compiler_evidence": all(
            bool(row.get("success")) == (_successful_compiler_result(row) is not None)
            for row in rows
        ),
        "call_budgets_respected": all(
            int(row.get("model_calls", 0)) <= 32
            and int(row.get("compiler_calls", 0)) <= 32
            and int(row.get("query_calls", 0)) <= expected_queries
            for row in rows
        ),
        "configured_query_budget_matches": config["protocol"]["max_query_calls_per_attempt"]
        == expected_queries,
        "all_model_events_high_64k_default_temperature": bool(model_events)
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
        "query_tool_presence_matches_arm": (not query_events) if compiler_only else True,
        "all_successful_queries_return_at_most_top50": all(
            len((event.get("result") or {}).get("results") or []) <= 50
            for event in query_events
            if not (event.get("result") or {}).get("error")
        ),
        "config_hash_matches_summary": all(
            row.get("config_hash") == summary.get("protocol_hash") for row in rows
        ),
        "repair_mode_is_free_failure_memory":
        (summary.get("repair_strategy") or {}).get("mode") == "free_failure_memory",
    }
    return {"pass": all(checks.values()), "checks": checks}


def _arm_payload(
    rows: list[dict[str, Any]],
    summary: dict[str, Any],
    audit_payload: dict[str, Any],
) -> dict[str, Any]:
    solved = sorted(str(row["problem_id"]) for row in rows if row.get("success"))
    costs = {str(row["problem_id"]): _record_cost(row, summary) for row in rows}
    return {
        "n": len(rows),
        "solved": len(solved),
        "accuracy": len(solved) / len(rows),
        "wilson_95": _wilson_interval(len(solved), len(rows)),
        "solved_problem_ids": solved,
        "solve_at": {str(k): _solve_at(audit_payload, k) for k in KS},
        "totals": audit_payload["totals"],
        "repeated_error_ratio": audit_payload["repeated_error_ratio_over_failed_compiles"],
        "proof_edit_counts": audit_payload["proof_edit_counts"],
        "reference_cost_usd": float(summary["api_cost_usd"]),
        "reference_cost_per_success_usd": (
            float(summary["api_cost_usd"]) / len(solved) if solved else None
        ),
        "per_problem_cost_usd": costs,
    }


def _pair(
    left_label: str,
    right_label: str,
    arms: dict[str, dict[str, Any]],
    audit_maps: dict[str, dict[str, dict[str, Any]]],
    ids: list[str],
    *,
    resamples: int,
    seed: int,
) -> dict[str, Any]:
    left = arms[left_label]
    right = arms[right_label]
    left_set = set(left["solved_problem_ids"])
    right_set = set(right["solved_problem_ids"])
    left_only = sorted(left_set - right_set)
    right_only = sorted(right_set - left_set)
    success_bootstrap = _paired_bootstrap(
        [float(audit_maps[left_label][problem_id]["success"]) for problem_id in ids],
        [float(audit_maps[right_label][problem_id]["success"]) for problem_id in ids],
        resamples=resamples,
        seed=seed,
    )
    return {
        "direction": f"{left_label}_minus_{right_label}",
        "solved_delta": left["solved"] - right["solved"],
        "accuracy_delta": left["accuracy"] - right["accuracy"],
        "left_only_successes": left_only,
        "right_only_successes": right_only,
        "shared_successes": sorted(left_set & right_set),
        "exact_mcnemar_p_two_sided": _exact_mcnemar(len(left_only), len(right_only)),
        "accuracy_delta_paired_bootstrap": success_bootstrap,
        "terminal_model_call_delta_paired_bootstrap": _paired_bootstrap(
            [float(audit_maps[left_label][problem_id]["model_calls"]) for problem_id in ids],
            [float(audit_maps[right_label][problem_id]["model_calls"]) for problem_id in ids],
            resamples=resamples,
            seed=seed + 1,
        ),
        "terminal_compiler_call_delta_paired_bootstrap": _paired_bootstrap(
            [float(audit_maps[left_label][problem_id]["compiler_calls"]) for problem_id in ids],
            [float(audit_maps[right_label][problem_id]["compiler_calls"]) for problem_id in ids],
            resamples=resamples,
            seed=seed + 2,
        ),
        "cost_delta_usd_paired_bootstrap": _paired_bootstrap(
            [left["per_problem_cost_usd"][problem_id] for problem_id in ids],
            [right["per_problem_cost_usd"][problem_id] for problem_id in ids],
            resamples=resamples,
            seed=seed + 3,
        ),
    }


def _load_arm(directory: Path) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any], dict[str, Any]]:
    rows = _read_jsonl(directory / "per_problem.jsonl")
    summary = _read_json(directory / "summary.json")
    config = yaml.safe_load((directory / "config.snapshot.yaml").read_text(encoding="utf-8"))
    audit_payload = audit(rows, source=directory / "per_problem.jsonl")
    return rows, summary, config, audit_payload


def analyze(
    directories: dict[str, Path],
    *,
    subset: str,
    resamples: int,
    seed: int,
    basic_directories: dict[str, Path] | None = None,
) -> dict[str, Any]:
    loaded = {label: _load_arm(directory) for label, directory in directories.items()}
    maps = {label: _row_map(value[0]) for label, value in loaded.items()}
    id_sets = {label: set(rows) for label, rows in maps.items()}
    if len({frozenset(values) for values in id_sets.values()}) != 1:
        raise ValueError("system problem ID sets differ")
    ids = sorted(next(iter(id_sets.values())))
    audit_maps = {label: _audit_map(value[3]) for label, value in loaded.items()}
    arms = {
        label: _arm_payload(value[0], value[1], value[3])
        for label, value in loaded.items()
    }
    validity = {
        label: _validity(value[0], value[1], value[2], label=label, subset=subset)
        for label, value in loaded.items()
    }
    projections = [_common_protocol_projection(value[2]) for value in loaded.values()]
    validity["matched_common_protocol"] = all(item == projections[0] for item in projections[1:])
    pairs = {}
    pair_specs = (("Graph Search", "LeanSearch"), ("Graph Search", "Compiler-only"), ("LeanSearch", "Compiler-only"))
    for index, (left, right) in enumerate(pair_specs):
        pairs[f"{left}_vs_{right}"] = _pair(
            left, right, arms, audit_maps, ids,
            resamples=resamples, seed=seed + index * 10,
        )
    basic_to_selected = None
    if basic_directories is not None:
        basic_loaded = {label: _load_arm(directory) for label, directory in basic_directories.items()}
        basic_arms = {
            label: _arm_payload(value[0], value[1], value[3])
            for label, value in basic_loaded.items()
        }
        basic_to_selected = {
            label: {
                "basic": basic_arms[label],
                subset: arms[label],
                "solved_delta_selected_minus_basic": arms[label]["solved"] - basic_arms[label]["solved"],
                "accuracy_delta_selected_minus_basic": arms[label]["accuracy"] - basic_arms[label]["accuracy"],
            }
            for label in LABELS
        }
    validity_pass = all(
        value["pass"] if isinstance(value, dict) else value
        for value in validity.values()
    )
    per_problem = []
    for problem_id in ids:
        item: dict[str, Any] = {"problem_id": problem_id}
        for label in LABELS:
            audited = audit_maps[label][problem_id]
            item[label] = {
                "success": audited["success"],
                "first_success_model_call": audited["first_success_model_call"],
                "first_success_compiler_call": audited["first_success_compiler_call"],
                "terminal_model_calls": audited["model_calls"],
                "terminal_compiler_calls": audited["compiler_calls"],
                "query_calls": int(maps[label][problem_id].get("query_calls", 0)),
                "cost_usd": arms[label]["per_problem_cost_usd"][problem_id],
            }
        per_problem.append(item)
    return {
        "schema_version": 1,
        "status": "PASS" if validity_pass else "AUDIT_FAILED",
        "subset": subset,
        "n": len(ids),
        "arms": arms,
        "paired": pairs,
        "basic_to_selected_descriptive": basic_to_selected,
        "per_problem": per_problem,
        "validity": validity,
        "source": {label: str(directory) for label, directory in directories.items()},
    }


def _render(result: dict[str, Any]) -> str:
    lines = [
        f"# IMO {result['subset'].capitalize()} A2 three-system comparison",
        "",
        f"Audit status: **{result['status']}**",
        "",
        "| System | solved | solve@8 | solve@16 | solve@32 | model | compiler | query | cost |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label in LABELS:
        arm = result["arms"][label]
        totals = arm["totals"]
        lines.append(
            f"| {label} | {arm['solved']}/{arm['n']} | {arm['solve_at']['8']} | "
            f"{arm['solve_at']['16']} | {arm['solve_at']['32']} | "
            f"{totals['model_calls']} | {totals['compiler_calls']} | "
            f"{totals['query_calls']} | ${arm['reference_cost_usd']:.3f} |"
        )
    lines.extend(["", "## Paired comparisons", ""])
    for pair in result["paired"].values():
        ci = pair["accuracy_delta_paired_bootstrap"]["ci_95"]
        lines.append(
            f"- {pair['direction']}: {pair['solved_delta']:+d}/30; "
            f"95% paired bootstrap [{ci[0]:+.4f}, {ci[1]:+.4f}]; "
            f"exact McNemar p={pair['exact_mcnemar_p_two_sided']:.6g}."
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--graph-dir", required=True)
    parser.add_argument("--leansearch-dir", required=True)
    parser.add_argument("--compiler-only-dir", required=True)
    parser.add_argument("--basic-graph-dir")
    parser.add_argument("--basic-leansearch-dir")
    parser.add_argument("--basic-compiler-only-dir")
    parser.add_argument("--subset", choices=("basic", "advanced"), required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--resamples", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20260807)
    args = parser.parse_args()
    directories = {
        "Graph Search": Path(args.graph_dir).resolve(),
        "LeanSearch": Path(args.leansearch_dir).resolve(),
        "Compiler-only": Path(args.compiler_only_dir).resolve(),
    }
    basic_args = (args.basic_graph_dir, args.basic_leansearch_dir, args.basic_compiler_only_dir)
    if any(basic_args) and not all(basic_args):
        parser.error("all three --basic-*-dir arguments must be supplied together")
    basic_directories = None
    if all(basic_args):
        basic_directories = {
            "Graph Search": Path(args.basic_graph_dir).resolve(),
            "LeanSearch": Path(args.basic_leansearch_dir).resolve(),
            "Compiler-only": Path(args.basic_compiler_only_dir).resolve(),
        }
    result = analyze(
        directories,
        subset=args.subset,
        resamples=args.resamples,
        seed=args.seed,
        basic_directories=basic_directories,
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
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
