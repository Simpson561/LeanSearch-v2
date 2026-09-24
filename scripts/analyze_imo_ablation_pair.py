#!/usr/bin/env python3
"""Validate and compare two paired IMO-LeanProofBench evaluation arms."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import statistics
from pathlib import Path
from typing import Any


def _read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"expected JSON object: {path}")
    return payload


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows = [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not all(isinstance(row, dict) for row in rows):
        raise ValueError(f"expected JSON objects in: {path}")
    return rows


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _wilson(successes: int, n: int, z: float = 1.959963984540054) -> list[float]:
    if n <= 0:
        raise ValueError("Wilson interval requires n > 0")
    rate = successes / n
    denominator = 1.0 + z * z / n
    centre = (rate + z * z / (2.0 * n)) / denominator
    radius = z * math.sqrt(rate * (1.0 - rate) / n + z * z / (4.0 * n * n)) / denominator
    return [centre - radius, centre + radius]


def _exact_mcnemar(left_only: int, right_only: int) -> float:
    discordant = left_only + right_only
    if discordant == 0:
        return 1.0
    tail = min(left_only, right_only)
    probability = sum(math.comb(discordant, k) for k in range(tail + 1)) / (2**discordant)
    return min(1.0, 2.0 * probability)


def _percentile(sorted_values: list[float], probability: float) -> float:
    if not sorted_values:
        raise ValueError("percentile requires values")
    position = probability * (len(sorted_values) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return sorted_values[lower]
    fraction = position - lower
    return sorted_values[lower] * (1.0 - fraction) + sorted_values[upper] * fraction


def _paired_bootstrap(
    left: list[int],
    right: list[int],
    *,
    resamples: int,
    seed: int,
) -> dict[str, Any]:
    if len(left) != len(right) or not left:
        raise ValueError("paired bootstrap requires non-empty equal-length vectors")
    n = len(left)
    deltas = [right[index] - left[index] for index in range(n)]
    generator = random.Random(seed)
    draws = sorted(
        sum(deltas[generator.randrange(n)] for _ in range(n)) / n
        for _ in range(resamples)
    )
    return {
        "observed_delta": sum(deltas) / n,
        "ci_95": [_percentile(draws, 0.025), _percentile(draws, 0.975)],
        "resamples": resamples,
        "seed": seed,
    }


def _successful_compiler_event(record: dict[str, Any]) -> bool:
    for event in record.get("events") or []:
        if not isinstance(event, dict) or event.get("type") != "compiler":
            continue
        result = event.get("result") or {}
        if (
            result.get("success") is True
            and result.get("complete") is True
            and result.get("has_sorry") is False
            and result.get("rejected") is False
        ):
            return True
    return False


def _model_protocol_checks(records: list[dict[str, Any]]) -> dict[str, bool]:
    model_events = [
        event
        for record in records
        for event in (record.get("events") or [])
        if isinstance(event, dict) and event.get("type") == "model"
    ]
    return {
        "has_model_events": bool(model_events),
        "all_model_events_thinking_level_high": bool(model_events)
        and all((event.get("sampling") or {}).get("thinking_level") == "HIGH" for event in model_events),
        "all_model_events_google_search_enabled": bool(model_events)
        and all(
            (event.get("provider_metadata") or {}).get("google_search_enabled") is True
            for event in model_events
        ),
        "all_model_events_max_tokens_65536": bool(model_events)
        and all((event.get("sampling") or {}).get("max_tokens") == 65536 for event in model_events),
    }


def _retrieval_shape_checks(
    records: list[dict[str, Any]], summary: dict[str, Any]
) -> dict[str, Any]:
    response_mode = (summary.get("retrieval") or {}).get("response_mode", "flat")
    query_events = [
        event
        for record in records
        for event in (record.get("events") or [])
        if isinstance(event, dict) and event.get("type") == "query"
    ]
    result_sets = [
        (event.get("result") or {}).get("results") or []
        for event in query_events
        if not (event.get("result") or {}).get("error")
    ]
    check: dict[str, Any] = {
        "response_mode": response_mode,
        "query_events": len(query_events),
        "successful_query_events": len(result_sets),
        "max_results_in_query": max((len(rows) for rows in result_sets), default=0),
    }
    if response_mode in {"balanced", "balanced_evidence"}:
        semantic_k = int((summary.get("retrieval") or {}).get("semantic_anchor_k", 8))
        graph_k = int((summary.get("retrieval") or {}).get("graph_only_k", 4))
        counts = []
        ranks_valid = True
        for rows in result_sets:
            semantic = [row for row in rows if row.get("retrieval_group") == "semantic_anchor"]
            graph = [row for row in rows if row.get("retrieval_group") == "graph_candidate"]
            unknown = [
                row
                for row in rows
                if row.get("retrieval_group") not in {"semantic_anchor", "graph_candidate"}
            ]
            counts.append((len(semantic), len(graph), len(unknown)))
            ranks_valid = ranks_valid and [row.get("group_rank") for row in semantic] == list(
                range(1, len(semantic) + 1)
            )
            ranks_valid = ranks_valid and [row.get("group_rank") for row in graph] == list(
                range(1, len(graph) + 1)
            )
        check.update(
            {
                "semantic_anchor_limit": semantic_k,
                "graph_candidate_limit": graph_k,
                "all_queries_within_balanced_limits": all(
                    semantic <= semantic_k and graph <= graph_k and unknown == 0
                    for semantic, graph, unknown in counts
                ),
                "all_group_ranks_contiguous": ranks_valid,
                "semantic_cards": sum(count[0] for count in counts),
                "graph_cards": sum(count[1] for count in counts),
            }
        )
    else:
        top_k = int((summary.get("budgets") or {}).get("query_top_k", 0))
        check["all_queries_within_flat_top_k"] = all(len(rows) <= top_k for rows in result_sets)
    return check


def _web_details(records: list[dict[str, Any]]) -> tuple[list[str], list[str], list[str]]:
    triggered: list[str] = []
    successful: list[str] = []
    queries: list[str] = []
    for record in records:
        record_queries: list[str] = []
        for event in record.get("events") or []:
            if not isinstance(event, dict) or event.get("type") != "model":
                continue
            metadata = event.get("provider_metadata") or {}
            record_queries.extend(str(value) for value in metadata.get("google_search_queries") or [])
        if record_queries:
            triggered.append(str(record.get("problem_id")))
            queries.extend(record_queries)
            if record.get("success") is True:
                successful.append(str(record.get("problem_id")))
    return sorted(triggered), sorted(successful), queries


def _arm_summary(
    summary: dict[str, Any], records: list[dict[str, Any]]
) -> dict[str, Any]:
    n = len(records)
    solved_ids = sorted(str(row["problem_id"]) for row in records if row.get("success") is True)
    usage_keys = {
        "input_tokens",
        "output_tokens",
        "candidate_tokens",
        "thinking_tokens",
        "cache_creation_input_tokens",
        "cache_read_input_tokens",
        "web_search_queries",
    }
    usage = {
        key: sum(int((row.get("token_usage") or {}).get(key, 0)) for row in records)
        for key in sorted(usage_keys)
    }
    web_ids, web_successes, web_queries = _web_details(records)
    cost = float(summary.get("api_cost_usd", 0.0))
    return {
        "n": n,
        "solved": len(solved_ids),
        "pass_at_1": len(solved_ids) / n,
        "wilson_95_ci": _wilson(len(solved_ids), n),
        "solved_problem_ids": solved_ids,
        "infrastructure_errors": sum(row.get("status") == "infrastructure_error" for row in records),
        "timed_out": sum(bool(row.get("timed_out")) for row in records),
        "model_calls": sum(int(row.get("model_calls", 0)) for row in records),
        "compiler_calls": sum(int(row.get("compiler_calls", 0)) for row in records),
        "query_calls": sum(int(row.get("query_calls", 0)) for row in records),
        "token_usage": usage,
        "web_triggered_problem_ids": web_ids,
        "web_triggered_success_ids": web_successes,
        "web_search_query_texts": web_queries,
        "reference_cost_usd": cost,
        "reference_cost_per_problem_usd": cost / n,
        "reference_cost_per_solved_problem_usd": cost / len(solved_ids) if solved_ids else None,
        "median_problem_elapsed_s": statistics.median(float(row.get("elapsed_s", 0.0)) for row in records),
        "retrieval_shape": _retrieval_shape_checks(records, summary),
    }


def _validate_arm(
    label: str,
    summary: dict[str, Any],
    records: list[dict[str, Any]],
) -> dict[str, Any]:
    ids = [str(row.get("problem_id")) for row in records]
    solved = sum(row.get("success") is True for row in records)
    checks = {
        "summary_complete": summary.get("complete") is True,
        "summary_n_matches_records": summary.get("n") == len(records),
        "summary_solved_matches_records": summary.get("solved") == solved,
        "thirty_records": len(records) == 30,
        "unique_problem_ids": len(ids) == len(set(ids)),
        "all_records_complete": all(row.get("status") == "complete" for row in records),
        "all_successes_have_verified_compiler_event": all(
            _successful_compiler_event(row) for row in records if row.get("success") is True
        ),
    }
    checks.update(_model_protocol_checks(records))
    failed = [name for name, passed in checks.items() if passed is not True]
    if failed:
        raise ValueError(f"{label} failed validity checks: {', '.join(failed)}")
    return checks


def _nested_differences(left: Any, right: Any, prefix: str = "") -> list[dict[str, Any]]:
    if isinstance(left, dict) and isinstance(right, dict):
        rows: list[dict[str, Any]] = []
        for key in sorted(set(left) | set(right)):
            child = f"{prefix}.{key}" if prefix else str(key)
            rows.extend(_nested_differences(left.get(key), right.get(key), child))
        return rows
    if left != right:
        return [{"field": prefix, "baseline": left, "candidate": right}]
    return []


def build_comparison(
    *,
    baseline_label: str,
    candidate_label: str,
    baseline_summary: dict[str, Any],
    candidate_summary: dict[str, Any],
    baseline_records: list[dict[str, Any]],
    candidate_records: list[dict[str, Any]],
    baseline_summary_path: Path,
    candidate_summary_path: Path,
    baseline_records_path: Path,
    candidate_records_path: Path,
    bootstrap_resamples: int,
    bootstrap_seed: int,
) -> dict[str, Any]:
    baseline_checks = _validate_arm(baseline_label, baseline_summary, baseline_records)
    candidate_checks = _validate_arm(candidate_label, candidate_summary, candidate_records)
    baseline_by_id = {str(row["problem_id"]): row for row in baseline_records}
    candidate_by_id = {str(row["problem_id"]): row for row in candidate_records}
    if set(baseline_by_id) != set(candidate_by_id):
        raise ValueError("paired arms do not contain identical problem IDs")
    ids = sorted(baseline_by_id)
    if any(baseline_by_id[key].get("seed") != candidate_by_id[key].get("seed") for key in ids):
        raise ValueError("paired arms do not use identical per-problem seeds")
    baseline_outcomes = [int(baseline_by_id[key].get("success") is True) for key in ids]
    candidate_outcomes = [int(candidate_by_id[key].get("success") is True) for key in ids]
    both = [key for key in ids if baseline_by_id[key].get("success") is True and candidate_by_id[key].get("success") is True]
    baseline_only = [key for key in ids if baseline_by_id[key].get("success") is True and candidate_by_id[key].get("success") is not True]
    candidate_only = [key for key in ids if baseline_by_id[key].get("success") is not True and candidate_by_id[key].get("success") is True]
    neither = [key for key in ids if baseline_by_id[key].get("success") is not True and candidate_by_id[key].get("success") is not True]
    baseline_arm = _arm_summary(baseline_summary, baseline_records)
    candidate_arm = _arm_summary(candidate_summary, candidate_records)
    return {
        "benchmark": "IMO-LeanProofBench",
        "subset": baseline_summary.get("subset"),
        "n": len(ids),
        "comparison": f"{candidate_label} versus {baseline_label}",
        "baseline_label": baseline_label,
        "candidate_label": candidate_label,
        "paired_controls": {
            "same_problem_ids": True,
            "same_per_problem_seeds": True,
            "model_differences": _nested_differences(
                baseline_summary.get("model") or {}, candidate_summary.get("model") or {}
            ),
            "budget_differences": _nested_differences(
                baseline_summary.get("budgets") or {}, candidate_summary.get("budgets") or {}
            ),
            "retrieval_differences": _nested_differences(
                baseline_summary.get("retrieval") or {}, candidate_summary.get("retrieval") or {}
            ),
        },
        "arms": {baseline_label: baseline_arm, candidate_label: candidate_arm},
        "paired_result": {
            "absolute_delta": candidate_arm["pass_at_1"] - baseline_arm["pass_at_1"],
            "both_solved": both,
            f"{baseline_label}_only": baseline_only,
            f"{candidate_label}_only": candidate_only,
            "neither_solved": neither,
            "discordant_counts": {
                f"{baseline_label}_only": len(baseline_only),
                f"{candidate_label}_only": len(candidate_only),
            },
            "exact_mcnemar_two_sided_p": _exact_mcnemar(len(baseline_only), len(candidate_only)),
            "paired_bootstrap": _paired_bootstrap(
                baseline_outcomes,
                candidate_outcomes,
                resamples=bootstrap_resamples,
                seed=bootstrap_seed,
            ),
        },
        "cost_delta_candidate_minus_baseline": {
            "reference_cost_usd": candidate_arm["reference_cost_usd"] - baseline_arm["reference_cost_usd"],
            "input_tokens": candidate_arm["token_usage"]["input_tokens"] - baseline_arm["token_usage"]["input_tokens"],
            "output_tokens": candidate_arm["token_usage"]["output_tokens"] - baseline_arm["token_usage"]["output_tokens"],
            "thinking_tokens": candidate_arm["token_usage"]["thinking_tokens"] - baseline_arm["token_usage"]["thinking_tokens"],
            "median_problem_elapsed_s": candidate_arm["median_problem_elapsed_s"] - baseline_arm["median_problem_elapsed_s"],
        },
        "validity_checks": {baseline_label: baseline_checks, candidate_label: candidate_checks},
        "source_artifacts": {
            "baseline_summary": {"path": str(baseline_summary_path.resolve()), "sha256": _sha256(baseline_summary_path)},
            "baseline_records": {"path": str(baseline_records_path.resolve()), "sha256": _sha256(baseline_records_path)},
            "candidate_summary": {"path": str(candidate_summary_path.resolve()), "sha256": _sha256(candidate_summary_path)},
            "candidate_records": {"path": str(candidate_records_path.resolve()), "sha256": _sha256(candidate_records_path)},
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-label", required=True)
    parser.add_argument("--candidate-label", required=True)
    parser.add_argument("--baseline-summary", type=Path, required=True)
    parser.add_argument("--candidate-summary", type=Path, required=True)
    parser.add_argument("--baseline-records", type=Path, required=True)
    parser.add_argument("--candidate-records", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bootstrap-resamples", type=int, default=100_000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260804)
    args = parser.parse_args()
    if args.bootstrap_resamples < 1:
        parser.error("--bootstrap-resamples must be positive")
    payload = build_comparison(
        baseline_label=args.baseline_label,
        candidate_label=args.candidate_label,
        baseline_summary=_read_json(args.baseline_summary),
        candidate_summary=_read_json(args.candidate_summary),
        baseline_records=_read_jsonl(args.baseline_records),
        candidate_records=_read_jsonl(args.candidate_records),
        baseline_summary_path=args.baseline_summary,
        candidate_summary_path=args.candidate_summary,
        baseline_records_path=args.baseline_records,
        candidate_records_path=args.candidate_records,
        bootstrap_resamples=args.bootstrap_resamples,
        bootstrap_seed=args.bootstrap_seed,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
