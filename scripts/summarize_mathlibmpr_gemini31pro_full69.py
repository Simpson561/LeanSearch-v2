#!/usr/bin/env python3
"""Audit and summarize the preregistered Gemini 3.1 Pro MathlibMPR run."""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import random
from pathlib import Path
from typing import Any

import yaml

from leansearchv2.eval.premise_metrics import aggregate, score_one


KS = [5, 10, 20, 30, 50, 100]
DEFAULT_STANDARD = Path(
    "artifacts/mathlibmpr_gemini31pro_high_standard_filter30_parallel3_full69_20260806"
)
DEFAULT_GRAPH = Path(
    "artifacts/mathlibmpr_gemini31pro_high_graph_rankfusion_filter30_parallel3_full69_20260806"
)
DEFAULT_PREREGISTRATION = Path(
    "artifacts/mathlibmpr_gemini31pro_high_filter30_full69_20260806/"
    "preregistered_protocol.json"
)
DEFAULT_BENCHMARK = Path("benchmark/MathlibMPR.json")
DEFAULT_OUTPUT = Path(
    "artifacts/mathlibmpr_gemini31pro_high_filter30_full69_20260806/"
    "final_official_comparison.json"
)


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _percentile(sorted_values: list[float], probability: float) -> float:
    if not sorted_values:
        raise ValueError("cannot take a percentile of an empty sample")
    position = probability * (len(sorted_values) - 1)
    lower = int(position)
    upper = min(lower + 1, len(sorted_values) - 1)
    fraction = position - lower
    return sorted_values[lower] * (1.0 - fraction) + sorted_values[upper] * fraction


def _paired_bootstrap(
    standard_scores: list[dict[str, dict[int, float]]],
    graph_scores: list[dict[str, dict[int, float]]],
    *,
    resamples: int,
    seed: int,
) -> dict[str, Any]:
    if len(standard_scores) != len(graph_scores):
        raise ValueError("paired systems must have the same number of problems")
    rng = random.Random(seed)
    n = len(standard_scores)
    output: dict[str, Any] = {
        "contrast": "graph_minus_leansearch",
        "unit": "percentage_points",
        "method": "paired percentile bootstrap over benchmark problems",
        "confidence": 0.95,
        "resamples": resamples,
        "seed": seed,
        "metrics": {},
    }
    for metric in ("recall_group", "covered"):
        output["metrics"][metric] = {}
        for k in KS:
            deltas = [
                100.0 * (graph_scores[i][metric][k] - standard_scores[i][metric][k])
                for i in range(n)
            ]
            observed = sum(deltas) / n
            samples = sorted(
                sum(deltas[rng.randrange(n)] for _ in range(n)) / n
                for _ in range(resamples)
            )
            output["metrics"][metric][str(k)] = {
                "observed_delta": observed,
                "ci_95": [
                    _percentile(samples, 0.025),
                    _percentile(samples, 0.975),
                ],
                "bootstrap_probability_delta_gt_zero": sum(value > 0.0 for value in samples)
                / resamples,
            }
    return output


def _usage_totals(rows: list[dict[str, Any]]) -> dict[str, Any]:
    fields = [
        "requests",
        "input_tokens",
        "output_tokens",
        "cache_creation_input_tokens",
        "cache_read_input_tokens",
    ]
    totals = {
        field: sum(int(row["api_usage"].get(field, 0)) for row in rows) for field in fields
    }
    totals["reference_cost_usd"] = sum(float(row["api_cost_usd"]) for row in rows)
    return totals


def _system_summary(rows: list[dict[str, Any]]) -> tuple[dict[str, Any], list[dict[str, dict[int, float]]]]:
    scores = [score_one(row["retrieved"], row["premise_group"], ks=KS) for row in rows]
    branch_errors = [
        {"id": row["id"], "branch": index, "error": error}
        for row in rows
        for index, error in enumerate(row["branch_errors"])
        if error is not None
    ]
    return (
        {
            "n": len(rows),
            "unique_ids": len({row["id"] for row in rows}),
            "problem_errors": sum("error" in row for row in rows),
            "sketch_status_counts": dict(collections.Counter(row["sketch_status"] for row in rows)),
            "branch_status_counts": dict(
                collections.Counter(status for row in rows for status in row["branch_statuses"])
            ),
            "nonfatal_branch_errors": branch_errors,
            "retrieved_length": {
                "min": min(len(row["retrieved"]) for row in rows),
                "max": max(len(row["retrieved"]) for row in rows),
            },
            "metrics_percent": aggregate(scores, KS),
            "api_usage": _usage_totals(rows),
        },
        scores,
    )


def _config_audit(config_path: Path, expected_sha256: str, graph_augment: bool) -> dict[str, Any]:
    config = yaml.safe_load(config_path.read_text())
    profile = config["llm"]["gemini31pro_vertex"]
    reasoning = config["reasoning"]
    checks = {
        "sha256_matches_preregistration": _sha256(config_path) == expected_sha256,
        "provider_is_gemini_vertex": profile.get("provider") == "gemini_vertex",
        "model_matches": profile.get("model") == "gemini-3.1-pro-preview-customtools",
        "thinking_level_high": profile.get("thinking_level") == "HIGH",
        "web_search_disabled": profile.get("enable_google_search") is False,
        "temperature_omitted": "temperature" not in profile,
        "max_tokens_65536": profile.get("max_tokens") == 65536,
        "branch_budget_2": reasoning.get("branch_budget") == 2,
        "big_loop_3": reasoning.get("big_loop") == 3,
        "search_top_k_30": reasoning.get("search_top_k") == 30,
        "filter_max_docs_30": reasoning.get("filter_max_docs") == 30,
        "output_top_k_100": reasoning.get("output_top_k") == 100,
        "parallelism_3": reasoning.get("parallelism") == 3,
        "graph_augment_matches": config["graph"].get("graph_augment") is graph_augment,
    }
    return {"config": str(config_path), "sha256": _sha256(config_path), "checks": checks}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--standard", type=Path, default=DEFAULT_STANDARD)
    parser.add_argument("--graph", type=Path, default=DEFAULT_GRAPH)
    parser.add_argument("--preregistration", type=Path, default=DEFAULT_PREREGISTRATION)
    parser.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--bootstrap-resamples", type=int, default=10_000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260806)
    args = parser.parse_args()

    preregistration = _read_json(args.preregistration)
    benchmark = _read_json(args.benchmark)
    benchmark_ids = [row["id"] for row in benchmark]
    standard_rows = _read_jsonl(args.standard / "per_query.jsonl")
    graph_rows = _read_jsonl(args.graph / "per_query.jsonl")
    standard_ids = [row["id"] for row in standard_rows]
    graph_ids = [row["id"] for row in graph_rows]

    standard_summary, standard_scores = _system_summary(standard_rows)
    graph_summary, graph_scores = _system_summary(graph_rows)

    standard_config = Path(preregistration["systems"]["leansearch"]["config"])
    graph_config = Path(preregistration["systems"]["graph"]["config"])
    audits = {
        "benchmark_sha256_matches_preregistration": _sha256(args.benchmark)
        == preregistration["benchmark"]["sha256"],
        "benchmark_has_69_problems": len(benchmark_ids) == 69,
        "standard_ids_match_benchmark_in_order": standard_ids == benchmark_ids,
        "graph_ids_match_benchmark_in_order": graph_ids == benchmark_ids,
        "standard_has_two_branch_slots_per_problem": all(
            row["branch_budget"] == 2
            and len(row["branch_results"]) == 2
            and len(row["branch_errors"]) == 2
            for row in standard_rows
        ),
        "graph_has_two_branch_slots_per_problem": all(
            row["branch_budget"] == 2
            and len(row["branch_results"]) == 2
            and len(row["branch_errors"]) == 2
            for row in graph_rows
        ),
        "standard_has_no_problem_level_errors": standard_summary["problem_errors"] == 0,
        "graph_has_no_problem_level_errors": graph_summary["problem_errors"] == 0,
        "standard_output_lengths_at_most_100": standard_summary["retrieved_length"]["max"] <= 100,
        "graph_output_lengths_at_most_100": graph_summary["retrieved_length"]["max"] <= 100,
    }
    config_audits = {
        "leansearch": _config_audit(
            standard_config,
            preregistration["systems"]["leansearch"]["config_sha256"],
            False,
        ),
        "graph": _config_audit(
            graph_config,
            preregistration["systems"]["graph"]["config_sha256"],
            True,
        ),
    }
    all_checks_pass = all(audits.values()) and all(
        all(system["checks"].values()) for system in config_audits.values()
    )

    output = {
        "schema_version": 1,
        "status": "PASS" if all_checks_pass else "FAIL",
        "scope": {
            "benchmark": "MathlibMPR",
            "official_frozen_metrics_only": True,
            "human_review": False,
            "ks": KS,
            "temperature": "omitted; provider default (1)",
        },
        "systems": {"leansearch": standard_summary, "graph": graph_summary},
        "paired_bootstrap": _paired_bootstrap(
            standard_scores,
            graph_scores,
            resamples=args.bootstrap_resamples,
            seed=args.bootstrap_seed,
        ),
        "audit": {"checks": audits, "configs": config_audits},
        "warnings": [
            "LeanSearch mathlibmpr_050 branch 1 returned non-JSON model output; the other branch was good. "
            "This nonfatal model-format failure was retained and was not selectively rerun."
        ]
        if standard_summary["nonfatal_branch_errors"]
        else [],
        "provenance": {
            "preregistration": str(args.preregistration),
            "preregistration_sha256": _sha256(args.preregistration),
            "benchmark": str(args.benchmark),
            "benchmark_sha256": _sha256(args.benchmark),
            "standard_run_manifest": str(args.standard / "run_manifest.json"),
            "standard_run_manifest_sha256": _sha256(args.standard / "run_manifest.json"),
            "graph_run_manifest": str(args.graph / "run_manifest.json"),
            "graph_run_manifest_sha256": _sha256(args.graph / "run_manifest.json"),
            "standard_per_query_sha256": _sha256(args.standard / "per_query.jsonl"),
            "graph_per_query_sha256": _sha256(args.graph / "per_query.jsonl"),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(output, ensure_ascii=False, indent=2))
    return 0 if all_checks_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
