#!/usr/bin/env python3
"""Analyze causal contrasts in a fixed-query crossed replay.

The replay crosses query source (baseline-run or graph-run) with retrieval
system (baseline or graph).  This script reports paired query-source effects,
paired retriever effects, their difference-in-differences interaction, and
ranking-overlap diagnostics for the latest complete-problem progress summary.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

from replay_mathlibmpr_fixed_queries import DEFAULT_OUTPUT, SCORE_KS, _load_cache


MODES = ("baseline_queries", "graph_queries")
SYSTEMS = ("baseline", "graph")
CUTOFFS = (30, 50, 100)
METRICS = ("recall_group", "covered")


def _percentile(sorted_values: list[float], probability: float) -> float:
    if not sorted_values:
        raise ValueError("cannot take a percentile of an empty sample")
    index = min(len(sorted_values) - 1, int(probability * len(sorted_values)))
    return sorted_values[index]


def _paired_contrast(
    left: list[dict[str, Any]],
    right: list[dict[str, Any]],
    *,
    metric: str,
    k: int,
    rng: random.Random,
    bootstrap_samples: int,
) -> dict[str, Any]:
    if [row["id"] for row in left] != [row["id"] for row in right]:
        raise ValueError("paired rows have different problem IDs or order")
    deltas = [
        100.0
        * (
            float(rrow["scores"][str(k)][metric])
            - float(lrow["scores"][str(k)][metric])
        )
        for lrow, rrow in zip(left, right)
    ]
    n = len(deltas)
    estimates = [
        sum(deltas[rng.randrange(n)] for _ in range(n)) / n
        for _ in range(bootstrap_samples)
    ]
    estimates.sort()
    return {
        "estimate_pp": sum(deltas) / n,
        "ci95_pp": [
            _percentile(estimates, 0.025),
            _percentile(estimates, 0.975),
        ],
        "n": n,
    }


def _interaction_contrast(
    results: dict[str, Any],
    *,
    cutoff: int,
    metric: str,
    k: int,
    rng: random.Random,
    bootstrap_samples: int,
) -> dict[str, Any]:
    cells = {
        (mode, system): results[mode][system][str(cutoff)]["per_problem"]
        for mode in MODES
        for system in SYSTEMS
    }
    ids = [row["id"] for row in cells[(MODES[0], SYSTEMS[0])]]
    if any([row["id"] for row in rows] != ids for rows in cells.values()):
        raise ValueError("crossed cells have different problem IDs or order")
    deltas = []
    for index in range(len(ids)):
        value = lambda mode, system: float(
            cells[(mode, system)][index]["scores"][str(k)][metric]
        )
        deltas.append(
            100.0
            * (
                (value("graph_queries", "graph") - value("graph_queries", "baseline"))
                - (
                    value("baseline_queries", "graph")
                    - value("baseline_queries", "baseline")
                )
            )
        )
    n = len(deltas)
    estimates = [
        sum(deltas[rng.randrange(n)] for _ in range(n)) / n
        for _ in range(bootstrap_samples)
    ]
    estimates.sort()
    return {
        "estimate_pp": sum(deltas) / n,
        "ci95_pp": [
            _percentile(estimates, 0.025),
            _percentile(estimates, 0.975),
        ],
        "n": n,
    }


def _effects(
    results: dict[str, Any], *, seed: int, bootstrap_samples: int
) -> dict[str, Any]:
    rng = random.Random(seed)
    output: dict[str, Any] = {}
    for cutoff in CUTOFFS:
        cutoff_output: dict[str, Any] = {}
        for metric in METRICS:
            metric_output: dict[str, Any] = {}
            for k in SCORE_KS:
                query_source = {}
                for system in SYSTEMS:
                    query_source[system] = _paired_contrast(
                        results["baseline_queries"][system][str(cutoff)]["per_problem"],
                        results["graph_queries"][system][str(cutoff)]["per_problem"],
                        metric=metric,
                        k=k,
                        rng=rng,
                        bootstrap_samples=bootstrap_samples,
                    )
                retriever = {}
                for mode in MODES:
                    retriever[mode] = _paired_contrast(
                        results[mode]["baseline"][str(cutoff)]["per_problem"],
                        results[mode]["graph"][str(cutoff)]["per_problem"],
                        metric=metric,
                        k=k,
                        rng=rng,
                        bootstrap_samples=bootstrap_samples,
                    )
                metric_output[str(k)] = {
                    "query_source_graph_minus_baseline": query_source,
                    "retriever_graph_minus_baseline": retriever,
                    "interaction_difference_in_differences": _interaction_contrast(
                        results,
                        cutoff=cutoff,
                        metric=metric,
                        k=k,
                        rng=rng,
                        bootstrap_samples=bootstrap_samples,
                    ),
                }
            cutoff_output[metric] = metric_output
        output[str(cutoff)] = cutoff_output
    return output


def _overlap(left: list[str], right: list[str], k: int) -> dict[str, Any]:
    lhs = left[:k]
    rhs = right[:k]
    return {
        "exact_order": lhs == rhs,
        "set_overlap_fraction": len(set(lhs) & set(rhs)) / k,
    }


def _ranking_diagnostics(
    cache: dict[tuple[str, str], dict[str, Any]], results: dict[str, Any]
) -> dict[str, Any]:
    hashes = sorted(
        query_hash
        for system, query_hash in cache
        if system == "baseline" and ("graph", query_hash) in cache
    )
    query_output: dict[str, Any] = {}
    for k in SCORE_KS:
        rows = [
            _overlap(
                cache[("baseline", query_hash)]["ids"],
                cache[("graph", query_hash)]["ids"],
                k,
            )
            for query_hash in hashes
        ]
        query_output[str(k)] = {
            "paired_query_count": len(rows),
            "exact_order_fraction": sum(row["exact_order"] for row in rows) / len(rows),
            "mean_set_overlap_fraction": sum(
                row["set_overlap_fraction"] for row in rows
            )
            / len(rows),
        }

    fused_output: dict[str, Any] = {}
    for mode in MODES:
        fused_output[mode] = {}
        for cutoff in CUTOFFS:
            baseline = results[mode]["baseline"][str(cutoff)]["per_problem"]
            graph = results[mode]["graph"][str(cutoff)]["per_problem"]
            if [row["id"] for row in baseline] != [row["id"] for row in graph]:
                raise ValueError("fused ranking rows are not paired")
            fused_output[mode][str(cutoff)] = {}
            for k in SCORE_KS:
                rows = [
                    _overlap(lrow["retrieved"], rrow["retrieved"], k)
                    for lrow, rrow in zip(baseline, graph)
                ]
                fused_output[mode][str(cutoff)][str(k)] = {
                    "problem_count": len(rows),
                    "exact_order_fraction": sum(row["exact_order"] for row in rows)
                    / len(rows),
                    "mean_set_overlap_fraction": sum(
                        row["set_overlap_fraction"] for row in rows
                    )
                    / len(rows),
                }
    return {"per_query": query_output, "fused_per_problem": fused_output}


def _integrity(cache: dict[tuple[str, str], dict[str, Any]]) -> dict[str, Any]:
    attempts = [int(record.get("attempt", 0)) for record in cache.values()]
    depths = [len(record.get("ids", [])) for record in cache.values()]
    graph_rows = [record for (system, _hash), record in cache.items() if system == "graph"]
    metadata_ok = all(
        len(record.get("metadata", [])) == 100
        and all(
            meta.get("rank_fusion") == "qwen_ppr_zscore"
            and "graph_rerank_score" in meta
            and "ppr_score_zscore_within_query" in meta
            for meta in record["metadata"]
        )
        for record in graph_rows
    )
    return {
        "cache_records": len(cache),
        "all_attempt_1": all(attempt == 1 for attempt in attempts),
        "all_depth_100": all(depth == 100 for depth in depths),
        "graph_metadata_complete": metadata_ok,
    }


def _markdown(payload: dict[str, Any]) -> str:
    lines = [
        f"# Crossed fixed-query effects ({payload['complete_problem_count']}/69 problems)",
        "",
        "Effects are percentage-point paired contrasts with 95% paired-bootstrap intervals.",
        "",
        "| c | Metric | k | Query-source effect (Graph−Baseline) | Retriever effect (Graph−Baseline) | Interaction |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    for cutoff in CUTOFFS:
        for metric in METRICS:
            for k in SCORE_KS:
                row = payload["effects"][str(cutoff)][metric][str(k)]
                query = row["query_source_graph_minus_baseline"]["baseline"]
                retriever = row["retriever_graph_minus_baseline"]["baseline_queries"]
                interaction = row["interaction_difference_in_differences"]

                def render(value: dict[str, Any]) -> str:
                    lo, hi = value["ci95_pp"]
                    return f"{value['estimate_pp']:+.2f} [{lo:+.2f}, {hi:+.2f}]"

                lines.append(
                    f"| {cutoff} | {metric} | {k} | {render(query)} | "
                    f"{render(retriever)} | {render(interaction)} |"
                )
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--replay-output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--seed", type=int, default=20260803)
    parser.add_argument("--bootstrap-samples", type=int, default=20_000)
    args = parser.parse_args()
    if args.bootstrap_samples < 1:
        parser.error("--bootstrap-samples must be positive")
    return args


def main() -> None:
    args = parse_args()
    progress_path = args.replay_output / "progress_summary.json"
    progress = json.loads(progress_path.read_text(encoding="utf-8"))
    cache = _load_cache(args.replay_output / "query_results.jsonl")
    payload = {
        "complete_problem_count": int(progress["complete_problem_count"]),
        "complete_problem_ids": progress["complete_problem_ids"],
        "seed": args.seed,
        "bootstrap_samples": args.bootstrap_samples,
        "integrity": _integrity(cache),
        "effects": _effects(
            progress["results"], seed=args.seed, bootstrap_samples=args.bootstrap_samples
        ),
        "ranking_diagnostics": _ranking_diagnostics(cache, progress["results"]),
    }
    json_path = args.replay_output / "progress_crossed_effects.json"
    markdown_path = args.replay_output / "progress_crossed_effects.md"
    json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    markdown_path.write_text(_markdown(payload), encoding="utf-8")
    print(
        json.dumps(
            {
                "complete_problem_count": payload["complete_problem_count"],
                "integrity": payload["integrity"],
                "json": str(json_path.resolve()),
                "markdown": str(markdown_path.resolve()),
            }
        )
    )


if __name__ == "__main__":
    main()
