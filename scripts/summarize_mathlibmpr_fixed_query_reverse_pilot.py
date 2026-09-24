#!/usr/bin/env python3
"""Score the preregistered one-query-per-problem reverse-edge pilot."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from leansearchv2.eval.premise_metrics import aggregate, score_one  # noqa: E402
from replay_mathlibmpr_fixed_graph_ablation import (  # noqa: E402
    DEFAULT_OUTPUT,
    SYSTEMS,
    _bootstrap_ci,
    _load_cache,
)
from replay_mathlibmpr_fixed_queries import (  # noqa: E402
    DEFAULT_BASELINE,
    DEFAULT_BENCHMARK,
    DEFAULT_GRAPH,
    SCORE_KS,
    _catalog,
    _query_sha256,
    _read_jsonl,
)


def summarize(
    *,
    cache: dict[tuple[str, str], dict[str, Any]],
    per_problem: dict[str, dict[str, list[str]]],
    benchmark: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    rows_by_system: dict[str, list[dict[str, Any]]] = {system: [] for system in SYSTEMS}
    scored_by_system: dict[str, list[dict[str, Any]]] = {system: [] for system in SYSTEMS}
    for problem_id, query_sets in per_problem.items():
        query = query_sets["shared"][0]
        query_hash = _query_sha256(query)
        for system in SYSTEMS:
            key = (system, query_hash)
            if key not in cache:
                raise ValueError(f"missing pilot row: {problem_id} {system} {query_hash}")
            retrieved = cache[key]["ids"]
            score = score_one(
                retrieved,
                benchmark[problem_id]["premise_group"],
                ks=list(SCORE_KS),
            )
            scored_by_system[system].append(score)
            rows_by_system[system].append(
                {
                    "id": problem_id,
                    "query": query,
                    "query_sha256": query_hash,
                    "retrieved": retrieved,
                    "scores": {
                        str(k): {
                            "recall_group": score["recall_group"][k],
                            "covered": score["covered"][k],
                        }
                        for k in SCORE_KS
                    },
                }
            )

    metrics = {
        system: {
            metric: {str(k): value for k, value in values.items()}
            for metric, values in aggregate(
                scored_by_system[system], ks=list(SCORE_KS)
            ).items()
        }
        for system in SYSTEMS
    }
    deltas: dict[str, dict[str, Any]] = {}
    before = scored_by_system["dep_only"]
    after = scored_by_system["dep_rev03_loghub_theorem025"]
    for metric in ("recall_group", "covered"):
        deltas[metric] = {}
        for k in SCORE_KS:
            values = [
                float(a[metric][k]) - float(b[metric][k])
                for a, b in zip(after, before, strict=True)
            ]
            deltas[metric][str(k)] = {
                "mean_percentage_points": 100.0 * statistics.fmean(values),
                "bootstrap_95_ci_percentage_points": _bootstrap_ci(
                    values,
                    seed=20260805 + k,
                    resamples=10000,
                ),
                "improved_problem_count": sum(value > 0 for value in values),
                "degraded_problem_count": sum(value < 0 for value in values),
                "tied_problem_count": sum(value == 0 for value in values),
            }
    return {
        "complete": True,
        "selection": "first_shared_per_problem",
        "n_problems": len(per_problem),
        "n_queries": len(per_problem),
        "score_ks": list(SCORE_KS),
        "metrics_percent": metrics,
        "paired_delta_variant_minus_dep_only": deltas,
        "per_system": rows_by_system,
    }


def markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# Reverse-dependency fixed-query pilot",
        "",
        "Selection: first shared frozen query for each of 69 MathlibMPR problems.",
        "",
        "| System | Metric | " + " | ".join(f"k={k}" for k in SCORE_KS) + " |",
        "|---|---|" + "---:|" * len(SCORE_KS),
    ]
    for system in SYSTEMS:
        metrics = summary["metrics_percent"][system]
        for metric, label in (("recall_group", "Recall"), ("covered", "Covered")):
            values = " | ".join(f"{metrics[metric][str(k)]:.2f}" for k in SCORE_KS)
            lines.append(f"| {system} | {label} | {values} |")
    lines.extend(
        [
            "",
            "| Delta (variant − dep-only) | "
            + " | ".join(f"k={k}" for k in SCORE_KS)
            + " |",
            "|---|" + "---:|" * len(SCORE_KS),
        ]
    )
    for metric, label in (("recall_group", "Recall (pp)"), ("covered", "Covered (pp)")):
        values = " | ".join(
            f"{summary['paired_delta_variant_minus_dep_only'][metric][str(k)]['mean_percentage_points']:+.2f}"
            for k in SCORE_KS
        )
        lines.append(f"| {label} | {values} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--graph-records", type=Path, default=DEFAULT_GRAPH)
    parser.add_argument("--baseline-records", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK)
    parser.add_argument("--replay-output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    _queries, per_problem = _catalog(
        _read_jsonl(args.graph_records),
        _read_jsonl(args.baseline_records),
    )
    benchmark = {
        row["id"]: row
        for row in json.loads(args.benchmark.read_text(encoding="utf-8"))
    }
    summary = summarize(
        cache=_load_cache(args.replay_output / "query_results.jsonl"),
        per_problem=per_problem,
        benchmark=benchmark,
    )
    (args.replay_output / "pilot_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    table = markdown(summary)
    (args.replay_output / "pilot_score_table.md").write_text(
        table,
        encoding="utf-8",
    )
    print(table, end="")


if __name__ == "__main__":
    main()
