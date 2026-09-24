#!/usr/bin/env python3
"""Summarize only complete problem prefixes of a fixed-query replay.

The live replay cache can end in the middle of a problem.  This reader includes
a problem only after every shared query has a successful baseline and graph
record, preventing partial-problem progress from contaminating metrics.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from replay_mathlibmpr_fixed_queries import (
    DEFAULT_BASELINE,
    DEFAULT_BENCHMARK,
    DEFAULT_GRAPH,
    DEFAULT_OUTPUT,
    SCORE_KS,
    SYSTEMS,
    _catalog,
    _load_cache,
    _query_sha256,
    _read_jsonl,
    _summarize,
)


def complete_problem_ids(
    per_problem: dict[str, dict[str, list[str]]],
    cache: dict[tuple[str, str], dict[str, Any]],
) -> list[str]:
    complete: list[str] = []
    for problem_id, query_sets in per_problem.items():
        keys = [
            (system, _query_sha256(query))
            for query in query_sets["shared"]
            for system in SYSTEMS
        ]
        if all(key in cache for key in keys):
            complete.append(problem_id)
    return complete


def markdown_tables(results: dict[str, Any]) -> str:
    lines: list[str] = []
    header = "| Query mode | System | c | Metric | " + " | ".join(
        f"k={k}" for k in SCORE_KS
    ) + " |"
    divider = "|---|---|---:|---|" + "---:|" * len(SCORE_KS)
    lines.extend([header, divider])
    for mode in ("shared", "own_queries"):
        for system in SYSTEMS:
            for cutoff in (30, 50, 100):
                metrics = results[mode][system][str(cutoff)]["metrics_percent"]
                for metric, label in (("recall_group", "Recall"), ("covered", "Covered")):
                    values = " | ".join(
                        f"{float(metrics[metric][str(k)]):.2f}" for k in SCORE_KS
                    )
                    lines.append(
                        f"| {mode} | {system} | {cutoff} | {label} | {values} |"
                    )
    return "\n".join(lines) + "\n"


def crossed_markdown_table(results: dict[str, Any]) -> str:
    lines = [
        "| Query source | Retrieval system | c | Metric | "
        + " | ".join(f"k={k}" for k in SCORE_KS)
        + " |",
        "|---|---|---:|---|" + "---:|" * len(SCORE_KS),
    ]
    for mode in ("baseline_queries", "graph_queries"):
        for system in SYSTEMS:
            for cutoff in (30, 50, 100):
                metrics = results[mode][system][str(cutoff)]["metrics_percent"]
                for metric, label in (("recall_group", "Recall"), ("covered", "Covered")):
                    values = " | ".join(
                        f"{float(metrics[metric][str(k)]):.2f}" for k in SCORE_KS
                    )
                    lines.append(
                        f"| {mode} | {system} | {cutoff} | {label} | {values} |"
                    )
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--graph-records", type=Path, default=DEFAULT_GRAPH)
    parser.add_argument("--baseline-records", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK)
    parser.add_argument("--replay-output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    graph_records = _read_jsonl(args.graph_records)
    baseline_records = _read_jsonl(args.baseline_records)
    _queries, per_problem = _catalog(graph_records, baseline_records)
    cache = _load_cache(args.replay_output / "query_results.jsonl")
    complete_ids = complete_problem_ids(per_problem, cache)
    complete_set = set(complete_ids)
    filtered = {
        problem_id: query_sets
        for problem_id, query_sets in per_problem.items()
        if problem_id in complete_set
    }
    benchmark_rows = json.loads(args.benchmark.read_text(encoding="utf-8"))
    benchmark = {
        row["id"]: row for row in benchmark_rows if row["id"] in complete_set
    }
    results = _summarize(cache=cache, per_problem=filtered, benchmark=benchmark)
    payload = {
        "complete_problem_count": len(complete_ids),
        "complete_problem_ids": complete_ids,
        "cache_records": len(cache),
        "results": results,
    }
    (args.replay_output / "progress_summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    table = markdown_tables(results)
    crossed_table = crossed_markdown_table(results)
    (args.replay_output / "progress_score_table.md").write_text(
        f"# Fixed-query replay progress ({len(complete_ids)}/69 complete problems)\n\n"
        + table,
        encoding="utf-8",
    )
    (args.replay_output / "progress_crossed_query_table.md").write_text(
        f"# Fixed-query crossed replay ({len(complete_ids)}/69 complete problems)\n\n"
        + crossed_table,
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "complete_problem_count": len(complete_ids),
                "last_complete_problem": complete_ids[-1] if complete_ids else None,
                "cache_records": len(cache),
            },
            ensure_ascii=False,
        )
    )
    print(table, end="")


if __name__ == "__main__":
    main()
