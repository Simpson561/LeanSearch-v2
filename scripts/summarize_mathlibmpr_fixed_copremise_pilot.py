#!/usr/bin/env python3
"""Compare the co-premise pilot against the frozen reverse-only pilot."""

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
from replay_mathlibmpr_fixed_copremise_pilot import (  # noqa: E402
    DEFAULT_OUTPUT,
    SYSTEM as AFTER_SYSTEM,
)
from replay_mathlibmpr_fixed_graph_ablation import (  # noqa: E402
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


BEFORE_SYSTEM = "dep_rev03_loghub_theorem025"
DEFAULT_BEFORE_SUMMARY = REPO_ROOT / (
    "artifacts/mathlibmpr_fixed_query_reverse03_loghub_theorem025_20260805/"
    "pilot_summary.json"
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--graph-records", type=Path, default=DEFAULT_GRAPH)
    parser.add_argument("--baseline-records", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK)
    parser.add_argument("--before-summary", type=Path, default=DEFAULT_BEFORE_SUMMARY)
    parser.add_argument("--before-system", default=BEFORE_SYSTEM)
    parser.add_argument("--after-system", default=AFTER_SYSTEM)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    before_system = args.before_system
    after_system = args.after_system

    _queries, per_problem = _catalog(
        _read_jsonl(args.graph_records),
        _read_jsonl(args.baseline_records),
    )
    benchmark = {
        row["id"]: row
        for row in json.loads(args.benchmark.read_text(encoding="utf-8"))
    }
    before_payload = json.loads(args.before_summary.read_text(encoding="utf-8"))
    before_rows = {
        row["id"]: row
        for row in before_payload["per_system"][before_system]
    }
    after_cache = _load_cache(args.output / "query_results.jsonl")

    rows: dict[str, list[dict[str, Any]]] = {
        before_system: [],
        after_system: [],
    }
    scores: dict[str, list[dict[str, Any]]] = {
        before_system: [],
        after_system: [],
    }
    for problem_id, query_sets in per_problem.items():
        query = query_sets["shared"][0]
        query_hash = _query_sha256(query)
        if query_hash != before_rows[problem_id]["query_sha256"]:
            raise ValueError(f"before query mismatch for {problem_id}")
        key = (after_system, query_hash)
        if key not in after_cache:
            raise ValueError(f"missing co-premise result for {problem_id}")
        retrieved_by_system = {
            before_system: before_rows[problem_id]["retrieved"],
            after_system: after_cache[key]["ids"],
        }
        for system, retrieved in retrieved_by_system.items():
            score = score_one(
                retrieved,
                benchmark[problem_id]["premise_group"],
                ks=list(SCORE_KS),
            )
            scores[system].append(score)
            rows[system].append(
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
            for metric, values in aggregate(values, ks=list(SCORE_KS)).items()
        }
        for system, values in scores.items()
    }
    deltas: dict[str, dict[str, Any]] = {}
    for metric in ("recall_group", "covered"):
        deltas[metric] = {}
        for k in SCORE_KS:
            values = [
                float(a[metric][k]) - float(b[metric][k])
                for a, b in zip(
                    scores[after_system],
                    scores[before_system],
                    strict=True,
                )
            ]
            deltas[metric][str(k)] = {
                "mean_percentage_points": 100.0 * statistics.fmean(values),
                "bootstrap_95_ci_percentage_points": _bootstrap_ci(
                    values,
                    seed=20260806 + k,
                    resamples=10000,
                ),
                "improved_problem_count": sum(value > 0 for value in values),
                "degraded_problem_count": sum(value < 0 for value in values),
                "tied_problem_count": sum(value == 0 for value in values),
            }
    summary = {
        "complete": True,
        "selection": "first_shared_per_problem",
        "n_problems": 69,
        "n_queries": 69,
        "comparison": f"{after_system} minus {before_system}",
        "score_ks": list(SCORE_KS),
        "metrics_percent": metrics,
        "paired_delta_after_minus_before": deltas,
        "per_system": rows,
    }
    (args.output / "pilot_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    lines = [
        "# Co-premise fixed-query pilot",
        "",
        "| System | Metric | " + " | ".join(f"k={k}" for k in SCORE_KS) + " |",
        "|---|---|" + "---:|" * len(SCORE_KS),
    ]
    for system in (before_system, after_system):
        for metric, label in (("recall_group", "Recall"), ("covered", "Covered")):
            values = " | ".join(
                f"{metrics[system][metric][str(k)]:.2f}" for k in SCORE_KS
            )
            lines.append(f"| {system} | {label} | {values} |")
    lines.extend(["", "| Delta | " + " | ".join(f"k={k}" for k in SCORE_KS) + " |", "|---|" + "---:|" * len(SCORE_KS)])
    for metric, label in (("recall_group", "Recall (pp)"), ("covered", "Covered (pp)")):
        values = " | ".join(
            f"{deltas[metric][str(k)]['mean_percentage_points']:+.2f}"
            for k in SCORE_KS
        )
        lines.append(f"| {label} | {values} |")
    table = "\n".join(lines) + "\n"
    (args.output / "pilot_score_table.md").write_text(table, encoding="utf-8")
    print(table, end="")


if __name__ == "__main__":
    main()
