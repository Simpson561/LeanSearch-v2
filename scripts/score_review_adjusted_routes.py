#!/usr/bin/env python3
"""Score conceptually approved MathlibMPR routes without changing strict gold.

The strict paper-aligned metric is recomputed from the frozen benchmark.  The
reviewed diagnostic then takes the best official route or conceptually
approved amendment route per problem.  All ranks are recomputed from the raw
system records; hand-entered ranks in audit files are evidence only and never
drive the score.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any


KS = (5, 10, 20, 30, 50, 100)
SYSTEMS = ("baseline", "graph")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def short_name(doc_id: str) -> str:
    parts = doc_id.rsplit("::", 1)
    if len(parts) == 2 and parts[1].isdigit():
        doc_id = parts[0]
    return doc_id.rsplit("::", 1)[-1]


def route_groups(route: dict[str, Any]) -> list[dict[str, Any]]:
    groups = route.get("required_premise_groups")
    if groups is None:
        groups = route.get("groups")
    if groups is None:
        raise ValueError(f"approved route has no premise groups: {route}")
    normalized = []
    for index, group in enumerate(groups, 1):
        aliases = list(dict.fromkeys(group.get("aliases", [])))
        if not aliases:
            raise ValueError(f"approved route group has no aliases: {group}")
        normalized.append(
            {
                "name": group.get("name") or group.get("group") or f"group_{index}",
                "aliases": aliases,
            }
        )
    return normalized


def approved_routes(decision: dict[str, Any]) -> list[dict[str, Any]]:
    if decision.get("decision") != "approved":
        return []
    routes = decision.get("approved_routes")
    if routes is None:
        routes = [
            {
                "route_id": f"{decision['id']}_conceptual_route",
                "required_premise_groups": decision.get("required_premise_groups", []),
            }
        ]
    output = []
    for index, route in enumerate(routes, 1):
        output.append(
            {
                "route_id": route.get("route_id") or f"{decision['id']}_route_{index}",
                "groups": route_groups(route),
            }
        )
    return output


def fraction_hit(groups: list[dict[str, Any]], seen: set[str]) -> float:
    if not groups:
        raise ValueError("cannot score an empty route")
    return sum(any(alias in seen for alias in group["aliases"]) for group in groups) / len(groups)


def score_problem(
    retrieved: list[str],
    benchmark_groups: list[dict[str, Any]],
    amendments: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    names = [short_name(doc_id) for doc_id in retrieved]
    original = [
        {"aliases": group.get("docs", [])}
        for group in benchmark_groups
        if group.get("kind") == "original"
    ]
    official_alternative = [
        {"aliases": group.get("docs", [])}
        for group in benchmark_groups
        if group.get("kind") == "alternative"
    ]
    all_official = original + official_alternative
    if not all_official:
        raise ValueError("benchmark problem has no premise groups")

    output: dict[str, dict[str, Any]] = {}
    for k in KS:
        seen = set(names[:k])
        strict_recall = fraction_hit(all_official, seen)
        original_complete = bool(original) and fraction_hit(original, seen) == 1.0
        alternative_complete = (
            bool(official_alternative)
            and fraction_hit(official_alternative, seen) == 1.0
        )
        strict_covered = int(original_complete or alternative_complete)

        official_route_scores: list[tuple[str, float]] = []
        if original:
            official_route_scores.append(("official_original", fraction_hit(original, seen)))
        if official_alternative:
            official_route_scores.append(
                ("official_alternative", fraction_hit(official_alternative, seen))
            )
        amendment_scores = [
            (route["route_id"], fraction_hit(route["groups"], seen))
            for route in amendments
        ]
        best_route, reviewed_recall = max(
            official_route_scores + amendment_scores,
            key=lambda item: item[1],
        )
        amendment_complete = any(score == 1.0 for _route_id, score in amendment_scores)
        reviewed_covered = int(strict_covered or amendment_complete)
        if reviewed_covered < strict_covered or reviewed_recall + 1e-12 < strict_recall:
            raise AssertionError("reviewed metric must be monotone relative to strict")
        output[str(k)] = {
            "strict_recall_group": strict_recall,
            "strict_covered": strict_covered,
            "reviewed_route_recall": reviewed_recall,
            "reviewed_covered": reviewed_covered,
            "best_route": best_route,
        }
    return output


def aggregate(per_problem: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    n = len(per_problem)
    metrics = {
        "strict_recall_group": {},
        "strict_covered": {},
        "reviewed_route_recall": {},
        "reviewed_covered": {},
    }
    for metric in metrics:
        for k in KS:
            metrics[metric][str(k)] = 100.0 * sum(
                row["scores"][str(k)][metric] for row in per_problem
            ) / n
    return metrics


def markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# MathlibMPR strict and concept-review-adjusted metrics",
        "",
        "All values are percentages. Strict metrics retain the frozen benchmark; reviewed metrics add only conceptually approved routes.",
        "",
        "| System | Metric | " + " | ".join(f"k={k}" for k in KS) + " |",
        "|---|---|" + "---:|" * len(KS),
    ]
    labels = (
        ("strict_recall_group", "Strict Recall"),
        ("strict_covered", "Strict Covered"),
        ("reviewed_route_recall", "Reviewed RouteRecall"),
        ("reviewed_covered", "Reviewed Covered"),
    )
    for system in SYSTEMS:
        metrics = summary["systems"][system]["metrics_percent"]
        for key, label in labels:
            values = " | ".join(f"{metrics[key][str(k)]:.2f}" for k in KS)
            lines.append(f"| {system} | {label} | {values} |")
    lines.extend(
        [
            "",
            "## Paired Graph minus baseline",
            "",
            "Bootstrap intervals condition on the frozen conceptual-review decisions.",
            "",
            "| Metric | k | Delta (pp) | 95% paired bootstrap CI | W/T/L |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for metric in ("reviewed_route_recall", "reviewed_covered"):
        for k in KS:
            row = summary["paired_graph_minus_baseline"][metric][str(k)]
            lines.append(
                f"| {metric} | {k} | {row['delta_pp']:.2f} | "
                f"[{row['ci95_pp'][0]:.2f}, {row['ci95_pp'][1]:.2f}] | "
                f"{row['wins']}/{row['ties']}/{row['losses']} |"
            )
    return "\n".join(lines) + "\n"


def paired_comparison(
    systems: dict[str, Any],
    *,
    samples: int,
    seed: int,
) -> dict[str, Any]:
    baseline = {row["id"]: row for row in systems["baseline"]["per_problem"]}
    graph = {row["id"]: row for row in systems["graph"]["per_problem"]}
    ids = list(baseline)
    if set(ids) != set(graph):
        raise ValueError("paired comparison IDs differ")
    metrics = (
        "strict_recall_group",
        "strict_covered",
        "reviewed_route_recall",
        "reviewed_covered",
    )
    differences: dict[tuple[str, int], list[float]] = {}
    for metric in metrics:
        for k in KS:
            differences[(metric, k)] = [
                graph[problem_id]["scores"][str(k)][metric]
                - baseline[problem_id]["scores"][str(k)][metric]
                for problem_id in ids
            ]

    rng = random.Random(seed)
    bootstrap: dict[tuple[str, int], list[float]] = {
        key: [] for key in differences
    }
    n = len(ids)
    keys = list(differences)
    for _ in range(samples):
        indices = [rng.randrange(n) for _ in range(n)]
        for key in keys:
            values = differences[key]
            bootstrap[key].append(100.0 * sum(values[index] for index in indices) / n)

    output: dict[str, Any] = {}
    for metric in metrics:
        output[metric] = {}
        for k in KS:
            values = differences[(metric, k)]
            draws = sorted(bootstrap[(metric, k)])
            lower = draws[int(0.025 * (samples - 1))]
            upper = draws[int(0.975 * (samples - 1))]
            output[metric][str(k)] = {
                "delta_pp": 100.0 * sum(values) / n,
                "ci95_pp": [lower, upper],
                "wins": sum(value > 1e-12 for value in values),
                "ties": sum(abs(value) <= 1e-12 for value in values),
                "losses": sum(value < -1e-12 for value in values),
            }
    return {
        "method": "paired nonparametric problem bootstrap",
        "samples": samples,
        "seed": seed,
        "metrics": output,
    }


def parse_args() -> argparse.Namespace:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", type=Path, default=root / "benchmark/MathlibMPR.json")
    parser.add_argument(
        "--baseline",
        type=Path,
        default=root / "artifacts/mathlibmpr_sonnet5_reasoning_budget2_thinking128k_full69_20260801/per_query.jsonl",
    )
    parser.add_argument(
        "--graph",
        type=Path,
        default=root / "artifacts/mathlibmpr_sonnet5_reasoning_graph_rankfusion_budget2_thinking128k_full69_20260802/per_query.jsonl",
    )
    parser.add_argument(
        "--decisions",
        type=Path,
        nargs="+",
        default=[
            root / f"artifacts/mathlibmpr_route_audit_full69_20260803/chunk_{index}_decisions.jsonl"
            for index in (1, 2, 3)
        ],
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=root / "artifacts/mathlibmpr_route_audit_full69_20260803/review_adjusted_summary.json",
    )
    parser.add_argument("--bootstrap-samples", type=int, default=20_000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260803)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    benchmark_rows = json.loads(args.benchmark.read_text(encoding="utf-8"))
    benchmark = {row["id"]: row for row in benchmark_rows}
    decisions_list = [row for path in args.decisions for row in read_jsonl(path)]
    decision_ids = [row["id"] for row in decisions_list]
    if len(decision_ids) != 69 or len(set(decision_ids)) != 69:
        raise ValueError(f"expected 69 unique audit decisions, found {len(decision_ids)}/{len(set(decision_ids))}")
    if set(decision_ids) != set(benchmark):
        raise ValueError("audit and benchmark problem IDs differ")
    decisions = {row["id"]: row for row in decisions_list}
    amendments = {problem_id: approved_routes(decisions[problem_id]) for problem_id in benchmark}

    records = {
        "baseline": {row["id"]: row for row in read_jsonl(args.baseline)},
        "graph": {row["id"]: row for row in read_jsonl(args.graph)},
    }
    output: dict[str, Any] = {
        "n_problems": 69,
        "ks": list(KS),
        "audit_decision_counts": {
            decision: sum(row.get("decision") == decision for row in decisions_list)
            for decision in ("approved", "plausible_unverified", "rejected")
        },
        "approved_route_count": sum(len(routes) for routes in amendments.values()),
        "systems": {},
    }
    for system in SYSTEMS:
        if set(records[system]) != set(benchmark):
            raise ValueError(f"{system} records and benchmark IDs differ")
        per_problem = []
        for problem_id in benchmark:
            scores = score_problem(
                records[system][problem_id]["retrieved"],
                benchmark[problem_id]["premise_group"],
                amendments[problem_id],
            )
            per_problem.append(
                {
                    "id": problem_id,
                    "approved_route_ids": [route["route_id"] for route in amendments[problem_id]],
                    "scores": scores,
                }
            )
        output["systems"][system] = {
            "metrics_percent": aggregate(per_problem),
            "per_problem": per_problem,
        }

    paired = paired_comparison(
        output["systems"],
        samples=args.bootstrap_samples,
        seed=args.bootstrap_seed,
    )
    output["paired_bootstrap"] = {
        key: paired[key] for key in ("method", "samples", "seed")
    }
    output["paired_graph_minus_baseline"] = paired["metrics"]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    table_path = args.output.with_suffix(".md")
    table_path.write_text(markdown(output), encoding="utf-8")
    print(markdown(output), end="")
    print(f"approved routes: {output['approved_route_count']}")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
