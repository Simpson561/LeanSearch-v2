#!/usr/bin/env python3
"""Summarize the preregistered 276-query proof-dependency ablation."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from leansearchv2.eval.premise_metrics import aggregate, score_one, short_name  # noqa: E402
from replay_mathlibmpr_fixed_graph_ablation import _bootstrap_ci, _load_cache  # noqa: E402
from replay_mathlibmpr_fixed_proof_dep_276 import (  # noqa: E402
    DEFAULT_OUTPUT,
    _selected_queries,
)
from replay_mathlibmpr_fixed_queries import (  # noqa: E402
    DEFAULT_BASELINE,
    DEFAULT_BENCHMARK,
    DEFAULT_GRAPH,
    SCORE_KS,
    _catalog,
    _query_sha256,
    _rank,
    _read_jsonl,
    _sha256,
)


BASELINE_SYSTEM = "dep_only"
DEFAULT_VARIANTS = (
    "dep_only_proof_dep_w1_gamma005",
    "dep_only_proof_dep_w1_gamma0",
)
DEFAULT_PRIOR_CACHE = REPO_ROOT / (
    "artifacts/mathlibmpr_fixed_query_cutoff_replay_top100_20260803/"
    "query_results.jsonl"
)


def _percent_metrics(scores: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    return {
        metric: {str(k): value for k, value in values.items()}
        for metric, values in aggregate(scores, ks=list(SCORE_KS)).items()
    }


def _score_record(ids: list[str], benchmark_row: dict[str, Any]) -> dict[str, Any]:
    return score_one(ids, benchmark_row["premise_group"], ks=list(SCORE_KS))


def _paired_score_delta(
    *,
    after_scores: list[dict[str, Any]],
    before_scores: list[dict[str, Any]],
    cluster_size: int,
    seed_base: int,
) -> dict[str, Any]:
    if len(after_scores) != len(before_scores):
        raise ValueError("paired score lists must have equal length")
    if len(after_scores) % cluster_size:
        raise ValueError("paired score count must be divisible by cluster size")
    result: dict[str, Any] = {}
    for metric in ("recall_group", "covered"):
        result[metric] = {}
        for k in SCORE_KS:
            observation_deltas = [
                float(after[metric][k]) - float(before[metric][k])
                for after, before in zip(after_scores, before_scores, strict=True)
            ]
            cluster_deltas = [
                statistics.fmean(observation_deltas[i : i + cluster_size])
                for i in range(0, len(observation_deltas), cluster_size)
            ]
            result[metric][str(k)] = {
                "mean_percentage_points": 100.0 * statistics.fmean(observation_deltas),
                "cluster_bootstrap_95_ci_percentage_points": _bootstrap_ci(
                    cluster_deltas,
                    seed=seed_base + k,
                    resamples=10000,
                ),
                "improved_observation_count": sum(value > 0 for value in observation_deltas),
                "degraded_observation_count": sum(value < 0 for value in observation_deltas),
                "tied_observation_count": sum(value == 0 for value in observation_deltas),
                "improved_cluster_mean_count": sum(value > 0 for value in cluster_deltas),
                "degraded_cluster_mean_count": sum(value < 0 for value in cluster_deltas),
                "tied_cluster_mean_count": sum(value == 0 for value in cluster_deltas),
            }
    return result


def _gold_docs(benchmark_row: dict[str, Any]) -> set[str]:
    return {
        str(doc)
        for group in benchmark_row["premise_group"]
        for doc in group.get("docs", [])
    }


def _candidate_source_diagnostic(
    *,
    baseline_records: list[dict[str, Any]],
    variant_records: list[dict[str, Any]],
    benchmark_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    source_counts: Counter[str] = Counter()
    new_gold_source_counts: Counter[str] = Counter()
    queries_with_graph_only_gold = 0
    queries_with_new_graph_only_gold = 0
    for baseline, variant, benchmark_row in zip(
        baseline_records, variant_records, benchmark_rows, strict=True
    ):
        gold = _gold_docs(benchmark_row)
        baseline_gold = {short_name(doc) for doc in baseline["ids"]} & gold
        variant_gold = {short_name(doc) for doc in variant["ids"]} & gold
        has_graph_only = False
        has_new_graph_only = False
        for doc, metadata in zip(variant["ids"], variant.get("metadata", []), strict=False):
            name = short_name(doc)
            if name not in gold:
                continue
            source = str(metadata.get("seed_source") or "unknown")
            source_counts[source] += 1
            if source == "graph_only":
                has_graph_only = True
            if name not in baseline_gold:
                new_gold_source_counts[source] += 1
                if source == "graph_only":
                    has_new_graph_only = True
        queries_with_graph_only_gold += int(has_graph_only)
        queries_with_new_graph_only_gold += int(has_new_graph_only)
        if not variant_gold:
            source_counts["queries_without_any_gold"] += 1
    return {
        "gold_hits_in_variant_top100_by_seed_source": dict(source_counts),
        "new_vs_dep_only_gold_hits_by_seed_source": dict(new_gold_source_counts),
        "queries_with_graph_only_gold": queries_with_graph_only_gold,
        "queries_with_new_graph_only_gold_vs_dep_only": queries_with_new_graph_only_gold,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--graph-records", type=Path, default=DEFAULT_GRAPH)
    parser.add_argument("--baseline-records", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK)
    parser.add_argument("--prior-cache", type=Path, default=DEFAULT_PRIOR_CACHE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--variants", nargs="+", default=list(DEFAULT_VARIANTS))
    args = parser.parse_args()

    _all_queries, per_problem = _catalog(
        _read_jsonl(args.graph_records),
        _read_jsonl(args.baseline_records),
    )
    selected = _selected_queries(per_problem)
    selected_hashes = {_query_sha256(query) for query in selected}
    benchmark = {
        row["id"]: row
        for row in json.loads(args.benchmark.read_text(encoding="utf-8"))
    }
    prior = _load_cache(args.prior_cache)
    variants = _load_cache(args.output / "query_results.jsonl")

    records: dict[str, dict[str, dict[str, Any]]] = {BASELINE_SYSTEM: {}}
    for query in selected:
        query_hash = _query_sha256(query)
        completed_key = (BASELINE_SYSTEM, query_hash)
        prior_key = ("graph", query_hash)
        if completed_key in variants:
            records[BASELINE_SYSTEM][query_hash] = variants[completed_key]
        elif prior_key in prior:
            records[BASELINE_SYSTEM][query_hash] = prior[prior_key]
        else:
            raise ValueError(f"missing exact dep-only row: {query_hash}")
    for system in args.variants:
        records[system] = {}
        for query in selected:
            query_hash = _query_sha256(query)
            key = (system, query_hash)
            if key not in variants:
                raise ValueError(f"missing {system} row: {query_hash}")
            records[system][query_hash] = variants[key]

    query_to_problem = {
        query: problem_id
        for problem_id, query_sets in per_problem.items()
        for query in query_sets["shared"][:4]
    }
    systems = [BASELINE_SYSTEM, *args.variants]
    per_system_scores: dict[str, list[dict[str, Any]]] = {system: [] for system in systems}
    per_system_rows: dict[str, list[dict[str, Any]]] = {system: [] for system in systems}
    ordered_benchmark_rows: list[dict[str, Any]] = []
    for query in selected:
        problem_id = query_to_problem[query]
        benchmark_row = benchmark[problem_id]
        ordered_benchmark_rows.append(benchmark_row)
        query_hash = _query_sha256(query)
        for system in systems:
            record = records[system][query_hash]
            score = _score_record(record["ids"], benchmark_row)
            per_system_scores[system].append(score)
            per_system_rows[system].append(
                {
                    "id": problem_id,
                    "query": query,
                    "query_sha256": query_hash,
                    "retrieved": record["ids"],
                    "scores": {
                        str(k): {
                            "recall_group": score["recall_group"][k],
                            "covered": score["covered"][k],
                        }
                        for k in SCORE_KS
                    },
                }
            )

    metrics = {system: _percent_metrics(per_system_scores[system]) for system in systems}
    paired_deltas: dict[str, Any] = {}
    for system in args.variants:
        paired_deltas[system] = {}
        for metric in ("recall_group", "covered"):
            paired_deltas[system][metric] = {}
            for k in SCORE_KS:
                query_deltas = [
                    float(after[metric][k]) - float(before[metric][k])
                    for after, before in zip(
                        per_system_scores[system],
                        per_system_scores[BASELINE_SYSTEM],
                        strict=True,
                    )
                ]
                problem_deltas = [
                    statistics.fmean(query_deltas[i : i + 4])
                    for i in range(0, len(query_deltas), 4)
                ]
                paired_deltas[system][metric][str(k)] = {
                    "mean_percentage_points": 100.0 * statistics.fmean(query_deltas),
                    "cluster_bootstrap_95_ci_percentage_points": _bootstrap_ci(
                        problem_deltas,
                        seed=20260805 + 1000 * args.variants.index(system) + k,
                        resamples=10000,
                    ),
                    "improved_query_count": sum(value > 0 for value in query_deltas),
                    "degraded_query_count": sum(value < 0 for value in query_deltas),
                    "tied_query_count": sum(value == 0 for value in query_deltas),
                    "improved_problem_mean_count": sum(value > 0 for value in problem_deltas),
                    "degraded_problem_mean_count": sum(value < 0 for value in problem_deltas),
                    "tied_problem_mean_count": sum(value == 0 for value in problem_deltas),
                }

    fused_scores: dict[str, list[dict[str, Any]]] = {system: [] for system in systems}
    fused_rows: dict[str, list[dict[str, Any]]] = {system: [] for system in systems}
    for problem_id, query_sets in per_problem.items():
        queries = query_sets["shared"][:4]
        for system in systems:
            ranked = _rank(
                (records[system][_query_sha256(query)]["ids"] for query in queries),
                100,
            )
            score = _score_record(ranked, benchmark[problem_id])
            fused_scores[system].append(score)
            fused_rows[system].append(
                {"id": problem_id, "retrieved": ranked, "scores": score}
            )

    mechanism_control = None
    mechanism_pair = (
        "dep_only_proof_dep_w1_gamma0",
        "dep_only_proof_dep_w1_gamma005",
    )
    if all(system in per_system_scores for system in mechanism_pair):
        mechanism_control = {
            "after": mechanism_pair[0],
            "before": mechanism_pair[1],
            "query_level": _paired_score_delta(
                after_scores=per_system_scores[mechanism_pair[0]],
                before_scores=per_system_scores[mechanism_pair[1]],
                cluster_size=4,
                seed_base=20263805,
            ),
            "four_query_rrf": _paired_score_delta(
                after_scores=fused_scores[mechanism_pair[0]],
                before_scores=fused_scores[mechanism_pair[1]],
                cluster_size=1,
                seed_base=20264805,
            ),
        }

    fused_paired_deltas = {
        system: _paired_score_delta(
            after_scores=fused_scores[system],
            before_scores=fused_scores[BASELINE_SYSTEM],
            cluster_size=1,
            seed_base=20265805 + 1000 * args.variants.index(system),
        )
        for system in args.variants
    }

    source_diagnostics = {}
    baseline_ordered = [
        records[BASELINE_SYSTEM][_query_sha256(query)] for query in selected
    ]
    for system in args.variants:
        source_diagnostics[system] = _candidate_source_diagnostic(
            baseline_records=baseline_ordered,
            variant_records=[records[system][_query_sha256(query)] for query in selected],
            benchmark_rows=ordered_benchmark_rows,
        )

    summary = {
        "complete": True,
        "selection": "first_four_shared_per_problem",
        "n_problems": 69,
        "queries_per_problem": 4,
        "n_queries": 276,
        "score_ks": list(SCORE_KS),
        "systems": systems,
        "query_level_metrics_percent": metrics,
        "paired_delta_variant_minus_dep_only": paired_deltas,
        "four_query_rrf_metrics_percent": {
            system: _percent_metrics(fused_scores[system]) for system in systems
        },
        "four_query_rrf_paired_delta_variant_minus_dep_only": fused_paired_deltas,
        "mechanism_control_gamma0_minus_gamma005": mechanism_control,
        "candidate_pool_oracle": {
            "definition": "top100 is the exact 100-member reranker pool, so k=100 is the pool oracle",
            "source_diagnostics": source_diagnostics,
        },
        "source": {
            "prior_cache": str(args.prior_cache.resolve()),
            "prior_cache_sha256": _sha256(args.prior_cache),
            "variant_cache": str((args.output / "query_results.jsonl").resolve()),
            "variant_cache_sha256": _sha256(args.output / "query_results.jsonl"),
            "selected_query_sha256_count": len(selected_hashes),
        },
        "per_system": per_system_rows,
        "four_query_rrf_per_system": fused_rows,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    lines = [
        "# Proof-dependency fixed-query ablation (276 queries)",
        "",
        "Primary: exact-query macro average; confidence intervals cluster over 69 problems.",
        "",
        "| System | Metric | " + " | ".join(f"k={k}" for k in SCORE_KS) + " |",
        "|---|---|" + "---:|" * len(SCORE_KS),
    ]
    for system in systems:
        for metric, label in (("recall_group", "Recall"), ("covered", "Covered")):
            values = " | ".join(f"{metrics[system][metric][str(k)]:.2f}" for k in SCORE_KS)
            lines.append(f"| {system} | {label} | {values} |")
    lines.extend(
        [
            "",
            "| Delta vs dep-only | Metric | "
            + " | ".join(f"k={k}" for k in SCORE_KS)
            + " |",
            "|---|---|" + "---:|" * len(SCORE_KS),
        ]
    )
    for system in args.variants:
        for metric, label in (("recall_group", "Recall pp"), ("covered", "Covered pp")):
            values = " | ".join(
                f"{paired_deltas[system][metric][str(k)]['mean_percentage_points']:+.2f}"
                for k in SCORE_KS
            )
            lines.append(f"| {system} | {label} | {values} |")
    table = "\n".join(lines) + "\n"
    (args.output / "score_table.md").write_text(table, encoding="utf-8")
    print(table, end="")


if __name__ == "__main__":
    main()
