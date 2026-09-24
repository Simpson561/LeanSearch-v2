#!/usr/bin/env python3
"""Exploratory fusion-weight sensitivity on a frozen returned candidate pool.

This script never calls the retriever.  It reorders the graph system's cached
top-100 candidates using

    graph_rerank_score + lambda * ppr_score_zscore_within_query

and reruns the exact multi-query fusion and MathlibMPR scoring code used by the
crossed replay.  Because candidates outside the top-100 returned at lambda
0.005 are unavailable, this is a restricted-pool mechanism diagnostic rather
than an exact evaluation of a newly deployed weight.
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
    _catalog,
    _load_cache,
    _query_sha256,
    _read_jsonl,
    _summarize,
)
from summarize_fixed_query_replay import complete_problem_ids


DEFAULT_ANALYSIS_OUTPUT = DEFAULT_OUTPUT.parent / (
    "mathlibmpr_fixed_query_fusion_weight_sensitivity_top100_20260803"
)
DEFAULT_WEIGHTS = (0.0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.1)


def _reranked_record(record: dict[str, Any], weight: float) -> dict[str, Any]:
    ids = record["ids"]
    metadata = record["metadata"]
    if len(ids) != 100 or len(metadata) != len(ids):
        raise ValueError(
            f"expected 100 graph candidates with metadata for {record['query_sha256']}"
        )
    rows = []
    for position, (doc_id, meta) in enumerate(zip(ids, metadata)):
        if "graph_rerank_score" not in meta or "ppr_score_zscore_within_query" not in meta:
            raise ValueError(f"missing fusion features for {record['query_sha256']}")
        qwen = float(meta["graph_rerank_score"])
        ppr_z = float(meta["ppr_score_zscore_within_query"])
        rows.append((-(qwen + weight * ppr_z), position, doc_id, meta))
    rows.sort(key=lambda row: (row[0], row[1]))
    out = dict(record)
    out["ids"] = [row[2] for row in rows]
    out["metadata"] = [row[3] for row in rows]
    return out


def _metric_subset(results: dict[str, Any]) -> dict[str, Any]:
    return {
        mode: {
            cutoff: results[mode]["graph"][cutoff]["metrics_percent"]
            for cutoff in ("30", "50", "100")
        }
        for mode in ("baseline_queries", "graph_queries")
    }


def _ranking_diagnostics(
    base_cache: dict[tuple[str, str], dict[str, Any]],
    weighted_cache: dict[tuple[str, str], dict[str, Any]],
    graph_hashes: list[str],
) -> dict[str, Any]:
    output: dict[str, Any] = {}
    for k in SCORE_KS:
        exact = 0
        overlaps = []
        for query_hash in graph_hashes:
            base = base_cache[("graph", query_hash)]["ids"][:k]
            weighted = weighted_cache[("graph", query_hash)]["ids"][:k]
            exact += base == weighted
            overlaps.append(len(set(base) & set(weighted)) / k)
        output[str(k)] = {
            "exact_order_fraction": exact / len(graph_hashes),
            "mean_set_overlap_fraction": sum(overlaps) / len(overlaps),
        }
    return output


def _markdown(payload: dict[str, Any]) -> str:
    lines = [
        "# MathlibMPR restricted-top100 fusion-weight sensitivity",
        "",
        (
            "Exploratory only: candidates outside the top-100 returned at "
            "lambda=0.005 are unavailable. Values are Recall/Covered (%)."
        ),
        "",
        "| Query source | c | lambda | "
        + " | ".join(f"k={k}" for k in SCORE_KS)
        + " |",
        "|---|---:|---:|" + "---:|" * len(SCORE_KS),
    ]
    for mode in ("baseline_queries", "graph_queries"):
        for cutoff in ("30", "50", "100"):
            for weight_key, weight_payload in payload["weights"].items():
                metrics = weight_payload["metrics"][mode][cutoff]
                values = " | ".join(
                    f"{metrics['recall_group'][str(k)]:.2f}/{metrics['covered'][str(k)]:.2f}"
                    for k in SCORE_KS
                )
                lines.append(f"| {mode} | {cutoff} | {weight_key} | {values} |")
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--graph-records", type=Path, default=DEFAULT_GRAPH)
    parser.add_argument("--baseline-records", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--benchmark", type=Path, default=DEFAULT_BENCHMARK)
    parser.add_argument("--replay-output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_ANALYSIS_OUTPUT)
    parser.add_argument("--problem-count", type=int, default=25)
    parser.add_argument(
        "--weights",
        type=float,
        nargs="+",
        default=list(DEFAULT_WEIGHTS),
    )
    args = parser.parse_args()
    if args.problem_count < 1:
        parser.error("--problem-count must be positive")
    if any(weight < 0 for weight in args.weights):
        parser.error("weights must be nonnegative")
    if 0.005 not in args.weights:
        parser.error("weights must include 0.005 for reconstruction validation")
    return args


def main() -> None:
    args = parse_args()
    graph_records = _read_jsonl(args.graph_records)
    baseline_records = _read_jsonl(args.baseline_records)
    _all_queries, per_problem = _catalog(graph_records, baseline_records)
    cache = _load_cache(args.replay_output / "query_results.jsonl")
    complete_ids = complete_problem_ids(per_problem, cache)
    if len(complete_ids) < args.problem_count:
        raise ValueError(
            f"requested {args.problem_count} problems but only {len(complete_ids)} are complete"
        )
    selected_ids = complete_ids[: args.problem_count]
    selected_set = set(selected_ids)
    selected_problem_queries = {
        problem_id: query_sets
        for problem_id, query_sets in per_problem.items()
        if problem_id in selected_set
    }
    graph_hashes = list(
        dict.fromkeys(
            _query_sha256(query)
            for query_sets in selected_problem_queries.values()
            for query in query_sets["shared"]
        )
    )
    selected_cache = {
        key: value
        for key, value in cache.items()
        if key[1] in set(graph_hashes)
    }
    expected_keys = {
        (system, query_hash)
        for query_hash in graph_hashes
        for system in ("baseline", "graph")
    }
    if set(selected_cache) != expected_keys:
        raise ValueError("selected cache is missing crossed query records")

    benchmark_rows = json.loads(args.benchmark.read_text(encoding="utf-8"))
    benchmark = {row["id"]: row for row in benchmark_rows if row["id"] in selected_set}

    weights_payload: dict[str, Any] = {}
    reconstruction_exact = False
    for weight in args.weights:
        weighted_cache = dict(selected_cache)
        for query_hash in graph_hashes:
            key = ("graph", query_hash)
            weighted_cache[key] = _reranked_record(selected_cache[key], weight)
        if weight == 0.005:
            reconstruction_exact = all(
                weighted_cache[("graph", query_hash)]["ids"]
                == selected_cache[("graph", query_hash)]["ids"]
                for query_hash in graph_hashes
            )
            if not reconstruction_exact:
                raise RuntimeError("lambda=0.005 did not reconstruct every cached ranking")
        results = _summarize(
            cache=weighted_cache,
            per_problem=selected_problem_queries,
            benchmark=benchmark,
        )
        key = f"{weight:g}"
        weights_payload[key] = {
            "metrics": _metric_subset(results),
            "ranking_vs_lambda_0.005": _ranking_diagnostics(
                selected_cache, weighted_cache, graph_hashes
            ),
        }

    payload = {
        "scope": "restricted_cached_top100_mechanism_diagnostic",
        "confirmatory_external_weight": 0.03,
        "selection_warning": (
            "Do not select a main MathlibMPR configuration from this test-set "
            "sweep; only lambda=0.03 was selected externally on MathlibQR."
        ),
        "limitation": (
            "Candidates outside the top-100 returned by the lambda=0.005 service "
            "cannot enter this offline reranking."
        ),
        "problem_count": len(selected_ids),
        "problem_ids": selected_ids,
        "unique_query_count": len(graph_hashes),
        "lambda_0.005_reconstruction_exact": reconstruction_exact,
        "weights": weights_payload,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    table = _markdown(payload)
    (args.output / "score_table.md").write_text(table, encoding="utf-8")
    print(
        json.dumps(
            {
                "problem_count": payload["problem_count"],
                "unique_query_count": payload["unique_query_count"],
                "reconstruction_exact": reconstruction_exact,
                "summary": str((args.output / "summary.json").resolve()),
            }
        )
    )
    print(table, end="")


if __name__ == "__main__":
    main()
