"""Paired audit for theorem-body value-reference graph edges on MathlibQR.

The analysis compares a frozen dep-only fair810 run with a treatment run that
adds directed theorem/Prop ``valueReferences`` edges.  It also audits whether
the independently executed cuVS standard candidate seeds stayed identical and
reports sensitivity analyses that exclude any mismatched query seeds.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np


METRICS = ["ndcg@1", "ndcg@5", "ndcg@10", "ndcg@50", "recall@10", "recall@50", "recall@100"]
EPS = 1e-12


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def metric_value(row: dict[str, Any], metric: str) -> float:
    family, k = metric.split("@", 1)
    return float(row[family][k])


def summarize(rows: list[dict[str, Any]]) -> dict[str, float | int]:
    return {
        "n": len(rows),
        **{
            metric: sum(metric_value(row, metric) for row in rows) / len(rows) if rows else 0.0
            for metric in METRICS
        },
    }


def paired_rows(
    before: list[dict[str, Any]], after: list[dict[str, Any]], allowed_ids: set[str] | None = None
) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    before_by_id = {str(row["id"]): row for row in before}
    return [
        (before_by_id[str(row["id"])], row)
        for row in after
        if str(row["id"]) in before_by_id and (allowed_ids is None or str(row["id"]) in allowed_ids)
    ]


def bootstrap(
    pairs: list[tuple[dict[str, Any], dict[str, Any]]],
    *,
    resamples: int,
    seed: int,
    cluster_by_declaration: bool,
) -> dict[str, Any]:
    clusters: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = defaultdict(list)
    if cluster_by_declaration:
        for pair in pairs:
            clusters[str(pair[0]["full_name"])].append(pair)
    cluster_names = sorted(clusters)
    results: dict[str, Any] = {}
    for metric in METRICS:
        deltas = np.asarray(
            [metric_value(after, metric) - metric_value(before, metric) for before, after in pairs],
            dtype=np.float64,
        )
        rng = np.random.default_rng(seed)
        if cluster_by_declaration:
            cluster_sums = np.asarray(
                [
                    sum(metric_value(after, metric) - metric_value(before, metric) for before, after in clusters[name])
                    for name in cluster_names
                ],
                dtype=np.float64,
            )
            cluster_sizes = np.asarray([len(clusters[name]) for name in cluster_names], dtype=np.float64)
            sampled = rng.integers(0, len(cluster_names), size=(resamples, len(cluster_names)))
            samples = cluster_sums[sampled].sum(axis=1) / cluster_sizes[sampled].sum(axis=1)
        else:
            sampled = rng.integers(0, len(deltas), size=(resamples, len(deltas)))
            samples = deltas[sampled].mean(axis=1)
        ordered = np.sort(samples)
        lo = float(ordered[int(0.025 * (len(ordered) - 1))])
        hi = float(ordered[int(0.975 * (len(ordered) - 1))])
        results[metric] = {
            "mean_delta": float(deltas.mean()) if len(deltas) else 0.0,
            "ci95": [lo, hi],
            "wins": int((deltas > EPS).sum()),
            "losses": int((deltas < -EPS).sum()),
            "ties": int((np.abs(deltas) <= EPS).sum()),
        }
    return {
        "n_pairs": len(pairs),
        "n_declarations": len({str(before["full_name"]) for before, _ in pairs}),
        "resamples": resamples,
        "seed": seed,
        "resampling_unit": "ground_truth_declaration" if cluster_by_declaration else "query_row",
        "metrics": results,
    }


def reconstructed_seed_names(row: dict[str, Any]) -> list[str]:
    metadata = list(row.get("candidate_metadata") or [])
    metadata.sort(key=lambda item: (-float(item.get("retriever_score") or 0.0), int(item.get("rank") or 0)))
    return [str(item.get("name") or "") for item in metadata]


def standard_seed_audit(
    before: list[dict[str, Any]], after: list[dict[str, Any]]
) -> dict[str, Any]:
    after_by_id = {str(row["id"]): row for row in after}
    mismatches = []
    for row in before:
        query_id = str(row["id"])
        other = after_by_id.get(query_id)
        if other is None:
            mismatches.append({"id": query_id, "reason": "missing_treatment_standard_row"})
            continue
        left = reconstructed_seed_names(row)
        right = reconstructed_seed_names(other)
        if left != right:
            mismatches.append(
                {
                    "id": query_id,
                    "full_name": row.get("full_name"),
                    "same_candidate_set": set(left) == set(right),
                    "symmetric_difference": sorted(set(left) ^ set(right)),
                }
            )
    before_summary = summarize(before)
    after_summary = summarize(after)
    return {
        "n_before": len(before),
        "n_after": len(after),
        "n_exact_seed_matches": len(before) - len(mismatches),
        "n_seed_mismatches": len(mismatches),
        "mismatches": mismatches,
        "standard_summary_before": before_summary,
        "standard_summary_after": after_summary,
        "standard_metric_deltas": {
            metric: float(after_summary[metric]) - float(before_summary[metric]) for metric in METRICS
        },
    }


def comparison(
    before: list[dict[str, Any]],
    after: list[dict[str, Any]],
    *,
    allowed_ids: set[str] | None,
    resamples: int,
    seed: int,
) -> dict[str, Any]:
    pairs = paired_rows(before, after, allowed_ids)
    before_rows = [pair[0] for pair in pairs]
    after_rows = [pair[1] for pair in pairs]
    before_summary = summarize(before_rows)
    after_summary = summarize(after_rows)
    return {
        "before": before_summary,
        "after": after_summary,
        "delta": {metric: float(after_summary[metric]) - float(before_summary[metric]) for metric in METRICS},
        "query_bootstrap": bootstrap(
            pairs, resamples=resamples, seed=seed, cluster_by_declaration=False
        ),
        "declaration_cluster_bootstrap": bootstrap(
            pairs, resamples=resamples, seed=seed, cluster_by_declaration=True
        ),
    }


def kind_slices(
    before: list[dict[str, Any]],
    after: list[dict[str, Any]],
    allowed_ids: set[str],
    *,
    resamples: int,
    seed: int,
) -> dict[str, Any]:
    pairs = paired_rows(before, after, allowed_ids)
    kinds = sorted({str(pair[0].get("kind") or "unknown") for pair in pairs})
    output = {}
    for kind in kinds:
        selected = [pair for pair in pairs if str(pair[0].get("kind") or "unknown") == kind]
        left = summarize([pair[0] for pair in selected])
        right = summarize([pair[1] for pair in selected])
        output[kind] = {
            "n": len(selected),
            "delta": {metric: float(right[metric]) - float(left[metric]) for metric in METRICS},
            "declaration_cluster_bootstrap": bootstrap(
                selected,
                resamples=resamples,
                seed=seed,
                cluster_by_declaration=True,
            ),
        }
    return output


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-graph-jsonl", type=Path, required=True)
    parser.add_argument("--treatment-graph-jsonl", type=Path, required=True)
    parser.add_argument("--baseline-standard-jsonl", type=Path, required=True)
    parser.add_argument("--treatment-standard-jsonl", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resamples", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=20260903)
    args = parser.parse_args()

    baseline_graph = read_jsonl(args.baseline_graph_jsonl)
    treatment_graph = read_jsonl(args.treatment_graph_jsonl)
    baseline_standard = read_jsonl(args.baseline_standard_jsonl)
    treatment_standard = read_jsonl(args.treatment_standard_jsonl)
    audit = standard_seed_audit(baseline_standard, treatment_standard)
    mismatch_ids = {str(row["id"]) for row in audit["mismatches"]}
    all_ids = {str(row["id"]) for row in baseline_graph}
    exact_ids = all_ids - mismatch_ids
    mismatch_declarations = {
        str(row["full_name"]) for row in audit["mismatches"] if row.get("full_name") is not None
    }
    complete_declaration_ids = {
        str(row["id"])
        for row in baseline_graph
        if str(row.get("full_name") or "") not in mismatch_declarations
    }

    exact_comparison = comparison(
        baseline_graph,
        treatment_graph,
        allowed_ids=exact_ids,
        resamples=args.resamples,
        seed=args.seed,
    )
    exact_delta = exact_comparison["delta"]
    passes_existing_threshold = bool(
        (exact_delta["ndcg@10"] >= 0.005 and exact_delta["recall@50"] >= -EPS)
        or (exact_delta["ndcg@50"] >= 0.005 and exact_delta["ndcg@10"] >= -EPS)
        or (
            exact_delta["recall@50"] >= 0.005
            and exact_delta["ndcg@5"] >= -EPS
            and exact_delta["ndcg@10"] >= -EPS
        )
    )

    payload = {
        "status": "PASSED",
        "comparison": "theorem_value_references_w1_minus_frozen_dep_only",
        "input_sha256": {
            "baseline_graph_jsonl": sha256(args.baseline_graph_jsonl),
            "treatment_graph_jsonl": sha256(args.treatment_graph_jsonl),
            "baseline_standard_jsonl": sha256(args.baseline_standard_jsonl),
            "treatment_standard_jsonl": sha256(args.treatment_standard_jsonl),
        },
        "config": {"resamples": args.resamples, "seed": args.seed},
        "standard_seed_audit": audit,
        "all_paired_queries": comparison(
            baseline_graph,
            treatment_graph,
            allowed_ids=None,
            resamples=args.resamples,
            seed=args.seed,
        ),
        "exact_seed_matched_queries": exact_comparison,
        "complete_declaration_sensitivity": comparison(
            baseline_graph,
            treatment_graph,
            allowed_ids=complete_declaration_ids,
            resamples=args.resamples,
            seed=args.seed,
        ),
        "kind_slices_exact_seed_matched": kind_slices(
            baseline_graph,
            treatment_graph,
            exact_ids,
            resamples=args.resamples,
            seed=args.seed,
        ),
        "decision": {
            "existing_replacement_threshold_passed": passes_existing_threshold,
            "threshold": (
                "nDCG@10 >= +0.005 without Recall@50 loss, or nDCG@50 >= +0.005 "
                "without nDCG@10 loss, or Recall@50 >= +0.005 without nDCG@5/10 loss"
            ),
            "research_action": "CONTINUE" if passes_existing_threshold else "KILL_AS_DEFAULT_REFINE_MECHANISM",
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
