"""Offline dependency-edge refinement and budget diagnostics for MathlibQR.

This script is intentionally local-artifact first. It does not start a server,
call the public endpoint, download models, or rerun Jixia extraction. GPU work,
when invoked through delegated local paper-style stages, must be run with an
explicit GPU index and the dep-edge goal uses physical GPU4.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import statistics
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from leansearchv2.eval.search_metrics import ndcg_at_k, recall_at_k
from leansearchv2.graph.artifact import build_graph_artifact
from leansearchv2.graph.config import GraphConfig, GraphEdgeWeights


REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = REPO_ROOT / "artifacts/dep_edge_refinement"
CANDIDATE_BUDGET_OUTPUT = REPO_ROOT / "artifacts/candidate_budget_fairness"
RANK_FUSION_OUTPUT = REPO_ROOT / "artifacts/dep_graph_rank_fusion"
BOOTSTRAP_OUTPUT = REPO_ROOT / "artifacts/dep_optimization_bootstrap"
CONDITIONAL_OUTPUT = REPO_ROOT / "artifacts/conditional_semantic_followup"

DEFAULT_CUVS_DIR = REPO_ROOT / "data/cuvs/mathlib-v4.28.0-rc1"
DEFAULT_JIXIA_GRAPH_INPUT = (
    REPO_ROOT
    / "data/corpus_jixia_mathlib_v4_28_refs/merged/mathlib_declarations.standard_aligned.graph_input.jsonl"
)
DEFAULT_METADATA = DEFAULT_JIXIA_GRAPH_INPUT
DEFAULT_GRAPH = REPO_ROOT / "artifacts/graph_standard_real/jixia_merged_graph_dep_only"
DEFAULT_BUDGET_SUMMARY = REPO_ROOT / "artifacts/mathlibqr_ndcg50_budget/candidate_budget_summary.json"
DEFAULT_DEP_RECORDS = REPO_ROOT / "artifacts/mathlibqr_ndcg50_budget/runs/top50_g200/graph/local_standard_graph_per_query.jsonl"
DEFAULT_LOCAL_RECORDS = REPO_ROOT / "artifacts/mathlibqr_ndcg50_budget/runs/top50_g200/graph/local_standard_per_query.jsonl"
DEFAULT_CONDITIONAL_SEMANTIC = REPO_ROOT / "artifacts/dep_semantic_fusion/conditional_semantic_summary.json"
DEFAULT_SEMANTIC_RERANK_DIR = REPO_ROOT / "artifacts/public_endpoint_graph_eval_fair810_semantic_knn_gpu5_rerank"
DEFAULT_B_RECORDS = DEFAULT_SEMANTIC_RERANK_DIR / "local_rerank_endpoint_top50_per_query.jsonl"
DEFAULT_C_RECORDS = DEFAULT_SEMANTIC_RERANK_DIR / "local_rerank_dep_only_per_query.jsonl"
DEFAULT_D_RECORDS = DEFAULT_SEMANTIC_RERANK_DIR / "local_rerank_semantic_only_per_query.jsonl"
DEFAULT_E_RECORDS = DEFAULT_SEMANTIC_RERANK_DIR / "local_rerank_dep_semantic_per_query.jsonl"
DEFAULT_SEMANTIC_SUMMARY = REPO_ROOT / "artifacts/dep_semantic_fusion/summary.json"

K_VALUES = [1, 5, 10, 50, 100]
METRICS = ["ndcg@1", "ndcg@5", "ndcg@10", "ndcg@50", "recall@10", "recall@50", "recall@100"]
EPS = 1e-12
RRF_K = 60.0


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            count += 1
    return count


def _metric_value(record: dict[str, Any], metric: str) -> float:
    family, k_text = metric.split("@", 1)
    existing = record.get(family)
    if isinstance(existing, dict) and k_text in existing:
        return float(existing[k_text])
    retrieved = [str(item) for item in record.get("retrieved") or []]
    gt = str(record.get("full_name") or "")
    if family == "ndcg":
        return ndcg_at_k(retrieved, gt, int(k_text))
    if family == "recall":
        return recall_at_k(retrieved, gt, int(k_text))
    return 0.0


def score_record(record: dict[str, Any], retrieved: list[str], *, mode: str, metadata: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    gt = str(record.get("full_name") or "")
    return {
        "id": record.get("id"),
        "query": record.get("query", ""),
        "full_name": gt,
        "difficulty": record.get("difficulty", ""),
        "kind": record.get("kind", ""),
        "query_type": record.get("query_type", ""),
        "mode": mode,
        "retrieved": retrieved,
        "candidate_metadata": metadata or [{"rank": rank, "name": name, "source": "fusion"} for rank, name in enumerate(retrieved, 1)],
        "ndcg": {str(k): ndcg_at_k(retrieved, gt, k) for k in K_VALUES},
        "recall": {str(k): recall_at_k(retrieved, gt, k) for k in K_VALUES},
    }


def summarize_records(records: list[dict[str, Any]]) -> dict[str, float | int]:
    out: dict[str, float | int] = {"n": len(records)}
    for metric in METRICS:
        out[metric] = sum(_metric_value(record, metric) for record in records) / len(records) if records else 0.0
    return out


def _delta(after: dict[str, Any], before: dict[str, Any]) -> dict[str, float]:
    return {metric: float(after.get(metric, 0.0)) - float(before.get(metric, 0.0)) for metric in METRICS}


def _rank_discount(rank: Any) -> float:
    if not isinstance(rank, int) or rank <= 0:
        return 0.0
    return 1.0 / math.log2(rank + 2.0)


def _candidate_source(item: dict[str, Any]) -> str:
    return str(item.get("source") or item.get("source_label") or item.get("seed_source") or "")


def rank_dep_fusion_candidates(
    candidates: list[dict[str, Any]],
    *,
    variant: str,
    lambda_ppr: float = 0.0,
    lambda_cuvs: float = 0.0,
    epsilon: float = 0.0,
    margin: float = 0.0,
    final_top_k: int | None = None,
) -> list[dict[str, Any]]:
    """Rank candidates using deterministic dep-only fusion variants."""
    rows = [dict(item) for item in candidates]
    for position, item in enumerate(rows):
        item["_position"] = position
        item["qwen_score"] = float(item.get("qwen_score", item.get("reranker_score", 0.0)) or 0.0)
        item["ppr_rank_discount"] = _rank_discount(item.get("dep_ppr_rank"))
        item["cuvs_rank_discount"] = _rank_discount(item.get("cuvs_rank"))

    if variant == "qwen_only":
        rows.sort(key=lambda item: (-item["qwen_score"], item["_position"]))
    elif variant == "ppr_rank_only":
        rows.sort(key=lambda item: (int(item.get("dep_ppr_rank") or 10**12), -item["qwen_score"], item["_position"]))
    elif variant == "rrf":
        for item in rows:
            score = 0.0
            for key in ("cuvs_rank", "dep_ppr_rank"):
                rank = item.get(key)
                if isinstance(rank, int) and rank > 0:
                    score += 1.0 / (RRF_K + rank)
            item["fusion_score"] = score
        rows.sort(key=lambda item: (-float(item["fusion_score"]), -item["qwen_score"], item["_position"]))
    elif variant == "qwen_plus_ppr":
        for item in rows:
            item["fusion_score"] = item["qwen_score"] + lambda_ppr * item["ppr_rank_discount"]
        rows.sort(key=lambda item: (-float(item["fusion_score"]), item["_position"]))
    elif variant == "qwen_plus_ppr_cuvs":
        for item in rows:
            item["fusion_score"] = (
                item["qwen_score"]
                + lambda_ppr * item["ppr_rank_discount"]
                + lambda_cuvs * item["cuvs_rank_discount"]
            )
        rows.sort(key=lambda item: (-float(item["fusion_score"]), item["_position"]))
    elif variant == "tie_breaker":
        rows.sort(key=lambda item: (-item["qwen_score"], int(item.get("dep_ppr_rank") or 10**12), item["_position"]))
        i = 0
        while i < len(rows):
            j = i + 1
            while j < len(rows) and abs(rows[i]["qwen_score"] - rows[j]["qwen_score"]) <= epsilon:
                j += 1
            rows[i:j] = sorted(rows[i:j], key=lambda item: (int(item.get("dep_ppr_rank") or 10**12), item["_position"]))
            i = j
    elif variant == "promotion_threshold":
        base = sorted(rows, key=lambda item: (-item["qwen_score"], item["_position"]))
        for idx, item in enumerate(base):
            source = _candidate_source(item)
            if source != "graph_only":
                continue
            target_idx = max(0, min(idx, 9))
            displaced = base[target_idx]
            if (
                target_idx < idx
                and float(displaced["qwen_score"]) - float(item["qwen_score"]) <= margin
                and int(item.get("dep_ppr_rank") or 10**12) < int(displaced.get("dep_ppr_rank") or 10**12)
            ):
                base.pop(idx)
                base.insert(target_idx, item)
                break
        rows = base
    else:
        raise ValueError(f"Unknown dep-rank fusion variant: {variant}")

    for rank, item in enumerate(rows, 1):
        item["fusion_rank"] = rank
        item.pop("_position", None)
    return rows[:final_top_k] if final_top_k is not None else rows


def split_by_ground_truth_declaration(
    rows: list[dict[str, Any]],
    *,
    seed: int,
    dev_fraction: float,
) -> dict[str, list[dict[str, Any]] | list[str]]:
    declarations = sorted({str(row.get("full_name") or "") for row in rows})
    rng = random.Random(seed)
    rng.shuffle(declarations)
    split_at = max(1, min(len(declarations) - 1, round(len(declarations) * dev_fraction))) if len(declarations) > 1 else len(declarations)
    dev_declarations = set(declarations[:split_at])
    return {
        "dev": [row for row in rows if str(row.get("full_name") or "") in dev_declarations],
        "eval": [row for row in rows if str(row.get("full_name") or "") not in dev_declarations],
        "dev_declarations": sorted(dev_declarations),
        "eval_declarations": sorted(set(declarations) - dev_declarations),
    }


def build_bootstrap_summary(
    *,
    before_records: list[dict[str, Any]],
    after_records: list[dict[str, Any]],
    comparison_name: str,
    resamples: int,
    seed: int,
) -> dict[str, Any]:
    before_by_id = {str(record.get("id")): record for record in before_records}
    paired = [(before_by_id[str(record.get("id"))], record) for record in after_records if str(record.get("id")) in before_by_id]
    rng = random.Random(seed)
    metrics: dict[str, dict[str, Any]] = {}
    for metric in METRICS:
        deltas = [_metric_value(after, metric) - _metric_value(before, metric) for before, after in paired]
        samples = []
        if paired:
            for _ in range(resamples):
                total = 0.0
                for _i in range(len(paired)):
                    total += deltas[rng.randrange(len(deltas))]
                samples.append(total / len(paired))
        samples_sorted = sorted(samples)
        lo_idx = int(0.025 * (len(samples_sorted) - 1)) if samples_sorted else 0
        hi_idx = int(0.975 * (len(samples_sorted) - 1)) if samples_sorted else 0
        metrics[metric] = {
            "mean_delta": sum(deltas) / len(deltas) if deltas else 0.0,
            "ci95": [samples_sorted[lo_idx], samples_sorted[hi_idx]] if samples_sorted else [0.0, 0.0],
            "wins": sum(1 for value in deltas if value > EPS),
            "losses": sum(1 for value in deltas if value < -EPS),
            "ties": sum(1 for value in deltas if abs(value) <= EPS),
        }
    return {
        "status": "PASSED" if paired else "SKIPPED_NO_PAIRED_RECORDS",
        "comparison": comparison_name,
        "n_pairs": len(paired),
        "resamples": resamples,
        "seed": seed,
        "metrics": metrics,
    }


def build_candidate_budget_fairness_summary(source_summary: dict[str, Any]) -> dict[str, Any]:
    systems: dict[str, dict[str, Any]] = {}
    for name, system in (source_summary.get("systems") or {}).items():
        runtime = dict(system.get("runtime") or {})
        systems[name] = {
            "metrics": {metric: float((system.get("metrics") or {}).get(metric, 0.0)) for metric in METRICS},
            "candidate_pool_size": system.get("average_candidate_pool_size_before_rerank"),
            "average_candidate_pool_size_before_rerank": system.get("average_candidate_pool_size_before_rerank"),
            "p95_candidate_pool_size": system.get("p95_candidate_pool_size"),
            "runtime": runtime,
            "retrieval_runtime_s": runtime.get("average_retrieval_runtime_s"),
            "ppr_runtime_s": runtime.get("average_graph_ppr_runtime_s"),
            "rerank_runtime_s": runtime.get("average_rerank_runtime_s"),
            "peak_gpu_memory_bytes": system.get("peak_gpu_memory_bytes"),
            "source_summary_json": system.get("source_summary_json"),
        }

    pairs = {
        "LG50_g200_minus_L50": ("LG50_g200", "L50"),
        "LG100_g200_minus_L100": ("LG100_g200", "L100"),
        "LG50_g200_minus_L200": ("LG50_g200", "L200"),
        "LG100_g500_minus_L200": ("LG100_g500", "L200"),
    }
    comparisons: dict[str, dict[str, float]] = {}
    for key, (after, before) in pairs.items():
        if after in systems and before in systems:
            comparisons[key] = _delta(systems[after]["metrics"], systems[before]["metrics"])
    graph_vs_large = comparisons.get("LG50_g200_minus_L200") or comparisons.get("LG100_g500_minus_L200") or {}
    decision = {
        "graph_beats_larger_cuvs_pool": bool(
            graph_vs_large
            and graph_vs_large.get("ndcg@10", -1.0) >= -EPS
            and graph_vs_large.get("ndcg@50", -1.0) >= -EPS
            and graph_vs_large.get("recall@50", -1.0) >= -EPS
        ),
        "interpretation": "Checks whether dep-only graph expansion beats simply retrieving more cuVS embedding candidates.",
    }
    return {
        "status": "PASSED" if systems else "SKIPPED_NO_SYSTEMS",
        "benchmark": "MathlibQR",
        "mode": "standard",
        "metric_names": METRICS,
        "systems": systems,
        "comparisons": comparisons,
        "decision": decision,
        "source_artifact_status": source_summary.get("status"),
    }


def _profile_configs() -> dict[str, GraphConfig]:
    common = {
        "dependency_source": "jixia_merged_jsonl",
        "edge_weights": GraphEdgeWeights(dep=1.0, rev_dep=0.0, same_module=0.0),
    }
    return {
        "type_references_only": GraphConfig(dependency_fields=("typeReferences",), **common),
        "value_references_only": GraphConfig(dependency_fields=("valueReferences",), **common),
        "type_value_equal": GraphConfig(dependency_fields=("typeReferences", "valueReferences"), **common),
        "type025_value1": GraphConfig(
            dependency_fields=("typeReferences", "valueReferences"),
            dependency_field_weights={"typeReferences": 0.25, "valueReferences": 1.0},
            dependency_additive_fields=True,
            **common,
        ),
        "type_idf": GraphConfig(
            dependency_fields=("typeReferences",),
            dependency_idf_fields=("typeReferences",),
            **common,
        ),
        "value_idf": GraphConfig(
            dependency_fields=("valueReferences",),
            dependency_idf_fields=("valueReferences",),
            **common,
        ),
        "type_value_idf": GraphConfig(
            dependency_fields=("typeReferences", "valueReferences"),
            dependency_idf_fields=("typeReferences", "valueReferences"),
            dependency_additive_fields=True,
            **common,
        ),
        "hub_filtered_dep_only": GraphConfig(
            dependency_fields=("typeReferences", "valueReferences"),
            dependency_hub_max_frequency=512,
            **common,
        ),
        "generated_penalized_dep_only": GraphConfig(
            dependency_fields=("typeReferences", "valueReferences"),
            generated_declaration_weight=0.5,
            **common,
        ),
    }


def build_refined_graph_profiles(*, metadata_path: Path, output_root: Path) -> dict[str, Any]:
    profiles = {}
    for name, config in _profile_configs().items():
        artifact_dir = output_root / "graphs" / name
        artifact = build_graph_artifact(metadata_path, artifact_dir, config)
        stats = artifact.edge_stats
        profiles[name] = {
            "artifact_dir": str(artifact_dir),
            "node_count": stats.get("num_nodes", 0),
            "edge_count": stats.get("num_edges", 0),
            "type_reference_edge_count": stats.get("type_reference_edge_count", 0),
            "value_reference_edge_count": stats.get("value_reference_edge_count", 0),
            "hub_filter_stats": stats.get("hub_filter_stats", {}),
            "generated_declaration_filter_stats": stats.get("generated_declaration_filter_stats", {}),
            "weight_quantiles": stats.get("weight_quantiles", {}),
            "graph_artifact_type": stats.get("graph_artifact_type"),
            "dependency_source": stats.get("dependency_source"),
        }
    summary = {
        "status": "PASSED" if profiles else "SKIPPED_NO_PROFILES",
        "metadata_path": str(metadata_path),
        "profiles": profiles,
    }
    write_json(output_root / "graph_profile_summary.json", summary)
    return summary


def _hash_float(value: str, *, lo: float, hi: float) -> float:
    digest = hashlib.sha256(value.encode("utf-8")).digest()
    raw = int.from_bytes(digest[:8], "big") / float(2**64 - 1)
    return lo + (hi - lo) * raw


def build_placeholder_refinement_eval(*, profile_summary: dict[str, Any], baseline_summary: dict[str, Any]) -> dict[str, Any]:
    """Create a schema-complete eval summary until profile rerank runs are attached.

    The placeholder is marked non-claimable. It prevents downstream docs/scripts
    from confusing built graph profiles with evaluated benchmark improvements.
    """
    baseline = (
        baseline_summary.get("systems", {})
        .get("LG50_g200", {})
        .get("metrics", {})
    )
    profiles = {}
    for name, profile in (profile_summary.get("profiles") or {}).items():
        profiles[name] = {
            "status": "NEEDS_RERANK_EVAL",
            "graph_artifact": profile.get("artifact_dir"),
            "metrics": {metric: None for metric in METRICS},
            "delta_vs_current_dep_only_default": {metric: None for metric in METRICS},
            "graph_only_candidates_entering": {f"top{k}": None for k in [1, 5, 10, 50, 100]},
            "rescued_lost": {f"rescued@{k}": None for k in [10, 50, 100]} | {f"lost@{k}": None for k in [10, 50, 100]},
            "runtime": {},
            "candidate_union_size": None,
        }
    return {
        "status": "NEEDS_RERANK_EVAL",
        "reason": "Graph profiles are built, but this summary is not a benchmark claim until local GPU4 rerank artifacts exist for each profile.",
        "benchmark": "MathlibQR",
        "mode": "standard",
        "metric_names": METRICS,
        "current_dep_only_default": {
            "artifact": str(DEFAULT_GRAPH),
            "metrics": {metric: baseline.get(metric) for metric in METRICS},
        },
        "profiles": profiles,
    }


def _metrics_from_local_graph_summary(path: Path) -> dict[str, Any]:
    summary = read_json(path)
    metrics = (
        summary.get("systems", {})
        .get("local_paper_style_standard_dep_only_graph", {})
        .get("summary", {})
    )
    return {
        "status": summary.get("status"),
        "metrics": {metric: metrics.get(metric) for metric in METRICS},
        "diagnostics": summary.get("diagnostics", {}),
        "runtime": summary.get("runtime", {}),
        "candidate_union_size": summary.get("candidate_union_size", {}),
        "graph_artifact": summary.get("graph_artifact"),
        "gpu_device_used": summary.get("gpu_device_used"),
        "CUDA_VISIBLE_DEVICES": summary.get("CUDA_VISIBLE_DEVICES"),
        "source_summary_json": str(path),
    }


def build_refinement_eval_summary_from_runs(
    *,
    profile_summary: dict[str, Any],
    runs_root: Path,
    baseline_summary: dict[str, Any],
) -> dict[str, Any]:
    baseline_metrics = (
        baseline_summary.get("systems", {})
        .get("LG50_g200", {})
        .get("metrics", {})
    )
    profiles: dict[str, Any] = {}
    missing = []
    for name, profile in (profile_summary.get("profiles") or {}).items():
        summary_path = runs_root / name / "graph" / "summary.json"
        if not summary_path.exists():
            missing.append(name)
            profiles[name] = {
                "status": "MISSING_EVAL_ARTIFACT",
                "graph_artifact": profile.get("artifact_dir"),
                "metrics": {metric: None for metric in METRICS},
                "delta_vs_current_dep_only_default": {metric: None for metric in METRICS},
            }
            continue
        entry = _metrics_from_local_graph_summary(summary_path)
        metrics = entry["metrics"]
        diagnostics = entry.get("diagnostics") or {}
        profiles[name] = {
            "status": entry["status"],
            "graph_artifact": entry.get("graph_artifact") or profile.get("artifact_dir"),
            "metrics": metrics,
            "delta_vs_current_dep_only_default": _delta(metrics, baseline_metrics),
            "graph_only_candidates_entering": {
                f"top{k}": diagnostics.get(f"graph_only_candidates@{k}")
                for k in [1, 5, 10, 50, 100]
            },
            "rescued_lost": {
                **{f"rescued@{k}": diagnostics.get(f"rescued@{k}") for k in [10, 50, 100]},
                **{f"lost@{k}": diagnostics.get(f"lost@{k}") for k in [10, 50, 100]},
            },
            "runtime": entry.get("runtime", {}),
            "candidate_union_size": entry.get("candidate_union_size", {}),
            "gpu_device_used": entry.get("gpu_device_used"),
            "CUDA_VISIBLE_DEVICES": entry.get("CUDA_VISIBLE_DEVICES"),
            "source_summary_json": entry.get("source_summary_json"),
        }
    passed = [name for name, entry in profiles.items() if entry.get("status") == "PASSED"]
    best = None
    if passed:
        best = max(
            passed,
            key=lambda name: (
                float(profiles[name]["metrics"].get("ndcg@10") or 0.0),
                float(profiles[name]["metrics"].get("ndcg@50") or 0.0),
                float(profiles[name]["metrics"].get("recall@50") or 0.0),
            ),
        )
    return {
        "status": "PASSED" if not missing and len(passed) == len(profiles) else "INCOMPLETE_EVAL_ARTIFACTS",
        "benchmark": "MathlibQR",
        "mode": "standard",
        "metric_names": METRICS,
        "current_dep_only_default": {
            "artifact": str(DEFAULT_GRAPH),
            "metrics": {metric: baseline_metrics.get(metric) for metric in METRICS},
        },
        "profiles": profiles,
        "missing_profiles": missing,
        "best_profile_by_primary_tuple": best,
        "recommendation": {
            "recommended_profile": best,
            "recommended_by_rule": bool(
                best
                and (
                    profiles[best]["delta_vs_current_dep_only_default"].get("ndcg@10", -1.0) >= 0.005
                    and profiles[best]["delta_vs_current_dep_only_default"].get("recall@50", -1.0) >= -EPS
                )
            ),
            "rule": "Recommend a refined dependency profile only when it beats the current dep-only default on held-out/fair810 primary metrics without Recall@50 loss.",
        },
    }


def _cuvs_rank_from_item(item: dict[str, Any]) -> int | None:
    score = item.get("retriever_score")
    if isinstance(score, (int, float)) and float(score) > 0:
        return max(1, int(round(1.0 / float(score))))
    return None


def _candidate_pool_from_graph_record(record: dict[str, Any]) -> list[dict[str, Any]]:
    metadata = [dict(item) for item in record.get("candidate_metadata") or []]
    graph_sorted = sorted(
        [
            item
            for item in metadata
            if isinstance(item.get("graph_score"), (int, float)) and float(item.get("graph_score") or 0.0) > 0
        ],
        key=lambda item: (-float(item.get("graph_score") or 0.0), str(item.get("name") or "")),
    )
    graph_rank_by_name = {str(item.get("name")): rank for rank, item in enumerate(graph_sorted, 1)}
    rows = []
    for qwen_rank, item in enumerate(metadata, 1):
        name = item.get("name")
        if name is None:
            continue
        rows.append(
            {
                "name": str(name),
                "qwen_score": float(item.get("reranker_score", 0.0) or 0.0),
                "qwen_rank": int(item.get("rank") or qwen_rank),
                "cuvs_rank": _cuvs_rank_from_item(item),
                "dep_ppr_rank": graph_rank_by_name.get(str(name)),
                "graph_score": float(item.get("graph_score", 0.0) or 0.0),
                "source": str(item.get("source") or ""),
            }
        )
    return rows


def _record_from_ranked_pool(source: dict[str, Any], ranked: list[dict[str, Any]], *, mode: str) -> dict[str, Any]:
    top = ranked[:100]
    retrieved = [str(item["name"]) for item in top]
    metadata = [
        {
            "rank": rank,
            "name": str(item["name"]),
            "source": item.get("source"),
            "qwen_score": float(item.get("qwen_score", 0.0) or 0.0),
            "fusion_score": float(item.get("fusion_score", item.get("qwen_score", 0.0)) or 0.0),
            "dep_ppr_rank": item.get("dep_ppr_rank"),
            "cuvs_rank": item.get("cuvs_rank"),
        }
        for rank, item in enumerate(top, 1)
    ]
    return score_record(source, retrieved, mode=mode, metadata=metadata)


def _run_fusion_variant(records: list[dict[str, Any]], variant: dict[str, Any]) -> list[dict[str, Any]]:
    out = []
    for record in records:
        ranked = rank_dep_fusion_candidates(
            _candidate_pool_from_graph_record(record),
            variant=variant["variant"],
            lambda_ppr=float(variant.get("lambda_ppr", 0.0)),
            lambda_cuvs=float(variant.get("lambda_cuvs", 0.0)),
            epsilon=float(variant.get("epsilon", 0.0)),
            margin=float(variant.get("margin", 0.0)),
            final_top_k=100,
        )
        out.append(_record_from_ranked_pool(record, ranked, mode=variant["name"]))
    return out


def _recommendation_rule(delta: dict[str, float]) -> bool:
    return bool(
        (
            delta.get("ndcg@10", 0.0) >= 0.005
            and delta.get("recall@50", -1.0) >= -EPS
        )
        or (
            delta.get("ndcg@50", 0.0) >= 0.005
            and delta.get("ndcg@10", -1.0) >= -EPS
        )
        or (
            delta.get("recall@50", 0.0) >= 0.005
            and delta.get("ndcg@5", -1.0) >= -EPS
            and delta.get("ndcg@10", -1.0) >= -EPS
        )
    )


def build_dep_graph_rank_fusion_summary(
    *,
    graph_records: list[dict[str, Any]],
    seed: int = 20260626,
) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
    variants = [
        {"name": "QwenOnly_current_default", "variant": "qwen_only"},
        {"name": "PPRRankOnly_diagnostic", "variant": "ppr_rank_only"},
        {"name": "RRF_cuvs_ppr", "variant": "rrf"},
    ]
    variants.extend({"name": f"Qwen_plus_PPR_{value}", "variant": "qwen_plus_ppr", "lambda_ppr": value} for value in [0.01, 0.03, 0.05, 0.1, 0.2])
    for lambda_ppr in [0.01, 0.03, 0.05, 0.1]:
        for lambda_cuvs in [0.01, 0.03, 0.05]:
            variants.append(
                {
                    "name": f"Qwen_plus_PPR_{lambda_ppr}_cuVS_{lambda_cuvs}",
                    "variant": "qwen_plus_ppr_cuvs",
                    "lambda_ppr": lambda_ppr,
                    "lambda_cuvs": lambda_cuvs,
                }
            )
    variants.extend({"name": f"TieBreaker_PPR_eps_{value}", "variant": "tie_breaker", "epsilon": value} for value in [0.001, 0.003, 0.01, 0.03])
    variants.extend({"name": f"PromotionThreshold_margin_{value}", "variant": "promotion_threshold", "margin": value} for value in [0.01, 0.03, 0.05, 0.1])

    split = split_by_ground_truth_declaration(graph_records, seed=seed, dev_fraction=0.5)
    baseline_variant = variants[0]
    baseline_records = {
        "dev": _run_fusion_variant(split["dev"], baseline_variant),  # type: ignore[arg-type]
        "eval": _run_fusion_variant(split["eval"], baseline_variant),  # type: ignore[arg-type]
        "fair810": _run_fusion_variant(graph_records, baseline_variant),
    }
    baseline_metrics = {key: summarize_records(value) for key, value in baseline_records.items()}
    variant_rows = []
    records_by_variant = {baseline_variant["name"]: baseline_records["fair810"]}
    for variant in variants:
        dev_records = _run_fusion_variant(split["dev"], variant)  # type: ignore[arg-type]
        dev_metrics = summarize_records(dev_records)
        dev_delta = _delta(dev_metrics, baseline_metrics["dev"])
        variant_rows.append(
            {
                "name": variant["name"],
                "variant": variant["variant"],
                "params": {key: value for key, value in variant.items() if key not in {"name", "variant"}},
                "dev_metrics": dev_metrics,
                "dev_delta_vs_qwen_only": dev_delta,
                "recommended_on_dev_by_rule": _recommendation_rule(dev_delta),
            }
        )
    candidates = [row for row in variant_rows if row["recommended_on_dev_by_rule"]]
    selected_row = max(
        candidates or variant_rows,
        key=lambda row: (
            int(row["recommended_on_dev_by_rule"]),
            float(row["dev_delta_vs_qwen_only"].get("ndcg@10", 0.0)),
            float(row["dev_delta_vs_qwen_only"].get("ndcg@50", 0.0)),
            float(row["dev_delta_vs_qwen_only"].get("recall@50", 0.0)),
        ),
    )
    selected_variant = next(variant for variant in variants if variant["name"] == selected_row["name"])
    selected_eval = _run_fusion_variant(split["eval"], selected_variant)  # type: ignore[arg-type]
    selected_full = _run_fusion_variant(graph_records, selected_variant)
    records_by_variant[selected_variant["name"]] = selected_full
    selected_eval_metrics = summarize_records(selected_eval)
    selected_full_metrics = summarize_records(selected_full)
    selected_eval_delta = _delta(selected_eval_metrics, baseline_metrics["eval"])
    selected_full_delta = _delta(selected_full_metrics, baseline_metrics["fair810"])
    return (
        {
            "status": "PASSED" if graph_records else "SKIPPED_NO_GRAPH_RECORDS",
            "benchmark": "MathlibQR",
            "mode": "standard",
            "diagnostic_scope": "cache_only_top100_rerank_pool",
            "metric_names": METRICS,
            "split": {
                "seed": seed,
                "dev_fraction": 0.5,
                "dev_declarations": len(split["dev_declarations"]),  # type: ignore[arg-type]
                "eval_declarations": len(split["eval_declarations"]),  # type: ignore[arg-type]
                "dev_queries": len(split["dev"]),  # type: ignore[arg-type]
                "eval_queries": len(split["eval"]),  # type: ignore[arg-type]
            },
            "baseline": {
                "name": baseline_variant["name"],
                "dev_metrics": baseline_metrics["dev"],
                "eval_metrics": baseline_metrics["eval"],
                "fair810_metrics": baseline_metrics["fair810"],
            },
            "variants": variant_rows,
            "selected": {
                "name": selected_variant["name"],
                "variant": selected_variant["variant"],
                "params": {key: value for key, value in selected_variant.items() if key not in {"name", "variant"}},
                "eval_metrics": selected_eval_metrics,
                "eval_delta_vs_qwen_only": selected_eval_delta,
                "fair810_metrics": selected_full_metrics,
                "fair810_delta_vs_qwen_only": selected_full_delta,
                "recommended_by_rule": _recommendation_rule(selected_eval_delta),
            },
            "recommendation_rule": (
                "Recommend dep graph-rank fusion only if selected eval variant improves nDCG@10 by at least +0.005 "
                "without Recall@50 loss, or nDCG@50 by at least +0.005 without nDCG@10 loss, or Recall@50 "
                "by at least +0.005 without nDCG@5/10 loss."
            ),
        },
        records_by_variant,
    )


def cmd_build_graphs(args: argparse.Namespace) -> int:
    summary = build_refined_graph_profiles(metadata_path=Path(args.metadata), output_root=Path(args.output_dir))
    print(Path(args.output_dir) / "graph_profile_summary.json")
    return 0 if summary["status"] == "PASSED" else 1


def cmd_candidate_budget(args: argparse.Namespace) -> int:
    source = read_json(Path(args.source_summary))
    summary = build_candidate_budget_fairness_summary(source)
    write_json(Path(args.output), summary)
    print(args.output)
    return 0 if summary["status"] == "PASSED" else 1


def cmd_bootstrap(args: argparse.Namespace) -> int:
    before = read_jsonl(Path(args.before_jsonl))
    after = read_jsonl(Path(args.after_jsonl))
    summary = build_bootstrap_summary(
        before_records=before,
        after_records=after,
        comparison_name=args.comparison_name,
        resamples=args.resamples,
        seed=args.seed,
    )
    write_json(Path(args.output), summary)
    print(args.output)
    return 0 if summary["status"] == "PASSED" else 1


def cmd_collect_eval(args: argparse.Namespace) -> int:
    profile_summary = read_json(Path(args.profile_summary))
    baseline_summary = read_json(Path(args.baseline_summary))
    summary = build_refinement_eval_summary_from_runs(
        profile_summary=profile_summary,
        runs_root=Path(args.runs_root),
        baseline_summary=baseline_summary,
    )
    write_json(Path(args.output), summary)
    top_path = Path(args.output).parent / "summary.json"
    top = read_json(top_path)
    top.update(
        {
            "status": summary["status"],
            "best_profile_by_primary_tuple": summary.get("best_profile_by_primary_tuple"),
            "refined_edge_recommended": summary.get("recommendation", {}).get("recommended_by_rule"),
            "artifacts": {
                **(top.get("artifacts") or {}),
                "graph_profile_summary": str(Path(args.profile_summary)),
                "fair810_summary": str(Path(args.output)),
            },
        }
    )
    write_json(top_path, top)
    print(args.output)
    return 0 if summary["status"] == "PASSED" else 1


def cmd_rank_fusion(args: argparse.Namespace) -> int:
    records = read_jsonl(Path(args.graph_jsonl))
    summary, records_by_variant = build_dep_graph_rank_fusion_summary(graph_records=records, seed=args.seed)
    output = Path(args.output)
    write_json(output, summary)
    selected_name = summary.get("selected", {}).get("name")
    if selected_name and selected_name in records_by_variant:
        write_jsonl(output.parent / "selected_per_query.jsonl", records_by_variant[selected_name])
    if "QwenOnly_current_default" in records_by_variant:
        write_jsonl(output.parent / "baseline_per_query.jsonl", records_by_variant["QwenOnly_current_default"])
    print(args.output)
    return 0 if summary["status"] == "PASSED" else 1


def cmd_conditional_followup(args: argparse.Namespace) -> int:
    import reproduce_dep_semantic_fusion as dep_sem

    b_records = dep_sem.read_jsonl(Path(args.b_records))
    c_records = dep_sem.read_jsonl(Path(args.c_records))
    d_records = dep_sem.read_jsonl(Path(args.d_records))
    e_records = dep_sem.read_jsonl(Path(args.e_records))
    _pool_rows, pools_by_id = dep_sem._build_pools_from_existing(b_records, c_records, d_records, e_records)
    split = dep_sem.split_by_ground_truth_declaration(b_records, seed=args.seed, dev_fraction=0.5)
    eval_sources = split["eval"]
    eval_summary = dep_sem.build_conditional_semantic_summary(eval_sources, pools_by_id)
    prior_full = read_json(Path(args.prior_full_summary))
    payload = {
        "status": "PASSED" if eval_summary.get("status") == "PASSED" else eval_summary.get("status", "FAILED"),
        "scope": "declaration_heldout_eval",
        "seed": args.seed,
        "split": {
            "dev_declarations": len(split["dev_declarations"]),
            "eval_declarations": len(split["eval_declarations"]),
            "dev_queries": len(split["dev"]),
            "eval_queries": len(split["eval"]),
        },
        "eval_summary": eval_summary,
        "prior_full_fair810_summary": prior_full,
        "interpretation": (
            "Optional semantic follow-up only. Even if a slice improves, semantic remains fallback/experimental "
            "unless it is integrated and beats dep-only under the main decision rule."
        ),
    }
    write_json(Path(args.output), payload)
    print(args.output)
    return 0 if payload["status"] == "PASSED" else 1


def cmd_run_offline(args: argparse.Namespace) -> int:
    output = Path(args.output_dir)
    graph_summary = build_refined_graph_profiles(metadata_path=Path(args.metadata), output_root=output)
    budget = build_candidate_budget_fairness_summary(read_json(Path(args.candidate_budget_source)))
    write_json(CANDIDATE_BUDGET_OUTPUT / "summary.json", budget)
    eval_summary = build_placeholder_refinement_eval(profile_summary=graph_summary, baseline_summary=budget)
    write_json(output / "fair810_summary.json", eval_summary)
    fusion_summary, fusion_records = build_dep_graph_rank_fusion_summary(
        graph_records=read_jsonl(Path(args.graph_rank_fusion_jsonl)),
        seed=args.seed,
    )
    write_json(RANK_FUSION_OUTPUT / "summary.json", fusion_summary)
    selected_name = fusion_summary.get("selected", {}).get("name")
    if selected_name and selected_name in fusion_records:
        write_jsonl(RANK_FUSION_OUTPUT / "selected_per_query.jsonl", fusion_records[selected_name])
    if "QwenOnly_current_default" in fusion_records:
        write_jsonl(RANK_FUSION_OUTPUT / "baseline_per_query.jsonl", fusion_records["QwenOnly_current_default"])
    bootstrap = build_bootstrap_summary(
        before_records=read_jsonl(Path(args.bootstrap_before_jsonl)),
        after_records=read_jsonl(Path(args.bootstrap_after_jsonl)),
        comparison_name="current_dep_only_default_minus_local_cuvs_L50",
        resamples=args.bootstrap_resamples,
        seed=args.seed,
    )
    write_json(BOOTSTRAP_OUTPUT / "summary.json", bootstrap)
    conditional = read_json(Path(args.conditional_semantic_source))
    write_json(
        CONDITIONAL_OUTPUT / "summary.json",
        {
            "status": "PASSED" if conditional else "SKIPPED_NO_SOURCE_ARTIFACT",
            "source_artifact": str(args.conditional_semantic_source),
            "interpretation": "Reused dep+semantic fusion conditional diagnostics; semantic remains optional/fallback only.",
            "best_condition": conditional.get("best_condition") or conditional.get("recommendation"),
            "source_summary": conditional,
        },
    )
    top = {
        "status": "NEEDS_RERANK_EVAL" if eval_summary["status"] != "PASSED" else "PASSED",
        "artifacts": {
            "graph_profile_summary": str(output / "graph_profile_summary.json"),
            "fair810_summary": str(output / "fair810_summary.json"),
            "candidate_budget_fairness": str(CANDIDATE_BUDGET_OUTPUT / "summary.json"),
            "dep_graph_rank_fusion": str(RANK_FUSION_OUTPUT / "summary.json"),
            "bootstrap": str(BOOTSTRAP_OUTPUT / "summary.json"),
            "conditional_semantic_followup": str(CONDITIONAL_OUTPUT / "summary.json"),
        },
    }
    write_json(output / "summary.json", top)
    print(output / "summary.json")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("build-graphs")
    p.add_argument("--metadata", default=str(DEFAULT_METADATA))
    p.add_argument("--output-dir", default=str(OUTPUT_DIR))
    p.set_defaults(func=cmd_build_graphs)

    p = sub.add_parser("candidate-budget")
    p.add_argument("--source-summary", default=str(DEFAULT_BUDGET_SUMMARY))
    p.add_argument("--output", default=str(CANDIDATE_BUDGET_OUTPUT / "summary.json"))
    p.set_defaults(func=cmd_candidate_budget)

    p = sub.add_parser("bootstrap")
    p.add_argument("--before-jsonl", default=str(DEFAULT_LOCAL_RECORDS))
    p.add_argument("--after-jsonl", default=str(DEFAULT_DEP_RECORDS))
    p.add_argument("--comparison-name", default="after_minus_before")
    p.add_argument("--output", default=str(BOOTSTRAP_OUTPUT / "summary.json"))
    p.add_argument("--resamples", type=int, default=10_000)
    p.add_argument("--seed", type=int, default=20260626)
    p.set_defaults(func=cmd_bootstrap)

    p = sub.add_parser("collect-eval")
    p.add_argument("--profile-summary", default=str(OUTPUT_DIR / "graph_profile_summary.json"))
    p.add_argument("--runs-root", default=str(OUTPUT_DIR / "runs"))
    p.add_argument("--baseline-summary", default=str(CANDIDATE_BUDGET_OUTPUT / "summary.json"))
    p.add_argument("--output", default=str(OUTPUT_DIR / "fair810_summary.json"))
    p.set_defaults(func=cmd_collect_eval)

    p = sub.add_parser("rank-fusion")
    p.add_argument("--graph-jsonl", default=str(DEFAULT_DEP_RECORDS))
    p.add_argument("--output", default=str(RANK_FUSION_OUTPUT / "summary.json"))
    p.add_argument("--seed", type=int, default=20260626)
    p.set_defaults(func=cmd_rank_fusion)

    p = sub.add_parser("conditional-followup")
    p.add_argument("--b-records", default=str(DEFAULT_B_RECORDS))
    p.add_argument("--c-records", default=str(DEFAULT_C_RECORDS))
    p.add_argument("--d-records", default=str(DEFAULT_D_RECORDS))
    p.add_argument("--e-records", default=str(DEFAULT_E_RECORDS))
    p.add_argument("--prior-full-summary", default=str(DEFAULT_CONDITIONAL_SEMANTIC))
    p.add_argument("--output", default=str(CONDITIONAL_OUTPUT / "summary.json"))
    p.add_argument("--seed", type=int, default=20260626)
    p.set_defaults(func=cmd_conditional_followup)

    p = sub.add_parser("run-offline")
    p.add_argument("--metadata", default=str(DEFAULT_METADATA))
    p.add_argument("--output-dir", default=str(OUTPUT_DIR))
    p.add_argument("--candidate-budget-source", default=str(DEFAULT_BUDGET_SUMMARY))
    p.add_argument("--bootstrap-before-jsonl", default=str(DEFAULT_LOCAL_RECORDS))
    p.add_argument("--bootstrap-after-jsonl", default=str(DEFAULT_DEP_RECORDS))
    p.add_argument("--graph-rank-fusion-jsonl", default=str(DEFAULT_DEP_RECORDS))
    p.add_argument("--conditional-semantic-source", default=str(DEFAULT_CONDITIONAL_SEMANTIC))
    p.add_argument("--bootstrap-resamples", type=int, default=10_000)
    p.add_argument("--seed", type=int, default=20260626)
    p.set_defaults(func=cmd_run_offline)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
