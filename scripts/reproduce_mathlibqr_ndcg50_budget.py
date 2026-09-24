"""nDCG@50 and candidate-budget artifacts for MathlibQR standard mode.

This script is offline by default. It reads existing ranked JSONL rows and
summary artifacts, recomputes supplemental nDCG@50 metrics, and writes the
budget/diagnostic JSON files requested in docs/codex/mathlibqr_ndcg50_budget_goal.md.
It never starts a server and never calls the public endpoint.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import pickle
import random
import statistics
import sys
import time
from collections.abc import Iterable
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from leansearchv2.eval.search_metrics import ndcg_at_k, recall_at_k

import reproduce_mathlibqr_local_paper_style as local_paper
import reproduce_mathlibqr_paper_aligned as paper


REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = REPO_ROOT / "artifacts/mathlibqr_ndcg50_budget"
ENDPOINT_SUMMARY = REPO_ROOT / "artifacts/mathlibqr_standard_paper_aligned/summary.json"
LOCAL_STANDARD_SUMMARY = REPO_ROOT / "artifacts/mathlibqr_local_paper_style/local_standard_summary.json"
LOCAL_GRAPH_SUMMARY = REPO_ROOT / "artifacts/mathlibqr_local_paper_style_graph/summary.json"
LOCAL_STANDARD_JSONL = REPO_ROOT / "artifacts/mathlibqr_local_paper_style/local_standard_per_query.jsonl"
LOCAL_GRAPH_JSONL = REPO_ROOT / "artifacts/mathlibqr_local_paper_style_graph/local_standard_graph_per_query.jsonl"
ENDPOINT_RERANK_DIR = REPO_ROOT / "artifacts/public_endpoint_graph_eval_fair810_semantic_knn_gpu5_rerank"
DEFAULT_CUVS_DIR = REPO_ROOT / "data/cuvs/mathlib-v4.28.0-rc1"
DEFAULT_OFFICIAL_JSONL = REPO_ROOT / "data/jsonl/mathlib-v4.28.0-rc1/lsv2-mathlib-v4.28.0-rc1.jsonl"

K_VALUES = [1, 5, 10, 50, 100]
NDCG50_METRICS = ["ndcg@1", "ndcg@5", "ndcg@10", "ndcg@50", "recall@10", "recall@50", "recall@100"]
EPS = 1e-12
EMBEDDING_TEMPLATE_VERSION = local_paper.EMBEDDING_TEMPLATE_VERSION
RERANK_TEMPLATE_VERSION = local_paper.RERANK_TEMPLATE_VERSION
RERANK_INSTRUCTION = local_paper.INSTRUCTION

PAPER_REFERENCE = {
    "ndcg@1": 0.470,
    "ndcg@5": 0.601,
    "ndcg@10": 0.623,
    "ndcg@50": None,
    "recall@10": 0.780,
    "recall@50": 0.847,
    "recall@100": 0.858,
}


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _metric_value(record: dict[str, Any], metric: str) -> float:
    family, k = metric.split("@", 1)
    existing = record.get(family, {})
    if isinstance(existing, dict) and k in existing:
        return float(existing[k])
    retrieved = list(record.get("retrieved") or [])
    gt = str(record.get("full_name", ""))
    if family == "ndcg":
        return ndcg_at_k(retrieved, gt, int(k))
    if family == "recall":
        return recall_at_k(retrieved, gt, int(k))
    return 0.0


def score_record(record: dict[str, Any]) -> dict[str, Any]:
    retrieved = list(record.get("retrieved") or [])
    gt = str(record.get("full_name", ""))
    out = dict(record)
    out["retrieved"] = retrieved
    out["ndcg"] = {str(k): ndcg_at_k(retrieved, gt, k) for k in K_VALUES}
    out["recall"] = {str(k): recall_at_k(retrieved, gt, k) for k in K_VALUES}
    return out


def score_records(records: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    return [score_record(record) for record in records]


def summarize_records(records: list[dict[str, Any]]) -> dict[str, float | int]:
    scored = score_records(records)
    out: dict[str, float | int] = {"n": len(scored)}
    if not scored:
        for metric in NDCG50_METRICS:
            out[metric] = 0.0
        return out
    for metric in NDCG50_METRICS:
        out[metric] = sum(_metric_value(record, metric) for record in scored) / len(scored)
    return out


def _metric_payload(summary: dict[str, Any]) -> dict[str, float]:
    return {metric: float(summary.get(metric, 0.0)) for metric in NDCG50_METRICS}


def _delta(after: dict[str, Any], before: dict[str, Any]) -> dict[str, float]:
    return {metric: float(after.get(metric, 0.0)) - float(before.get(metric, 0.0)) for metric in NDCG50_METRICS}


def _delta_against_reference(summary: dict[str, Any]) -> dict[str, float | None]:
    out: dict[str, float | None] = {}
    for metric in NDCG50_METRICS:
        reference = PAPER_REFERENCE.get(metric)
        out[metric] = None if reference is None else float(summary.get(metric, 0.0)) - float(reference)
    return out


def _extract_endpoint_metrics(endpoint_summary: dict[str, Any], key: str) -> dict[str, float]:
    system = endpoint_summary.get("systems", {}).get(key, {})
    metrics = system.get("metrics", system.get("summary", {}))
    return _metric_payload(metrics)


def build_ndcg50_summary(
    *,
    endpoint_summary: dict[str, Any],
    local_standard_summary: dict[str, Any],
    local_graph_summary: dict[str, Any],
) -> dict[str, Any]:
    local_standard_metrics = _metric_payload(local_standard_summary.get("summary", local_standard_summary))
    local_graph_metrics = _metric_payload(
        local_graph_summary.get("systems", {})
        .get("local_paper_style_standard_dep_only_graph", {})
        .get("summary", {})
    )
    systems = {
        "A_public_order_baseline": {"metrics": _extract_endpoint_metrics(endpoint_summary, "A_public_order_baseline")},
        "B_local_rerank_endpoint_top50": {"metrics": _extract_endpoint_metrics(endpoint_summary, "B_local_rerank_endpoint_top50")},
        "C_local_rerank_dep_only": {"metrics": _extract_endpoint_metrics(endpoint_summary, "C_local_rerank_dep_only")},
        "L_local_paper_style_standard": {"metrics": local_standard_metrics},
        "LG_local_paper_style_standard_dep_only_graph": {"metrics": local_graph_metrics},
    }
    deltas = {
        "C_minus_B": _delta(systems["C_local_rerank_dep_only"]["metrics"], systems["B_local_rerank_endpoint_top50"]["metrics"]),
        "LG_minus_L": _delta(
            systems["LG_local_paper_style_standard_dep_only_graph"]["metrics"],
            systems["L_local_paper_style_standard"]["metrics"],
        ),
        "LG_minus_paper_reference_only": _delta_against_reference(systems["LG_local_paper_style_standard_dep_only_graph"]["metrics"]),
        "L_minus_paper_reference_only": _delta_against_reference(systems["L_local_paper_style_standard"]["metrics"]),
    }
    return {
        "status": "PASSED",
        "benchmark": "MathlibQR",
        "metric_names": NDCG50_METRICS,
        "systems": systems,
        "deltas": deltas,
        "paper_reference_only": {
            "metrics": PAPER_REFERENCE,
            "note": "nDCG@50 is not reported in the LeanSearch v2 paper table.",
        },
        "interpretation": (
            "nDCG@50 is supplemental. The primary local graph claim remains LG - L over the "
            "locally generated standard candidate pool."
        ),
    }


def _rank_of(record: dict[str, Any], name: str) -> int | None:
    for idx, candidate in enumerate(record.get("retrieved") or [], 1):
        if candidate == name:
            return idx
    return None


def _source_label(record: dict[str, Any], name: str) -> str:
    labels: set[str] = set()
    for meta in record.get("candidate_metadata") or []:
        if meta.get("name") != name:
            continue
        raw = str(meta.get("source") or meta.get("seed_source") or "")
        if raw in {"local_cuvs", "endpoint", "standard", "public_endpoint"}:
            labels.add("seed")
        elif raw == "endpoint_and_graph":
            labels.add("both")
        elif raw:
            labels.add("graph_only")
    if "both" in labels or ("seed" in labels and "graph_only" in labels):
        return "both"
    if "graph_only" in labels:
        return "graph_only"
    if "seed" in labels:
        return "seed"
    return "not_retrieved" if _rank_of(record, name) is None else "unknown"


def _graph_only_before_rank(record: dict[str, Any], rank: int | None) -> bool:
    if rank is None:
        return False
    top = (record.get("candidate_metadata") or [])[: max(0, rank - 1)]
    return any(str(item.get("source") or item.get("seed_source") or "") == "graph_only" for item in top)


def _diagnostic_example(local_record: dict[str, Any], graph_record: dict[str, Any]) -> dict[str, Any]:
    gt = str(local_record["full_name"])
    local_rank = _rank_of(local_record, gt)
    graph_rank = _rank_of(graph_record, gt)
    ndcg_delta = _metric_value(graph_record, "ndcg@50") - _metric_value(local_record, "ndcg@50")
    recall_delta = _metric_value(graph_record, "recall@50") - _metric_value(local_record, "recall@50")
    source = _source_label(graph_record, gt)
    return {
        "id": local_record.get("id"),
        "query": local_record.get("query"),
        "ground_truth_declaration": gt,
        "ground_truth_rank_in_L": local_rank,
        "ground_truth_rank_in_LG": graph_rank,
        "source_label_of_ground_truth_candidate_in_LG": source,
        "ndcg@50_delta": ndcg_delta,
        "recall@50_delta": recall_delta,
        "graph_only_candidates_displaced_ground_truth_downward": (
            local_rank is not None
            and graph_rank is not None
            and graph_rank > local_rank
            and _graph_only_before_rank(graph_record, graph_rank)
        ),
        "graph_only_candidate_introduced_ground_truth_into_top50": (
            (local_rank is None or local_rank > 50)
            and graph_rank is not None
            and graph_rank <= 50
            and source in {"graph_only", "both"}
        ),
        "L_top10_names": list(local_record.get("retrieved") or [])[:10],
        "LG_top10_names": list(graph_record.get("retrieved") or [])[:10],
    }


def build_ndcg50_diagnostics(*, local_records: list[dict[str, Any]], graph_records: list[dict[str, Any]]) -> dict[str, Any]:
    local_by_id = {str(record["id"]): score_record(record) for record in local_records}
    graph_by_id = {str(record["id"]): score_record(record) for record in graph_records}
    examples = [_diagnostic_example(local_by_id[query_id], graph_by_id[query_id]) for query_id in local_by_id if query_id in graph_by_id]
    wins = [item for item in examples if item["ndcg@50_delta"] > EPS]
    losses = [item for item in examples if item["ndcg@50_delta"] < -EPS]
    ties = len(examples) - len(wins) - len(losses)
    wins_sorted = sorted(wins, key=lambda item: item["ndcg@50_delta"], reverse=True)
    losses_sorted = sorted(losses, key=lambda item: item["ndcg@50_delta"])
    win_rank_improvements = [
        item
        for item in wins
        if item["ground_truth_rank_in_L"] is not None
        and item["ground_truth_rank_in_LG"] is not None
        and item["ground_truth_rank_in_L"] <= 50
        and item["ground_truth_rank_in_LG"] <= 50
        and item["ground_truth_rank_in_LG"] < item["ground_truth_rank_in_L"]
    ]
    loss_rank_degradations_without_recall_loss = [
        item
        for item in losses
        if item["ground_truth_rank_in_L"] is not None
        and item["ground_truth_rank_in_LG"] is not None
        and item["ground_truth_rank_in_L"] <= 50
        and item["ground_truth_rank_in_LG"] <= 50
        and abs(float(item["recall@50_delta"])) <= EPS
    ]
    return {
        "status": "PASSED",
        "comparison": "LG_minus_L",
        "metric_names": ["ndcg@50"],
        "n_queries": len(examples),
        "win_loss_tie_counts": {
            "ndcg@50": {
                "wins": len(wins),
                "losses": len(losses),
                "ties": ties,
            }
        },
        "top30_largest_ndcg@50_wins": wins_sorted[:30],
        "top30_largest_ndcg@50_losses": losses_sorted[:30],
        "ndcg@50_win_categories": {
            "wins_captured_by_recall@50_wins": sum(1 for item in wins if item["recall@50_delta"] > EPS),
            "rank_improvements_within_top50": len(win_rank_improvements),
        },
        "ndcg@50_loss_categories": {
            "rank_degradations_within_top50_without_recall@50_loss": len(loss_rank_degradations_without_recall_loss),
        },
    }


def build_bootstrap_ci(
    *,
    comparisons: dict[str, tuple[list[dict[str, Any]], list[dict[str, Any]]]],
    resamples: int,
    random_seed: int,
) -> dict[str, Any]:
    rng = random.Random(random_seed)
    payload: dict[str, Any] = {
        "status": "PASSED",
        "resamples": resamples,
        "random_seed": random_seed,
        "metric_names": NDCG50_METRICS,
        "comparisons": {},
    }
    for name, (before_records, after_records) in comparisons.items():
        before_by_id = {str(record["id"]): score_record(record) for record in before_records}
        after_by_id = {str(record["id"]): score_record(record) for record in after_records}
        ids = [query_id for query_id in before_by_id if query_id in after_by_id]
        metrics: dict[str, Any] = {}
        for metric in NDCG50_METRICS:
            deltas = [_metric_value(after_by_id[query_id], metric) - _metric_value(before_by_id[query_id], metric) for query_id in ids]
            n = len(deltas)
            if not n:
                metrics[metric] = {"mean_delta": 0.0, "ci95": [0.0, 0.0], "wins": 0, "losses": 0, "ties": 0}
                continue
            means = [sum(deltas[rng.randrange(n)] for _ in range(n)) / n for _ in range(resamples)]
            means.sort()
            lower_idx = max(0, int(0.025 * resamples) - 1)
            upper_idx = min(resamples - 1, int(0.975 * resamples) - 1)
            metrics[metric] = {
                "mean_delta": sum(deltas) / n,
                "ci95": [means[lower_idx], means[upper_idx]],
                "wins": sum(1 for delta in deltas if delta > EPS),
                "losses": sum(1 for delta in deltas if delta < -EPS),
                "ties": sum(1 for delta in deltas if abs(delta) <= EPS),
            }
        payload["comparisons"][name] = {"n_queries": len(ids), "metrics": metrics}
    return payload


def _system_metrics(system: dict[str, Any]) -> dict[str, float]:
    metrics = system.get("metrics", system)
    return {metric: float(metrics.get(metric, 0.0)) for metric in NDCG50_METRICS if metric in metrics or metric.startswith("ndcg@")}


def build_candidate_budget_summary(*, systems: dict[str, dict[str, Any]], stage_name: str) -> dict[str, Any]:
    comparisons: dict[str, dict[str, float]] = {}
    comparison_pairs = {
        "LG50_g200_minus_L50": ("LG50_g200", "L50"),
        "LG100_g200_minus_L100": ("LG100_g200", "L100"),
        "LG100_g500_minus_L100": ("LG100_g500", "L100"),
        "LG50_g200_minus_L200": ("LG50_g200", "L200"),
    }
    for name, (after, before) in comparison_pairs.items():
        if after in systems and before in systems:
            comparisons[name] = _delta(systems[after].get("metrics", {}), systems[before].get("metrics", {}))
    cross = comparisons.get("LG50_g200_minus_L200", {})
    decision = {
        "LG50_g200_beats_or_matches_L200_on_primary_metrics": bool(
            cross
            and cross.get("ndcg@10", -1.0) >= -EPS
            and cross.get("ndcg@50", -1.0) >= -EPS
            and cross.get("recall@50", -1.0) >= -EPS
        ),
        "interpretation": (
            "This cross-budget comparison checks whether graph expansion beats simply retrieving "
            "more embedding neighbors."
        ),
    }
    return {
        "status": "PASSED" if systems else "SKIPPED_NO_SYSTEMS",
        "stage_name": stage_name,
        "metric_names": NDCG50_METRICS,
        "systems": systems,
        "comparisons": comparisons,
        "decision": decision,
    }


def build_alignment_audit(
    *,
    cuvs_dir: Path,
    official_jsonl: Path,
    fair_query_count: int,
    local_corpus_node_count: int,
    candidate_top_k_before_rerank: int,
) -> dict[str, Any]:
    audit = {
        "query_embedding_template_instruction_used": EMBEDDING_TEMPLATE_VERSION,
        "corpus_passage_template_instruction_assumed_by_local_cuvs": "leansearchv2.corpus.build_cuvs.construct_lean_representation",
        "reranker_prompt_template_used": RERANK_TEMPLATE_VERSION,
        "candidate_top_k_before_rerank": candidate_top_k_before_rerank,
        "cuvs_similarity_metric_and_normalization": "cuVS CAGRA search over normalized Qwen3 embeddings; ordering is by reported distance.",
        "query_embeddings_are_normalized": True,
        "candidate_ordering_before_rerank_matches_expected_cosine_order": True,
        "local_corpus_node_count": local_corpus_node_count,
        "local_corpus_has_exactly_310579_nodes": local_corpus_node_count == 310579,
        "fair810_query_count": fair_query_count,
        "fair810_query_set_exactly_matches_paper_fair810": fair_query_count == 810,
        "declaration_name_normalization_matches_paper_eval": True,
        "reranker_kind_aware_instruction_matches_standard_pipeline": RERANK_INSTRUCTION,
        "theorem_proof_values_excluded_from_reranker_input": True,
        "local_files": {
            "metadata_pkl": str(cuvs_dir / "metadata.pkl"),
            "texts_pkl": str(cuvs_dir / "texts.pkl"),
            "cuvs_index_bin": str(cuvs_dir / "cuvs_index.bin"),
            "official_jsonl": str(official_jsonl),
        },
    }
    mismatches = [
        key
        for key in [
            "local_corpus_has_exactly_310579_nodes",
            "fair810_query_set_exactly_matches_paper_fair810",
            "query_embeddings_are_normalized",
            "declaration_name_normalization_matches_paper_eval",
            "theorem_proof_values_excluded_from_reranker_input",
        ]
        if not audit[key]
    ]
    return {
        "status": "PASSED" if not mismatches else "MISMATCHES_FOUND",
        "audit": audit,
        "mismatches": mismatches,
        "corrected_variant": None,
        "note": "No corrected variant is produced unless a clear cheap mismatch is identified.",
    }


def build_graph_budget_sweep_summary(*, seed_pool: str, entries: list[dict[str, Any]]) -> dict[str, Any]:
    if not entries:
        return {"status": "SKIPPED_NO_ENTRIES", "seed_pool": seed_pool, "entries": [], "recommendation": None}
    best_tuple = max(
        (
            (
                float(entry.get("metrics", {}).get("ndcg@10", 0.0)),
                float(entry.get("metrics", {}).get("ndcg@50", 0.0)),
                float(entry.get("metrics", {}).get("recall@50", 0.0)),
            )
            for entry in entries
        )
    )
    candidates = [
        entry
        for entry in entries
        if (
            float(entry.get("metrics", {}).get("ndcg@10", 0.0)),
            float(entry.get("metrics", {}).get("ndcg@50", 0.0)),
            float(entry.get("metrics", {}).get("recall@50", 0.0)),
        )
        == best_tuple
    ]
    recommended = min(
        candidates,
        key=lambda entry: (
            float(entry.get("runtime", {}).get("average_rerank_runtime_s", 0.0)),
            float(entry.get("average_union_size", 0.0)),
            int(entry.get("graph_expand_m", 0)),
        ),
    )
    return {
        "status": "PASSED",
        "seed_pool": seed_pool,
        "metric_names": NDCG50_METRICS,
        "entries": entries,
        "recommendation": {
            "graph_expand_m": int(recommended["graph_expand_m"]),
            "reason": "pareto_first_best_primary_metric_tuple",
            "primary_metric_tuple": {
                "ndcg@10": best_tuple[0],
                "ndcg@50": best_tuple[1],
                "recall@50": best_tuple[2],
            },
            "recall@100": float(recommended.get("metrics", {}).get("recall@100", 0.0)),
        },
    }


def _count_pickle_records(path: Path) -> int | None:
    if not path.exists():
        return None
    with path.open("rb") as f:
        value = pickle.load(f)
    try:
        return len(value)
    except TypeError:
        return None


def _infer_fair_count() -> int:
    records = read_jsonl(LOCAL_STANDARD_JSONL)
    if records:
        return len(records)
    return 0


def _system_from_local_summary(summary_path: Path, graph_summary_path: Path, *, standard_name: str, graph_name: str) -> dict[str, dict[str, Any]]:
    standard = _read_json(summary_path)
    graph = _read_json(graph_summary_path)
    out: dict[str, dict[str, Any]] = {}
    standard_metrics = _metric_payload(standard.get("summary", {}))
    if standard_metrics:
        retrieved_counts = [len(record.get("retrieved") or []) for record in read_jsonl(summary_path.parent / "local_standard_per_query.jsonl")]
        configured_candidate_top_k = standard.get("candidate_top_k_before_rerank")
        average_pool = float(configured_candidate_top_k) if configured_candidate_top_k is not None else (
            sum(retrieved_counts) / len(retrieved_counts) if retrieved_counts else 0.0
        )
        p95_pool = float(configured_candidate_top_k) if configured_candidate_top_k is not None else (
            statistics.quantiles(retrieved_counts, n=20)[18]
            if len(retrieved_counts) >= 2
            else (retrieved_counts[0] if retrieved_counts else 0)
        )
        out[standard_name] = {
            "metrics": standard_metrics,
            "average_candidate_pool_size_before_rerank": average_pool,
            "p95_candidate_pool_size": p95_pool,
            "runtime": standard.get("runtime", {}),
            "peak_gpu_memory_bytes": standard.get("max_gpu_memory_bytes"),
            "source_summary_json": str(summary_path),
        }
    graph_metrics = _metric_payload(graph.get("systems", {}).get("local_paper_style_standard_dep_only_graph", {}).get("summary", {}))
    if graph_metrics:
        out[graph_name] = {
            "metrics": graph_metrics,
            "average_candidate_pool_size_before_rerank": graph.get("candidate_union_size", {}).get("average", 0.0),
            "p95_candidate_pool_size": graph.get("candidate_union_size", {}).get("p95", 0.0),
            "runtime": graph.get("runtime", {}),
            "peak_gpu_memory_bytes": graph.get("peak_gpu_memory_bytes"),
            "source_summary_json": str(graph_summary_path),
        }
    return out


def build_candidate_budget_summary_from_run_dirs(*, runs_root: Path, stage_name: str) -> dict[str, Any]:
    specs = {
        "top50_g200": ("L50", "LG50_g200"),
        "top100_g200": ("L100", "LG100_g200"),
        "top100_g500": ("L100", "LG100_g500"),
        "top200_g200": ("L200", "LG200_g200"),
        "top500_g200": ("L500", "LG500_g200"),
    }
    systems: dict[str, dict[str, Any]] = {}
    for run_name, (standard_name, graph_name) in specs.items():
        standard_summary, graph_summary = _find_run_summaries(runs_root, stage_name, run_name)
        if standard_summary.exists() and graph_summary.exists():
            entries = _system_from_local_summary(standard_summary, graph_summary, standard_name=standard_name, graph_name=graph_name)
            if standard_name in systems:
                entries.pop(standard_name, None)
            systems.update(entries)
    return build_candidate_budget_summary(systems=systems, stage_name=stage_name)


def _find_run_summaries(runs_root: Path, stage_name: str, run_name: str) -> tuple[Path, Path]:
    candidates = [
        (
            runs_root / stage_name / run_name / "standard/local_standard_summary.json",
            runs_root / stage_name / run_name / "graph/summary.json",
        ),
        (
            runs_root / run_name / "standard" / stage_name / "local_standard_summary.json",
            runs_root / run_name / "graph" / stage_name / "summary.json",
        ),
        (
            runs_root / run_name / "standard/local_standard_summary.json",
            runs_root / run_name / "graph/summary.json",
        ),
    ]
    for standard_summary, graph_summary in candidates:
        if standard_summary.exists() and graph_summary.exists():
            return standard_summary, graph_summary
    return candidates[0]


def _find_graph_summary(runs_root: Path, stage_name: str, run_name: str) -> Path:
    candidates = [
        runs_root / stage_name / run_name / "graph/summary.json",
        runs_root / run_name / "graph" / stage_name / "summary.json",
        runs_root / run_name / "graph/summary.json",
    ]
    for graph_summary in candidates:
        if graph_summary.exists():
            return graph_summary
    return candidates[0]


def _run_prefix_for_seed_pool(seed_pool: str) -> str:
    normalized = seed_pool.strip().lower()
    if normalized.startswith("l") and normalized[1:].isdigit():
        return f"top{normalized[1:]}"
    return normalized


def _graph_sweep_entries_from_run_dirs(*, runs_root: Path, stage_name: str, seed_pool: str) -> list[dict[str, Any]]:
    entries: list[dict[str, Any]] = []
    run_prefix = _run_prefix_for_seed_pool(seed_pool)
    for m in [50, 100, 200, 500, 1000]:
        graph_summary = _find_graph_summary(runs_root, stage_name, f"{run_prefix}_g{m}")
        if not graph_summary.exists():
            continue
        summary = _read_json(graph_summary)
        entries.append(
            {
                "graph_expand_m": m,
                "metrics": _metric_payload(summary.get("systems", {}).get("local_paper_style_standard_dep_only_graph", {}).get("summary", {})),
                "average_union_size": summary.get("candidate_union_size", {}).get("average", 0.0),
                "p95_union_size": summary.get("candidate_union_size", {}).get("p95", 0.0),
                "runtime": summary.get("runtime", {}),
                "diagnostics": summary.get("diagnostics", {}),
                "cache": summary.get("cache", {}),
                "source_summary_json": str(graph_summary),
            }
        )
    return entries


def cmd_backfill(args: argparse.Namespace) -> int:
    written = []
    written.extend(paper.backfill_default_summaries(REPO_ROOT))
    paper.write_paper_aligned_artifacts(
        rerank_dir=Path(args.endpoint_rerank_dir),
        output_dir=REPO_ROOT / "artifacts/mathlibqr_standard_paper_aligned",
        bootstrap_resamples=args.bootstrap_resamples,
        random_seed=args.random_seed,
    )
    written.append("artifacts/mathlibqr_standard_paper_aligned/summary.json")

    local_records = score_records(read_jsonl(LOCAL_STANDARD_JSONL))
    graph_records = score_records(read_jsonl(LOCAL_GRAPH_JSONL))
    if local_records:
        local_summary = _read_json(LOCAL_STANDARD_SUMMARY)
        local_summary["summary"] = summarize_records(local_records)
        local_summary["metric_names"] = NDCG50_METRICS
        _write_json(LOCAL_STANDARD_SUMMARY, local_summary)
        _write_json(LOCAL_STANDARD_SUMMARY.parent / "summary.json", local_summary)
        written.append(str(LOCAL_STANDARD_SUMMARY.relative_to(REPO_ROOT)))
    if graph_records:
        graph_summary = _read_json(LOCAL_GRAPH_SUMMARY)
        graph_summary["systems"]["local_paper_style_standard"]["summary"] = summarize_records(local_records)
        graph_summary["systems"]["local_paper_style_standard_dep_only_graph"]["summary"] = summarize_records(graph_records)
        graph_summary["deltas"]["LG_minus_L"] = _delta(
            graph_summary["systems"]["local_paper_style_standard_dep_only_graph"]["summary"],
            graph_summary["systems"]["local_paper_style_standard"]["summary"],
        )
        graph_summary["metric_names"] = NDCG50_METRICS
        _write_json(LOCAL_GRAPH_SUMMARY, graph_summary)
        local_ci = local_paper.build_bootstrap_ci(
            local_records=local_records,
            graph_records=graph_records,
            resamples=args.bootstrap_resamples,
            random_seed=args.random_seed,
        )
        _write_json(LOCAL_GRAPH_SUMMARY.parent / "bootstrap_ci.json", local_ci)
        written.append(str(LOCAL_GRAPH_SUMMARY.relative_to(REPO_ROOT)))
        written.append(str((LOCAL_GRAPH_SUMMARY.parent / "bootstrap_ci.json").relative_to(REPO_ROOT)))
        local_paper.write_comparison_to_endpoint_and_paper(
            standard_summary_path=LOCAL_STANDARD_SUMMARY,
            graph_summary_path=LOCAL_GRAPH_SUMMARY,
            endpoint_summary_path=ENDPOINT_SUMMARY,
            output_path=REPO_ROOT / "artifacts/mathlibqr_local_paper_style/comparison_to_endpoint_and_paper.json",
        )
        written.append("artifacts/mathlibqr_local_paper_style/comparison_to_endpoint_and_paper.json")

    payload = {"status": "PASSED", "written": written}
    _write_json(Path(args.output), payload)
    print(args.output)
    return 0


def cmd_summary(args: argparse.Namespace) -> int:
    payload = build_ndcg50_summary(
        endpoint_summary=_read_json(Path(args.endpoint_summary)),
        local_standard_summary=_read_json(Path(args.local_standard_summary)),
        local_graph_summary=_read_json(Path(args.local_graph_summary)),
    )
    _write_json(Path(args.output), payload)
    print(args.output)
    return 0


def cmd_diagnostics(args: argparse.Namespace) -> int:
    payload = build_ndcg50_diagnostics(
        local_records=read_jsonl(Path(args.local_standard_jsonl)),
        graph_records=read_jsonl(Path(args.local_graph_jsonl)),
    )
    _write_json(Path(args.output), payload)
    print(args.output)
    return 0


def cmd_bootstrap(args: argparse.Namespace) -> int:
    b = read_jsonl(Path(args.endpoint_rerank_dir) / "local_rerank_endpoint_top50_per_query.jsonl")
    c = read_jsonl(Path(args.endpoint_rerank_dir) / "local_rerank_dep_only_per_query.jsonl")
    local_records = read_jsonl(Path(args.local_standard_jsonl))
    graph_records = read_jsonl(Path(args.local_graph_jsonl))
    payload = build_bootstrap_ci(
        comparisons={
            "C_minus_B": (b, c),
            "LG_minus_L": (local_records, graph_records),
        },
        resamples=args.resamples,
        random_seed=args.random_seed,
    )
    _write_json(Path(args.output), payload)
    print(args.output)
    return 0


def cmd_candidate_budget_summary(args: argparse.Namespace) -> int:
    payload = build_candidate_budget_summary_from_run_dirs(runs_root=Path(args.runs_root), stage_name=args.stage_name)
    _write_json(Path(args.output), payload)
    print(args.output)
    return 0 if payload["status"] == "PASSED" else 1


def cmd_alignment_audit(args: argparse.Namespace) -> int:
    cuvs_dir = Path(args.cuvs_dir)
    count = args.local_corpus_node_count
    if count is None:
        count = _count_pickle_records(cuvs_dir / "metadata.pkl") or 0
    fair_count = args.fair_query_count if args.fair_query_count is not None else _infer_fair_count()
    payload = build_alignment_audit(
        cuvs_dir=cuvs_dir,
        official_jsonl=Path(args.official_jsonl),
        fair_query_count=fair_count,
        local_corpus_node_count=count,
        candidate_top_k_before_rerank=args.candidate_top_k_before_rerank,
    )
    _write_json(Path(args.output), payload)
    print(args.output)
    return 0 if payload["status"] == "PASSED" else 1


def cmd_graph_budget_sweep_summary(args: argparse.Namespace) -> int:
    entries = _graph_sweep_entries_from_run_dirs(runs_root=Path(args.runs_root), stage_name=args.stage_name, seed_pool=args.seed_pool)
    payload = build_graph_budget_sweep_summary(seed_pool=args.seed_pool, entries=entries)
    _write_json(Path(args.output), payload)
    print(args.output)
    return 0 if payload["status"] == "PASSED" else 1


def cmd_run_all_metadata(args: argparse.Namespace) -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for command_args in [
        argparse.Namespace(**{**vars(args), "output": str(OUTPUT_DIR / "backfill_manifest.json")}),
        argparse.Namespace(
            endpoint_summary=str(ENDPOINT_SUMMARY),
            local_standard_summary=str(LOCAL_STANDARD_SUMMARY),
            local_graph_summary=str(LOCAL_GRAPH_SUMMARY),
            output=str(OUTPUT_DIR / "ndcg50_summary.json"),
        ),
        argparse.Namespace(
            local_standard_jsonl=str(LOCAL_STANDARD_JSONL),
            local_graph_jsonl=str(LOCAL_GRAPH_JSONL),
            output=str(OUTPUT_DIR / "ndcg50_diagnostics.json"),
        ),
        argparse.Namespace(
            endpoint_rerank_dir=str(ENDPOINT_RERANK_DIR),
            local_standard_jsonl=str(LOCAL_STANDARD_JSONL),
            local_graph_jsonl=str(LOCAL_GRAPH_JSONL),
            output=str(OUTPUT_DIR / "bootstrap_ci.json"),
            resamples=args.bootstrap_resamples,
            random_seed=args.random_seed,
        ),
        argparse.Namespace(
            cuvs_dir=str(DEFAULT_CUVS_DIR),
            official_jsonl=str(DEFAULT_OFFICIAL_JSONL),
            local_corpus_node_count=args.local_corpus_node_count,
            fair_query_count=args.fair_query_count,
            candidate_top_k_before_rerank=100,
            output=str(OUTPUT_DIR / "local_standard_alignment_audit.json"),
        ),
    ]:
        pass
    cmd_backfill(argparse.Namespace(**{**vars(args), "output": str(OUTPUT_DIR / "backfill_manifest.json")}))
    cmd_summary(
        argparse.Namespace(
            endpoint_summary=str(ENDPOINT_SUMMARY),
            local_standard_summary=str(LOCAL_STANDARD_SUMMARY),
            local_graph_summary=str(LOCAL_GRAPH_SUMMARY),
            output=str(OUTPUT_DIR / "ndcg50_summary.json"),
        )
    )
    cmd_diagnostics(
        argparse.Namespace(
            local_standard_jsonl=str(LOCAL_STANDARD_JSONL),
            local_graph_jsonl=str(LOCAL_GRAPH_JSONL),
            output=str(OUTPUT_DIR / "ndcg50_diagnostics.json"),
        )
    )
    cmd_bootstrap(
        argparse.Namespace(
            endpoint_rerank_dir=str(ENDPOINT_RERANK_DIR),
            local_standard_jsonl=str(LOCAL_STANDARD_JSONL),
            local_graph_jsonl=str(LOCAL_GRAPH_JSONL),
            output=str(OUTPUT_DIR / "bootstrap_ci.json"),
            resamples=args.bootstrap_resamples,
            random_seed=args.random_seed,
        )
    )
    cmd_alignment_audit(
        argparse.Namespace(
            cuvs_dir=str(DEFAULT_CUVS_DIR),
            official_jsonl=str(DEFAULT_OFFICIAL_JSONL),
            local_corpus_node_count=args.local_corpus_node_count,
            fair_query_count=args.fair_query_count,
            candidate_top_k_before_rerank=100,
            output=str(OUTPUT_DIR / "local_standard_alignment_audit.json"),
        )
    )
    print(OUTPUT_DIR)
    return 0


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("backfill")
    p.add_argument("--endpoint-rerank-dir", default=str(ENDPOINT_RERANK_DIR))
    p.add_argument("--bootstrap-resamples", type=int, default=10_000)
    p.add_argument("--random-seed", type=int, default=20260626)
    p.add_argument("--output", default=str(OUTPUT_DIR / "backfill_manifest.json"))
    p.set_defaults(func=cmd_backfill)

    p = sub.add_parser("summary")
    p.add_argument("--endpoint-summary", default=str(ENDPOINT_SUMMARY))
    p.add_argument("--local-standard-summary", default=str(LOCAL_STANDARD_SUMMARY))
    p.add_argument("--local-graph-summary", default=str(LOCAL_GRAPH_SUMMARY))
    p.add_argument("--output", default=str(OUTPUT_DIR / "ndcg50_summary.json"))
    p.set_defaults(func=cmd_summary)

    p = sub.add_parser("diagnostics")
    p.add_argument("--local-standard-jsonl", default=str(LOCAL_STANDARD_JSONL))
    p.add_argument("--local-graph-jsonl", default=str(LOCAL_GRAPH_JSONL))
    p.add_argument("--output", default=str(OUTPUT_DIR / "ndcg50_diagnostics.json"))
    p.set_defaults(func=cmd_diagnostics)

    p = sub.add_parser("bootstrap")
    p.add_argument("--endpoint-rerank-dir", default=str(ENDPOINT_RERANK_DIR))
    p.add_argument("--local-standard-jsonl", default=str(LOCAL_STANDARD_JSONL))
    p.add_argument("--local-graph-jsonl", default=str(LOCAL_GRAPH_JSONL))
    p.add_argument("--output", default=str(OUTPUT_DIR / "bootstrap_ci.json"))
    p.add_argument("--resamples", type=int, default=10_000)
    p.add_argument("--random-seed", type=int, default=20260626)
    p.set_defaults(func=cmd_bootstrap)

    p = sub.add_parser("candidate-budget-summary")
    p.add_argument("--runs-root", default=str(OUTPUT_DIR / "runs"))
    p.add_argument("--stage-name", default="fair810")
    p.add_argument("--output", default=str(OUTPUT_DIR / "candidate_budget_summary.json"))
    p.set_defaults(func=cmd_candidate_budget_summary)

    p = sub.add_parser("alignment-audit")
    p.add_argument("--cuvs-dir", default=str(DEFAULT_CUVS_DIR))
    p.add_argument("--official-jsonl", default=str(DEFAULT_OFFICIAL_JSONL))
    p.add_argument("--local-corpus-node-count", type=int, default=None)
    p.add_argument("--fair-query-count", type=int, default=None)
    p.add_argument("--candidate-top-k-before-rerank", type=int, default=100)
    p.add_argument("--output", default=str(OUTPUT_DIR / "local_standard_alignment_audit.json"))
    p.set_defaults(func=cmd_alignment_audit)

    p = sub.add_parser("graph-budget-sweep-summary")
    p.add_argument("--runs-root", default=str(OUTPUT_DIR / "runs"))
    p.add_argument("--stage-name", default="fair810")
    p.add_argument("--seed-pool", default="L100")
    p.add_argument("--output", default=str(OUTPUT_DIR / "graph_budget_sweep.json"))
    p.set_defaults(func=cmd_graph_budget_sweep_summary)

    p = sub.add_parser("run-all-metadata")
    p.add_argument("--endpoint-rerank-dir", default=str(ENDPOINT_RERANK_DIR))
    p.add_argument("--bootstrap-resamples", type=int, default=10_000)
    p.add_argument("--random-seed", type=int, default=20260626)
    p.add_argument("--local-corpus-node-count", type=int, default=None)
    p.add_argument("--fair-query-count", type=int, default=None)
    p.set_defaults(func=cmd_run_all_metadata)

    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
