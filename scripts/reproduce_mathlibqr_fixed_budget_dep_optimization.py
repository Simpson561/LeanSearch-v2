"""Fixed-budget dep-graph optimization diagnostics for MathlibQR.

This script is intentionally cache-first. It does not start servers, call the
public endpoint, download models, rerun Jixia extraction, build semantic graphs,
or sweep graph_expand_m. The fixed candidate setting is:

- local cuVS seed top50
- dep-only Jixia graph artifact
- graph_expand_m=200
- final_top_k=100

The default command, ``run-existing``, writes an auditable artifact namespace
from existing fixed-budget per-query records and previously completed dep-edge
artifacts. Prompt variants that require fresh reranker scores are represented
as schema-complete blocked artifacts until explicitly run on approved GPUs.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from leansearchv2.eval.search_metrics import ndcg_at_k, recall_at_k


REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = REPO_ROOT / "artifacts/mathlibqr_fixed_budget_dep_optimization"

DEFAULT_GRAPH_ARTIFACT = REPO_ROOT / "artifacts/graph_standard_real/jixia_merged_graph_dep_only"
DEFAULT_FIXED_GRAPH_SUMMARY = REPO_ROOT / "artifacts/mathlibqr_ndcg50_budget/runs/top50_g200/graph/summary.json"
DEFAULT_FIXED_GRAPH_RECORDS = (
    REPO_ROOT / "artifacts/mathlibqr_ndcg50_budget/runs/top50_g200/graph/local_standard_graph_per_query.jsonl"
)
DEFAULT_FIXED_STANDARD_RECORDS = (
    REPO_ROOT / "artifacts/mathlibqr_ndcg50_budget/runs/top50_g200/standard/local_standard_per_query.jsonl"
)
DEFAULT_LOCAL_PAPER_GRAPH_SUMMARY = REPO_ROOT / "artifacts/mathlibqr_local_paper_style_graph/summary.json"
DEFAULT_LOCAL_PAPER_GRAPH_RECORDS = REPO_ROOT / "artifacts/mathlibqr_local_paper_style_graph/local_standard_graph_per_query.jsonl"
DEFAULT_LOCAL_RERANK_CACHE = REPO_ROOT / "artifacts/mathlibqr_local_paper_style_graph/reranker_scores_cache.jsonl"
DEFAULT_TEN_H_SUMMARY = REPO_ROOT / "artifacts/mathlibqr_10h_standard_optimization/summary.json"
DEFAULT_TEN_H_FEATURES = REPO_ROOT / "artifacts/mathlibqr_10h_standard_optimization/dep_rank_fusion/features_fair810.jsonl"
DEFAULT_PREVIOUS_FUSION = REPO_ROOT / "artifacts/dep_graph_rank_fusion/summary.json"
DEFAULT_PREVIOUS_BOOTSTRAP = REPO_ROOT / "artifacts/mathlibqr_10h_standard_optimization/bootstrap_best_variant.json"
DEFAULT_DEP_EDGE_FAIR = REPO_ROOT / "artifacts/dep_edge_refinement/fair810_summary.json"
DEFAULT_DEP_EDGE_STAGE_SOURCE = REPO_ROOT / "artifacts/mathlibqr_10h_standard_optimization/dep_edge_refinement/stage_50_summary.json"
DEFAULT_DEP_EDGE_PROFILE = REPO_ROOT / "artifacts/dep_edge_refinement/graph_profile_summary.json"
DEFAULT_CUVS_DIR = REPO_ROOT / "data/cuvs/mathlib-v4.28.0-rc1"
DEFAULT_OFFICIAL_JSONL = REPO_ROOT / "data/jsonl/mathlib-v4.28.0-rc1/lsv2-mathlib-v4.28.0-rc1.jsonl"

FIXED_SEED_TOP_K = 50
FIXED_GRAPH_EXPAND_M = 200
FIXED_FINAL_TOP_K = 100
SPLIT_SEED = 20260628
EPS = 1e-12
RRF_K = 60.0
K_VALUES = [1, 5, 10, 50, 100]
METRICS = ["ndcg@1", "ndcg@5", "ndcg@10", "ndcg@50", "recall@10", "recall@50", "recall@100"]


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")
            count += 1
    return count


def _metric_value(record: dict[str, Any], metric: str) -> float:
    family, k_text = metric.split("@", 1)
    existing = record.get(family)
    if isinstance(existing, dict) and k_text in existing:
        return float(existing[k_text])
    retrieved = [str(item) for item in record.get("retrieved") or []]
    ground_truth = str(record.get("full_name") or "")
    k = int(k_text)
    if family == "ndcg":
        return ndcg_at_k(retrieved, ground_truth, k)
    if family == "recall":
        return recall_at_k(retrieved, ground_truth, k)
    return 0.0


def summarize_records(records: list[dict[str, Any]]) -> dict[str, float | int]:
    summary: dict[str, float | int] = {"n": len(records)}
    for metric in METRICS:
        summary[metric] = sum(_metric_value(record, metric) for record in records) / len(records) if records else 0.0
    return summary


def delta(after: dict[str, Any], before: dict[str, Any]) -> dict[str, float]:
    return {metric: float(after.get(metric, 0.0) or 0.0) - float(before.get(metric, 0.0) or 0.0) for metric in METRICS}


def _summary_metrics(system: dict[str, Any]) -> dict[str, float]:
    payload = system.get("summary") if isinstance(system.get("summary"), dict) else system
    return {metric: float(payload.get(metric, 0.0) or 0.0) for metric in METRICS}


def _rank_discount(rank: Any) -> float:
    if not isinstance(rank, int) or rank <= 0:
        return 0.0
    return 1.0 / math.log2(rank + 2.0)


def _rank_from_inverse_score(score: Any) -> int | None:
    if isinstance(score, (int, float)) and float(score) > 0.0:
        return max(1, int(round(1.0 / float(score))))
    return None


def _source_label(item: dict[str, Any]) -> str:
    raw = str(item.get("source") or item.get("source_label") or item.get("seed_source") or "")
    has_seed = item.get("retriever_score") is not None or item.get("cuvs_rank") is not None
    has_graph = (
        item.get("dep_ppr_rank") is not None
        or item.get("ppr_rank") is not None
        or (isinstance(item.get("graph_score"), (int, float)) and float(item.get("graph_score") or 0.0) > 0.0)
    )
    if raw in {"seed_and_graph", "endpoint_and_graph", "local_cuvs_and_graph"} or (has_seed and has_graph):
        return "seed_and_graph"
    if raw == "graph_only" or (has_graph and not has_seed):
        return "graph_only"
    if raw in {"local_cuvs", "endpoint", "public_endpoint", "standard"} or has_seed:
        return "local_cuvs"
    return raw or "unknown"


def _source_flags(source: str) -> dict[str, bool]:
    return {
        "is_cuvs_seed": source in {"local_cuvs", "seed_and_graph"},
        "is_graph_only": source == "graph_only",
        "is_seed_and_graph": source == "seed_and_graph",
    }


def _zscore(value: float, mean: float, stdev: float) -> float:
    return (value - mean) / stdev if stdev > 0.0 else 0.0


def validate_fixed_budget_summary(summary: dict[str, Any]) -> dict[str, Any]:
    config = summary.get("config") or {}
    semantic_enabled = bool(
        config.get("semantic_knn")
        or config.get("semantic_graph_artifact")
        or config.get("semantic_expand_m")
        or config.get("use_semantic_knn")
    )
    checks = {
        "candidate_top_k_before_rerank": config.get("candidate_top_k_before_rerank") == FIXED_SEED_TOP_K,
        "graph_expand_m": config.get("graph_expand_m") == FIXED_GRAPH_EXPAND_M,
        "final_top_k": config.get("final_top_k") == FIXED_FINAL_TOP_K,
        "dep_only_graph_artifact": str(config.get("graph_artifact") or "").endswith("jixia_merged_graph_dep_only"),
        "semantic_knn_disabled": not semantic_enabled,
    }
    return {
        "status": "PASSED" if all(checks.values()) else "FAILED",
        "checks": checks,
        "local_cuvs_seed_top_k": config.get("candidate_top_k_before_rerank"),
        "graph_expand_m": config.get("graph_expand_m"),
        "final_top_k": config.get("final_top_k"),
        "graph_artifact": config.get("graph_artifact"),
        "semantic_knn_enabled": semantic_enabled,
        "candidate_union_size": summary.get("candidate_union_size") or {},
    }


def _required_artifact_audit(paths: dict[str, Path]) -> dict[str, Any]:
    entries = {
        name: {
            "path": str(path),
            "exists": path.exists(),
            "is_dir": path.is_dir(),
            "is_file": path.is_file(),
        }
        for name, path in sorted(paths.items())
    }
    return {
        "status": "PASSED" if all(entry["exists"] for entry in entries.values()) else "MISSING_REQUIRED_ARTIFACTS",
        "entries": entries,
    }


def feature_rows_from_fixed_graph_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for record in records:
        metadata = [dict(item) for item in record.get("candidate_metadata") or []]
        qwen_scores = [float(item.get("reranker_score", item.get("qwen_score", 0.0)) or 0.0) for item in metadata]
        qwen_mean = statistics.fmean(qwen_scores) if qwen_scores else 0.0
        qwen_stdev = statistics.pstdev(qwen_scores) if len(qwen_scores) > 1 else 0.0

        graph_items = [
            item
            for item in metadata
            if isinstance(item.get("graph_score"), (int, float)) and float(item.get("graph_score") or 0.0) > 0.0
        ]
        graph_items.sort(key=lambda item: (-float(item.get("graph_score") or 0.0), str(item.get("name") or "")))
        ppr_rank_by_name = {str(item.get("name")): rank for rank, item in enumerate(graph_items, 1)}
        ppr_scores = [float(item.get("graph_score") or 0.0) for item in metadata]
        ppr_mean = statistics.fmean(ppr_scores) if ppr_scores else 0.0
        ppr_stdev = statistics.pstdev(ppr_scores) if len(ppr_scores) > 1 else 0.0
        ppr_scores_sorted = sorted(ppr_scores)

        for fallback_rank, item in enumerate(metadata, 1):
            name = item.get("name")
            if name is None:
                continue
            qwen_score = float(item.get("reranker_score", item.get("qwen_score", 0.0)) or 0.0)
            ppr_score = float(item.get("graph_score", item.get("ppr_score", 0.0)) or 0.0)
            ppr_rank = item.get("dep_ppr_rank") or item.get("ppr_rank") or ppr_rank_by_name.get(str(name))
            if ppr_rank is not None:
                ppr_rank = int(ppr_rank)
            cuvs_rank = item.get("cuvs_rank") or _rank_from_inverse_score(item.get("retriever_score"))
            if cuvs_rank is not None:
                cuvs_rank = int(cuvs_rank)
            source = _source_label({**item, "ppr_rank": ppr_rank, "cuvs_rank": cuvs_rank})
            percentile = 0.0
            if ppr_scores_sorted:
                less_or_equal = sum(1 for score in ppr_scores_sorted if score <= ppr_score)
                percentile = less_or_equal / len(ppr_scores_sorted)
            row = {
                "id": record.get("id"),
                "query": record.get("query", ""),
                "full_name": record.get("full_name", ""),
                "candidate_name": str(name),
                "qwen_score": qwen_score,
                "qwen_rank": int(item.get("rank") or fallback_rank),
                "qwen_score_zscore_within_query": _zscore(qwen_score, qwen_mean, qwen_stdev),
                "cuvs_rank": cuvs_rank,
                "cuvs_rank_discount": _rank_discount(cuvs_rank),
                "ppr_rank": ppr_rank,
                "ppr_rank_discount": _rank_discount(ppr_rank),
                "ppr_score": ppr_score,
                "ppr_score_zscore_within_query": _zscore(ppr_score, ppr_mean, ppr_stdev),
                "ppr_score_percentile_within_query": percentile,
                "source": source,
                "candidate_in_degree": item.get("candidate_in_degree"),
                "candidate_out_degree": item.get("candidate_out_degree"),
                "degree_penalty": item.get("degree_penalty", item.get("candidate_degree_penalty")),
                "candidate_degree_penalty": item.get("candidate_degree_penalty", item.get("degree_penalty")),
                "declaration_kind": item.get("kind"),
                "query_style_label": record.get("query_type"),
                "difficulty_label": record.get("difficulty"),
            }
            row.update(_source_flags(source))
            rows.append(row)
    return rows


def _features_by_query(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row.get("id"))].append(dict(row))
    return grouped


def _candidate_name(item: dict[str, Any]) -> str:
    return str(item.get("candidate_name") or item.get("name") or "")


def _candidate_source(item: dict[str, Any]) -> str:
    return str(item.get("source") or _source_label(item))


def _candidate_qwen(item: dict[str, Any]) -> float:
    return float(item.get("qwen_score", item.get("reranker_score", 0.0)) or 0.0)


def _candidate_ppr_rank(item: dict[str, Any]) -> int | None:
    rank = item.get("ppr_rank", item.get("dep_ppr_rank"))
    return int(rank) if isinstance(rank, int) and rank > 0 else None


def rank_fixed_budget_candidates(
    candidates: list[dict[str, Any]],
    *,
    variant: str,
    ppr_lambda: float = 0.0,
    cuvs_lambda: float = 0.0,
    graph_only_penalty: float = 0.0,
    seed_and_graph_boost: float = 0.0,
    degree_penalty_lambda: float = 0.0,
    tiebreak_epsilon: float = 0.0,
    promotion_margin: float = 0.0,
    final_top_k: int | None = None,
) -> list[dict[str, Any]]:
    rows = [dict(item) for item in candidates]
    for position, item in enumerate(rows):
        source = _candidate_source(item)
        item["_position"] = position
        item["candidate_name"] = _candidate_name(item)
        item["source"] = source
        item["qwen_score"] = _candidate_qwen(item)
        item["ppr_rank_discount"] = float(item.get("ppr_rank_discount") or _rank_discount(_candidate_ppr_rank(item)))
        item["cuvs_rank_discount"] = float(item.get("cuvs_rank_discount") or _rank_discount(item.get("cuvs_rank")))
        item["ppr_score_zscore_within_query"] = float(item.get("ppr_score_zscore_within_query") or 0.0)
        item["degree_penalty"] = float(item.get("degree_penalty") or item.get("candidate_degree_penalty") or 0.0)
        item.update(_source_flags(source))

    if variant == "QwenOnly":
        for item in rows:
            item["fusion_score"] = item["qwen_score"]
        rows.sort(key=lambda item: (-float(item["fusion_score"]), item["_position"]))
    elif variant == "Qwen_plus_PPR_rank_discount":
        for item in rows:
            item["fusion_score"] = item["qwen_score"] + ppr_lambda * item["ppr_rank_discount"]
        rows.sort(key=lambda item: (-float(item["fusion_score"]), item["_position"]))
    elif variant == "Qwen_plus_PPR_zscore":
        for item in rows:
            item["fusion_score"] = item["qwen_score"] + ppr_lambda * item["ppr_score_zscore_within_query"]
        rows.sort(key=lambda item: (-float(item["fusion_score"]), item["_position"]))
    elif variant == "Qwen_plus_cuVS_rank_discount":
        for item in rows:
            item["fusion_score"] = item["qwen_score"] + cuvs_lambda * item["cuvs_rank_discount"]
        rows.sort(key=lambda item: (-float(item["fusion_score"]), item["_position"]))
    elif variant == "Qwen_plus_PPR_plus_cuVS_rank_discount":
        for item in rows:
            item["fusion_score"] = (
                item["qwen_score"]
                + ppr_lambda * item["ppr_rank_discount"]
                + cuvs_lambda * item["cuvs_rank_discount"]
            )
        rows.sort(key=lambda item: (-float(item["fusion_score"]), item["_position"]))
    elif variant == "Qwen_plus_PPR_with_graph_only_penalty":
        for item in rows:
            item["fusion_score"] = (
                item["qwen_score"]
                + ppr_lambda * item["ppr_rank_discount"]
                - (graph_only_penalty if item["source"] == "graph_only" else 0.0)
            )
        rows.sort(key=lambda item: (-float(item["fusion_score"]), item["_position"]))
    elif variant == "Qwen_plus_PPR_with_seed_and_graph_boost":
        for item in rows:
            item["fusion_score"] = (
                item["qwen_score"]
                + ppr_lambda * item["ppr_rank_discount"]
                + (seed_and_graph_boost if item["source"] == "seed_and_graph" else 0.0)
            )
        rows.sort(key=lambda item: (-float(item["fusion_score"]), item["_position"]))
    elif variant == "Qwen_plus_PPR_with_degree_penalty":
        for item in rows:
            item["fusion_score"] = (
                item["qwen_score"]
                + ppr_lambda * item["ppr_rank_discount"]
                - degree_penalty_lambda * item["degree_penalty"]
            )
        rows.sort(key=lambda item: (-float(item["fusion_score"]), item["_position"]))
    elif variant == "Qwen_tiebreak_by_PPR_rank":
        rows.sort(key=lambda item: (-float(item["qwen_score"]), item["_position"]))
        i = 0
        while i < len(rows):
            j = i + 1
            while j < len(rows) and abs(float(rows[i]["qwen_score"]) - float(rows[j]["qwen_score"])) <= tiebreak_epsilon:
                j += 1
            rows[i:j] = sorted(rows[i:j], key=lambda item: (_candidate_ppr_rank(item) or 10**12, item["_position"]))
            i = j
        for item in rows:
            item["fusion_score"] = item["qwen_score"]
    elif variant == "Qwen_graph_promotion_threshold":
        rows.sort(key=lambda item: (-float(item["qwen_score"]), item["_position"]))
        for idx, item in enumerate(list(rows)):
            if item["source"] != "graph_only":
                continue
            target_idx = max(0, min(idx, 9))
            displaced = rows[target_idx]
            if (
                target_idx < idx
                and float(displaced["qwen_score"]) - float(item["qwen_score"]) <= promotion_margin
                and (_candidate_ppr_rank(item) or 10**12) < (_candidate_ppr_rank(displaced) or 10**12)
            ):
                rows.pop(idx)
                rows.insert(target_idx, item)
                break
        for item in rows:
            item["fusion_score"] = item["qwen_score"]
    elif variant == "RRF_cuVS_PPR":
        for item in rows:
            score = 0.0
            for key in ("cuvs_rank", "ppr_rank"):
                rank = item.get(key)
                if isinstance(rank, int) and rank > 0:
                    score += 1.0 / (RRF_K + rank)
            item["fusion_score"] = score
        rows.sort(key=lambda item: (-float(item["fusion_score"]), -float(item["qwen_score"]), item["_position"]))
    else:
        raise ValueError(f"Unknown fixed-budget fusion variant: {variant}")

    for rank, item in enumerate(rows, 1):
        item["fusion_rank"] = rank
        item.pop("_position", None)
    return rows[:final_top_k] if final_top_k is not None else rows


def _score_ranked_record(source_record: dict[str, Any], ranked: list[dict[str, Any]], *, mode: str) -> dict[str, Any]:
    top = ranked[:FIXED_FINAL_TOP_K]
    retrieved = [_candidate_name(item) for item in top]
    metadata = []
    for rank, item in enumerate(top, 1):
        metadata.append(
            {
                "rank": rank,
                "name": _candidate_name(item),
                "source": _candidate_source(item),
                "qwen_score": float(item.get("qwen_score", 0.0) or 0.0),
                "fusion_score": float(item.get("fusion_score", item.get("qwen_score", 0.0)) or 0.0),
                "ppr_rank": item.get("ppr_rank"),
                "cuvs_rank": item.get("cuvs_rank"),
                "declaration_kind": item.get("declaration_kind"),
            }
        )
    ground_truth = str(source_record.get("full_name") or "")
    return {
        "id": source_record.get("id"),
        "query": source_record.get("query", ""),
        "full_name": ground_truth,
        "kind": source_record.get("kind", ""),
        "difficulty": source_record.get("difficulty", ""),
        "query_type": source_record.get("query_type", ""),
        "mode": mode,
        "retrieved": retrieved,
        "candidate_metadata": metadata,
        "ndcg": {str(k): ndcg_at_k(retrieved, ground_truth, k) for k in K_VALUES},
        "recall": {str(k): recall_at_k(retrieved, ground_truth, k) for k in K_VALUES},
    }


def split_by_ground_truth_declaration(
    rows: list[dict[str, Any]],
    *,
    seed: int,
    dev_fraction: float,
) -> dict[str, Any]:
    declarations = sorted({str(row.get("full_name") or "") for row in rows})
    rng = random.Random(seed)
    rng.shuffle(declarations)
    if not declarations:
        dev_declarations: set[str] = set()
    elif dev_fraction >= 1.0:
        dev_declarations = set(declarations)
    elif len(declarations) == 1:
        dev_declarations = set(declarations)
    else:
        split_at = max(1, min(len(declarations) - 1, round(len(declarations) * dev_fraction)))
        dev_declarations = set(declarations[:split_at])
    eval_declarations = set(declarations) - dev_declarations
    return {
        "seed": seed,
        "dev_fraction": dev_fraction,
        "dev": [row for row in rows if str(row.get("full_name") or "") in dev_declarations],
        "eval": [row for row in rows if str(row.get("full_name") or "") in eval_declarations],
        "dev_declarations": sorted(dev_declarations),
        "eval_declarations": sorted(eval_declarations),
    }


def _passes_decision_rule(metric_delta: dict[str, float]) -> bool:
    return bool(
        (
            metric_delta.get("ndcg@10", 0.0) >= 0.005
            and metric_delta.get("recall@50", -1.0) >= -EPS
        )
        or (
            metric_delta.get("ndcg@50", 0.0) >= 0.005
            and metric_delta.get("ndcg@10", -1.0) >= -EPS
        )
        or (
            metric_delta.get("recall@50", 0.0) >= 0.005
            and metric_delta.get("ndcg@5", -1.0) >= -EPS
            and metric_delta.get("ndcg@10", -1.0) >= -EPS
        )
    )


def _fusion_grid() -> list[dict[str, Any]]:
    variants: list[dict[str, Any]] = [{"name": "QwenOnly_current_default", "variant": "QwenOnly"}]
    variants.append({"name": "RRF_cuVS_PPR_diagnostic", "variant": "RRF_cuVS_PPR"})
    for value in [0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.1]:
        variants.append({"name": f"Qwen_plus_PPR_rank_discount_{value}", "variant": "Qwen_plus_PPR_rank_discount", "ppr_lambda": value})
        variants.append({"name": f"Qwen_plus_PPR_zscore_{value}", "variant": "Qwen_plus_PPR_zscore", "ppr_lambda": value})
    for value in [0.0, 0.005, 0.01, 0.02, 0.03, 0.05]:
        variants.append({"name": f"Qwen_plus_cuVS_rank_discount_{value}", "variant": "Qwen_plus_cuVS_rank_discount", "cuvs_lambda": value})
    for ppr_lambda in [0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.1]:
        for cuvs_lambda in [0.0, 0.005, 0.01, 0.02, 0.03, 0.05]:
            variants.append(
                {
                    "name": f"Qwen_plus_PPR_{ppr_lambda}_cuVS_{cuvs_lambda}",
                    "variant": "Qwen_plus_PPR_plus_cuVS_rank_discount",
                    "ppr_lambda": ppr_lambda,
                    "cuvs_lambda": cuvs_lambda,
                }
            )
        for penalty in [0.0, 0.005, 0.01, 0.02, 0.05]:
            variants.append(
                {
                    "name": f"Qwen_plus_PPR_{ppr_lambda}_graph_only_penalty_{penalty}",
                    "variant": "Qwen_plus_PPR_with_graph_only_penalty",
                    "ppr_lambda": ppr_lambda,
                    "graph_only_penalty": penalty,
                }
            )
        for boost in [0.0, 0.005, 0.01, 0.02, 0.05]:
            variants.append(
                {
                    "name": f"Qwen_plus_PPR_{ppr_lambda}_seed_and_graph_boost_{boost}",
                    "variant": "Qwen_plus_PPR_with_seed_and_graph_boost",
                    "ppr_lambda": ppr_lambda,
                    "seed_and_graph_boost": boost,
                }
            )
        for degree_penalty in [0.0, 0.005, 0.01, 0.02]:
            variants.append(
                {
                    "name": f"Qwen_plus_PPR_{ppr_lambda}_degree_penalty_{degree_penalty}",
                    "variant": "Qwen_plus_PPR_with_degree_penalty",
                    "ppr_lambda": ppr_lambda,
                    "degree_penalty_lambda": degree_penalty,
                }
            )
    for epsilon in [0.001, 0.003, 0.005, 0.01, 0.03]:
        variants.append({"name": f"Qwen_tiebreak_by_PPR_rank_eps_{epsilon}", "variant": "Qwen_tiebreak_by_PPR_rank", "tiebreak_epsilon": epsilon})
    for margin in [0.005, 0.01, 0.03, 0.05, 0.1]:
        variants.append({"name": f"Qwen_graph_promotion_threshold_margin_{margin}", "variant": "Qwen_graph_promotion_threshold", "promotion_margin": margin})
    return variants


def _run_fusion_variant(records: list[dict[str, Any]], features_by_id: dict[str, list[dict[str, Any]]], variant: dict[str, Any]) -> list[dict[str, Any]]:
    out = []
    for record in records:
        query_features = features_by_id.get(str(record.get("id")), [])
        ranked = rank_fixed_budget_candidates(
            query_features,
            variant=str(variant["variant"]),
            ppr_lambda=float(variant.get("ppr_lambda", 0.0)),
            cuvs_lambda=float(variant.get("cuvs_lambda", 0.0)),
            graph_only_penalty=float(variant.get("graph_only_penalty", 0.0)),
            seed_and_graph_boost=float(variant.get("seed_and_graph_boost", 0.0)),
            degree_penalty_lambda=float(variant.get("degree_penalty_lambda", 0.0)),
            tiebreak_epsilon=float(variant.get("tiebreak_epsilon", 0.0)),
            promotion_margin=float(variant.get("promotion_margin", 0.0)),
            final_top_k=FIXED_FINAL_TOP_K,
        )
        out.append(_score_ranked_record(record, ranked, mode=str(variant["name"])))
    return out


def build_fusion_expansion_summary(
    graph_records: list[dict[str, Any]],
    *,
    feature_rows: list[dict[str, Any]],
    split: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
    features_by_id = _features_by_query(feature_rows)
    variants = _fusion_grid()
    baseline_variant = variants[0]
    baseline_records = {
        "dev": _run_fusion_variant(split["dev"], features_by_id, baseline_variant),
        "eval": _run_fusion_variant(split["eval"], features_by_id, baseline_variant),
        "fair810": _run_fusion_variant(graph_records, features_by_id, baseline_variant),
    }
    baseline_metrics = {name: summarize_records(records) for name, records in baseline_records.items()}
    variant_rows = []
    for variant in variants:
        dev_records = _run_fusion_variant(split["dev"], features_by_id, variant)
        dev_metrics = summarize_records(dev_records)
        dev_delta = delta(dev_metrics, baseline_metrics["dev"])
        variant_rows.append(
            {
                "name": variant["name"],
                "variant": variant["variant"],
                "params": {key: value for key, value in variant.items() if key not in {"name", "variant"}},
                "dev_metrics": dev_metrics,
                "dev_delta_vs_qwen_only": dev_delta,
                "recommended_on_dev_by_rule": _passes_decision_rule(dev_delta),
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
    selected_eval = _run_fusion_variant(split["eval"], features_by_id, selected_variant)
    selected_full = _run_fusion_variant(graph_records, features_by_id, selected_variant)
    selected_eval_metrics = summarize_records(selected_eval)
    selected_full_metrics = summarize_records(selected_full)
    selected_eval_delta = delta(selected_eval_metrics, baseline_metrics["eval"])
    selected_full_delta = delta(selected_full_metrics, baseline_metrics["fair810"])
    summary = {
        "status": "PASSED" if graph_records and feature_rows else "SKIPPED_NO_FEATURES",
        "benchmark": "MathlibQR",
        "mode": "standard",
        "diagnostic_scope": "cache_only_returned_top100_from_fixed_top50_g200_pool",
        "fixed_budget": {
            "local_cuvs_seed_top_k": FIXED_SEED_TOP_K,
            "graph_expand_m": FIXED_GRAPH_EXPAND_M,
            "final_top_k": FIXED_FINAL_TOP_K,
            "semantic_knn": "disabled",
        },
        "metric_names": METRICS,
        "split": {
            "seed": split["seed"],
            "dev_fraction": split["dev_fraction"],
            "dev_declarations": len(split["dev_declarations"]),
            "eval_declarations": len(split["eval_declarations"]),
            "dev_queries": len(split["dev"]),
            "eval_queries": len(split["eval"]),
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
            "recommended_by_rule": _passes_decision_rule(selected_eval_delta),
        },
        "recommendation_rule": (
            "Recommend only if eval improves nDCG@10 by at least +0.005 without Recall@50 loss, "
            "or nDCG@50 by at least +0.005 without nDCG@10 loss, or Recall@50 by at least +0.005 "
            "without nDCG@5/10 loss."
        ),
    }
    return summary, {
        "QwenOnly_current_default": baseline_records["fair810"],
        str(selected_variant["name"]): selected_full,
        "selected_eval": selected_eval,
    }


def _record_sources_by_name(record: dict[str, Any]) -> dict[str, str]:
    return {
        str(item.get("name")): _source_label(item)
        for item in record.get("candidate_metadata") or []
        if item.get("name") is not None
    }


def _graph_only_count(record: dict[str, Any], k: int) -> int:
    sources = _record_sources_by_name(record)
    return sum(1 for name in (record.get("retrieved") or [])[:k] if sources.get(str(name)) == "graph_only")


def _diagnostics_vs_baseline(records: list[dict[str, Any]], baseline_records: list[dict[str, Any]]) -> dict[str, Any]:
    baseline_by_id = {str(record.get("id")): record for record in baseline_records}
    out: dict[str, Any] = {}
    for k in [1, 5, 10, 50, 100]:
        out[f"graph_only_candidates@{k}"] = sum(_graph_only_count(record, k) for record in records)
        rescued = 0
        lost = 0
        for record in records:
            baseline = baseline_by_id.get(str(record.get("id")))
            if not baseline:
                continue
            gt = str(record.get("full_name") or "")
            now_hit = gt in {str(name) for name in (record.get("retrieved") or [])[:k]}
            before_hit = gt in {str(name) for name in (baseline.get("retrieved") or [])[:k]}
            if now_hit and not before_hit:
                rescued += 1
            if before_hit and not now_hit:
                lost += 1
        out[f"rescued@{k}"] = rescued
        out[f"lost@{k}"] = lost
    return out


def _keep_pruned_candidates(candidates: list[dict[str, Any]], variant: str) -> list[dict[str, Any]]:
    rows = [dict(item) for item in candidates]
    if variant == "current_fixed_pool":
        kept = rows
    elif variant == "graph_top100_pruned":
        kept = [item for item in rows if item.get("is_cuvs_seed") or not item.get("ppr_rank") or int(item["ppr_rank"]) <= 100]
    elif variant == "graph_top150_pruned":
        kept = [item for item in rows if item.get("is_cuvs_seed") or not item.get("ppr_rank") or int(item["ppr_rank"]) <= 150]
    elif variant == "source_balanced":
        seeds = [item for item in rows if item.get("is_cuvs_seed")]
        graph = [item for item in rows if item.get("is_graph_only")]
        buckets = [[], [], []]
        for item in graph:
            rank = int(item.get("ppr_rank") or 10**12)
            buckets[0 if rank <= 50 else 1 if rank <= 100 else 2].append(item)
        kept = seeds[:]
        while len(kept) < len(rows) and any(buckets):
            for bucket in buckets:
                if bucket and len(kept) < len(rows):
                    kept.append(bucket.pop(0))
    elif variant == "seed_and_graph_priority":
        kept = rows
        for item in kept:
            item["qwen_score"] = float(item.get("qwen_score") or 0.0) + (0.01 if item.get("is_seed_and_graph") else 0.0)
    elif variant == "degree_penalized_graph":
        degree_values = [float(item.get("degree_penalty") or 0.0) for item in rows if item.get("degree_penalty") is not None]
        cutoff = statistics.quantiles(degree_values, n=20)[-1] if len(degree_values) >= 20 else None
        kept = [item for item in rows if cutoff is None or not item.get("is_graph_only") or float(item.get("degree_penalty") or 0.0) <= cutoff]
    elif variant == "kind_balanced_graph":
        kept = []
        graph_kind_counts: dict[str, int] = defaultdict(int)
        for item in rows:
            if not item.get("is_graph_only"):
                kept.append(item)
                continue
            kind = str(item.get("declaration_kind") or "unknown")
            if graph_kind_counts[kind] < 30:
                kept.append(item)
                graph_kind_counts[kind] += 1
    else:
        raise ValueError(f"Unknown pruning variant: {variant}")
    return sorted(kept, key=lambda item: (-float(item.get("qwen_score") or 0.0), int(item.get("qwen_rank") or 10**12)))


def _apply_top10_graph_guardrail(ranked: list[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    head: list[dict[str, Any]] = []
    tail: list[dict[str, Any]] = []
    graph_count = 0
    for item in ranked:
        if len(head) >= 10:
            tail.append(item)
            continue
        if item.get("is_graph_only") and graph_count >= limit:
            tail.append(item)
            continue
        head.append(item)
        graph_count += int(bool(item.get("is_graph_only")))
    return head + tail


def _apply_near_tie_graph_promotion(ranked: list[dict[str, Any]], margin: float) -> list[dict[str, Any]]:
    rows = [dict(item) for item in ranked]
    for idx, item in enumerate(list(rows)):
        if not item.get("is_graph_only"):
            continue
        target_idx = max(0, min(idx, 9))
        displaced = rows[target_idx]
        if (
            target_idx < idx
            and float(displaced.get("qwen_score") or 0.0) - float(item.get("qwen_score") or 0.0) <= margin
            and int(item.get("ppr_rank") or 10**12) < int(displaced.get("ppr_rank") or 10**12)
        ):
            rows.pop(idx)
            rows.insert(target_idx, item)
            break
    return rows


def _run_pruning_variant(
    records: list[dict[str, Any]],
    features_by_id: dict[str, list[dict[str, Any]]],
    *,
    variant: str,
) -> tuple[list[dict[str, Any]], list[int]]:
    out = []
    candidate_counts = []
    for record in records:
        rows = features_by_id.get(str(record.get("id")), [])
        if variant.startswith("top10_graph_guardrail_"):
            limit = int(variant.rsplit("_", 1)[-1])
            kept = _keep_pruned_candidates(rows, "current_fixed_pool")
            ranked = _apply_top10_graph_guardrail(kept, limit)
        elif variant.startswith("near_tie_graph_promotion_"):
            margin = float(variant.rsplit("_", 1)[-1])
            kept = _keep_pruned_candidates(rows, "current_fixed_pool")
            ranked = _apply_near_tie_graph_promotion(kept, margin)
        else:
            ranked = _keep_pruned_candidates(rows, variant)
        candidate_counts.append(len(ranked))
        out.append(_score_ranked_record(record, ranked[:FIXED_FINAL_TOP_K], mode=variant))
    return out, candidate_counts


def build_candidate_pruning_summary(
    graph_records: list[dict[str, Any]],
    *,
    split: dict[str, Any],
    feature_rows: list[dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    feature_rows = feature_rows or feature_rows_from_fixed_graph_records(graph_records)
    features_by_id = _features_by_query(feature_rows)
    variants = [
        "current_fixed_pool",
        "graph_top100_pruned",
        "graph_top150_pruned",
        "source_balanced",
        "seed_and_graph_priority",
        "degree_penalized_graph",
        "kind_balanced_graph",
        "top10_graph_guardrail_3",
        "top10_graph_guardrail_5",
        "top10_graph_guardrail_8",
        "near_tie_graph_promotion_0.01",
        "near_tie_graph_promotion_0.03",
    ]
    baseline_dev, baseline_dev_counts = _run_pruning_variant(split["dev"], features_by_id, variant="current_fixed_pool")
    baseline_eval, _ = _run_pruning_variant(split["eval"], features_by_id, variant="current_fixed_pool")
    baseline_full, baseline_full_counts = _run_pruning_variant(graph_records, features_by_id, variant="current_fixed_pool")
    baseline_dev_metrics = summarize_records(baseline_dev)
    baseline_eval_metrics = summarize_records(baseline_eval)
    baseline_full_metrics = summarize_records(baseline_full)

    rows_by_variant: dict[str, Any] = {}
    for variant in variants:
        dev_records, dev_counts = _run_pruning_variant(split["dev"], features_by_id, variant=variant)
        eval_records, eval_counts = _run_pruning_variant(split["eval"], features_by_id, variant=variant)
        full_records, full_counts = _run_pruning_variant(graph_records, features_by_id, variant=variant)
        dev_metrics = summarize_records(dev_records)
        eval_metrics = summarize_records(eval_records)
        full_metrics = summarize_records(full_records)
        dev_delta = delta(dev_metrics, baseline_dev_metrics)
        eval_delta = delta(eval_metrics, baseline_eval_metrics)
        avg_count = statistics.fmean(full_counts) if full_counts else 0.0
        rows_by_variant[variant] = {
            "status": "PASSED",
            "metrics": {
                "dev": dev_metrics,
                "eval": eval_metrics,
                "fair810": full_metrics,
            },
            "delta_vs_current_fixed_pool": {
                "dev": dev_delta,
                "eval": eval_delta,
                "fair810": delta(full_metrics, baseline_full_metrics),
            },
            "recommended_on_dev_by_rule": _passes_decision_rule(dev_delta)
            or (
                avg_count < (statistics.fmean(baseline_full_counts) if baseline_full_counts else avg_count)
                and dev_delta.get("ndcg@10", -1.0) >= -EPS
                and dev_delta.get("ndcg@50", -1.0) >= -EPS
                and dev_delta.get("recall@50", -1.0) >= -EPS
            ),
            "average_candidate_count_before_rerank": avg_count,
            "diagnostics": _diagnostics_vs_baseline(full_records, baseline_full),
            "average_rerank_time_s": 0.0,
            "rerank_time_note": "Existing cached Qwen scores were reused; no fresh reranking was run.",
            "_records": {"eval": eval_records, "fair810": full_records},
        }
    selected_name = max(
        rows_by_variant,
        key=lambda name: (
            int(rows_by_variant[name]["recommended_on_dev_by_rule"]),
            float(rows_by_variant[name]["delta_vs_current_fixed_pool"]["dev"].get("ndcg@10", 0.0)),
            float(rows_by_variant[name]["delta_vs_current_fixed_pool"]["dev"].get("ndcg@50", 0.0)),
            -float(rows_by_variant[name]["average_candidate_count_before_rerank"]),
        ),
    )
    selected_eval_records = rows_by_variant[selected_name]["_records"]["eval"]
    selected_full_records = rows_by_variant[selected_name]["_records"]["fair810"]
    for entry in rows_by_variant.values():
        entry.pop("_records", None)
    selected_eval_delta = rows_by_variant[selected_name]["delta_vs_current_fixed_pool"]["eval"]
    summary = {
        "status": "PASSED" if graph_records else "SKIPPED_NO_GRAPH_RECORDS",
        "benchmark": "MathlibQR",
        "mode": "standard",
        "diagnostic_scope": "cache_only_post_score_pruning_on_returned_top100",
        "fixed_budget": {
            "local_cuvs_seed_top_k": FIXED_SEED_TOP_K,
            "graph_expand_m": FIXED_GRAPH_EXPAND_M,
            "final_top_k": FIXED_FINAL_TOP_K,
        },
        "metric_names": METRICS,
        "variants": rows_by_variant,
        "selected": {
            "name": selected_name,
            "eval_delta_vs_current_fixed_pool": selected_eval_delta,
            "fair810_delta_vs_current_fixed_pool": rows_by_variant[selected_name]["delta_vs_current_fixed_pool"]["fair810"],
            "recommended_by_rule": _passes_decision_rule(selected_eval_delta),
        },
    }
    return summary, selected_eval_records, selected_full_records


def _copy_or_block_json(source: Path, fallback: dict[str, Any]) -> dict[str, Any]:
    return read_json(source) if source.exists() else fallback


def build_dep_edge_refinement_namespace(stage_source: Path, fair_source: Path, profile_source: Path) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    stage = _copy_or_block_json(
        stage_source,
        {
            "status": "MISSING_SOURCE_ARTIFACT",
            "reason": f"{stage_source} does not exist",
        },
    )
    fair = _copy_or_block_json(
        fair_source,
        {
            "status": "MISSING_SOURCE_ARTIFACT",
            "reason": f"{fair_source} does not exist",
        },
    )
    profile = _copy_or_block_json(profile_source, {"status": "MISSING_SOURCE_ARTIFACT", "profiles": {}})
    for payload in (stage, fair):
        payload.setdefault("fixed_budget", {})
        payload["fixed_budget"].update(
            {
                "local_cuvs_seed_top_k": FIXED_SEED_TOP_K,
                "graph_expand_m": FIXED_GRAPH_EXPAND_M,
                "final_top_k": FIXED_FINAL_TOP_K,
                "semantic_knn": "disabled",
            }
        )
        payload["source_artifact_note"] = "Reused existing dep-edge refinement artifacts; no Jixia extraction was rerun."
    return stage, fair, profile


def _ppr_rank_bucket(rank: Any) -> str:
    if not isinstance(rank, int) or rank <= 0:
        return "none"
    if rank <= 10:
        return "top10"
    if rank <= 50:
        return "top50"
    if rank <= 100:
        return "top100"
    return "tail"


def format_graph_evidence_doc(candidate: dict[str, Any], *, variant: str) -> str:
    name = str(candidate.get("name") or candidate.get("candidate_name") or "")
    signature = str(candidate.get("type") or candidate.get("signature") or "")
    desc = str(candidate.get("informal_description") or "")
    base = f"{name}\n{signature}\n{desc}".strip()
    source = str(candidate.get("source") or "unknown")
    ppr_rank = candidate.get("ppr_rank") or candidate.get("dep_ppr_rank")
    best_seed_rank = candidate.get("best_seed_rank")
    type_count = candidate.get("type_reference_count")
    value_count = candidate.get("value_reference_count")
    if variant == "doc_only":
        return base
    if variant == "doc_plus_source_label":
        return f"{base}\nGraph evidence: source={source}"
    if variant == "doc_plus_ppr_rank":
        return f"{base}\nGraph evidence: source={source}; ppr_rank={ppr_rank}; graph_only={source == 'graph_only'}"
    if variant == "doc_plus_edge_type_summary":
        return f"{base}\nGraph evidence: type_refs={type_count}; value_refs={value_count}"
    if variant == "doc_plus_best_seed":
        return f"{base}\nGraph evidence: best_seed_rank={best_seed_rank}"
    if variant == "doc_plus_compact_graph_evidence":
        return (
            f"{base}\nGraph evidence: source={source}; ppr_rank_bucket={_ppr_rank_bucket(ppr_rank)}; "
            f"best_seed_rank={best_seed_rank}; type_refs={type_count}; value_refs={value_count}"
        )
    raise ValueError(f"Unknown graph evidence prompt variant: {variant}")


def build_graph_evidence_prompt_blocked_summary() -> tuple[dict[str, Any], dict[str, Any]]:
    variants = [
        "doc_only",
        "doc_plus_source_label",
        "doc_plus_ppr_rank",
        "doc_plus_edge_type_summary",
        "doc_plus_best_seed",
        "doc_plus_compact_graph_evidence",
    ]
    payload = {
        "status": "BLOCKED_REQUIRES_NEW_RERANKING",
        "reason": (
            "No cached Qwen reranker scores exist for graph-evidence prompt variants. Running this phase requires "
            "fresh local reranking on approved GPUs 6 and 7."
        ),
        "benchmark": "MathlibQR",
        "mode": "standard",
        "fixed_budget": {
            "local_cuvs_seed_top_k": FIXED_SEED_TOP_K,
            "graph_expand_m": FIXED_GRAPH_EXPAND_M,
            "final_top_k": FIXED_FINAL_TOP_K,
            "semantic_knn": "disabled",
        },
        "prompt_variants": variants,
        "sample_prompt_lengths": {
            variant: len(
                format_graph_evidence_doc(
                    {
                        "name": "Nat.add_comm",
                        "type": "forall a b : Nat, a + b = b + a",
                        "informal_description": "Commutativity of addition.",
                        "source": "graph_only",
                        "ppr_rank": 7,
                        "best_seed_rank": 3,
                        "type_reference_count": 2,
                        "value_reference_count": 1,
                    },
                    variant=variant,
                )
            )
            for variant in variants
        },
    }
    return payload, dict(payload)


def build_combined_best_summary(*, baseline_snapshot: dict[str, Any], fusion_summary: dict[str, Any], pruning_summary: dict[str, Any] | None = None, dep_edge_summary: dict[str, Any] | None = None, prompt_summary: dict[str, Any] | None = None) -> dict[str, Any]:
    selected = fusion_summary.get("selected") or {}
    pruning_selected = (pruning_summary or {}).get("selected") or {}
    dep_edge_rec = (dep_edge_summary or {}).get("recommendation") or {}
    prompt_status = (prompt_summary or {}).get("status")
    safe_candidates = []
    if selected.get("recommended_by_rule"):
        safe_candidates.append(
            {
                "name": selected.get("name"),
                "source_phase": "fusion_expansion",
                "fair810_delta_vs_default": selected.get("fair810_delta_vs_qwen_only", {}),
            }
        )
    if pruning_selected.get("recommended_by_rule"):
        safe_candidates.append(
            {
                "name": pruning_selected.get("name"),
                "source_phase": "candidate_pruning",
                "fair810_delta_vs_default": pruning_selected.get("fair810_delta_vs_current_fixed_pool", {}),
            }
        )
    if dep_edge_rec.get("recommended_by_rule"):
        safe_candidates.append(
            {
                "name": dep_edge_rec.get("recommended_profile"),
                "source_phase": "dep_edge_refinement",
                "fair810_delta_vs_default": {},
            }
        )
    best = None
    if safe_candidates:
        best = max(
            safe_candidates,
            key=lambda item: (
                float((item.get("fair810_delta_vs_default") or {}).get("ndcg@10", 0.0)),
                float((item.get("fair810_delta_vs_default") or {}).get("ndcg@50", 0.0)),
                float((item.get("fair810_delta_vs_default") or {}).get("recall@50", 0.0)),
            ),
        )
    return {
        "status": "PASSED",
        "benchmark": "MathlibQR",
        "mode": "standard",
        "fixed_budget": {
            "local_cuvs_seed_top_k": FIXED_SEED_TOP_K,
            "graph_expand_m": FIXED_GRAPH_EXPAND_M,
            "final_top_k": FIXED_FINAL_TOP_K,
            "semantic_knn": "disabled",
        },
        "baseline_metrics": baseline_snapshot.get("metrics") or baseline_snapshot.get("current_qwen_only_metrics"),
        "safe_candidates_considered": safe_candidates,
        "recommended_variant": best.get("name") if best else "QwenOnly_current_default",
        "recommended_source_phase": best.get("source_phase") if best else "current_default",
        "prompt_phase_status": prompt_status,
        "note": "No weak or negative variant is combined. Semantic kNN and graph budget changes are excluded.",
    }


def build_fixed_budget_bootstrap_summary(
    before_records: list[dict[str, Any]],
    after_records: list[dict[str, Any]],
    *,
    resamples: int,
    seed: int,
    comparison: str = "best_variant_minus_QwenOnly_current_default",
) -> dict[str, Any]:
    before_by_id = {str(record.get("id")): record for record in before_records}
    pairs = [(before_by_id[str(record.get("id"))], record) for record in after_records if str(record.get("id")) in before_by_id]
    rng = random.Random(seed)
    metrics: dict[str, dict[str, Any]] = {}
    for metric in METRICS:
        deltas = [_metric_value(after, metric) - _metric_value(before, metric) for before, after in pairs]
        samples = []
        if deltas:
            for _ in range(resamples):
                total = 0.0
                for _idx in range(len(deltas)):
                    total += deltas[rng.randrange(len(deltas))]
                samples.append(total / len(deltas))
        samples.sort()
        lo_idx = int(0.025 * (len(samples) - 1)) if samples else 0
        hi_idx = int(0.975 * (len(samples) - 1)) if samples else 0
        metrics[metric] = {
            "mean_delta": sum(deltas) / len(deltas) if deltas else 0.0,
            "ci95": [samples[lo_idx], samples[hi_idx]] if samples else [0.0, 0.0],
            "wins": sum(1 for value in deltas if value > EPS),
            "losses": sum(1 for value in deltas if value < -EPS),
            "ties": sum(1 for value in deltas if abs(value) <= EPS),
        }
    ndcg10_ci = metrics.get("ndcg@10", {}).get("ci95", [0.0, 0.0])
    ndcg50_ci = metrics.get("ndcg@50", {}).get("ci95", [0.0, 0.0])
    recall_regressed = any(metrics.get(metric, {}).get("mean_delta", 0.0) < -EPS for metric in ["recall@10", "recall@50", "recall@100"])
    point_delta = {metric: values["mean_delta"] for metric, values in metrics.items()}
    if (ndcg10_ci[0] > 0.0 or ndcg50_ci[0] > 0.0) and not recall_regressed:
        interpretation = "STRONG_RECOMMENDATION"
    elif _passes_decision_rule(point_delta):
        interpretation = "SCORING_LAYER_CANDIDATE_REQUIRES_REVALIDATION"
    else:
        interpretation = "KEEP_CURRENT_DEFAULT"
    return {
        "status": "PASSED" if pairs else "SKIPPED_NO_PAIRED_RECORDS",
        "comparison": comparison,
        "n_pairs": len(pairs),
        "resamples": resamples,
        "seed": seed,
        "metrics": metrics,
        "bootstrap_interpretation": interpretation,
    }


def build_baseline_snapshot(
    *,
    fixed_summary: dict[str, Any],
    required_audit: dict[str, Any],
    previous_bootstrap: dict[str, Any],
    previous_fusion: dict[str, Any],
) -> dict[str, Any]:
    systems = fixed_summary.get("systems") or {}
    qwen_only = _summary_metrics(systems.get("local_paper_style_standard_dep_only_graph", {}))
    local_seed = _summary_metrics(systems.get("local_paper_style_standard", {}))
    ppr_candidate = (previous_fusion.get("selected") or {}).get("fair810_metrics", {})
    ppr_delta = (previous_fusion.get("selected") or {}).get("fair810_delta_vs_qwen_only", {})
    return {
        "status": "PASSED" if fixed_summary and required_audit.get("status") == "PASSED" else "INCOMPLETE",
        "benchmark": "MathlibQR",
        "mode": "standard",
        "current_recommendation": "QwenOnly over local cuVS top50 + dep-only graph_expand_m=200",
        "fixed_budget_audit": validate_fixed_budget_summary(fixed_summary),
        "required_artifact_audit": required_audit,
        "current_qwen_only_metrics": qwen_only,
        "local_cuvs_top50_metrics": local_seed,
        "current_Qwen_plus_PPR_0.03_metrics": {metric: ppr_candidate.get(metric) for metric in METRICS},
        "current_Qwen_plus_PPR_0.03_delta_vs_qwen_only": {metric: ppr_delta.get(metric) for metric in METRICS},
        "candidate_union_size": fixed_summary.get("candidate_union_size") or {},
        "graph_expand_m": FIXED_GRAPH_EXPAND_M,
        "local_cuvs_seed_top_k": FIXED_SEED_TOP_K,
        "final_top_k": FIXED_FINAL_TOP_K,
        "graph_artifact": str(DEFAULT_GRAPH_ARTIFACT),
        "previous_bootstrap_summary": previous_bootstrap,
    }


def _write_dev_eval_split(path: Path, split: dict[str, Any]) -> None:
    write_json(
        path,
        {
            "seed": split["seed"],
            "dev_fraction": split["dev_fraction"],
            "dev_declarations": split["dev_declarations"],
            "eval_declarations": split["eval_declarations"],
            "dev_query_count": len(split["dev"]),
            "eval_query_count": len(split["eval"]),
        },
    )


def run_existing(args: argparse.Namespace) -> dict[str, Any]:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    fixed_summary = read_json(Path(args.fixed_graph_summary))
    fixed_graph_records = read_jsonl(Path(args.fixed_graph_records))
    required_audit = _required_artifact_audit(
        {
            "graph_artifact": Path(args.graph_artifact),
            "mathlibqr_local_paper_style_graph_summary": Path(args.local_paper_graph_summary),
            "mathlibqr_local_paper_style_graph_local_standard_per_query": Path(args.local_paper_graph_records).with_name("local_standard_per_query.jsonl"),
            "mathlibqr_local_paper_style_graph_local_standard_graph_per_query": Path(args.local_paper_graph_records),
            "mathlibqr_local_paper_style_graph_reranker_scores_cache": Path(args.local_rerank_cache),
            "mathlibqr_10h_standard_optimization_summary": Path(args.ten_h_summary),
            "mathlibqr_10h_standard_optimization_features": Path(args.ten_h_features),
            "local_cuvs_dir": Path(args.cuvs_dir),
            "official_jsonl": Path(args.official_jsonl),
        }
    )
    previous_bootstrap = read_json(Path(args.previous_bootstrap))
    previous_fusion = read_json(Path(args.previous_fusion))
    baseline_snapshot = build_baseline_snapshot(
        fixed_summary=fixed_summary,
        required_audit=required_audit,
        previous_bootstrap=previous_bootstrap,
        previous_fusion=previous_fusion,
    )
    write_json(output_dir / "current_baseline_snapshot.json", baseline_snapshot)

    feature_rows = feature_rows_from_fixed_graph_records(fixed_graph_records)
    feature_count = write_jsonl(output_dir / "fusion_expansion/features_fair810.jsonl", feature_rows)
    split = split_by_ground_truth_declaration(fixed_graph_records, seed=args.seed, dev_fraction=0.5)
    _write_dev_eval_split(output_dir / "fusion_expansion/dev_eval_split.json", split)
    fusion_summary, fusion_records = build_fusion_expansion_summary(
        fixed_graph_records,
        feature_rows=feature_rows,
        split=split,
    )
    write_json(output_dir / "fusion_expansion/summary.json", fusion_summary)
    write_jsonl(output_dir / "fusion_expansion/baseline_per_query.jsonl", fusion_records["QwenOnly_current_default"])
    selected_name = str(fusion_summary.get("selected", {}).get("name") or "")
    selected_records = fusion_records.get(selected_name, fusion_records["QwenOnly_current_default"])
    write_jsonl(output_dir / "fusion_expansion/selected_per_query.jsonl", selected_records)

    pruning_summary, pruning_eval, pruning_full = build_candidate_pruning_summary(
        fixed_graph_records,
        split=split,
        feature_rows=feature_rows,
    )
    write_json(output_dir / "candidate_pruning/summary.json", pruning_summary)
    write_jsonl(output_dir / "candidate_pruning/per_query_selected_eval.jsonl", pruning_eval)
    write_jsonl(output_dir / "candidate_pruning/per_query_full_diagnostic.jsonl", pruning_full)

    dep_stage, dep_fair, dep_profile = build_dep_edge_refinement_namespace(
        Path(args.dep_edge_stage_source),
        Path(args.dep_edge_fair),
        Path(args.dep_edge_profile),
    )
    write_json(output_dir / "dep_edge_refinement/stage_50_summary.json", dep_stage)
    write_json(output_dir / "dep_edge_refinement/fair810_summary.json", dep_fair)
    write_json(output_dir / "dep_edge_refinement/graph_profile_summary.json", dep_profile)

    prompt_stage, prompt_fair = build_graph_evidence_prompt_blocked_summary()
    write_json(output_dir / "graph_evidence_prompt/stage_50_summary.json", prompt_stage)
    write_json(output_dir / "graph_evidence_prompt/fair810_summary.json", prompt_fair)

    combined = build_combined_best_summary(
        baseline_snapshot=baseline_snapshot,
        fusion_summary=fusion_summary,
        pruning_summary=pruning_summary,
        dep_edge_summary=dep_fair,
        prompt_summary=prompt_stage,
    )
    write_json(output_dir / "combined_best/summary.json", combined)

    best_records = selected_records if fusion_summary.get("selected", {}).get("recommended_by_rule") else pruning_full
    if not best_records:
        best_records = fusion_records["QwenOnly_current_default"]
    bootstrap = build_fixed_budget_bootstrap_summary(
        fusion_records["QwenOnly_current_default"],
        best_records,
        resamples=args.bootstrap_resamples,
        seed=args.seed,
        comparison=f"{combined.get('recommended_variant')}_minus_QwenOnly_current_default",
    )
    write_json(output_dir / "bootstrap_best_variant.json", bootstrap)
    bootstrap_interpretation = str(bootstrap.get("bootstrap_interpretation") or "")
    production_rank_variant = (
        combined.get("recommended_variant")
        if bootstrap_interpretation == "STRONG_RECOMMENDATION"
        else "QwenOnly_current_default"
    )
    optional_rank_candidate = (
        combined.get("recommended_variant")
        if bootstrap_interpretation == "SCORING_LAYER_CANDIDATE_REQUIRES_REVALIDATION"
        else None
    )

    phase_statuses = {
        "phase0_baseline_snapshot": baseline_snapshot.get("status"),
        "phase1_fusion_expansion": fusion_summary.get("status"),
        "phase2_candidate_pruning": pruning_summary.get("status"),
        "phase3_dep_edge_refinement": dep_fair.get("status"),
        "phase4_graph_evidence_prompt": prompt_stage.get("status"),
        "phase5_combined_best": combined.get("status"),
        "phase6_bootstrap": bootstrap.get("status"),
    }
    summary = {
        "status": "PASSED_WITH_PROMPT_PHASE_BLOCKED" if prompt_stage.get("status") != "PASSED" else "PASSED",
        "benchmark": "MathlibQR",
        "mode": "standard",
        "scope": "fixed_budget_dep_graph_optimization",
        "metric_names": METRICS,
        "fixed_budget": {
            "local_cuvs_seed_top_k": FIXED_SEED_TOP_K,
            "graph_artifact": str(DEFAULT_GRAPH_ARTIFACT),
            "graph_edge_profile": "dep_only",
            "graph_expand_m": FIXED_GRAPH_EXPAND_M,
            "final_top_k": FIXED_FINAL_TOP_K,
            "semantic_knn": "disabled",
            "same_module_edges": "disabled",
            "co_premise_edges": "disabled",
            "reverse_dependency_edges": "disabled",
        },
        "gpu_policy": {
            "approved_physical_gpus_for_new_gpu_work": [6, 7],
            "new_gpu_jobs_run_by_this_script": False,
            "cache_only_phases_run": True,
        },
        "hard_constraints_satisfied": {
            "public_endpoint_called": False,
            "models_downloaded": False,
            "jixia_extraction_rerun": False,
            "semantic_knn_used": False,
            "graph_budget_sweep_run": False,
            "local_server_started": False,
            "scripts_serve_sh_run": False,
            "package_versions_modified": False,
        },
        "phase_statuses": phase_statuses,
        "feature_rows": feature_count,
        "baseline_metrics": baseline_snapshot.get("current_qwen_only_metrics"),
        "fusion_selected": fusion_summary.get("selected"),
        "candidate_pruning_selected": pruning_summary.get("selected"),
        "dep_edge_refinement_recommendation": dep_fair.get("recommendation", {}),
        "graph_evidence_prompt_status": prompt_stage.get("status"),
        "combined_best": combined,
        "bootstrap_best_variant": bootstrap,
        "recommended_config": {
            "candidate_top_k_before_rerank": FIXED_SEED_TOP_K,
            "graph_expand_m": FIXED_GRAPH_EXPAND_M,
            "final_top_k": FIXED_FINAL_TOP_K,
            "graph_artifact": str(DEFAULT_GRAPH_ARTIFACT),
            "rank_fusion_variant": production_rank_variant,
            "optional_rank_fusion_candidate": optional_rank_candidate,
            "scoring_layer_candidate_requires_revalidation": optional_rank_candidate is not None,
            "semantic_knn": "disabled",
        },
        "artifacts": {
            "current_baseline_snapshot": str(output_dir / "current_baseline_snapshot.json"),
            "fusion_features": str(output_dir / "fusion_expansion/features_fair810.jsonl"),
            "fusion_dev_eval_split": str(output_dir / "fusion_expansion/dev_eval_split.json"),
            "fusion_summary": str(output_dir / "fusion_expansion/summary.json"),
            "candidate_pruning_summary": str(output_dir / "candidate_pruning/summary.json"),
            "dep_edge_stage_50": str(output_dir / "dep_edge_refinement/stage_50_summary.json"),
            "dep_edge_fair810": str(output_dir / "dep_edge_refinement/fair810_summary.json"),
            "graph_evidence_prompt_stage_50": str(output_dir / "graph_evidence_prompt/stage_50_summary.json"),
            "graph_evidence_prompt_fair810": str(output_dir / "graph_evidence_prompt/fair810_summary.json"),
            "combined_best": str(output_dir / "combined_best/summary.json"),
            "bootstrap_best_variant": str(output_dir / "bootstrap_best_variant.json"),
            "summary": str(output_dir / "summary.json"),
        },
    }
    write_json(output_dir / "summary.json", summary)
    return summary


def cmd_run_existing(args: argparse.Namespace) -> int:
    summary = run_existing(args)
    print(Path(args.output_dir) / "summary.json")
    return 0 if summary.get("status") in {"PASSED", "PASSED_WITH_PROMPT_PHASE_BLOCKED"} else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("run-existing")
    p.add_argument("--output-dir", default=str(OUTPUT_DIR))
    p.add_argument("--fixed-graph-summary", default=str(DEFAULT_FIXED_GRAPH_SUMMARY))
    p.add_argument("--fixed-graph-records", default=str(DEFAULT_FIXED_GRAPH_RECORDS))
    p.add_argument("--fixed-standard-records", default=str(DEFAULT_FIXED_STANDARD_RECORDS))
    p.add_argument("--graph-artifact", default=str(DEFAULT_GRAPH_ARTIFACT))
    p.add_argument("--local-paper-graph-summary", default=str(DEFAULT_LOCAL_PAPER_GRAPH_SUMMARY))
    p.add_argument("--local-paper-graph-records", default=str(DEFAULT_LOCAL_PAPER_GRAPH_RECORDS))
    p.add_argument("--local-rerank-cache", default=str(DEFAULT_LOCAL_RERANK_CACHE))
    p.add_argument("--ten-h-summary", default=str(DEFAULT_TEN_H_SUMMARY))
    p.add_argument("--ten-h-features", default=str(DEFAULT_TEN_H_FEATURES))
    p.add_argument("--previous-fusion", default=str(DEFAULT_PREVIOUS_FUSION))
    p.add_argument("--previous-bootstrap", default=str(DEFAULT_PREVIOUS_BOOTSTRAP))
    p.add_argument("--dep-edge-fair", default=str(DEFAULT_DEP_EDGE_FAIR))
    p.add_argument("--dep-edge-stage-source", default=str(DEFAULT_DEP_EDGE_STAGE_SOURCE))
    p.add_argument("--dep-edge-profile", default=str(DEFAULT_DEP_EDGE_PROFILE))
    p.add_argument("--cuvs-dir", default=str(DEFAULT_CUVS_DIR))
    p.add_argument("--official-jsonl", default=str(DEFAULT_OFFICIAL_JSONL))
    p.add_argument("--bootstrap-resamples", type=int, default=10_000)
    p.add_argument("--seed", type=int, default=SPLIT_SEED)
    p.set_defaults(func=cmd_run_existing)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
