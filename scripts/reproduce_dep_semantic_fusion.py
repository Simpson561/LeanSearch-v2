"""Offline dep + semantic fusion diagnostics for MathlibQR standard mode.

This script intentionally works from existing artifacts first. It does not
start a server, call the public endpoint, download models, or rerun Jixia. The
default command reconstructs source-labeled candidate pools from cached
fair810 B/C/D/E rerank outputs and evaluates source-aware fusion variants over
those already-scored candidates.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import random
import re
import statistics
import time
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np

import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from leansearchv2.eval.search_metrics import ndcg_at_k, recall_at_k


REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = REPO_ROOT / "artifacts/dep_semantic_fusion"
ENDPOINT_RERANK_DIR = REPO_ROOT / "artifacts/public_endpoint_graph_eval_fair810_semantic_knn_gpu5_rerank"

DEFAULT_B_RECORDS = ENDPOINT_RERANK_DIR / "local_rerank_endpoint_top50_per_query.jsonl"
DEFAULT_C_RECORDS = ENDPOINT_RERANK_DIR / "local_rerank_dep_only_per_query.jsonl"
DEFAULT_D_RECORDS = ENDPOINT_RERANK_DIR / "local_rerank_semantic_only_per_query.jsonl"
DEFAULT_E_RECORDS = ENDPOINT_RERANK_DIR / "local_rerank_dep_semantic_per_query.jsonl"

K_VALUES = [1, 5, 10, 50, 100]
METRICS = ["ndcg@1", "ndcg@5", "ndcg@10", "ndcg@50", "recall@10", "recall@50", "recall@100"]
PRIMARY_METRICS = ["ndcg@10", "ndcg@50", "recall@50"]
EPS = 1e-12
RRF_K = 60.0

SEMANTIC_PROFILE_ARTIFACTS = {
    "semantic_mutual_k16": REPO_ROOT / "artifacts/graph_standard_real/semantic_knn_mutual_k16",
    "semantic_mutual_k8": REPO_ROOT / "artifacts/graph_standard_real/semantic_knn_mutual_k8",
    "semantic_directed_k16": REPO_ROOT / "artifacts/graph_standard_real/semantic_knn_directed_k16",
    "semantic_directed_k16_similarity_p75": REPO_ROOT / "artifacts/graph_standard_real/semantic_knn_directed_k16_similarity_p75",
    "semantic_directed_k16_similarity_p90": REPO_ROOT / "artifacts/graph_standard_real/semantic_knn_directed_k16_similarity_p90",
}

SOURCE_LABELS = {
    (True, False, False): "endpoint",
    (False, True, False): "dep_only",
    (False, False, True): "semantic_only",
    (True, True, False): "endpoint_and_dep",
    (True, False, True): "endpoint_and_semantic",
    (False, True, True): "dep_and_semantic",
    (True, True, True): "endpoint_dep_semantic",
}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            count += 1
    return count


def _rank_of_retrieved(retrieved: list[str], name: str) -> int | None:
    for rank, candidate in enumerate(retrieved, 1):
        if candidate == name:
            return rank
    return None


def rank_of(record: dict[str, Any], name: str | None = None) -> int | None:
    return _rank_of_retrieved([str(item) for item in record.get("retrieved") or []], str(name or record.get("full_name") or ""))


def metric_value(record: dict[str, Any], metric: str) -> float:
    family, k_text = metric.split("@", 1)
    k = int(k_text)
    existing = record.get(family)
    if isinstance(existing, dict) and k_text in existing:
        return float(existing[k_text])
    retrieved = [str(item) for item in record.get("retrieved") or []]
    gt = str(record.get("full_name") or "")
    if family == "ndcg":
        return ndcg_at_k(retrieved, gt, k)
    if family == "recall":
        return recall_at_k(retrieved, gt, k)
    return 0.0


def score_record(source: dict[str, Any], retrieved: list[str], *, mode: str, metadata: list[dict[str, Any]]) -> dict[str, Any]:
    gt = str(source.get("full_name") or "")
    return {
        "id": source.get("id"),
        "query": source.get("query", ""),
        "full_name": gt,
        "mode": mode,
        "difficulty": source.get("difficulty", ""),
        "kind": source.get("kind", ""),
        "query_type": source.get("query_type", ""),
        "retrieved": retrieved,
        "candidate_metadata": metadata,
        "ndcg": {str(k): ndcg_at_k(retrieved, gt, k) for k in K_VALUES},
        "recall": {str(k): recall_at_k(retrieved, gt, k) for k in K_VALUES},
    }


def summarize_records(records: list[dict[str, Any]]) -> dict[str, float | int]:
    out: dict[str, float | int] = {"n": len(records)}
    for metric in METRICS:
        out[metric] = sum(metric_value(record, metric) for record in records) / len(records) if records else 0.0
    return out


def metric_deltas(after: dict[str, Any], before: dict[str, Any]) -> dict[str, float]:
    return {metric: float(after.get(metric, 0.0)) - float(before.get(metric, 0.0)) for metric in METRICS}


def win_loss_tie(before_records: list[dict[str, Any]], after_records: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    before_by_id = {str(row["id"]): row for row in before_records}
    out: dict[str, dict[str, int]] = {}
    for metric in METRICS:
        wins = losses = ties = 0
        for after in after_records:
            before = before_by_id.get(str(after.get("id")))
            if before is None:
                continue
            delta = metric_value(after, metric) - metric_value(before, metric)
            wins += int(delta > EPS)
            losses += int(delta < -EPS)
            ties += int(abs(delta) <= EPS)
        out[metric] = {"wins": wins, "losses": losses, "ties": ties}
    return out


def rescue_loss_counts(reference: list[dict[str, Any]], profile: list[dict[str, Any]], ks: list[int] = K_VALUES) -> dict[str, int]:
    ref_by_id = {str(row["id"]): row for row in reference}
    out: dict[str, int] = {}
    for k in ks:
        rescued = lost = 0
        for row in profile:
            ref = ref_by_id.get(str(row.get("id")))
            if ref is None:
                continue
            gt = str(row.get("full_name") or "")
            ref_hit = recall_at_k([str(item) for item in ref.get("retrieved") or []], gt, k) > 0
            row_hit = recall_at_k([str(item) for item in row.get("retrieved") or []], gt, k) > 0
            rescued += int((not ref_hit) and row_hit)
            lost += int(ref_hit and not row_hit)
        out[f"rescued@{k}"] = rescued
        out[f"lost@{k}"] = lost
    return out


def _metadata_by_name(record: dict[str, Any]) -> dict[str, dict[str, Any]]:
    rows = {}
    for rank, item in enumerate(record.get("candidate_metadata") or [], 1):
        name = item.get("name")
        if name is None:
            continue
        row = dict(item)
        row.setdefault("rank", rank)
        rows.setdefault(str(name), row)
    return rows


def _score_lookup(*records: dict[str, Any]) -> dict[str, float]:
    scores: dict[str, float] = {}
    for record in records:
        for item in record.get("candidate_metadata") or []:
            name = item.get("name")
            score = item.get("reranker_score")
            if name is None or not isinstance(score, (int, float)):
                continue
            scores[str(name)] = max(float(score), scores.get(str(name), float("-inf")))
    return scores


def _items_from_metadata(record: dict[str, Any], *, include_sources: set[str] | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for rank, item in enumerate(record.get("candidate_metadata") or [], 1):
        source = str(item.get("source") or item.get("seed_source") or "")
        if include_sources is not None and source not in include_sources:
            continue
        name = item.get("name")
        if name is None:
            continue
        rows.append(
            {
                "name": str(name),
                "rank": int(item.get("rank") or rank),
                "qwen_score": float(item.get("reranker_score", 0.0)),
                "source": source,
            }
        )
    return rows


def _limited_channel(items: list[dict[str, Any]], limit: int | None) -> list[dict[str, Any]]:
    if limit is None:
        return list(items)
    return list(items[: max(0, limit)])


def _update_channel(slot: dict[str, Any], prefix: str, item: dict[str, Any], rank: int) -> None:
    slot[f"is_{prefix}"] = True
    slot[f"{prefix}_rank"] = int(item.get("rank") or rank)
    if "qwen_score" in item:
        slot[f"{prefix}_qwen_score"] = float(item.get("qwen_score") or 0.0)
    if prefix == "dep":
        if "ppr_score" in item:
            slot["dep_ppr_score"] = float(item["ppr_score"])
    if prefix == "semantic":
        if "similarity_score" in item:
            slot["semantic_similarity_score"] = float(item["similarity_score"])


def merge_source_labeled_pool(
    *,
    endpoint: list[dict[str, Any]],
    dep: list[dict[str, Any]],
    semantic: list[dict[str, Any]],
    dep_limit: int | None = None,
    semantic_limit: int | None = None,
) -> list[dict[str, Any]]:
    """Merge endpoint, dep, and semantic channels while preserving membership labels."""
    pool: dict[str, dict[str, Any]] = {}
    order: list[str] = []

    def ensure(name: str) -> dict[str, Any]:
        if name not in pool:
            pool[name] = {
                "name": name,
                "is_endpoint": False,
                "is_dep": False,
                "is_semantic": False,
                "qwen_score": 0.0,
            }
            order.append(name)
        return pool[name]

    for rank, item in enumerate(endpoint, 1):
        name = str(item["name"])
        slot = ensure(name)
        _update_channel(slot, "endpoint", item, rank)
    for rank, item in enumerate(_limited_channel(dep, dep_limit), 1):
        name = str(item["name"])
        slot = ensure(name)
        _update_channel(slot, "dep", item, rank)
    for rank, item in enumerate(_limited_channel(semantic, semantic_limit), 1):
        name = str(item["name"])
        slot = ensure(name)
        _update_channel(slot, "semantic", item, rank)

    rows: list[dict[str, Any]] = []
    for position, name in enumerate(order, 1):
        item = pool[name]
        item["source_label"] = SOURCE_LABELS[
            (bool(item.get("is_endpoint")), bool(item.get("is_dep")), bool(item.get("is_semantic")))
        ]
        item["pool_order"] = position
        score_candidates = [
            float(item[key])
            for key in ("endpoint_qwen_score", "dep_qwen_score", "semantic_qwen_score")
            if isinstance(item.get(key), (int, float))
        ]
        if score_candidates:
            item["qwen_score"] = max(score_candidates)
        rows.append(item)
    return rows


def rank_discount(rank: int | None) -> float:
    if rank is None or rank <= 0:
        return 0.0
    return 1.0 / math.log2(rank + 2)


def _source_flag(label: str, source: str) -> int:
    if source == "endpoint":
        return int(label in {"endpoint", "endpoint_and_dep", "endpoint_and_semantic", "endpoint_dep_semantic"})
    if source == "dep":
        return int(label in {"dep_only", "endpoint_and_dep", "dep_and_semantic", "endpoint_dep_semantic"})
    if source == "semantic":
        return int(label in {"semantic_only", "endpoint_and_semantic", "dep_and_semantic", "endpoint_dep_semantic"})
    return 0


def extract_rank_features(
    item: dict[str, Any],
    *,
    qwen_zscore: float,
    dep_zscore: float,
    semantic_percentile: float | None,
) -> dict[str, Any]:
    label = str(item.get("source_label") or "")
    cuvs_rank = item.get("cuvs_rank", item.get("endpoint_rank"))
    dep_rank = item.get("dep_ppr_rank", item.get("dep_rank"))
    semantic_rank = item.get("semantic_rank")
    semantic_score = item.get("semantic_similarity_score")
    return {
        "name": str(item.get("name") or ""),
        "qwen_score": float(item.get("qwen_score", 0.0) or 0.0),
        "qwen_score_zscore_within_query": float(qwen_zscore),
        "qwen_rank": int(item.get("qwen_rank") or 0),
        "cuvs_rank": int(cuvs_rank) if cuvs_rank is not None else None,
        "cuvs_rank_discount": rank_discount(int(cuvs_rank)) if cuvs_rank is not None else 0.0,
        "dep_ppr_rank": int(dep_rank) if dep_rank is not None else None,
        "dep_rank_discount": rank_discount(int(dep_rank)) if dep_rank is not None else 0.0,
        "dep_ppr_score_zscore": float(dep_zscore),
        "semantic_rank": int(semantic_rank) if semantic_rank is not None else None,
        "semantic_rank_discount": rank_discount(int(semantic_rank)) if semantic_rank is not None else 0.0,
        "semantic_similarity_score": None if semantic_score is None else float(semantic_score),
        "semantic_score_percentile": semantic_percentile,
        "is_endpoint": _source_flag(label, "endpoint"),
        "is_dep_only": int(label == "dep_only"),
        "is_semantic_only": int(label == "semantic_only"),
        "is_dep_and_semantic": int(label in {"dep_and_semantic", "endpoint_dep_semantic"}),
        "source_label": label,
        "candidate_degree_penalty": item.get("candidate_degree_penalty"),
    }


def _zscore_map(values: dict[str, float]) -> dict[str, float]:
    if not values:
        return {}
    vals = list(values.values())
    mean = statistics.fmean(vals)
    std = statistics.pstdev(vals)
    if std <= EPS:
        return {name: 0.0 for name in values}
    return {name: (value - mean) / std for name, value in values.items()}


def _percentile_map(values: dict[str, float]) -> dict[str, float]:
    if not values:
        return {}
    sorted_items = sorted(values.items(), key=lambda item: (item[1], item[0]))
    denom = max(1, len(sorted_items) - 1)
    return {name: rank / denom for rank, (name, _) in enumerate(sorted_items)}


def feature_rows_for_pool(source: dict[str, Any], pool: list[dict[str, Any]]) -> list[dict[str, Any]]:
    ranked_by_qwen = sorted(pool, key=lambda item: (-float(item.get("qwen_score", 0.0)), int(item.get("pool_order", 0))))
    for rank, item in enumerate(ranked_by_qwen, 1):
        item["qwen_rank"] = rank
    qwen_z = _zscore_map({str(item["name"]): float(item.get("qwen_score", 0.0)) for item in pool})
    dep_z = _zscore_map(
        {
            str(item["name"]): float(item.get("dep_ppr_score", 0.0))
            for item in pool
            if item.get("dep_ppr_score") is not None
        }
    )
    semantic_percentiles = _percentile_map(
        {
            str(item["name"]): float(item.get("semantic_similarity_score", 0.0))
            for item in pool
            if item.get("semantic_similarity_score") is not None
        }
    )
    rows = []
    for item in pool:
        name = str(item["name"])
        features = extract_rank_features(
            item,
            qwen_zscore=qwen_z.get(name, 0.0),
            dep_zscore=dep_z.get(name, 0.0),
            semantic_percentile=semantic_percentiles.get(name),
        )
        features.update(
            {
                "id": source.get("id"),
                "query": source.get("query", ""),
                "full_name": source.get("full_name", ""),
                "difficulty": source.get("difficulty", ""),
                "kind": source.get("kind", ""),
                "query_type": source.get("query_type", ""),
                "is_ground_truth": int(name == str(source.get("full_name") or "")),
            }
        )
        rows.append(features)
    return rows


def split_by_ground_truth_declaration(
    rows: list[dict[str, Any]],
    *,
    seed: int,
    dev_fraction: float,
) -> dict[str, list[dict[str, Any]]]:
    declarations = sorted({str(row.get("full_name") or "") for row in rows})
    rng = random.Random(seed)
    rng.shuffle(declarations)
    split_at = max(1, min(len(declarations) - 1, round(len(declarations) * dev_fraction))) if len(declarations) > 1 else len(declarations)
    dev_decls = set(declarations[:split_at])
    return {
        "dev": [row for row in rows if str(row.get("full_name") or "") in dev_decls],
        "eval": [row for row in rows if str(row.get("full_name") or "") not in dev_decls],
        "dev_declarations": sorted(dev_decls),
        "eval_declarations": sorted(set(declarations) - dev_decls),
    }


def fusion_score(
    features: dict[str, Any],
    *,
    variant: str,
    lambda_dep: float = 0.0,
    lambda_sem: float = 0.0,
    lambda_cuvs: float = 0.0,
    penalty: float = 0.0,
) -> float:
    qwen = float(features.get("qwen_score", 0.0) or 0.0)
    qwen_z = float(features.get("qwen_score_zscore_within_query", qwen) or 0.0)
    dep = float(features.get("dep_rank_discount", 0.0) or 0.0)
    sem = float(features.get("semantic_rank_discount", 0.0) or 0.0)
    cuvs = float(features.get("cuvs_rank_discount", 0.0) or 0.0)
    if variant == "qwen_only":
        return qwen
    if variant == "rrf":
        score = 0.0
        for key in ("cuvs_rank", "dep_ppr_rank", "semantic_rank"):
            rank = features.get(key)
            if isinstance(rank, int) and rank > 0:
                score += 1.0 / (RRF_K + rank)
        return score
    if variant == "qwen_dep":
        return qwen_z + lambda_dep * dep
    if variant == "qwen_sem":
        return qwen_z + lambda_sem * sem
    if variant == "qwen_dep_sem":
        return qwen_z + lambda_dep * dep + lambda_sem * sem
    if variant == "qwen_cuvs_dep_sem":
        return qwen_z + lambda_cuvs * cuvs + lambda_dep * dep + lambda_sem * sem
    if variant == "qwen_dep_sem_penalty":
        return qwen_z + lambda_dep * dep + lambda_sem * sem - penalty * int(features.get("is_semantic_only", 0))
    return qwen


def _keeps_dep_or_endpoint(item: dict[str, Any]) -> bool:
    label = str(item.get("source_label") or "")
    return _source_flag(label, "endpoint") == 1 or _source_flag(label, "dep") == 1


def apply_conditional_semantic_gate(pool: list[dict[str, Any]], *, activate_semantic: bool) -> list[dict[str, Any]]:
    if activate_semantic:
        return list(pool)
    return [item for item in pool if _keeps_dep_or_endpoint(item) and not str(item.get("source_label")) == "dep_and_semantic"]


def semantic_anchor_seed_distribution(
    endpoint: list[dict[str, Any]],
    anchors: list[dict[str, Any]],
    *,
    semantic_anchor_k: int,
    endpoint_weight: float = 1.0,
    semantic_weight: float = 0.5,
) -> dict[int, float]:
    seeds: dict[int, float] = {}
    for rank, item in enumerate(endpoint, 1):
        node = item.get("node")
        if node is None:
            continue
        seeds[int(node)] = seeds.get(int(node), 0.0) + endpoint_weight * float(item.get("weight", 1.0 / rank) or 0.0)
    for rank, item in enumerate(anchors[: max(0, semantic_anchor_k)], 1):
        node = item.get("node")
        if node is None:
            continue
        seeds[int(node)] = seeds.get(int(node), 0.0) + semantic_weight * float(item.get("weight", 1.0 / rank) or 0.0)
    total = sum(value for value in seeds.values() if value > 0)
    if total <= 0:
        return {}
    return {node: value / total for node, value in seeds.items() if value > 0}


def _record_with_gt_rank(source: dict[str, Any], rank: int | None, *, mode: str, depth: int = 100) -> dict[str, Any]:
    gt = str(source.get("full_name") or "")
    retrieved = [f"__oracle_filler_{source.get('id')}_{idx}" for idx in range(depth)]
    if rank is not None and 1 <= rank <= depth:
        retrieved[rank - 1] = gt
    metadata = [{"rank": idx, "name": name, "source": "oracle"} for idx, name in enumerate(retrieved, 1)]
    return score_record(source, retrieved, mode=mode, metadata=metadata)


def build_complementarity_diagnostics(records_by_system: dict[str, list[dict[str, Any]]]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    b_records = records_by_system["B"]
    c_records = records_by_system["C"]
    d_records = records_by_system["D"]
    e_records = records_by_system["E"]
    c_by_id = {str(row["id"]): row for row in c_records}
    d_by_id = {str(row["id"]): row for row in d_records}
    e_by_id = {str(row["id"]): row for row in e_records}

    best_records: list[dict[str, Any]] = []
    union_records: list[dict[str, Any]] = []
    best_rank_records: list[dict[str, Any]] = []
    examples: list[dict[str, Any]] = []
    semantic_gt_ranked_too_low = 0
    semantic_displaced_dep_gt = 0

    for c in c_records:
        query_id = str(c["id"])
        d = d_by_id[query_id]
        e = e_by_id[query_id]
        gt = str(c["full_name"])
        c_rank = rank_of(c, gt)
        d_rank = rank_of(d, gt)
        e_rank = rank_of(e, gt)
        best = min([r for r in [c_rank, d_rank] if r is not None], default=None)
        if d_rank is not None and d_rank > 50:
            d_meta = _metadata_by_name(d).get(gt, {})
            if d_meta.get("source") == "semantic_only":
                semantic_gt_ranked_too_low += 1
        c_gt_source = _metadata_by_name(c).get(gt, {}).get("source")
        if c_gt_source == "dep_only" and c_rank is not None and e_rank is not None and e_rank > c_rank:
            before_gt = (e.get("candidate_metadata") or [])[: max(0, e_rank - 1)]
            if any(str(item.get("source")) == "semantic_only" for item in before_gt):
                semantic_displaced_dep_gt += 1

        c_metric = metric_value(c, "ndcg@50")
        d_metric = metric_value(d, "ndcg@50")
        best_records.append(d if d_metric > c_metric else c)

        union = list(c.get("retrieved") or [])
        seen = set(union)
        for name in d.get("retrieved") or []:
            if name not in seen:
                union.append(str(name))
                seen.add(str(name))
        union_records.append(
            score_record(
                c,
                union[:100],
                mode="oracle_union_C_D_candidate_hit",
                metadata=[{"rank": rank, "name": name, "source": "oracle_union"} for rank, name in enumerate(union[:100], 1)],
            )
        )
        best_rank_records.append(_record_with_gt_rank(c, best, mode="oracle_best_rank_within_C_union_D"))

        e_delta = metric_value(e, "ndcg@50") - metric_value(c, "ndcg@50")
        examples.append(
            {
                "id": query_id,
                "query": c.get("query", ""),
                "full_name": gt,
                "kind": c.get("kind", ""),
                "query_type": c.get("query_type", ""),
                "rank_C_dep_only": c_rank,
                "rank_D_semantic_only": d_rank,
                "rank_E_dep_semantic": e_rank,
                "ndcg@50_E_minus_C": e_delta,
                "source_C_ground_truth": _metadata_by_name(c).get(gt, {}).get("source", "not_retrieved"),
                "source_D_ground_truth": _metadata_by_name(d).get(gt, {}).get("source", "not_retrieved"),
                "source_E_ground_truth": _metadata_by_name(e).get(gt, {}).get("source", "not_retrieved"),
            }
        )

    summaries = {
        "B_local_rerank_endpoint_top50": summarize_records(b_records),
        "C_local_rerank_dep_only": summarize_records(c_records),
        "D_local_rerank_semantic_only": summarize_records(d_records),
        "E_local_rerank_dep_semantic": summarize_records(e_records),
        "oracle_best_C_or_D": summarize_records(best_records),
        "oracle_union_C_D_candidate_hit": summarize_records(union_records),
        "oracle_best_rank_within_C_union_D": summarize_records(best_rank_records),
    }
    diagnostics = {
        "status": "PASSED",
        "n_queries": len(c_records),
        "metric_names": METRICS,
        "systems": summaries,
        "deltas": {
            "D_minus_C": metric_deltas(summaries["D_local_rerank_semantic_only"], summaries["C_local_rerank_dep_only"]),
            "E_minus_C": metric_deltas(summaries["E_local_rerank_dep_semantic"], summaries["C_local_rerank_dep_only"]),
            "oracle_best_C_or_D_minus_C": metric_deltas(summaries["oracle_best_C_or_D"], summaries["C_local_rerank_dep_only"]),
            "oracle_union_C_D_candidate_hit_minus_C": metric_deltas(summaries["oracle_union_C_D_candidate_hit"], summaries["C_local_rerank_dep_only"]),
            "oracle_best_rank_within_C_union_D_minus_C": metric_deltas(summaries["oracle_best_rank_within_C_union_D"], summaries["C_local_rerank_dep_only"]),
        },
        "rescues": {
            "D_rescues_over_C": rescue_loss_counts(c_records, d_records),
            "C_rescues_over_D": rescue_loss_counts(d_records, c_records),
            "E_vs_C": rescue_loss_counts(c_records, e_records),
        },
        "losses": {
            "E_losses_relative_to_C": {f"lost@{k}": rescue_loss_counts(c_records, e_records)[f"lost@{k}"] for k in K_VALUES},
        },
        "win_loss_tie": {
            "D_vs_C": win_loss_tie(c_records, d_records),
            "E_vs_C": win_loss_tie(c_records, e_records),
        },
        "semantic_only_ground_truth_present_but_ranked_too_low": semantic_gt_ranked_too_low,
        "semantic_candidates_displace_dep_only_ground_truth_downward": semantic_displaced_dep_gt,
    }
    examples.sort(key=lambda item: float(item["ndcg@50_E_minus_C"]))
    return diagnostics, examples


def _build_pools_from_existing(
    b_records: list[dict[str, Any]],
    c_records: list[dict[str, Any]],
    d_records: list[dict[str, Any]],
    e_records: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, list[dict[str, Any]]]]:
    c_by_id = {str(row["id"]): row for row in c_records}
    d_by_id = {str(row["id"]): row for row in d_records}
    e_by_id = {str(row["id"]): row for row in e_records}
    rows: list[dict[str, Any]] = []
    pools_by_id: dict[str, list[dict[str, Any]]] = {}
    for b in b_records:
        query_id = str(b["id"])
        c = c_by_id[query_id]
        d = d_by_id[query_id]
        e = e_by_id[query_id]
        endpoint = _items_from_metadata(b)
        dep = _items_from_metadata(c, include_sources={"dep_only", "dep_semantic"})
        semantic = _items_from_metadata(d, include_sources={"semantic_only", "dep_semantic"})
        pool = merge_source_labeled_pool(endpoint=endpoint, dep=dep, semantic=semantic)
        scores = _score_lookup(b, c, d, e)
        for item in pool:
            name = str(item["name"])
            if name in scores:
                item["qwen_score"] = scores[name]
        features = feature_rows_for_pool(b, [dict(item) for item in pool])
        features_by_name = {str(item["name"]): item for item in features}
        for item in pool:
            item["_features"] = features_by_name[str(item["name"])]
        pools_by_id[query_id] = pool
        artifact_pool = [{key: value for key, value in item.items() if key != "_features"} for item in pool]
        rows.append(
            {
                "id": query_id,
                "query": b.get("query", ""),
                "full_name": b.get("full_name", ""),
                "kind": b.get("kind", ""),
                "query_type": b.get("query_type", ""),
                "difficulty": b.get("difficulty", ""),
                "candidate_count": len(artifact_pool),
                "candidates": artifact_pool,
            }
        )
    return rows, pools_by_id


def _rank_pool_by_score(
    source: dict[str, Any],
    pool: list[dict[str, Any]],
    *,
    mode: str,
    variant: str = "qwen_only",
    params: dict[str, float] | None = None,
    final_top_k: int = 100,
) -> dict[str, Any]:
    params = params or {}
    if pool and all(isinstance(item.get("_features"), dict) for item in pool):
        features_by_name = {str(item["name"]): dict(item["_features"]) for item in pool}
    else:
        features = feature_rows_for_pool(source, [dict(item) for item in pool])
        features_by_name = {str(item["name"]): item for item in features}
    scored: list[tuple[float, int, dict[str, Any]]] = []
    for position, item in enumerate(pool):
        name = str(item["name"])
        score = fusion_score(features_by_name[name], variant=variant, **params)
        scored.append((score, position, {**item, "fusion_score": score, "qwen_score": features_by_name[name]["qwen_score"]}))
    scored.sort(key=lambda row: (-row[0], row[1]))
    ranked = [item for _, _, item in scored[:final_top_k]]
    retrieved = [str(item["name"]) for item in ranked]
    metadata = []
    for rank, item in enumerate(ranked, 1):
        metadata.append(
            {
                "rank": rank,
                "name": str(item["name"]),
                "source": item.get("source_label"),
                "source_label": item.get("source_label"),
                "qwen_score": float(item.get("qwen_score", 0.0) or 0.0),
                "fusion_score": float(item.get("fusion_score", 0.0) or 0.0),
            }
        )
    return score_record(source, retrieved, mode=mode, metadata=metadata)


def _source_survival(records: list[dict[str, Any]]) -> dict[str, int]:
    out: dict[str, int] = {}
    for k in [1, 5, 10, 50, 100]:
        semantic_only = dep_only = 0
        for record in records:
            for item in (record.get("candidate_metadata") or [])[:k]:
                source = str(item.get("source_label") or item.get("source") or "")
                semantic_only += int(source == "semantic_only")
                dep_only += int(source == "dep_only")
        out[f"semantic_only_candidates_entering_top{k}"] = semantic_only
        out[f"dep_only_candidates_entering_top{k}"] = dep_only
    return out


def _budget_pool(pool: list[dict[str, Any]], *, dep_limit: int, semantic_limit: int) -> list[dict[str, Any]]:
    endpoint = [item for item in pool if item.get("is_endpoint")]
    dep = [item for item in pool if item.get("is_dep")]
    semantic = [item for item in pool if item.get("is_semantic")]
    dep.sort(key=lambda item: int(item.get("dep_rank") or item.get("dep_ppr_rank") or 10**9))
    semantic.sort(key=lambda item: int(item.get("semantic_rank") or 10**9))
    return merge_source_labeled_pool(
        endpoint=endpoint,
        dep=dep,
        semantic=semantic,
        dep_limit=dep_limit,
        semantic_limit=semantic_limit,
    )


def evaluate_budget_sweep(
    sources: list[dict[str, Any]],
    pools_by_id: dict[str, list[dict[str, Any]]],
    *,
    stage_limit: int | None = None,
) -> dict[str, Any]:
    rows = sources[:stage_limit] if stage_limit is not None else sources
    dep_expand_values = [100, 200, 500]
    semantic_expand_values = [0, 5, 10, 20, 50, 100]
    profiles = [
        "semantic_mutual_k16",
        "semantic_mutual_k8",
        "semantic_directed_k16",
        "semantic_directed_k16_similarity_p75",
        "semantic_directed_k16_similarity_p90",
    ]
    profile_availability = {
        profile: {
            "graph_artifact_path": str(SEMANTIC_PROFILE_ARTIFACTS.get(profile, "")),
            "graph_artifact_exists": bool(SEMANTIC_PROFILE_ARTIFACTS.get(profile, Path()).exists()),
            "cached_source_labeled_rerank_pool_exists": profile == "semantic_mutual_k16",
        }
        for profile in profiles
    }
    entries = []
    for profile in profiles:
        profile_available = bool(profile_availability[profile]["cached_source_labeled_rerank_pool_exists"])
        for dep_expand_m, semantic_expand_m in itertools.product(dep_expand_values, semantic_expand_values):
            if not profile_available:
                entries.append(
                    {
                        "status": "SKIPPED_MISSING_SOURCE_LABELED_RERANK_POOL",
                        "semantic_profile": profile,
                        "dep_expand_m": dep_expand_m,
                        "semantic_expand_m": semantic_expand_m,
                    }
                )
                continue
            t0 = time.time()
            records = []
            dep_records = []
            union_sizes = []
            for source in rows:
                pool = pools_by_id[str(source["id"])]
                dep_pool = _budget_pool(pool, dep_limit=dep_expand_m, semantic_limit=0)
                semantic_pool = _budget_pool(pool, dep_limit=dep_expand_m, semantic_limit=semantic_expand_m)
                dep_records.append(_rank_pool_by_score(source, dep_pool, mode="dep_only_budget"))
                records.append(_rank_pool_by_score(source, semantic_pool, mode="dep_semantic_budget"))
                union_sizes.append(len(semantic_pool))
            summary = summarize_records(records)
            dep_summary = summarize_records(dep_records)
            entry = {
                "status": "PASSED",
                "semantic_profile": profile,
                "dep_expand_m": dep_expand_m,
                "semantic_expand_m": semantic_expand_m,
                "metrics": summary,
                "baseline_dep_only_metrics": dep_summary,
                "deltas_vs_dep_only": metric_deltas(summary, dep_summary),
                "average_union_size": sum(union_sizes) / len(union_sizes) if union_sizes else 0.0,
                "semantic_rescues_losses_vs_dep_only": rescue_loss_counts(dep_records, records, ks=[10, 50, 100]),
                "source_survival": _source_survival(records),
                "runtime_s": time.time() - t0,
            }
            entries.append(entry)
    passed = [entry for entry in entries if entry.get("status") == "PASSED" and entry.get("semantic_expand_m", 0) > 0]
    best = None
    if passed:
        best = max(
            passed,
            key=lambda entry: (
                entry["deltas_vs_dep_only"]["ndcg@10"],
                entry["deltas_vs_dep_only"]["ndcg@50"],
                entry["deltas_vs_dep_only"]["recall@50"],
            ),
        )
    return {
        "status": "PASSED",
        "stage": f"stage_{stage_limit}" if stage_limit is not None else "fair810",
        "n_queries": len(rows),
        "metric_names": METRICS,
        "profile_availability": profile_availability,
        "entries": entries,
        "decision": {
            "any_small_semantic_budget_improves_over_dep_only": bool(best and _recommend_delta(best["deltas_vs_dep_only"])),
            "best_available_setting": None if best is None else {
                "semantic_profile": best["semantic_profile"],
                "dep_expand_m": best["dep_expand_m"],
                "semantic_expand_m": best["semantic_expand_m"],
                "deltas_vs_dep_only": best["deltas_vs_dep_only"],
            },
        },
        "interpretation_note": (
            "This offline sweep uses existing cached reranked source-labeled pools. Profiles whose graph artifacts "
            "exist but whose source-labeled rerank pools were not generated are marked skipped rather than scored."
        ),
    }


def _recommend_delta(delta: dict[str, float]) -> bool:
    return bool(
        (delta.get("ndcg@10", 0.0) >= 0.005 and delta.get("recall@50", 0.0) >= -EPS)
        or (delta.get("ndcg@50", 0.0) >= 0.005 and delta.get("ndcg@10", 0.0) >= -EPS)
        or (
            delta.get("recall@50", 0.0) >= 0.005
            and delta.get("ndcg@5", 0.0) >= -EPS
            and delta.get("ndcg@10", 0.0) >= -EPS
        )
    )


def _variant_grid() -> list[dict[str, Any]]:
    variants: list[dict[str, Any]] = [
        {"name": "QwenOnly_dep_only_baseline", "variant": "qwen_only", "pool": "dep_only", "params": {}},
        {"name": "QwenOnly_dep_semantic_union", "variant": "qwen_only", "pool": "union", "params": {}},
        {"name": "RRF_cuvs_dep_semantic", "variant": "rrf", "pool": "union", "params": {}},
    ]
    for lambda_dep in [0.01, 0.03, 0.05, 0.1, 0.2]:
        variants.append({"name": f"Qwen_dep_{lambda_dep}", "variant": "qwen_dep", "pool": "union", "params": {"lambda_dep": lambda_dep}})
    for lambda_sem in [-0.05, -0.02, 0.0, 0.005, 0.01, 0.03, 0.05]:
        variants.append({"name": f"Qwen_sem_{lambda_sem}", "variant": "qwen_sem", "pool": "union", "params": {"lambda_sem": lambda_sem}})
    for lambda_dep, lambda_sem in itertools.product([0.01, 0.03, 0.05, 0.1, 0.2], [-0.05, -0.02, 0.0, 0.005, 0.01, 0.03, 0.05]):
        variants.append(
            {
                "name": f"Qwen_dep_sem_{lambda_dep}_{lambda_sem}",
                "variant": "qwen_dep_sem",
                "pool": "union",
                "params": {"lambda_dep": lambda_dep, "lambda_sem": lambda_sem},
            }
        )
    for lambda_cuvs, lambda_dep, lambda_sem in itertools.product([0.0, 0.01, 0.03, 0.05], [0.01, 0.03, 0.05, 0.1, 0.2], [-0.05, 0.0, 0.01, 0.03, 0.05]):
        variants.append(
            {
                "name": f"Qwen_cuvs_dep_sem_{lambda_cuvs}_{lambda_dep}_{lambda_sem}",
                "variant": "qwen_cuvs_dep_sem",
                "pool": "union",
                "params": {"lambda_cuvs": lambda_cuvs, "lambda_dep": lambda_dep, "lambda_sem": lambda_sem},
            }
        )
    for lambda_dep, lambda_sem, penalty in itertools.product([0.01, 0.03, 0.05, 0.1, 0.2], [-0.05, 0.0, 0.01, 0.03, 0.05], [0.0, 0.01, 0.03, 0.05, 0.1]):
        variants.append(
            {
                "name": f"Qwen_dep_sem_penalty_{lambda_dep}_{lambda_sem}_{penalty}",
                "variant": "qwen_dep_sem_penalty",
                "pool": "union",
                "params": {"lambda_dep": lambda_dep, "lambda_sem": lambda_sem, "penalty": penalty},
            }
        )
    for epsilon in [0.001, 0.003, 0.01, 0.03]:
        variants.append({"name": f"Qwen_tie_breaker_{epsilon}", "variant": "qwen_dep_sem", "pool": "union", "params": {"lambda_dep": epsilon, "lambda_sem": epsilon}})
    for margin in [0.01, 0.03, 0.05, 0.1]:
        variants.append({"name": f"Qwen_promotion_threshold_{margin}", "variant": "qwen_dep_sem_penalty", "pool": "union", "params": {"lambda_dep": 0.03, "lambda_sem": margin, "penalty": margin}})
    return variants


def _pool_for_variant(pool: list[dict[str, Any]], pool_kind: str) -> list[dict[str, Any]]:
    if pool_kind == "dep_only":
        return [item for item in pool if _keeps_dep_or_endpoint(item)]
    return list(pool)


def _run_variant(
    rows: list[dict[str, Any]],
    pools_by_id: dict[str, list[dict[str, Any]]],
    variant: dict[str, Any],
) -> list[dict[str, Any]]:
    records = []
    for source in rows:
        pool = _pool_for_variant(pools_by_id[str(source["id"])], str(variant["pool"]))
        records.append(
            _rank_pool_by_score(
                source,
                pool,
                mode=str(variant["name"]),
                variant=str(variant["variant"]),
                params=dict(variant.get("params") or {}),
            )
        )
    return records


def build_fusion_grid_summary(sources: list[dict[str, Any]], pools_by_id: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    split = split_by_ground_truth_declaration(sources, seed=20260626, dev_fraction=0.5)
    baseline_variant = {"name": "QwenOnly_dep_only_baseline", "variant": "qwen_only", "pool": "dep_only", "params": {}}
    baseline_dev = _run_variant(split["dev"], pools_by_id, baseline_variant)
    baseline_eval = _run_variant(split["eval"], pools_by_id, baseline_variant)
    baseline_full = _run_variant(sources, pools_by_id, baseline_variant)
    baseline_dev_summary = summarize_records(baseline_dev)
    baseline_eval_summary = summarize_records(baseline_eval)
    baseline_full_summary = summarize_records(baseline_full)

    variants = _variant_grid()
    rows = []
    best_dev = None
    for variant in variants:
        dev_records = _run_variant(split["dev"], pools_by_id, variant)
        dev_summary = summarize_records(dev_records)
        dev_delta = metric_deltas(dev_summary, baseline_dev_summary)
        entry = {
            "name": variant["name"],
            "variant": variant["variant"],
            "pool": variant["pool"],
            "params": variant["params"],
            "dev_metrics": dev_summary,
            "dev_delta_vs_dep_only": dev_delta,
        }
        rows.append(entry)
        if variant["name"] == baseline_variant["name"]:
            continue
        if best_dev is None or (
            dev_delta["ndcg@10"],
            dev_delta["ndcg@50"],
            dev_delta["recall@50"],
        ) > (
            best_dev["dev_delta_vs_dep_only"]["ndcg@10"],
            best_dev["dev_delta_vs_dep_only"]["ndcg@50"],
            best_dev["dev_delta_vs_dep_only"]["recall@50"],
        ):
            best_dev = entry

    selected_name = best_dev["name"] if best_dev is not None else baseline_variant["name"]
    selected_variant = next(variant for variant in variants if variant["name"] == selected_name)
    selected_eval_records = _run_variant(split["eval"], pools_by_id, selected_variant)
    selected_full_records = _run_variant(sources, pools_by_id, selected_variant)
    eval_summary = summarize_records(selected_eval_records)
    full_summary = summarize_records(selected_full_records)
    eval_delta = metric_deltas(eval_summary, baseline_eval_summary)
    full_delta = metric_deltas(full_summary, baseline_full_summary)
    recommend = _recommend_delta(eval_delta)

    return {
        "status": "PASSED",
        "split": {
            "seed": 20260626,
            "dev_fraction": 0.5,
            "dev_declarations": len(split["dev_declarations"]),
            "eval_declarations": len(split["eval_declarations"]),
            "dev_queries": len(split["dev"]),
            "eval_queries": len(split["eval"]),
        },
        "metric_names": METRICS,
        "baseline": {
            "name": baseline_variant["name"],
            "dev_metrics": baseline_dev_summary,
            "eval_metrics": baseline_eval_summary,
            "fair810_metrics": baseline_full_summary,
        },
        "selected": {
            "name": selected_variant["name"],
            "variant": selected_variant["variant"],
            "pool": selected_variant["pool"],
            "params": selected_variant["params"],
            "dev_delta_vs_dep_only": best_dev["dev_delta_vs_dep_only"] if best_dev is not None else {metric: 0.0 for metric in METRICS},
            "eval_metrics": eval_summary,
            "eval_delta_vs_dep_only": eval_delta,
            "fair810_metrics": full_summary,
            "fair810_delta_vs_dep_only": full_delta,
            "recommended_by_rule": recommend,
        },
        "variants": rows,
        "recommendation_rule": (
            "Recommend dep+semantic only if eval nDCG@10 improves by at least +0.005 without Recall@50 loss, "
            "or eval nDCG@50 improves by at least +0.005 without nDCG@10 loss, or eval Recall@50 improves "
            "by at least +0.005 without nDCG@5/10 loss."
        ),
    }


def _condition_active(source: dict[str, Any], dep_record: dict[str, Any], pool: list[dict[str, Any]], condition: str) -> bool:
    query_type = str(source.get("query_type") or "")
    kind = str(source.get("kind") or "").lower()
    difficulty = str(source.get("difficulty") or "").lower()
    query = str(source.get("query") or "")
    dep_meta = dep_record.get("candidate_metadata") or []
    dep_scores = [float(item.get("qwen_score", item.get("reranker_score", 0.0)) or 0.0) for item in dep_meta]
    top1 = dep_scores[0] if dep_scores else 0.0
    top2 = dep_scores[1] if len(dep_scores) > 1 else 0.0
    if condition == "hard_only":
        return "hard" in difficulty
    if condition == "nickname_only":
        return "nickname" in query_type
    if condition == "special_case_only":
        return "special" in query_type
    if condition == "plain_text_only":
        return "natural" in query_type or "slogan" in query_type
    if condition == "def_only":
        return "def" in kind or "definition" in kind
    if condition == "instance_only":
        return "instance" in kind
    if condition == "theorem_only":
        return "theorem" in kind
    if condition == "low_qwen_top1_score":
        return top1 < 0.5
    if condition == "small_qwen_top1_top2_margin":
        return top1 - top2 < 0.03
    if condition == "dep_only_fails_to_add_graph_only_candidates_to_top50":
        return not any(str(item.get("source_label") or item.get("source")) == "dep_only" for item in dep_meta[:50])
    if condition == "query_contains_no_lean_like_identifiers":
        return re.search(r"[._]|[A-Z][A-Za-z0-9_]*\.", query) is None
    if condition == "cuvs_retrieval_confidence_low":
        endpoint_scores = [float(item.get("endpoint_qwen_score", 0.0) or 0.0) for item in pool if item.get("is_endpoint")]
        return (max(endpoint_scores) if endpoint_scores else 0.0) < 0.5
    return False


def build_conditional_semantic_summary(sources: list[dict[str, Any]], pools_by_id: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    conditions = [
        "hard_only",
        "nickname_only",
        "special_case_only",
        "plain_text_only",
        "def_only",
        "instance_only",
        "theorem_only",
        "low_qwen_top1_score",
        "small_qwen_top1_top2_margin",
        "dep_only_fails_to_add_graph_only_candidates_to_top50",
        "query_contains_no_lean_like_identifiers",
        "cuvs_retrieval_confidence_low",
    ]
    baseline_records = [
        _rank_pool_by_score(source, _pool_for_variant(pools_by_id[str(source["id"])], "dep_only"), mode="dep_only")
        for source in sources
    ]
    baseline_by_id = {str(row["id"]): row for row in baseline_records}
    baseline_summary = summarize_records(baseline_records)
    entries = []
    for condition in conditions:
        records = []
        active_rows = []
        for source in sources:
            pool = pools_by_id[str(source["id"])]
            dep_record = baseline_by_id[str(source["id"])]
            active = _condition_active(source, dep_record, pool, condition)
            active_rows.append(active)
            candidate_pool = pool if active else _pool_for_variant(pool, "dep_only")
            records.append(_rank_pool_by_score(source, candidate_pool, mode=f"conditional_{condition}"))
        summary = summarize_records(records)
        active_subset = [record for record, active in zip(records, active_rows) if active]
        dep_active_subset = [record for record, active in zip(baseline_records, active_rows) if active]
        entries.append(
            {
                "condition": condition,
                "activated_queries": sum(active_rows),
                "metrics": summary,
                "delta_vs_dep_only": metric_deltas(summary, baseline_summary),
                "activated_slice_metrics": summarize_records(active_subset),
                "activated_slice_delta_vs_dep_only": metric_deltas(summarize_records(active_subset), summarize_records(dep_active_subset)),
            }
        )
    best = max(entries, key=lambda entry: (entry["delta_vs_dep_only"]["ndcg@10"], entry["delta_vs_dep_only"]["ndcg@50"], entry["delta_vs_dep_only"]["recall@50"]))
    return {
        "status": "PASSED",
        "baseline_dep_only_metrics": baseline_summary,
        "entries": entries,
        "best_condition": {
            "condition": best["condition"],
            "activated_queries": best["activated_queries"],
            "delta_vs_dep_only": best["delta_vs_dep_only"],
            "recommended_by_rule": _recommend_delta(best["delta_vs_dep_only"]),
        },
    }


def build_anchor_then_dep_summary(sources: list[dict[str, Any]], pools_by_id: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    baseline_records = [
        _rank_pool_by_score(source, _pool_for_variant(pools_by_id[str(source["id"])], "dep_only"), mode="dep_only")
        for source in sources
    ]
    baseline_summary = summarize_records(baseline_records)
    entries = []
    for anchor_k, dep_expand_m in itertools.product([3, 5, 10, 20], [100, 200, 500]):
        records = []
        union_sizes = []
        for source in sources:
            pool = pools_by_id[str(source["id"])]
            endpoint = [item for item in pool if item.get("is_endpoint")]
            dep = [item for item in pool if item.get("is_dep")]
            semantic = sorted(
                [item for item in pool if item.get("is_semantic")],
                key=lambda item: int(item.get("semantic_rank") or 10**9),
            )[:anchor_k]
            anchor_names = {str(item["name"]) for item in semantic}
            anchored_dep = [item for item in dep if str(item["name"]) in anchor_names or str(item.get("source_label")) == "dep_and_semantic"]
            expanded_dep = sorted(dep, key=lambda item: int(item.get("dep_rank") or 10**9))[:dep_expand_m]
            candidate_pool = merge_source_labeled_pool(endpoint=endpoint, dep=expanded_dep + anchored_dep, semantic=[])
            union_sizes.append(len(candidate_pool))
            records.append(_rank_pool_by_score(source, candidate_pool, mode="semantic_anchor_then_dep"))
        summary = summarize_records(records)
        entries.append(
            {
                "semantic_anchor_k": anchor_k,
                "dep_expand_m": dep_expand_m,
                "metrics": summary,
                "delta_vs_dep_only": metric_deltas(summary, baseline_summary),
                "average_union_size": sum(union_sizes) / len(union_sizes) if union_sizes else 0.0,
            }
        )
    best = max(entries, key=lambda entry: (entry["delta_vs_dep_only"]["ndcg@10"], entry["delta_vs_dep_only"]["ndcg@50"], entry["delta_vs_dep_only"]["recall@50"]))
    return {
        "status": "PASSED",
        "method_note": (
            "Offline proxy: semantic anchors are taken from existing semantic-only candidates, then only "
            "endpoint/dep-channel candidates are ranked. It does not mix dep and semantic edges into one PPR graph."
        ),
        "baseline_dep_only_metrics": baseline_summary,
        "entries": entries,
        "best_setting": {
            "semantic_anchor_k": best["semantic_anchor_k"],
            "dep_expand_m": best["dep_expand_m"],
            "delta_vs_dep_only": best["delta_vs_dep_only"],
            "recommended_by_rule": _recommend_delta(best["delta_vs_dep_only"]),
        },
    }


def build_bootstrap_ci(
    before_records: list[dict[str, Any]],
    after_records: list[dict[str, Any]],
    *,
    resamples: int,
    random_seed: int,
) -> dict[str, Any]:
    before_by_id = {str(row["id"]): row for row in before_records}
    ids = [str(row["id"]) for row in after_records if str(row.get("id")) in before_by_id]
    rng = random.Random(random_seed)
    metrics: dict[str, Any] = {}
    for metric in METRICS:
        deltas = [metric_value(next(row for row in after_records if str(row.get("id")) == query_id), metric) - metric_value(before_by_id[query_id], metric) for query_id in ids]
        n = len(deltas)
        means = []
        for _ in range(resamples):
            means.append(sum(deltas[rng.randrange(n)] for _ in range(n)) / n if n else 0.0)
        means.sort()
        lower = means[max(0, int(0.025 * resamples) - 1)] if means else 0.0
        upper = means[min(resamples - 1, int(0.975 * resamples) - 1)] if means else 0.0
        metrics[metric] = {
            "mean_delta": sum(deltas) / n if n else 0.0,
            "ci95": [lower, upper],
            "wins": sum(1 for delta in deltas if delta > EPS),
            "losses": sum(1 for delta in deltas if delta < -EPS),
            "ties": sum(1 for delta in deltas if abs(delta) <= EPS),
        }
    return {
        "status": "PASSED",
        "comparison": "optimized_dep_semantic_minus_dep_only",
        "n_queries": len(ids),
        "resamples": resamples,
        "random_seed": random_seed,
        "metrics": metrics,
    }


def _top_win_loss_examples(before_records: list[dict[str, Any]], after_records: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    before_by_id = {str(row["id"]): row for row in before_records}
    rows = []
    for after in after_records:
        before = before_by_id[str(after["id"])]
        gt = str(after.get("full_name") or "")
        delta = metric_value(after, "ndcg@50") - metric_value(before, "ndcg@50")
        after_meta = _metadata_by_name(after).get(gt, {})
        rows.append(
            {
                "id": after.get("id"),
                "query": after.get("query", ""),
                "full_name": gt,
                "rank_dep_only": rank_of(before, gt),
                "rank_optimized_dep_semantic": rank_of(after, gt),
                "ndcg@50_delta": delta,
                "optimized_source_label": after_meta.get("source_label") or after_meta.get("source"),
                "improvement_from_semantic_only_or_dep_and_semantic": str(after_meta.get("source_label") or after_meta.get("source")) in {"semantic_only", "dep_and_semantic", "endpoint_and_semantic", "endpoint_dep_semantic"},
            }
        )
    rows.sort(key=lambda item: float(item["ndcg@50_delta"]), reverse=True)
    return {"top30_wins": rows[:30], "top30_losses": list(reversed(rows[-30:]))}


def run_all_existing(args: argparse.Namespace) -> int:
    output_dir = Path(args.output_dir)
    b_records = read_jsonl(Path(args.b_records))
    c_records = read_jsonl(Path(args.c_records))
    d_records = read_jsonl(Path(args.d_records))
    e_records = read_jsonl(Path(args.e_records))
    if not (b_records and c_records and d_records and e_records):
        write_json(
            output_dir / "run_status.json",
            {
                "status": "BLOCKED_MISSING_EXISTING_BCDE_ARTIFACTS",
                "paths": {
                    "B": str(args.b_records),
                    "C": str(args.c_records),
                    "D": str(args.d_records),
                    "E": str(args.e_records),
                },
            },
        )
        return 2

    records_by_system = {"B": b_records, "C": c_records, "D": d_records, "E": e_records}
    diagnostics, examples = build_complementarity_diagnostics(records_by_system)
    write_json(output_dir / "complementarity_diagnostics.json", diagnostics)
    write_jsonl(output_dir / "complementarity_examples.jsonl", examples)

    pool_rows, pools_by_id = _build_pools_from_existing(b_records, c_records, d_records, e_records)
    write_jsonl(output_dir / "source_labeled_pools" / "fair810.jsonl", pool_rows)

    feature_rows: list[dict[str, Any]] = []
    for source in b_records:
        feature_rows.extend(feature_rows_for_pool(source, [dict(item) for item in pools_by_id[str(source["id"])]]))
    write_jsonl(output_dir / "features_fair810.jsonl", feature_rows)

    stage_sweep = evaluate_budget_sweep(b_records, pools_by_id, stage_limit=50)
    fair_sweep = evaluate_budget_sweep(b_records, pools_by_id, stage_limit=None)
    sweep = {
        "status": "PASSED",
        "stage_50": stage_sweep,
        "fair810": fair_sweep,
    }
    write_json(output_dir / "semantic_budget_sweep.json", sweep)

    fusion_grid = build_fusion_grid_summary(b_records, pools_by_id)
    write_json(output_dir / "fusion_grid_summary.json", fusion_grid)

    conditional = build_conditional_semantic_summary(b_records, pools_by_id)
    write_json(output_dir / "conditional_semantic_summary.json", conditional)

    anchor = build_anchor_then_dep_summary(b_records, pools_by_id)
    write_json(output_dir / "semantic_anchor_then_dep_summary.json", anchor)

    selected = fusion_grid["selected"]
    baseline_variant = {"name": "QwenOnly_dep_only_baseline", "variant": "qwen_only", "pool": "dep_only", "params": {}}
    selected_variant = {
        "name": selected["name"],
        "variant": selected["variant"],
        "pool": selected["pool"],
        "params": selected["params"],
    }
    baseline_records = _run_variant(b_records, pools_by_id, baseline_variant)
    selected_records = _run_variant(b_records, pools_by_id, selected_variant)
    bootstrap = build_bootstrap_ci(
        baseline_records,
        selected_records,
        resamples=args.bootstrap_resamples,
        random_seed=args.random_seed,
    )
    bootstrap.update(_top_win_loss_examples(baseline_records, selected_records))
    write_json(output_dir / "bootstrap_ci.json", bootstrap)

    final = {
        "status": "PASSED",
        "created_at_unix": time.time(),
        "method": "existing_cached_rerank_source_labeled_fusion",
        "n_queries": len(b_records),
        "constraints": {
            "local_server_started": False,
            "serve_sh_run": False,
            "public_endpoint_called": False,
            "model_downloads": False,
            "jixia_rerun": False,
            "gpu_required_for_this_existing_artifact_pass": False,
        },
        "recommendation": {
            "dep_semantic_recommended": bool(selected.get("recommended_by_rule")),
            "default_should_remain_dep_only": not bool(selected.get("recommended_by_rule")),
            "selected_variant": selected,
        },
        "artifacts": {
            "complementarity_diagnostics": str(output_dir / "complementarity_diagnostics.json"),
            "complementarity_examples": str(output_dir / "complementarity_examples.jsonl"),
            "source_labeled_pools": str(output_dir / "source_labeled_pools"),
            "features_fair810": str(output_dir / "features_fair810.jsonl"),
            "semantic_budget_sweep": str(output_dir / "semantic_budget_sweep.json"),
            "fusion_grid_summary": str(output_dir / "fusion_grid_summary.json"),
            "conditional_semantic_summary": str(output_dir / "conditional_semantic_summary.json"),
            "semantic_anchor_then_dep_summary": str(output_dir / "semantic_anchor_then_dep_summary.json"),
            "bootstrap_ci": str(output_dir / "bootstrap_ci.json"),
        },
        "notes": [
            "Semantic budget/fusion artifacts are computed over existing cached fair810 B/C/D/E reranked candidates.",
            "Missing semantic profiles are reported as skipped until source-labeled rerank pools are generated for them.",
        ],
    }
    write_json(output_dir / "summary.json", final)
    print(output_dir / "summary.json")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("run-existing")
    p.add_argument("--output-dir", default=str(OUTPUT_DIR))
    p.add_argument("--b-records", default=str(DEFAULT_B_RECORDS))
    p.add_argument("--c-records", default=str(DEFAULT_C_RECORDS))
    p.add_argument("--d-records", default=str(DEFAULT_D_RECORDS))
    p.add_argument("--e-records", default=str(DEFAULT_E_RECORDS))
    p.add_argument("--bootstrap-resamples", type=int, default=10_000)
    p.add_argument("--random-seed", type=int, default=20260626)
    p.set_defaults(func=run_all_existing)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
