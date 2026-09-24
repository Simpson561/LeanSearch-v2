"""Build paper-aligned MathlibQR standard-mode summaries from cached rows.

This script is intentionally offline: it reads existing per-query JSONL files,
recomputes paper metrics, and writes summaries/diagnostics. It does not start a
server, call the public endpoint, or rescore reranker pairs.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import random
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from leansearchv2.eval.search_metrics import ndcg_at_k, recall_at_k


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RERANK_DIR = REPO_ROOT / "artifacts/public_endpoint_graph_eval_fair810_semantic_knn_gpu5_rerank"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "artifacts/mathlibqr_standard_paper_aligned"
DEFAULT_RERANKER_MODEL_PATH = "/data2/yihan/models/Qwen3-Reranker-8B"
DEFAULT_EMBEDDING_MODEL_PATH = Path("/data2/yihan/models/Qwen3-Embedding-8B")
DEFAULT_CUVS_INDEX_DIR = REPO_ROOT / "data/cuvs/mathlib-v4.28.0-rc1"
K_VALUES = [1, 5, 10, 50, 100]
PAPER_METRICS = ["ndcg@1", "ndcg@5", "ndcg@10", "ndcg@50", "recall@10", "recall@50", "recall@100"]
EPS = 1e-12

SYSTEM_FILES = {
    "A_public_order_baseline": "public_order_baseline_per_query.jsonl",
    "B_local_rerank_endpoint_top50": "local_rerank_endpoint_top50_per_query.jsonl",
    "C_local_rerank_dep_only": "local_rerank_dep_only_per_query.jsonl",
    "D_local_rerank_semantic_only": "local_rerank_semantic_only_per_query.jsonl",
    "E_local_rerank_dep_semantic": "local_rerank_dep_semantic_per_query.jsonl",
}

SYSTEM_DESCRIPTIONS = {
    "A_public_order_baseline": "Cached public endpoint order, actual top50.",
    "B_local_rerank_endpoint_top50": "Public endpoint actual top50 reranked locally by Qwen3-Reranker-8B.",
    "C_local_rerank_dep_only": (
        "Public endpoint actual top50 plus dep-only Jixia graph-expanded candidates, "
        "reranked locally by Qwen3-Reranker-8B."
    ),
    "D_local_rerank_semantic_only": (
        "Public endpoint actual top50 plus semantic kNN graph-expanded candidates, "
        "reranked locally by Qwen3-Reranker-8B."
    ),
    "E_local_rerank_dep_semantic": (
        "Public endpoint actual top50 plus dep-only and semantic kNN candidates, "
        "reranked locally by Qwen3-Reranker-8B."
    ),
}

QUERY_STYLE_LABELS = {
    "q1a_lean": "Lean",
    "q1b_latex": "LaTeX",
    "q1c_natural": "plain text",
    "q2_slogan": "slogan",
    "q3_nickname": "nickname",
    "q4_special_case": "special case",
}


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def _metric_key(metric: str) -> tuple[str, str]:
    family, k = metric.split("@", 1)
    return family, k


def score_record(record: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of a per-query row with all standard paper metrics."""
    retrieved = list(record.get("retrieved") or [])
    gt = str(record.get("full_name", ""))
    out = dict(record)
    out["retrieved"] = retrieved
    out["ndcg"] = {str(k): ndcg_at_k(retrieved, gt, k) for k in K_VALUES}
    out["recall"] = {str(k): recall_at_k(retrieved, gt, k) for k in K_VALUES}
    return out


def _scored_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [score_record(record) for record in records]


def metric_value(record: dict[str, Any], metric: str) -> float:
    family, k = _metric_key(metric)
    existing = record.get(family, {})
    if isinstance(existing, dict) and k in existing:
        return float(existing[k])
    scored = score_record(record)
    return float(scored[family][k])


def summarize_records(records: list[dict[str, Any]]) -> dict[str, float | int]:
    scored = _scored_records(records)
    out: dict[str, float | int] = {"n": len(scored)}
    if not scored:
        for k in K_VALUES:
            out[f"ndcg@{k}"] = 0.0
            out[f"recall@{k}"] = 0.0
        return out
    for k in K_VALUES:
        out[f"ndcg@{k}"] = sum(float(record["ndcg"][str(k)]) for record in scored) / len(scored)
        out[f"recall@{k}"] = sum(float(record["recall"][str(k)]) for record in scored) / len(scored)
    return out


def paper_metrics(summary: dict[str, Any]) -> dict[str, float]:
    return {metric: float(summary.get(metric, 0.0)) for metric in PAPER_METRICS}


def delta_metrics(after: dict[str, Any], before: dict[str, Any]) -> dict[str, float]:
    return {metric: float(after.get(metric, 0.0)) - float(before.get(metric, 0.0)) for metric in PAPER_METRICS}


def _candidate_depth_stats(records: list[dict[str, Any]]) -> dict[str, float | int | dict[str, int]]:
    counts = [len(record.get("retrieved") or []) for record in records]
    if not counts:
        return {
            "n": 0,
            "min": 0,
            "median": 0,
            "mean": 0.0,
            "max": 0,
            "count_ge_10": 0,
            "count_ge_50": 0,
            "count_ge_100": 0,
            "distribution": {},
        }
    median = statistics.median(counts)
    if isinstance(median, float) and median.is_integer():
        median = int(median)
    return {
        "n": len(counts),
        "min": min(counts),
        "median": median,
        "mean": sum(counts) / len(counts),
        "max": max(counts),
        "count_ge_10": sum(1 for count in counts if count >= 10),
        "count_ge_50": sum(1 for count in counts if count >= 50),
        "count_ge_100": sum(1 for count in counts if count >= 100),
        "distribution": {str(k): v for k, v in sorted(Counter(counts).items())},
    }


def _system_name_for_per_query(path: Path) -> str:
    name = path.name
    if name == "baseline_per_query.jsonl":
        return "baseline"
    if name == "graph_per_query.jsonl":
        return "graph_augment"
    return name.removesuffix("_per_query.jsonl")


def _insert_system_summary(data: dict[str, Any], system: str, summary: dict[str, float | int]) -> None:
    if system in {"baseline", "graph_augment"}:
        data.setdefault("summary", {})[system] = summary
    elif system == "public_order_baseline":
        target = data.setdefault("public_order_baseline", {})
        if isinstance(target, dict):
            target["summary"] = summary
        else:
            data["public_order_baseline"] = {"summary": summary}
    elif system.startswith("local_rerank_"):
        data.setdefault("profiles", {}).setdefault(system, {})["summary"] = summary
    else:
        data.setdefault("per_query_system_summaries", {})[system] = summary


def _update_known_deltas(data: dict[str, Any], summaries: dict[str, dict[str, float | int]]) -> None:
    if "baseline" in summaries and "graph_augment" in summaries:
        data["deltas"] = delta_metrics(summaries["graph_augment"], summaries["baseline"])
    comparisons = {
        "B_minus_A": ("local_rerank_endpoint_top50", "public_order_baseline"),
        "C_minus_B": ("local_rerank_dep_only", "local_rerank_endpoint_top50"),
        "D_minus_B": ("local_rerank_semantic_only", "local_rerank_endpoint_top50"),
        "E_minus_C": ("local_rerank_dep_semantic", "local_rerank_dep_only"),
        "E_minus_B": ("local_rerank_dep_semantic", "local_rerank_endpoint_top50"),
        "E_minus_A": ("local_rerank_dep_semantic", "public_order_baseline"),
    }
    for name, (after, before) in comparisons.items():
        if after in summaries and before in summaries:
            data.setdefault("deltas", {})[name] = delta_metrics(summaries[after], summaries[before])


def backfill_summary_from_per_query(summary_path: Path) -> dict[str, Any]:
    """Refresh a summary.json from sibling/subdir per-query ranked files."""
    data = _read_json(summary_path)
    root = summary_path.parent
    summaries: dict[str, dict[str, float | int]] = {}
    records_by_system: dict[str, list[dict[str, Any]]] = {}

    for path in sorted(root.glob("*_per_query.jsonl")):
        system = _system_name_for_per_query(path)
        records = read_jsonl(path)
        records_by_system[system] = records
        summary = summarize_records(records)
        summaries[system] = summary
        _insert_system_summary(data, system, summary)

    for path in sorted(root.glob("*/graph_per_query.jsonl")):
        profile = path.parent.name
        records = read_jsonl(path)
        records_by_system[profile] = records
        summary = summarize_records(records)
        summaries[profile] = summary
        data.setdefault("profiles", {}).setdefault(profile, {})["summary"] = summary

    _update_known_deltas(data, summaries)

    baseline_records = records_by_system.get("baseline") or records_by_system.get("public_order_baseline")
    if baseline_records:
        depth = _candidate_depth_stats(baseline_records)
        data.setdefault("endpoint_actual_min_results", depth["min"])
        data.setdefault("endpoint_actual_median_results", depth["median"])
        data.setdefault("endpoint_actual_max_results", depth["max"])
        data.setdefault("endpoint_has_true_top100", False)
        data.setdefault("endpoint_requested_num_results", 100)

    systems_payload = {name: paper_metrics(summary) for name, summary in sorted(summaries.items())}
    data["paper_aligned_metrics"] = {
        "status": "PASSED",
        "metric_names": PAPER_METRICS,
        "systems": systems_payload,
        "source": "recomputed_from_existing_per_query_ranked_jsonl",
    }
    _write_json(summary_path, data)
    return data


def backfill_default_summaries(repo_root: Path = REPO_ROOT) -> list[str]:
    paths = [
        repo_root / "artifacts/public_endpoint_graph_eval_fair810_jixia_graph/summary.json",
        repo_root / "artifacts/public_endpoint_graph_eval_fair810_jixia_graph_append_only/summary.json",
        repo_root / "artifacts/public_endpoint_graph_eval_fair810_edge_ablation/summary.json",
        repo_root / "artifacts/public_endpoint_graph_eval_fair810_semantic_knn_ablation/summary.json",
        repo_root / "artifacts/public_endpoint_graph_eval_fair810_semantic_knn_gpu5_rerank/summary.json",
    ]
    guardrail_root = repo_root / "artifacts/public_endpoint_graph_eval_fair810_semantic_knn_gpu5_rerank/guardrails"
    if guardrail_root.exists():
        paths.extend(sorted(guardrail_root.glob("*/summary.json")))

    written: list[str] = []
    for path in paths:
        if path.exists():
            backfill_summary_from_per_query(path)
            written.append(str(path.relative_to(repo_root)))
    return written


def _load_system_records(rerank_dir: Path) -> dict[str, list[dict[str, Any]]]:
    systems: dict[str, list[dict[str, Any]]] = {}
    for system, filename in SYSTEM_FILES.items():
        path = rerank_dir / filename
        if path.exists():
            systems[system] = _scored_records(read_jsonl(path))
    missing_required = [
        system for system in ["A_public_order_baseline", "B_local_rerank_endpoint_top50", "C_local_rerank_dep_only"]
        if system not in systems
    ]
    if missing_required:
        raise FileNotFoundError(f"Missing required per-query files for systems: {missing_required}")
    return systems


def _records_by_id(records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {str(record["id"]): record for record in records}


def _rank_of(record: dict[str, Any], name: str) -> int | None:
    for idx, candidate in enumerate(record.get("retrieved") or [], 1):
        if candidate == name:
            return idx
    return None


def _normalize_source_label(raw: str) -> str:
    if raw in {"endpoint", "standard", "public_endpoint"}:
        return "endpoint"
    if raw in {"endpoint_and_graph"}:
        return "endpoint_and_graph"
    if raw:
        return "graph_only"
    return "unknown"


def source_label_for_candidate(record: dict[str, Any], name: str) -> str:
    labels: set[str] = set()
    for meta in record.get("candidate_metadata") or []:
        if meta.get("name") != name:
            continue
        labels.add(_normalize_source_label(str(meta.get("source") or meta.get("seed_source") or "")))
    if "endpoint" in labels and "graph_only" in labels:
        return "endpoint_and_graph"
    if "endpoint_and_graph" in labels:
        return "endpoint_and_graph"
    if "graph_only" in labels:
        return "graph_only"
    if "endpoint" in labels:
        return "endpoint"
    return "not_retrieved" if _rank_of(record, name) is None else "unknown"


def _has_graph_only_in_topk(record: dict[str, Any], k: int) -> bool:
    for name in (record.get("retrieved") or [])[:k]:
        if source_label_for_candidate(record, name) == "graph_only":
            return True
    return False


def _compact_example(b_record: dict[str, Any], c_record: dict[str, Any]) -> dict[str, Any]:
    gt = str(b_record["full_name"])
    return {
        "id": b_record.get("id"),
        "query": b_record.get("query"),
        "ground_truth_declaration": gt,
        "B_top10_names": list(b_record.get("retrieved") or [])[:10],
        "C_top10_names": list(c_record.get("retrieved") or [])[:10],
        "ground_truth_rank_in_B": _rank_of(b_record, gt),
        "ground_truth_rank_in_C": _rank_of(c_record, gt),
        "source_label_of_ground_truth_candidate_in_C": source_label_for_candidate(c_record, gt),
        "ndcg@1_delta": metric_value(c_record, "ndcg@1") - metric_value(b_record, "ndcg@1"),
        "ndcg@5_delta": metric_value(c_record, "ndcg@5") - metric_value(b_record, "ndcg@5"),
        "ndcg@10_delta": metric_value(c_record, "ndcg@10") - metric_value(b_record, "ndcg@10"),
    }


def build_head_metric_diagnostics(systems: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    b_by_id = _records_by_id(systems["B_local_rerank_endpoint_top50"])
    c_by_id = _records_by_id(systems["C_local_rerank_dep_only"])
    common_ids = [record["id"] for record in systems["B_local_rerank_endpoint_top50"] if record["id"] in c_by_id]
    by_metric: dict[str, dict[str, Any]] = {}
    all_examples: list[dict[str, Any]] = []

    for metric in ["ndcg@1", "ndcg@5", "ndcg@10"]:
        wins: list[dict[str, Any]] = []
        losses: list[dict[str, Any]] = []
        ties = 0
        for query_id in common_ids:
            b_record = b_by_id[query_id]
            c_record = c_by_id[query_id]
            delta = metric_value(c_record, metric) - metric_value(b_record, metric)
            if delta > EPS:
                wins.append(_compact_example(b_record, c_record))
            elif delta < -EPS:
                losses.append(_compact_example(b_record, c_record))
            else:
                ties += 1
        by_metric[metric] = {
            "wins": len(wins),
            "losses": len(losses),
            "ties": ties,
            "queries_where_C_improves": wins,
            "queries_where_C_hurts": losses,
        }

    for query_id in common_ids:
        example = _compact_example(b_by_id[query_id], c_by_id[query_id])
        all_examples.append(example)

    ndcg5_sorted = sorted(all_examples, key=lambda item: item["ndcg@5_delta"], reverse=True)
    wins_top20 = [item for item in ndcg5_sorted if item["ndcg@5_delta"] > EPS][:20]
    losses_top20 = [item for item in reversed(ndcg5_sorted) if item["ndcg@5_delta"] < -EPS][:20]

    wins_with_graph_gt = sum(
        1
        for item in all_examples
        if item["ndcg@5_delta"] > EPS
        and item["ground_truth_rank_in_C"] is not None
        and item["ground_truth_rank_in_C"] <= 5
        and item["source_label_of_ground_truth_candidate_in_C"] == "graph_only"
    )
    losses_with_graph_displacement = sum(
        1
        for item in all_examples
        if item["ndcg@5_delta"] < -EPS and _has_graph_only_in_topk(c_by_id[item["id"]], 5)
    )

    return {
        "status": "PASSED",
        "comparison": "C_local_rerank_dep_only_minus_B_local_rerank_endpoint_top50",
        "metric_names": ["ndcg@1", "ndcg@5", "ndcg@10"],
        "win_loss_tie_counts": {
            metric: {
                "wins": payload["wins"],
                "losses": payload["losses"],
                "ties": payload["ties"],
            }
            for metric, payload in by_metric.items()
        },
        "queries_where_C_improves_ndcg@1": by_metric["ndcg@1"]["queries_where_C_improves"],
        "queries_where_C_hurts_ndcg@1": by_metric["ndcg@1"]["queries_where_C_hurts"],
        "queries_where_C_improves_ndcg@5": by_metric["ndcg@5"]["queries_where_C_improves"],
        "queries_where_C_hurts_ndcg@5": by_metric["ndcg@5"]["queries_where_C_hurts"],
        "top20_largest_ndcg@5_wins": wins_top20,
        "top20_largest_ndcg@5_losses": losses_top20,
        "graph_only_candidate_diagnostics": {
            "ndcg@5_wins_with_graph_only_ground_truth_entering_top5": wins_with_graph_gt,
            "ndcg@5_losses_with_graph_only_candidate_in_C_top5": losses_with_graph_displacement,
        },
    }


def _kind_slice(kind: str) -> str:
    normalized = (kind or "").strip().lower()
    if normalized == "theorem":
        return "theorem"
    if normalized in {"def", "definition"}:
        return "def"
    if normalized == "instance":
        return "instance"
    return "other"


def _slice_payload(
    systems: dict[str, list[dict[str, Any]]],
    query_ids: list[str],
) -> dict[str, Any]:
    payload: dict[str, Any] = {"n": len(query_ids), "systems": {}}
    ids = set(query_ids)
    for system, records in systems.items():
        selected = [record for record in records if record.get("id") in ids]
        payload["systems"][system] = paper_metrics(summarize_records(selected))
    return payload


def build_slice_summary(systems: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    canonical_systems = {
        key: systems[key]
        for key in ["A_public_order_baseline", "B_local_rerank_endpoint_top50", "C_local_rerank_dep_only"]
        if key in systems
    }
    reference = next(iter(canonical_systems.values()))
    missing_fields = {
        "difficulty": sum(1 for record in reference if not record.get("difficulty")),
        "kind": sum(1 for record in reference if not record.get("kind")),
        "query_type": sum(1 for record in reference if not record.get("query_type")),
    }
    slices: dict[str, Any] = {
        "difficulty": {},
        "ground_truth_kind": {},
        "query_style": {},
    }

    for label in ["Easy", "Hard"]:
        ids = [record["id"] for record in reference if record.get("difficulty") == label]
        slices["difficulty"][label] = _slice_payload(canonical_systems, ids)

    for label in ["theorem", "def", "instance", "other"]:
        ids = [record["id"] for record in reference if _kind_slice(str(record.get("kind", ""))) == label]
        slices["ground_truth_kind"][label] = _slice_payload(canonical_systems, ids)

    for raw, label in QUERY_STYLE_LABELS.items():
        ids = [record["id"] for record in reference if record.get("query_type") == raw]
        slices["query_style"][label] = _slice_payload(canonical_systems, ids)

    unavailable = [field for field, count in missing_fields.items() if count]
    return {
        "status": "SKIPPED_MISSING_SLICE_LABELS" if unavailable else "PASSED",
        "metric_names": PAPER_METRICS,
        "missing_slice_labels": missing_fields,
        "unavailable_label_fields": unavailable,
        "raw_label_counts": {
            "difficulty": dict(Counter(str(record.get("difficulty", "")) for record in reference)),
            "kind": dict(Counter(str(record.get("kind", "")) for record in reference)),
            "query_type": dict(Counter(str(record.get("query_type", "")) for record in reference)),
        },
        "slices": slices,
    }


def build_bootstrap_ci(
    systems: dict[str, list[dict[str, Any]]],
    *,
    resamples: int,
    random_seed: int,
) -> dict[str, Any]:
    b_by_id = _records_by_id(systems["B_local_rerank_endpoint_top50"])
    c_by_id = _records_by_id(systems["C_local_rerank_dep_only"])
    ids = [record["id"] for record in systems["B_local_rerank_endpoint_top50"] if record["id"] in c_by_id]
    rng = random.Random(random_seed)
    metrics: dict[str, Any] = {}
    for metric in PAPER_METRICS:
        deltas = [metric_value(c_by_id[query_id], metric) - metric_value(b_by_id[query_id], metric) for query_id in ids]
        n = len(deltas)
        if not n:
            metrics[metric] = {
                "mean_delta": 0.0,
                "ci95": [0.0, 0.0],
                "wins": 0,
                "losses": 0,
                "ties": 0,
            }
            continue
        means = []
        for _ in range(resamples):
            means.append(sum(deltas[rng.randrange(n)] for _ in range(n)) / n)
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
    return {
        "status": "PASSED",
        "comparison": "C_local_rerank_dep_only_minus_B_local_rerank_endpoint_top50",
        "n_queries": len(ids),
        "resamples": resamples,
        "random_seed": random_seed,
        "metrics": metrics,
    }


def _local_paper_style_status() -> dict[str, Any]:
    if not DEFAULT_EMBEDDING_MODEL_PATH.exists():
        return {
            "attempted": False,
            "status": "SKIPPED_LOCAL_PAPER_STYLE_STANDARD_EMBEDDING_MODEL_MISSING",
            "reason": f"Missing local embedding model at {DEFAULT_EMBEDDING_MODEL_PATH}.",
        }
    if not DEFAULT_CUVS_INDEX_DIR.exists():
        return {
            "attempted": False,
            "status": "SKIPPED_LOCAL_PAPER_STYLE_STANDARD_CUVS_QUERY_UNAVAILABLE",
            "reason": f"Missing local cuVS index directory at {DEFAULT_CUVS_INDEX_DIR}.",
        }
    if importlib.util.find_spec("cuvs") is None:
        return {
            "attempted": False,
            "status": "SKIPPED_LOCAL_PAPER_STYLE_STANDARD_CUVS_QUERY_UNAVAILABLE",
            "reason": "The local cuVS Python query backend is not importable in this environment.",
        }
    return {
        "attempted": False,
        "status": "SKIPPED_LOCAL_PAPER_STYLE_STANDARD_OPTIONAL_NOT_ATTEMPTED",
        "reason": (
            "Sections A-G were completed from cached artifacts. The optional local paper-style run was not "
            "introduced here because the existing local standard pipeline assigns the embedding model to "
            "cuda:0 and reranker replicas to later visible GPUs; under the goal constraint only physical "
            "GPU5 may be visible, so there is no validated one-GPU local embedding+cuVS+reranker runner in "
            "this repository path."
        ),
    }


def _source_summary_field(source_summary: dict[str, Any], key: str, default: Any = None) -> Any:
    if key in source_summary:
        return source_summary[key]
    return default


def write_paper_aligned_artifacts(
    *,
    rerank_dir: Path = DEFAULT_RERANK_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    bootstrap_resamples: int = 10_000,
    random_seed: int = 20260626,
) -> dict[str, Any]:
    rerank_dir = rerank_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    systems = _load_system_records(rerank_dir)
    source_summary_path = rerank_dir / "summary.json"
    source_summary = _read_json(source_summary_path) if source_summary_path.exists() else {}

    summaries = {system: summarize_records(records) for system, records in systems.items()}
    system_payload = {
        system: {
            "label": system.split("_", 1)[1],
            "description": SYSTEM_DESCRIPTIONS.get(system, ""),
            "source_per_query_jsonl": str((rerank_dir / SYSTEM_FILES[system]).relative_to(REPO_ROOT))
            if (rerank_dir / SYSTEM_FILES[system]).is_relative_to(REPO_ROOT)
            else str(rerank_dir / SYSTEM_FILES[system]),
            "metrics": paper_metrics(summary),
        }
        for system, summary in summaries.items()
    }

    comparisons = {
        "B_minus_A": ("B_local_rerank_endpoint_top50", "A_public_order_baseline"),
        "C_minus_B": ("C_local_rerank_dep_only", "B_local_rerank_endpoint_top50"),
        "D_minus_B": ("D_local_rerank_semantic_only", "B_local_rerank_endpoint_top50"),
        "E_minus_C": ("E_local_rerank_dep_semantic", "C_local_rerank_dep_only"),
        "E_minus_B": ("E_local_rerank_dep_semantic", "B_local_rerank_endpoint_top50"),
    }
    deltas = {
        name: delta_metrics(summaries[after], summaries[before])
        for name, (after, before) in comparisons.items()
        if after in summaries and before in summaries
    }

    baseline_depth = _candidate_depth_stats(systems["A_public_order_baseline"])
    summary = {
        "status": "PASSED",
        "benchmark": "MathlibQR",
        "fair_subset": "MathlibQR shared171 declarations flattened over non-empty query fields; fair810 has 810 query rows.",
        "n_queries": len(systems["A_public_order_baseline"]),
        "metric_names": PAPER_METRICS,
        "systems": system_payload,
        "deltas": deltas,
        "primary_comparison": {
            "name": "C_minus_B",
            "interpretation": (
                "Dep-only graph-expanded candidates plus the same local Qwen reranker versus "
                "the endpoint-top50-only local rerank baseline."
            ),
            "metrics": deltas.get("C_minus_B", {}),
        },
        "secondary_comparisons": [name for name in ["B_minus_A", "D_minus_B", "E_minus_C", "E_minus_B"] if name in deltas],
        "endpoint_requested_num_results": int(_source_summary_field(source_summary, "endpoint_requested_num_results", 100)),
        "endpoint_actual_min_results": baseline_depth["min"],
        "endpoint_actual_median_results": baseline_depth["median"],
        "endpoint_actual_max_results": baseline_depth["max"],
        "endpoint_has_true_top100": False,
        "cap_aware_interpretation": {
            "baseline_available_recall@100": system_payload["A_public_order_baseline"]["metrics"]["recall@100"],
            "same_depth_recall@50_is_primary_public_endpoint_comparison": True,
            "expanded_depth_recall@100_from_endpoint_top50_seed": (
                "Graph-expanded Recall@100 starts from endpoint-top50 seeds because the endpoint returned 50 rows."
            ),
            "do_not_describe_as_graph_top100_vs_endpoint_top100": True,
        },
        "graph_artifact_path": _source_summary_field(
            source_summary,
            "dep_graph_artifact",
            "artifacts/graph_standard_real/jixia_merged_graph_dep_only",
        ),
        "graph_edge_profile": "dep_only",
        "reranker_model_path": _source_summary_field(source_summary, "reranker_model_path", DEFAULT_RERANKER_MODEL_PATH),
        "gpu_device": _source_summary_field(
            source_summary,
            "gpu_device_used",
            _source_summary_field(source_summary, "CUDA_VISIBLE_DEVICES", "5"),
        ),
        "public_endpoint_called": False,
        "cached_public_endpoint_rows_used": True,
        "source_rerank_summary_json": str(source_summary_path.relative_to(REPO_ROOT))
        if source_summary_path.is_relative_to(REPO_ROOT)
        else str(source_summary_path),
        "paper_reference_only": {
            "label": "LeanSearch v2 rerank paper Table 1 reference only",
            "metrics": {
                "ndcg@1": 0.470,
                "ndcg@5": 0.601,
                "ndcg@10": 0.623,
                "ndcg@50": None,
                "recall@10": 0.780,
                "recall@50": 0.847,
                "recall@100": 0.858,
            },
            "not_exact_reproduction_reasons": [
                "The public endpoint returned only 50 candidates per query.",
                "The public endpoint deployment may differ from the paper local setup.",
                "System B reranks endpoint top50 rather than a locally reproduced embedding-retrieval candidate pool.",
            ],
        },
        "local_paper_style_standard_reproduction": _local_paper_style_status(),
        "recommendation": {
            "graph_edge_profile": "dep_only",
            "graph_artifact": "artifacts/graph_standard_real/jixia_merged_graph_dep_only",
            "ranking": "Qwen3-Reranker-8B over endpoint actual top50 plus graph-expanded candidates",
            "semantic_knn_default": False,
        },
    }

    head = build_head_metric_diagnostics(systems)
    slice_summary = build_slice_summary(systems)
    bootstrap = build_bootstrap_ci(systems, resamples=bootstrap_resamples, random_seed=random_seed)
    _write_json(output_dir / "head_metric_diagnostics.json", head)
    _write_json(output_dir / "slice_summary.json", slice_summary)
    _write_json(output_dir / "bootstrap_ci.json", bootstrap)
    summary["diagnostic_artifacts"] = {
        "head_metric_diagnostics": str((output_dir / "head_metric_diagnostics.json").relative_to(REPO_ROOT))
        if (output_dir / "head_metric_diagnostics.json").is_relative_to(REPO_ROOT)
        else str(output_dir / "head_metric_diagnostics.json"),
        "slice_summary": str((output_dir / "slice_summary.json").relative_to(REPO_ROOT))
        if (output_dir / "slice_summary.json").is_relative_to(REPO_ROOT)
        else str(output_dir / "slice_summary.json"),
        "bootstrap_ci": str((output_dir / "bootstrap_ci.json").relative_to(REPO_ROOT))
        if (output_dir / "bootstrap_ci.json").is_relative_to(REPO_ROOT)
        else str(output_dir / "bootstrap_ci.json"),
    }
    _write_json(output_dir / "summary.json", summary)
    return summary


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rerank-dir", type=Path, default=DEFAULT_RERANK_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--bootstrap-resamples", type=int, default=10_000)
    parser.add_argument("--random-seed", type=int, default=20260626)
    parser.add_argument("--skip-backfill", action="store_true")
    parser.add_argument("--backfill-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    written = [] if args.skip_backfill else backfill_default_summaries()
    if args.backfill_only:
        print(json.dumps({"backfilled_summary_paths": written}, indent=2, sort_keys=True))
        return
    summary = write_paper_aligned_artifacts(
        rerank_dir=args.rerank_dir,
        output_dir=args.output_dir,
        bootstrap_resamples=args.bootstrap_resamples,
        random_seed=args.random_seed,
    )
    summary["backfilled_summary_paths"] = written
    _write_json(args.output_dir / "summary.json", summary)
    print(json.dumps({"summary": str(args.output_dir / "summary.json"), "backfilled_summary_paths": written}, indent=2))


if __name__ == "__main__":
    main()
