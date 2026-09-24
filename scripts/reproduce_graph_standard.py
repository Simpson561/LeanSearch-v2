"""Graph-augmented standard-mode smoke/eval runner.

The live path uses the public LeanSearch endpoint as a standard-mode baseline
only, caches every response, and applies graph augmentation locally when a real
graph artifact is available. It never sends graph flags to the public service.

The fixture mode remains CPU-only and intentionally small; it proves the graph
path and artifact format without making network requests.
"""

from __future__ import annotations

import argparse
import json
import pickle
import statistics
import sys
import time
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from leansearchv2.eval.search_metrics import ndcg_at_k, recall_at_k
from leansearchv2.graph.artifact import GraphArtifact, GraphArtifactError, build_graph_artifact, load_graph_artifact
from leansearchv2.graph.augment import CandidateScore, augment_candidates
from leansearchv2.graph.config import GraphConfig, GraphEdgeWeights
from leansearchv2.graph.ppr import transition_matrix_from_adjacency
from leansearchv2.public_endpoint import (
    PUBLIC_ENDPOINT,
    PUBLIC_ENDPOINT_STATUS,
    PUBLIC_HEADERS,
    PublicEndpointClient,
    PublicEndpointResult,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = REPO_ROOT / "artifacts" / "graph_standard_eval.json"
PUBLIC_OUTPUT_DIR = REPO_ROOT / "artifacts" / "public_endpoint_graph_eval"
PUBLIC_CACHE_DIR = REPO_ROOT / "artifacts" / "public_endpoint_cache"
K_VALUES = [1, 5, 10, 50, 100]
QUERY_FIELDS = ["q1a_lean", "q1b_latex", "q1c_natural", "q2_slogan", "q3_nickname", "q4_special_case"]
DEPENDENCY_FIELDS = ["dependencies", "deps", "typeReferences", "valueReferences", "references"]
GRAPH_SKIPPED_MISSING = "SKIPPED_MISSING_REAL_GRAPH_ARTIFACT"
GRAPH_WEAK_NO_DEPS = "WEAK_GRAPH_NO_DEPENDENCIES"
GRAPH_TEXT_INFERRED = "REAL_GRAPH_TEXT_INFERRED_REFS"
GRAPH_STRUCTURED = "REAL_GRAPH_WITH_STRUCTURED_REFS"
GRAPH_JIXIA = "REAL_GRAPH_WITH_JIXIA_DEPENDENCIES"
DEFAULT_OFFICIAL_SCHEMA_REPORT = REPO_ROOT / "artifacts" / "jsonl_schema_inspection" / "official_released_jsonl_schema.json"


def _fixture_records() -> list[dict[str, Any]]:
    return [
        {
            "name": ["Alpha"],
            "module_name": ["Mathlib", "Tiny"],
            "kind": "theorem",
            "typeReferences": [["Beta"]],
            "isProp": True,
        },
        {
            "name": ["Beta"],
            "module_name": ["Mathlib", "Tiny"],
            "kind": "theorem",
            "typeReferences": [],
            "isProp": True,
        },
        {
            "name": ["Gamma"],
            "module_name": ["Mathlib", "Other"],
            "kind": "definition",
            "typeReferences": [],
            "valueReferences": [],
            "isProp": False,
        },
    ]


def _write_fixture_metadata(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        pickle.dump({"data": _fixture_records(), "embedding_dim": 2, "num_vectors": 3}, f)


def _names(artifact: GraphArtifact, candidates: list[CandidateScore]) -> list[str]:
    return [artifact.node_names[c.index] for c in candidates]


def _score_row(row: dict[str, Any], retrieved: list[str], mode: str) -> dict[str, Any]:
    gt = row["full_name"]
    return {
        "id": row["id"],
        "query": row["query"],
        "full_name": gt,
        "mode": mode,
        "retrieved": retrieved,
        "ndcg": {str(k): ndcg_at_k(retrieved, gt, k) for k in K_VALUES},
        "recall": {str(k): recall_at_k(retrieved, gt, k) for k in K_VALUES},
    }


def _summarize(records: list[dict[str, Any]]) -> dict[str, float | int]:
    out: dict[str, float | int] = {"n": len(records)}
    if not records:
        return out
    for k in K_VALUES:
        out[f"ndcg@{k}"] = sum(r["ndcg"][str(k)] for r in records) / len(records)
        out[f"recall@{k}"] = sum(r["recall"][str(k)] for r in records) / len(records)
    return out


def _rescue_loss(baseline: list[str], graph: list[str], gt: str, k: int) -> tuple[int, int]:
    base_hit = recall_at_k(baseline, gt, k) > 0
    graph_hit = recall_at_k(graph, gt, k) > 0
    rescued = int((not base_hit) and graph_hit)
    lost = int(base_hit and (not graph_hit))
    return rescued, lost


def _run_fixture_once(
    artifact: GraphArtifact,
    cfg: GraphConfig,
) -> tuple[list[CandidateScore], float]:
    baseline = [
        CandidateScore(index=0, standard_score=0.9, distance=0.1),
        CandidateScore(index=2, standard_score=0.4, distance=0.3),
    ]
    t0 = time.perf_counter()
    graph = augment_candidates(baseline, artifact=artifact, config=cfg, final_top_k=50)
    return graph, time.perf_counter() - t0


def _degree_summary(artifact: GraphArtifact, candidates: list[CandidateScore]) -> dict[str, float | int]:
    degrees = [
        artifact.in_degree[c.index] + artifact.out_degree[c.index]
        for c in candidates
        if c.index < len(artifact.in_degree)
    ]
    if not degrees:
        return {"average_node_degree_top50": 0.0, "high_degree_hub_frequency": 0}
    return {
        "average_node_degree_top50": sum(degrees) / len(degrees),
        "high_degree_hub_frequency": sum(1 for d in degrees if d >= 10),
    }


def _flatten_mathlibqr(bench: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for entry in bench:
        for qf in QUERY_FIELDS:
            query = (entry.get(qf) or "").strip()
            if not query:
                continue
            rows.append(
                {
                    "id": f"{entry['id']}_{qf}",
                    "original_id": entry["id"],
                    "query_type": qf,
                    "query": query,
                    "full_name": entry["full_name"],
                    "difficulty": entry.get("difficulty", ""),
                    "kind": entry.get("kind", ""),
                }
            )
    return rows


def _has_query_rows(payload: Any) -> bool:
    return isinstance(payload, list) and any(
        isinstance(entry, dict) and any((entry.get(field) or "").strip() for field in QUERY_FIELDS)
        for entry in payload
    )


def _resolve_query_benchmark(preferred_path: Path) -> Path:
    if preferred_path.exists():
        payload = json.loads(preferred_path.read_text())
        if _has_query_rows(payload):
            return preferred_path
    fallback = REPO_ROOT / "benchmark" / "MathlibQR.json"
    if fallback.exists():
        return fallback
    raise FileNotFoundError(f"No MathlibQR query benchmark found at {preferred_path} or {fallback}")


def _shared_declarations(shared_path: Path) -> set[str]:
    if not shared_path.exists():
        return set()
    payload = json.loads(shared_path.read_text())
    if isinstance(payload, dict):
        return {str(item) for item in payload.get("shared_declarations", [])}
    if isinstance(payload, list):
        return {str(item) for item in payload}
    return set()


def _select_rows(benchmark_path: Path, shared_path: Path, limit: int) -> tuple[list[dict[str, Any]], Path, set[str]]:
    query_benchmark = _resolve_query_benchmark(benchmark_path)
    bench_payload = json.loads(query_benchmark.read_text())
    rows = _flatten_mathlibqr(bench_payload)
    shared = _shared_declarations(shared_path)
    fair_rows = [row for row in rows if row["full_name"] in shared] if shared else rows
    selected = fair_rows[:limit]
    if not selected:
        selected = rows[:limit]
    if not selected:
        raise ValueError(f"No query rows found in {query_benchmark}")
    return selected, query_benchmark, shared


def _public_result_names(results: list[PublicEndpointResult]) -> list[str]:
    return [result.name for result in results if result.name]


def _public_result_rows(results: list[PublicEndpointResult]) -> list[dict[str, Any]]:
    rows = []
    for rank, result in enumerate(results, 1):
        rows.append(
            {
                "rank": rank,
                "name": result.name,
                "kind": result.kind,
                "score": result.score,
                "distance": result.distance,
                "statement": result.statement,
                "metadata": result.metadata,
            }
        )
    return rows


def _baseline_record(row: dict[str, Any], results: list[PublicEndpointResult]) -> dict[str, Any]:
    scored = _score_row(row, _public_result_names(results), "baseline")
    scored["difficulty"] = row.get("difficulty", "")
    scored["kind"] = row.get("kind", "")
    scored["query_type"] = row.get("query_type", "")
    scored["candidate_metadata"] = _public_result_rows(results)
    return scored


def _write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if records:
        path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n")
    else:
        path.write_text("")


def _score_for_graph_seed(result: PublicEndpointResult, rank: int) -> float:
    if result.score is not None and result.score > 0:
        return result.score
    if result.distance is not None and result.distance >= 0:
        return 1.0 / (1.0 + result.distance)
    return 1.0 / rank


def _public_results_to_candidates(
    results: list[PublicEndpointResult], artifact: GraphArtifact
) -> list[CandidateScore]:
    candidates: list[CandidateScore] = []
    seen: set[int] = set()
    for rank, result in enumerate(results, 1):
        index = artifact.name_to_node.get(result.name)
        if index is None or index in seen:
            continue
        seen.add(index)
        candidates.append(
            CandidateScore(
                index=index,
                standard_score=_score_for_graph_seed(result, rank),
                distance=result.distance if result.distance is not None else float(rank),
            )
        )
    return candidates


def _graph_candidate_metadata(artifact: GraphArtifact, candidates: list[CandidateScore]) -> list[dict[str, Any]]:
    return [
        {
            "name": artifact.node_names[c.index],
            "standard_score": c.standard_score,
            "graph_score": c.graph_score,
            "combined_score": c.combined_score,
            "seed_source": c.seed_source,
            "graph_evidence": c.graph_evidence,
        }
        for c in candidates
    ]


def _dependency_field_counts(artifact: GraphArtifact) -> dict[str, int]:
    counts = {field: 0 for field in DEPENDENCY_FIELDS}
    for record in artifact.node_records:
        for field in DEPENDENCY_FIELDS:
            if field in record and record.get(field) not in (None, [], ""):
                counts[field] += 1
    stats_counts = artifact.edge_stats.get("dependency_field_counts")
    if isinstance(stats_counts, dict):
        for field in DEPENDENCY_FIELDS:
            counts[field] = max(counts[field], int(stats_counts.get(field) or 0))
    return counts


def _edge_count_breakdown(artifact: GraphArtifact | None) -> dict[str, int]:
    if artifact is None:
        return {
            "structured_dependency_edge_count": 0,
            "text_inferred_edge_count": 0,
            "same_module_edge_count": 0,
            "reverse_edge_count": 0,
        }
    stats = artifact.edge_stats
    edge_counts = dict(stats.get("edge_counts") or {})
    dep_edges = int(edge_counts.get("dep") or 0)
    text_edges = int(stats.get("text_inferred_edge_count", stats.get("text_reference_edges", 0)) or 0)
    structured_edges = int(stats.get("structured_dependency_edge_count", max(0, dep_edges - text_edges)) or 0)
    return {
        "structured_dependency_edge_count": structured_edges,
        "text_inferred_edge_count": text_edges,
        "same_module_edge_count": int(stats.get("same_module_edge_count", edge_counts.get("same_module", 0)) or 0),
        "reverse_edge_count": int(stats.get("reverse_edge_count", edge_counts.get("rev_dep", 0)) or 0),
    }


def _dependency_source(artifact: GraphArtifact | None) -> str:
    if artifact is None:
        return "missing"
    explicit = artifact.edge_stats.get("dependency_source")
    if isinstance(explicit, str) and explicit:
        return explicit
    breakdown = _edge_count_breakdown(artifact)
    if breakdown["structured_dependency_edge_count"] > 0:
        return "structured_reference_fields"
    if breakdown["text_inferred_edge_count"] > 0:
        return "text_inferred_names"
    if breakdown["same_module_edge_count"] > 0:
        return "same_module_only"
    return "none"


def _classify_graph_artifact(artifact: GraphArtifact) -> str:
    source = _dependency_source(artifact)
    breakdown = _edge_count_breakdown(artifact)
    if source == "jixia_merged_jsonl" and breakdown["structured_dependency_edge_count"] > 0:
        return GRAPH_JIXIA
    if breakdown["structured_dependency_edge_count"] > 0:
        return GRAPH_STRUCTURED
    if breakdown["text_inferred_edge_count"] > 0:
        return GRAPH_TEXT_INFERRED
    return GRAPH_WEAK_NO_DEPS


def _official_jsonl_has_structured_refs(report_path: Path | None) -> bool | None:
    path = report_path or DEFAULT_OFFICIAL_SCHEMA_REPORT
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text())
    except Exception:
        return None
    value = payload.get("official_jsonl_has_structured_refs")
    return value if isinstance(value, bool) else None


def _load_real_graph_artifact(graph_artifact_dir: Path | None) -> tuple[GraphArtifact | None, str, str | None]:
    if graph_artifact_dir is None:
        return None, "MISSING", "no real graph artifact directory was supplied"
    graph_dir = Path(graph_artifact_dir)
    if not graph_dir.exists():
        return None, "MISSING", f"graph artifact directory does not exist: {graph_dir}"
    if "graph_standard_fixture" in graph_dir.parts:
        return None, "FIXTURE_ONLY", "fixture graph artifact is not acceptable for MathlibQR paired evaluation"
    try:
        artifact = load_graph_artifact(graph_dir)
    except GraphArtifactError as exc:
        return None, "MISSING", str(exc)
    return artifact, _classify_graph_artifact(artifact), None


def _graph_skip_diagnostics(
    *,
    graph_artifact_type: str,
    graph_skip_reason: str | None,
    dependency_counts: dict[str, int] | None = None,
    dependency_source: str = "missing",
    edge_breakdown: dict[str, int] | None = None,
) -> dict[str, Any]:
    breakdown = edge_breakdown or _edge_count_breakdown(None)
    diagnostics: dict[str, Any] = {
        "graph_eval_status": GRAPH_SKIPPED_MISSING,
        "graph_artifact_type": graph_artifact_type,
        "graph_skip_reason": graph_skip_reason,
        "dependency_source": dependency_source,
        **breakdown,
        "dependency_field_counts": dependency_counts or {field: 0 for field in DEPENDENCY_FIELDS},
        "graph_only_candidates@50": 0,
        "average_ppr_runtime_s": None,
        "p95_ppr_runtime_s": None,
        "average_node_degree_top50": None,
        "high_degree_hub_frequency": None,
        "rescued@10": 0,
        "lost@10": 0,
        "rescued@50": 0,
        "lost@50": 0,
        "rescued@100": 0,
        "lost@100": 0,
        "rescue_loss_ratio@50": None,
        "skipped_queries": None,
    }
    return diagnostics


def _run_graph_one(
    row: dict[str, Any],
    baseline_results: list[PublicEndpointResult],
    artifact: GraphArtifact,
    cfg: GraphConfig,
    final_top_k: int,
) -> tuple[dict[str, Any], list[CandidateScore], float, str | None]:
    seeds = _public_results_to_candidates(baseline_results, artifact)
    if not seeds:
        retrieved = _public_result_names(baseline_results)
        scored = _score_row(row, retrieved, "graph_augment")
        scored["graph_skipped_reason"] = "no_public_results_matched_graph_nodes"
        scored["candidate_metadata"] = []
        return scored, [], 0.0, "no_public_results_matched_graph_nodes"
    t0 = time.perf_counter()
    graph_candidates = augment_candidates(seeds, artifact=artifact, config=cfg, final_top_k=final_top_k)
    runtime = time.perf_counter() - t0
    retrieved = _names(artifact, graph_candidates)
    scored = _score_row(row, retrieved, "graph_augment")
    scored["difficulty"] = row.get("difficulty", "")
    scored["kind"] = row.get("kind", "")
    scored["query_type"] = row.get("query_type", "")
    scored["candidate_metadata"] = _graph_candidate_metadata(artifact, graph_candidates)
    return scored, graph_candidates, runtime, None


def _graph_diagnostics(
    *,
    artifact: GraphArtifact,
    baseline_records: list[dict[str, Any]],
    graph_records: list[dict[str, Any]],
    graph_candidates_by_id: dict[str, list[CandidateScore]],
    ppr_runtimes: list[float],
    skipped_reasons: list[str],
    graph_artifact_type: str,
) -> dict[str, Any]:
    graph_only_queries_50 = sum(
        1
        for candidates in graph_candidates_by_id.values()
        if any(candidate.seed_source == "graph_only" for candidate in candidates[:50])
    )
    diagnostics: dict[str, Any] = {
        "graph_eval_status": "PASSED",
        "graph_artifact_type": graph_artifact_type,
        "graph_skip_reason": None,
        "dependency_source": _dependency_source(artifact),
        **_edge_count_breakdown(artifact),
        "dependency_field_counts": _dependency_field_counts(artifact),
        "graph_only_candidates@50": sum(
            1
            for candidates in graph_candidates_by_id.values()
            for candidate in candidates[:50]
            if candidate.seed_source == "graph_only"
        ),
        "graph_only_queries@50": graph_only_queries_50,
        "graph_only_query_fraction@50": graph_only_queries_50 / len(graph_candidates_by_id) if graph_candidates_by_id else 0.0,
        "average_ppr_runtime_s": sum(ppr_runtimes) / len(ppr_runtimes) if ppr_runtimes else 0.0,
        "p95_ppr_runtime_s": (
            max(ppr_runtimes)
            if 0 < len(ppr_runtimes) < 20
            else (statistics.quantiles(ppr_runtimes, n=20)[18] if ppr_runtimes else 0.0)
        ),
        "skipped_queries": len(skipped_reasons),
        "skipped_query_reasons": skipped_reasons,
    }
    all_graph_candidates = [candidate for candidates in graph_candidates_by_id.values() for candidate in candidates[:50]]
    diagnostics.update(_degree_summary(artifact, all_graph_candidates))
    baseline_by_id = {record["id"]: record for record in baseline_records}
    for k in [10, 50, 100]:
        rescued = 0
        lost = 0
        for graph_rec in graph_records:
            base_rec = baseline_by_id[graph_rec["id"]]
            r, l = _rescue_loss(base_rec["retrieved"], graph_rec["retrieved"], graph_rec["full_name"], k)
            rescued += r
            lost += l
        diagnostics[f"rescued@{k}"] = rescued
        diagnostics[f"lost@{k}"] = lost
    diagnostics["rescue_loss_ratio@50"] = (
        None if diagnostics["lost@50"] == 0 else diagnostics["rescued@50"] / diagnostics["lost@50"]
    )
    return diagnostics


def _metric_deltas(
    baseline_summary: dict[str, float | int], graph_summary: dict[str, float | int] | None
) -> dict[str, float] | None:
    if graph_summary is None:
        return None
    return {
        key: float(graph_summary.get(key, 0.0)) - float(baseline_summary.get(key, 0.0))
        for key in ["ndcg@1", "ndcg@5", "ndcg@10", "recall@10", "recall@50", "recall@100"]
    }


def _slice_label(value: Any) -> str:
    text = str(value or "").strip()
    return text if text else "UNKNOWN"


def _slice_summaries(
    baseline_records: list[dict[str, Any]],
    graph_records: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    graph_by_id = {record["id"]: record for record in graph_records}
    slices: dict[str, dict[str, Any]] = {}
    for section, field in [
        ("difficulty", "difficulty"),
        ("query_type", "query_type"),
        ("kind", "kind"),
    ]:
        labels = sorted({_slice_label(record.get(field)) for record in baseline_records})
        section_rows: dict[str, Any] = {}
        for label in labels:
            baseline_group = [record for record in baseline_records if _slice_label(record.get(field)) == label]
            graph_group = [
                graph_by_id[record["id"]]
                for record in baseline_group
                if record["id"] in graph_by_id
            ]
            baseline_summary = _summarize(baseline_group)
            graph_summary = _summarize(graph_group) if graph_group else None
            section_rows[label] = {
                "baseline": baseline_summary,
                "graph_augment": graph_summary,
                "deltas": _metric_deltas(baseline_summary, graph_summary),
            }
        slices[section] = section_rows
    return slices


def _count_stats(values: list[int]) -> dict[str, Any]:
    if not values:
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
    median = statistics.median(values)
    if isinstance(median, float) and median.is_integer():
        median = int(median)
    return {
        "n": len(values),
        "min": min(values),
        "median": median,
        "mean": statistics.fmean(values),
        "max": max(values),
        "count_ge_10": sum(value >= 10 for value in values),
        "count_ge_50": sum(value >= 50 for value in values),
        "count_ge_100": sum(value >= 100 for value in values),
        "distribution": {str(value): values.count(value) for value in sorted(set(values))},
    }


def _candidate_metadata_for_names(names: list[str], *, seed_source: str = "standard") -> list[dict[str, Any]]:
    return [
        {
            "name": name,
            "rank": rank,
            "seed_source": seed_source,
        }
        for rank, name in enumerate(names, 1)
    ]


def _copy_candidate_metadata(item: dict[str, Any], *, rank: int, seed_source: str | None = None) -> dict[str, Any]:
    copied = dict(item)
    copied["rank"] = rank
    if seed_source is not None:
        copied["seed_source"] = seed_source
    elif "seed_source" not in copied:
        copied["seed_source"] = "standard"
    return copied


def _candidate_name(item: dict[str, Any]) -> str | None:
    name = item.get("name")
    return str(name) if name is not None else None


def _slot_composition_diagnostics(records: list[dict[str, Any]]) -> dict[str, Any]:
    graph_only_1_10: list[int] = []
    graph_only_11_50: list[int] = []
    graph_only_51_100: list[int] = []
    endpoint_11_50: list[int] = []
    endpoint_51_100: list[int] = []

    for record in records:
        metadata = record.get("candidate_metadata") or []
        band_1_10 = metadata[:10]
        band_11_50 = metadata[10:50]
        band_51_100 = metadata[50:100]

        def is_graph_only(item: dict[str, Any]) -> bool:
            return item.get("seed_source") == "graph_only"

        def is_endpoint(item: dict[str, Any]) -> bool:
            return not is_graph_only(item)

        graph_only_1_10.append(sum(1 for item in band_1_10 if is_graph_only(item)))
        graph_only_11_50.append(sum(1 for item in band_11_50 if is_graph_only(item)))
        graph_only_51_100.append(sum(1 for item in band_51_100 if is_graph_only(item)))
        endpoint_11_50.append(sum(1 for item in band_11_50 if is_endpoint(item)))
        endpoint_51_100.append(sum(1 for item in band_51_100 if is_endpoint(item)))

    return {
        "graph_only_count_ranks_1_10": _count_stats(graph_only_1_10),
        "graph_only_count_ranks_11_50": _count_stats(graph_only_11_50),
        "graph_only_count_ranks_51_100": _count_stats(graph_only_51_100),
        "endpoint_count_ranks_11_50": _count_stats(endpoint_11_50),
        "endpoint_count_ranks_51_100": _count_stats(endpoint_51_100),
    }


def _kind_bucket(kind: Any) -> str:
    text = str(kind or "").strip().lower()
    if text == "theorem":
        return "theorem"
    if text in {"def", "definition"}:
        return "def"
    if text == "instance" or "instance" in text:
        return "instance"
    return "other"


def _recall_value(summary: dict[str, float | int], key: str) -> float | None:
    value = summary.get(key)
    return float(value) if value is not None else None


def _ground_truth_kind_recall_diagnostics(
    baseline_records: list[dict[str, Any]],
    graph_records: list[dict[str, Any]],
) -> dict[str, Any]:
    graph_by_id = {record["id"]: record for record in graph_records}
    diagnostics: dict[str, Any] = {}
    for bucket in ["theorem", "def", "instance", "other"]:
        baseline_group = [record for record in baseline_records if _kind_bucket(record.get("kind")) == bucket]
        graph_group = [graph_by_id[record["id"]] for record in baseline_group if record["id"] in graph_by_id]
        baseline_summary = _summarize(baseline_group)
        graph_summary = _summarize(graph_group) if graph_group else {"n": 0}
        diagnostics[bucket] = {
            "ground_truth_declaration_count": baseline_summary.get("n", 0),
            "baseline_recall@50": _recall_value(baseline_summary, "recall@50"),
            "graph_recall@50": _recall_value(graph_summary, "recall@50"),
            "delta_recall@50": (
                None
                if "recall@50" not in graph_summary
                else float(graph_summary.get("recall@50", 0.0)) - float(baseline_summary.get("recall@50", 0.0))
            ),
            "baseline_available_recall@100": _recall_value(baseline_summary, "recall@100"),
            "graph_expanded_recall@100": _recall_value(graph_summary, "recall@100"),
            "delta_recall@100": (
                None
                if "recall@100" not in graph_summary
                else float(graph_summary.get("recall@100", 0.0)) - float(baseline_summary.get("recall@100", 0.0))
            ),
        }
    return diagnostics


def _cap_aware_interpretation(
    *,
    baseline_records: list[dict[str, Any]],
    graph_records: list[dict[str, Any]],
    endpoint_requested_num_results: int,
    ppr_configured_seed_top_n: int,
    ppr_actual_seed_counts: list[int],
    preserve_top_k: int,
    graph_expand_m: int,
    final_top_k: int,
) -> dict[str, Any]:
    baseline_counts = [len(record.get("retrieved") or []) for record in baseline_records]
    baseline_metadata_counts = [len(record.get("candidate_metadata") or []) for record in baseline_records]
    baseline_depth = _count_stats(baseline_counts)
    baseline_metadata_depth = _count_stats(baseline_metadata_counts)
    ppr_seed_depth = _count_stats(ppr_actual_seed_counts)
    baseline_summary = _summarize(baseline_records)
    graph_summary = _summarize(graph_records) if graph_records else None
    baseline_recall_50 = float(baseline_summary.get("recall@50", 0.0))
    baseline_recall_100 = float(baseline_summary.get("recall@100", 0.0))
    graph_recall_50 = None if graph_summary is None else float(graph_summary.get("recall@50", 0.0))
    graph_recall_100 = None if graph_summary is None else float(graph_summary.get("recall@100", 0.0))
    endpoint_has_true_top100 = baseline_depth["max"] >= 100
    slot_composition = _slot_composition_diagnostics(graph_records)
    kind_diagnostics = _ground_truth_kind_recall_diagnostics(baseline_records, graph_records)

    candidate_depth_audit = {
        "endpoint_requested_num_results": endpoint_requested_num_results,
        "endpoint_actual_min_results": baseline_depth["min"],
        "endpoint_actual_median_results": baseline_depth["median"],
        "endpoint_actual_max_results": baseline_depth["max"],
        "endpoint_has_true_top100": endpoint_has_true_top100,
        "baseline_candidate_count": baseline_depth,
        "baseline_candidate_metadata_count": baseline_metadata_depth,
        "baseline_candidate_count_matches_metadata_count_for_all_queries": baseline_counts == baseline_metadata_counts,
        "baseline_recall_at_100_is_true_endpoint_top100": endpoint_has_true_top100,
        "baseline_recall_at_100_interpretation": (
            "true_endpoint_top100_metric"
            if endpoint_has_true_top100
            else "available_depth_metric_capped_at_endpoint_top50"
        ),
        "baseline_available_recall@100": baseline_recall_100,
        "baseline_recall@50": baseline_recall_50,
        "ppr_configured_seed_top_n": ppr_configured_seed_top_n,
        "ppr_actual_seed_count": ppr_seed_depth,
        "ppr_actual_seed_count_min": ppr_seed_depth["min"],
        "ppr_actual_seed_count_median": ppr_seed_depth["median"],
        "ppr_actual_seed_count_max": ppr_seed_depth["max"],
        "preserve_top_k": preserve_top_k,
        "graph_expand_m": graph_expand_m,
        "final_top_k": final_top_k,
    }

    same_depth = {
        "metric": "same_depth_recall@50",
        "baseline": baseline_recall_50,
        "graph": graph_recall_50,
        "delta": None if graph_recall_50 is None else graph_recall_50 - baseline_recall_50,
        "interpretation": "Primary fair same-cutoff comparison over the endpoint-available top-50 depth.",
    }
    expanded_depth = {
        "metric": "expanded_depth_recall@100_from_endpoint_top50_seed",
        "graph": graph_recall_100,
        "baseline_available_recall@100": baseline_recall_100,
        "delta_vs_baseline_available_recall@100": (
            None if graph_recall_100 is None else graph_recall_100 - baseline_recall_100
        ),
        "interpretation": "Graph-expanded top-100 from endpoint-top-50 seeds; not a graph top-100 versus endpoint top-100 comparison.",
    }

    report: dict[str, Any] = {
        **candidate_depth_audit,
        "same_depth_recall@50": same_depth,
        "expanded_depth_recall@100_from_endpoint_top50_seed": expanded_depth,
        "baseline_available_recall@100": baseline_recall_100,
        "candidate_depth_audit": candidate_depth_audit,
        "slot_composition_diagnostics": slot_composition,
        "ground_truth_kind_recall_diagnostics": kind_diagnostics,
        "interpretation_note": (
            "Use ground-truth declarations for aggregate claims. Recall@50 is the primary same-cutoff comparison; "
            "Recall@100 is graph-expanded depth from endpoint-top-50 seeds because the endpoint returned only 50 results."
        ),
    }
    return report


def _append_only_records_from_replace_tail(
    baseline_records: list[dict[str, Any]],
    graph_records: list[dict[str, Any]],
    *,
    final_top_k: int = 100,
    preserve_top_k: int = 50,
) -> list[dict[str, Any]]:
    graph_by_id = {record["id"]: record for record in graph_records}
    append_records: list[dict[str, Any]] = []
    for baseline in baseline_records:
        graph = graph_by_id.get(baseline["id"])
        if graph is None:
            continue
        preserved_names = list((baseline.get("retrieved") or [])[:preserve_top_k])
        baseline_metadata = list(baseline.get("candidate_metadata") or [])
        if baseline_metadata:
            preserved_metadata = [
                _copy_candidate_metadata(item, rank=rank, seed_source="standard")
                for rank, item in enumerate(baseline_metadata[:preserve_top_k], 1)
            ]
        else:
            preserved_metadata = _candidate_metadata_for_names(preserved_names, seed_source="standard")

        seen = set(preserved_names)
        graph_only_metadata: list[dict[str, Any]] = []
        for item in graph.get("candidate_metadata") or []:
            if item.get("seed_source") != "graph_only":
                continue
            name = _candidate_name(item)
            if name is None or name in seen:
                continue
            seen.add(name)
            graph_only_metadata.append(
                _copy_candidate_metadata(
                    item,
                    rank=len(preserved_metadata) + len(graph_only_metadata) + 1,
                    seed_source="graph_only",
                )
            )
            if len(preserved_metadata) + len(graph_only_metadata) >= final_top_k:
                break

        metadata = preserved_metadata + graph_only_metadata
        retrieved = [str(item.get("name")) for item in metadata if item.get("name") is not None]
        row = {
            "id": baseline["id"],
            "query": baseline["query"],
            "full_name": baseline["full_name"],
        }
        record = _score_row(row, retrieved, "append_only_preserve_top50")
        for key in ["difficulty", "kind", "query_type"]:
            if key in baseline:
                record[key] = baseline[key]
        record["candidate_metadata"] = metadata
        append_records.append(record)
    return append_records


def _run_graph_batch(
    *,
    rows: list[dict[str, Any]],
    raw_results_by_id: dict[str, list[PublicEndpointResult]],
    artifact: GraphArtifact,
    cfg: GraphConfig,
    final_top_k: int,
) -> tuple[list[dict[str, Any]], dict[str, list[CandidateScore]], list[float], list[str]]:
    graph_records: list[dict[str, Any]] = []
    graph_candidates_by_id: dict[str, list[CandidateScore]] = {}
    ppr_runtimes: list[float] = []
    skipped_reasons: list[str] = []
    for row in rows:
        graph_rec, graph_candidates, runtime, skipped_reason = _run_graph_one(
            row,
            raw_results_by_id[row["id"]],
            artifact,
            cfg,
            final_top_k=final_top_k,
        )
        graph_records.append(graph_rec)
        graph_candidates_by_id[row["id"]] = graph_candidates
        if skipped_reason:
            skipped_reasons.append(skipped_reason)
        else:
            ppr_runtimes.append(runtime)
    return graph_records, graph_candidates_by_id, ppr_runtimes, skipped_reasons


def _filter_artifact_by_edge_types(artifact: GraphArtifact, allowed_edge_types: set[str]) -> GraphArtifact:
    adjacency: list[dict[int, float]] = [dict() for _ in artifact.node_names]
    edge_types: dict[tuple[int, int], list[str]] = {}
    edge_counts = {
        "dep": 0,
        "rev_dep": 0,
        "same_module": 0,
        "semantic_knn": 0,
        "co_premise": 0,
    }
    for (source, target), types in artifact.edge_types.items():
        kept = [edge_type for edge_type in types if edge_type in allowed_edge_types]
        if not kept:
            continue
        weight = artifact.adjacency[source].get(target, 0.0)
        if weight <= 0:
            continue
        adjacency[source][target] = weight
        edge_types[(source, target)] = kept
        for edge_type in kept:
            edge_counts[edge_type] = edge_counts.get(edge_type, 0) + 1
    out_degree = [len(neighbors) for neighbors in adjacency]
    in_degree = [0 for _ in artifact.node_names]
    for neighbors in adjacency:
        for target in neighbors:
            in_degree[target] += 1
    transition, dangling = transition_matrix_from_adjacency(adjacency)
    stats = dict(artifact.edge_stats)
    stats["num_edges"] = int(sum(len(neighbors) for neighbors in adjacency))
    stats["edge_counts"] = edge_counts
    stats["ablation_allowed_edge_types"] = sorted(allowed_edge_types)
    return GraphArtifact(
        adjacency=adjacency,
        node_names=artifact.node_names,
        node_records=artifact.node_records,
        name_to_node=artifact.name_to_node,
        edge_stats=stats,
        edge_types=edge_types,
        in_degree=in_degree,
        out_degree=out_degree,
        transition=transition,
        dangling=dangling,
    )


def _edge_type_ablation_report(
    *,
    run_ablation: bool,
    rows: list[dict[str, Any]],
    raw_results_by_id: dict[str, list[PublicEndpointResult]],
    baseline_records: list[dict[str, Any]],
    artifact: GraphArtifact | None,
    cfg: GraphConfig | None,
    final_top_k: int,
) -> dict[str, Any]:
    ablations = {
        "dep_only": {"dep"},
        "dep_rev_dep": {"dep", "rev_dep"},
        "dep_rev_dep_same_module": {"dep", "rev_dep", "same_module"},
    }
    if artifact is None or cfg is None:
        return {
            name: {"status": "SKIPPED_NO_GRAPH_ARTIFACT", "edge_types": sorted(edge_types)}
            for name, edge_types in ablations.items()
        }
    if not run_ablation:
        return {
            name: {"status": "NOT_RUN", "edge_types": sorted(edge_types)}
            for name, edge_types in ablations.items()
        }

    report: dict[str, Any] = {}
    baseline_summary = _summarize(baseline_records)
    for name, edge_types in ablations.items():
        filtered = _filter_artifact_by_edge_types(artifact, edge_types)
        if filtered.edge_stats.get("num_edges", 0) == 0:
            report[name] = {
                "status": "SKIPPED_NO_MATCHING_EDGES",
                "edge_types": sorted(edge_types),
                "num_edges": 0,
            }
            continue
        graph_records, candidates_by_id, runtimes, skipped = _run_graph_batch(
            rows=rows,
            raw_results_by_id=raw_results_by_id,
            artifact=filtered,
            cfg=cfg,
            final_top_k=final_top_k,
        )
        graph_summary = _summarize(graph_records)
        graph_only_queries_50 = sum(
            1
            for candidates in candidates_by_id.values()
            if any(candidate.seed_source == "graph_only" for candidate in candidates[:50])
        )
        report[name] = {
            "status": "PASSED",
            "edge_types": sorted(edge_types),
            "num_edges": filtered.edge_stats.get("num_edges", 0),
            "summary": graph_summary,
            "deltas": _metric_deltas(baseline_summary, graph_summary),
            "graph_only_candidates@50": sum(
                1
                for candidates in candidates_by_id.values()
                for candidate in candidates[:50]
                if candidate.seed_source == "graph_only"
            ),
            "graph_only_queries@50": graph_only_queries_50,
            "graph_only_query_fraction@50": graph_only_queries_50 / len(candidates_by_id) if candidates_by_id else 0.0,
            "average_ppr_runtime_s": sum(runtimes) / len(runtimes) if runtimes else 0.0,
            "skipped_queries": len(skipped),
        }
    return report


def _write_client_manifest(client: Any, path: Path) -> None:
    if hasattr(client, "write_manifest"):
        client.write_manifest(path)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"endpoint_status": PUBLIC_ENDPOINT_STATUS, "entries": []}, indent=2))


def run_public_endpoint_eval(
    *,
    benchmark_path: Path,
    shared_path: Path,
    output_dir: Path,
    cache_dir: Path,
    limit: int = 5,
    num_results: int = 100,
    rate_limit_s: float = 1.0,
    timeout_s: float = 60.0,
    endpoint: str = PUBLIC_ENDPOINT,
    graph_artifact_dir: Path | None = None,
    graph_alpha: float = 1.0,
    graph_beta: float = 1.0,
    graph_gamma: float = 0.05,
    graph_preserve_standard_top_k: int = 0,
    graph_only_slots_after_preserved: int = 0,
    graph_expand_m: int = 300,
    run_ablation: bool = False,
    official_jsonl_schema_report: Path | None = None,
    real_jixia_dependency_graph_status: str = "NOT_CHECKED",
    gpu_usage_status: str = "NOT_USED",
    cuda_visible_devices: str | None = None,
    local_rerank_attempted: bool = False,
    local_rerank_status: str = "NOT_REQUESTED",
    client_factory: Any = PublicEndpointClient,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    rows, query_benchmark, shared = _select_rows(benchmark_path, shared_path, limit)
    client = client_factory(
        cache_dir=cache_dir,
        endpoint=endpoint,
        rate_limit_s=rate_limit_s,
        timeout_s=timeout_s,
    )

    smoke_row = rows[0]
    smoke_results = client.search(smoke_row["query"], num_results=num_results)
    smoke_record = _baseline_record(smoke_row, smoke_results)
    smoke_payload = {
        "endpoint_status": PUBLIC_ENDPOINT_STATUS,
        "query": smoke_row,
        "num_results": num_results,
        "result_count": len(smoke_results),
        "baseline_record": smoke_record,
        "results": _public_result_rows(smoke_results),
    }
    smoke_path = output_dir / "smoke_result.json"
    smoke_path.write_text(json.dumps(smoke_payload, ensure_ascii=False, indent=2))

    raw_results_by_id: dict[str, list[PublicEndpointResult]] = {}
    baseline_records: list[dict[str, Any]] = []
    for row in rows:
        results = client.search(row["query"], num_results=num_results)
        raw_results_by_id[row["id"]] = results
        baseline_records.append(_baseline_record(row, results))

    baseline_jsonl = output_dir / "baseline_per_query.jsonl"
    _write_jsonl(baseline_jsonl, baseline_records)

    artifact, graph_artifact_type, graph_skip_reason = _load_real_graph_artifact(graph_artifact_dir)
    dependency_source = _dependency_source(artifact)
    edge_breakdown = _edge_count_breakdown(artifact)
    official_jsonl_has_structured_refs = _official_jsonl_has_structured_refs(official_jsonl_schema_report)
    graph_records: list[dict[str, Any]] = []
    graph_jsonl: Path | None = None
    graph_summary: dict[str, float | int] | None = None
    cfg: GraphConfig | None = None
    graph_candidates_by_id: dict[str, list[CandidateScore]] = {}
    ppr_actual_seed_counts: list[int] = []
    if artifact is None:
        graph_eval_status = GRAPH_SKIPPED_MISSING
        graph_diagnostics = _graph_skip_diagnostics(
            graph_artifact_type=graph_artifact_type,
            graph_skip_reason=graph_skip_reason,
            dependency_source=dependency_source,
            edge_breakdown=edge_breakdown,
        )
    else:
        graph_eval_status = "PASSED"
        cfg = GraphConfig(
            graph_augment=True,
            alpha=graph_alpha,
            beta=graph_beta,
            gamma=graph_gamma,
            preserve_standard_top_k=graph_preserve_standard_top_k,
            graph_only_slots_after_preserved=graph_only_slots_after_preserved,
            graph_expand_m=graph_expand_m,
        )
        ppr_actual_seed_counts = [
            len(_public_results_to_candidates(results, artifact))
            for results in raw_results_by_id.values()
        ]
        graph_records, graph_candidates_by_id, ppr_runtimes, skipped_reasons = _run_graph_batch(
            rows=rows,
            raw_results_by_id=raw_results_by_id,
            artifact=artifact,
            cfg=cfg,
            final_top_k=num_results,
        )
        graph_jsonl = output_dir / "graph_per_query.jsonl"
        _write_jsonl(graph_jsonl, graph_records)
        graph_summary = _summarize(graph_records)
        graph_diagnostics = _graph_diagnostics(
            artifact=artifact,
            baseline_records=baseline_records,
            graph_records=graph_records,
            graph_candidates_by_id=graph_candidates_by_id,
            ppr_runtimes=ppr_runtimes,
            skipped_reasons=skipped_reasons,
            graph_artifact_type=graph_artifact_type,
        )

    baseline_summary = _summarize(baseline_records)
    ppr_configured_seed_top_n = cfg.initial_top_n if cfg is not None else GraphConfig().initial_top_n
    cap_aware_metrics = _cap_aware_interpretation(
        baseline_records=baseline_records,
        graph_records=graph_records,
        endpoint_requested_num_results=num_results,
        ppr_configured_seed_top_n=ppr_configured_seed_top_n,
        ppr_actual_seed_counts=ppr_actual_seed_counts,
        preserve_top_k=graph_preserve_standard_top_k,
        graph_expand_m=graph_expand_m,
        final_top_k=num_results,
    )
    config_payload = {
        "endpoint_status": PUBLIC_ENDPOINT_STATUS,
        "endpoint": endpoint,
        "headers": PUBLIC_HEADERS,
        "cache_dir": str(cache_dir),
        "preferred_benchmark": str(benchmark_path),
        "query_benchmark": str(query_benchmark),
        "shared_declarations_file": str(shared_path),
        "shared_declarations_count": len(shared),
        "limit": limit,
        "evaluated_queries": len(rows),
        "num_results": num_results,
        "rate_limit_s": rate_limit_s,
        "timeout_s": timeout_s,
        "graph_artifact_dir": str(graph_artifact_dir) if graph_artifact_dir else None,
        "graph_artifact_type": graph_artifact_type,
        "dependency_source": dependency_source,
        **edge_breakdown,
        "official_jsonl_schema_report": str(official_jsonl_schema_report or DEFAULT_OFFICIAL_SCHEMA_REPORT),
        "official_jsonl_has_structured_refs": official_jsonl_has_structured_refs,
        "real_jixia_dependency_graph_status": real_jixia_dependency_graph_status,
        "gpu_usage_status": gpu_usage_status,
        "cuda_visible_devices": cuda_visible_devices,
        "local_rerank_attempted": local_rerank_attempted,
        "local_rerank_status": local_rerank_status,
        "graph_eval_status": graph_eval_status,
        "graph_alpha": graph_alpha,
        "graph_beta": graph_beta,
        "graph_gamma": graph_gamma,
        "graph_preserve_standard_top_k": graph_preserve_standard_top_k,
        "graph_only_slots_after_preserved": graph_only_slots_after_preserved,
        "graph_expand_m": graph_expand_m,
        "run_ablation": run_ablation,
    }
    config_path = output_dir / "config.json"
    config_path.write_text(json.dumps(config_payload, indent=2))

    cache_manifest_path = output_dir / "endpoint_cache_manifest.json"
    cache_dir_manifest_path = cache_dir / "manifest.json"
    _write_client_manifest(client, cache_manifest_path)
    _write_client_manifest(client, cache_dir_manifest_path)

    paths: dict[str, str] = {
        "smoke_result": str(smoke_path),
        "baseline_jsonl": str(baseline_jsonl),
        "config": str(config_path),
        "endpoint_cache_manifest": str(cache_manifest_path),
        "cache_manifest": str(cache_dir_manifest_path),
    }
    if graph_jsonl is not None:
        paths["graph_jsonl"] = str(graph_jsonl)

    graph_diagnostics["slot_composition_diagnostics"] = cap_aware_metrics["slot_composition_diagnostics"]
    graph_diagnostics["ablation_by_edge_type"] = _edge_type_ablation_report(
        run_ablation=run_ablation,
        rows=rows,
        raw_results_by_id=raw_results_by_id,
        baseline_records=baseline_records,
        artifact=artifact,
        cfg=cfg,
        final_top_k=num_results,
    )

    summary_path = output_dir / "summary.json"
    paths["summary"] = str(summary_path)

    report = {
        "endpoint_status": PUBLIC_ENDPOINT_STATUS,
        "graph_eval_status": graph_eval_status,
        "graph_artifact_type": graph_artifact_type,
        "dependency_source": dependency_source,
        **edge_breakdown,
        "official_jsonl_has_structured_refs": official_jsonl_has_structured_refs,
        "real_jixia_dependency_graph_status": real_jixia_dependency_graph_status,
        "gpu_usage_status": gpu_usage_status,
        "cuda_visible_devices": cuda_visible_devices,
        "local_rerank_attempted": local_rerank_attempted,
        "local_rerank_status": local_rerank_status,
        "graph_skip_reason": graph_skip_reason,
        "endpoint_requested_num_results": cap_aware_metrics["endpoint_requested_num_results"],
        "endpoint_actual_min_results": cap_aware_metrics["endpoint_actual_min_results"],
        "endpoint_actual_median_results": cap_aware_metrics["endpoint_actual_median_results"],
        "endpoint_actual_max_results": cap_aware_metrics["endpoint_actual_max_results"],
        "endpoint_has_true_top100": cap_aware_metrics["endpoint_has_true_top100"],
        "ppr_configured_seed_top_n": cap_aware_metrics["ppr_configured_seed_top_n"],
        "ppr_actual_seed_count_min": cap_aware_metrics["ppr_actual_seed_count_min"],
        "ppr_actual_seed_count_median": cap_aware_metrics["ppr_actual_seed_count_median"],
        "ppr_actual_seed_count_max": cap_aware_metrics["ppr_actual_seed_count_max"],
        "preserve_top_k": cap_aware_metrics["preserve_top_k"],
        "graph_expand_m": cap_aware_metrics["graph_expand_m"],
        "final_top_k": cap_aware_metrics["final_top_k"],
        "same_depth_recall@50": cap_aware_metrics["same_depth_recall@50"],
        "expanded_depth_recall@100_from_endpoint_top50_seed": cap_aware_metrics[
            "expanded_depth_recall@100_from_endpoint_top50_seed"
        ],
        "baseline_available_recall@100": cap_aware_metrics["baseline_available_recall@100"],
        "candidate_depth_audit": cap_aware_metrics["candidate_depth_audit"],
        "slot_composition_diagnostics": cap_aware_metrics["slot_composition_diagnostics"],
        "ground_truth_kind_recall_diagnostics": cap_aware_metrics["ground_truth_kind_recall_diagnostics"],
        "cap_aware_metrics": cap_aware_metrics,
        "benchmark": {
            "name": "MathlibQR",
            "preferred_path": str(benchmark_path),
            "query_path": str(query_benchmark),
            "shared_path": str(shared_path),
            "selection": "first shared declarations after flattening" if shared else "first flattened rows",
        },
        "paths": paths,
        "summary": {
            "baseline": baseline_summary,
            "graph_augment": graph_summary,
            "graph_plus_rerank": None,
        },
        "deltas": _metric_deltas(baseline_summary, graph_summary),
        "graph_plus_rerank_deltas": None,
        "slices": _slice_summaries(baseline_records, graph_records),
        "kind_sliced_recall_diagnostics": cap_aware_metrics["ground_truth_kind_recall_diagnostics"],
        "graph_diagnostics": graph_diagnostics,
        "per_query": baseline_records + graph_records,
    }
    summary_path.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    return report


def run_endpoint_sync(**kwargs: Any) -> dict[str, Any]:
    """Compatibility wrapper for older local calls; now runs public baseline eval."""
    return run_public_endpoint_eval(**kwargs)


def run_fixture(output_path: Path) -> dict[str, Any]:
    artifact_root = output_path.parent / "graph_standard_fixture"
    metadata_path = artifact_root / "metadata.pkl"
    graph_dir = artifact_root / "graph"
    _write_fixture_metadata(metadata_path)

    row = {
        "id": "fixture_beta_dependency",
        "query": "result reached through a dependency edge",
        "full_name": "Beta",
    }
    baseline_candidates = [
        CandidateScore(index=0, standard_score=0.9, distance=0.1),
        CandidateScore(index=2, standard_score=0.4, distance=0.3),
    ]

    ablation_configs = {
        "dep_only": GraphConfig(
            graph_augment=True,
            graph_expand_m=10,
            final_top_k=50,
            beta=5.0,
            gamma=0.0,
            edge_weights=GraphEdgeWeights(dep=1.0, rev_dep=0.0, same_module=0.0),
        ),
        "dep_rev_dep": GraphConfig(
            graph_augment=True,
            graph_expand_m=10,
            final_top_k=50,
            beta=5.0,
            gamma=0.0,
            edge_weights=GraphEdgeWeights(dep=1.0, rev_dep=0.7, same_module=0.0),
        ),
        "dep_rev_dep_same_module": GraphConfig(
            graph_augment=True,
            graph_expand_m=10,
            final_top_k=50,
            beta=5.0,
            gamma=0.0,
        ),
    }

    ablations: dict[str, Any] = {}
    ppr_runtimes: list[float] = []
    final_artifact: GraphArtifact | None = None
    final_graph_candidates: list[CandidateScore] = []
    for name, cfg in ablation_configs.items():
        artifact = build_graph_artifact(metadata_path, graph_dir / name, cfg)
        graph_candidates, runtime = _run_fixture_once(artifact, cfg)
        ppr_runtimes.append(runtime)
        retrieved = _names(artifact, graph_candidates)
        rec = _score_row(row, retrieved, "graph_augment")
        ablations[name] = {
            "metrics": _summarize([rec]),
            "retrieved": retrieved,
            "graph_only_candidates@50": sum(1 for c in graph_candidates[:50] if c.seed_source == "graph_only"),
        }
        final_artifact = artifact
        final_graph_candidates = graph_candidates

    assert final_artifact is not None
    baseline_retrieved = _names(final_artifact, baseline_candidates)
    graph_retrieved = _names(final_artifact, final_graph_candidates)
    baseline_rec = _score_row(row, baseline_retrieved, "baseline")
    graph_rec = _score_row(row, graph_retrieved, "graph_augment")
    graph_rec["candidate_metadata"] = [
        {
            "name": final_artifact.node_names[c.index],
            "graph_score": c.graph_score,
            "seed_source": c.seed_source,
            "graph_evidence": c.graph_evidence,
        }
        for c in final_graph_candidates
    ]

    diagnostics: dict[str, Any] = {
        "graph_only_candidates@50": sum(1 for c in final_graph_candidates[:50] if c.seed_source == "graph_only"),
        "average_ppr_runtime_s": sum(ppr_runtimes) / len(ppr_runtimes),
        "p95_ppr_runtime_s": max(ppr_runtimes) if len(ppr_runtimes) < 20 else statistics.quantiles(ppr_runtimes, n=20)[18],
        "ablation_by_edge_type": ablations,
    }
    diagnostics.update(_degree_summary(final_artifact, final_graph_candidates[:50]))
    for k in [10, 50, 100]:
        rescued, lost = _rescue_loss(baseline_retrieved, graph_retrieved, row["full_name"], k)
        diagnostics[f"rescued@{k}"] = rescued
        diagnostics[f"lost@{k}"] = lost
    diagnostics["rescue_loss_ratio@50"] = (
        None if diagnostics["lost@50"] == 0 else diagnostics["rescued@50"] / diagnostics["lost@50"]
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    baseline_jsonl = output_path.with_name("graph_standard_baseline.jsonl")
    graph_jsonl = output_path.with_name("graph_standard_graph.jsonl")
    baseline_jsonl.write_text(json.dumps(baseline_rec, ensure_ascii=False) + "\n")
    graph_jsonl.write_text(json.dumps(graph_rec, ensure_ascii=False) + "\n")

    report = {
        "benchmark": "fixture",
        "note": "CPU-only fixture smoke eval; full MathlibQR paired evaluation requires real corpus metadata.",
        "seed": 0,
        "paths": {
            "baseline_jsonl": str(baseline_jsonl),
            "graph_jsonl": str(graph_jsonl),
            "graph_artifact_dir": str(graph_dir / "dep_rev_dep_same_module"),
        },
        "summary": {
            "baseline": _summarize([baseline_rec]),
            "graph_augment": _summarize([graph_rec]),
        },
        "deltas": {
            key: _summarize([graph_rec]).get(key, 0.0) - _summarize([baseline_rec]).get(key, 0.0)
            for key in ["ndcg@1", "ndcg@5", "ndcg@10", "recall@10", "recall@50", "recall@100"]
        },
        "graph_diagnostics": diagnostics,
        "per_query": [baseline_rec, graph_rec],
    }
    output_path.write_text(json.dumps(report, indent=2))
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fixture", action="store_true", help="Run CPU-only tiny fixture eval")
    parser.add_argument("--benchmark", type=str, default=str(REPO_ROOT / "benchmark" / "MathlibQR_shared171.json"))
    parser.add_argument("--shared", type=str, default=str(REPO_ROOT / "benchmark" / "MathlibQR_shared171.json"))
    parser.add_argument("--output", type=str, default=str(DEFAULT_OUTPUT), help="Fixture summary path")
    parser.add_argument("--output-dir", type=str, default=str(PUBLIC_OUTPUT_DIR), help="Public eval artifact directory")
    parser.add_argument("--cache-dir", type=str, default=str(PUBLIC_CACHE_DIR), help="Public endpoint response cache")
    parser.add_argument("--limit", type=int, default=5, help="Number of flattened benchmark queries")
    parser.add_argument("--num-results", type=int, default=100, help="Public endpoint num_results")
    parser.add_argument("--rate-limit-s", type=float, default=1.0)
    parser.add_argument("--timeout-s", type=float, default=60.0)
    parser.add_argument("--endpoint", default=PUBLIC_ENDPOINT)
    parser.add_argument("--graph-artifact-dir", default="")
    parser.add_argument("--graph-alpha", type=float, default=1.0)
    parser.add_argument("--graph-beta", type=float, default=1.0)
    parser.add_argument("--graph-gamma", type=float, default=0.05)
    parser.add_argument("--graph-preserve-standard-top-k", type=int, default=0)
    parser.add_argument("--graph-only-slots-after-preserved", type=int, default=0)
    parser.add_argument("--graph-expand-m", type=int, default=300)
    parser.add_argument("--run-ablation", action="store_true", help="Run edge-type ablation diagnostics")
    parser.add_argument("--official-jsonl-schema-report", default=str(DEFAULT_OFFICIAL_SCHEMA_REPORT))
    parser.add_argument("--real-jixia-dependency-graph-status", default="NOT_CHECKED")
    parser.add_argument("--gpu-usage-status", default="NOT_USED")
    parser.add_argument("--cuda-visible-devices", default="")
    parser.add_argument("--local-rerank-status", default="NOT_REQUESTED")
    parser.add_argument("--local-rerank-attempted", action="store_true")
    parser.add_argument("--smoke", action="store_true", help="Deprecated; public eval always writes smoke_result.json")
    parser.add_argument("--top-k", type=int, default=100, help="Deprecated compatibility option")
    parser.add_argument("--retrieve-k", type=int, default=200, help="Deprecated compatibility option")
    args = parser.parse_args()
    if args.fixture:
        report = run_fixture(Path(args.output))
        output = args.output
    else:
        graph_artifact_dir = Path(args.graph_artifact_dir) if args.graph_artifact_dir else None
        report = run_public_endpoint_eval(
            benchmark_path=Path(args.benchmark),
            shared_path=Path(args.shared),
            output_dir=Path(args.output_dir),
            cache_dir=Path(args.cache_dir),
            limit=args.limit,
            num_results=args.num_results,
            rate_limit_s=args.rate_limit_s,
            timeout_s=args.timeout_s,
            endpoint=args.endpoint,
            graph_artifact_dir=graph_artifact_dir,
            graph_alpha=args.graph_alpha,
            graph_beta=args.graph_beta,
            graph_gamma=args.graph_gamma,
            graph_preserve_standard_top_k=args.graph_preserve_standard_top_k,
            graph_only_slots_after_preserved=args.graph_only_slots_after_preserved,
            graph_expand_m=args.graph_expand_m,
            run_ablation=args.run_ablation,
            official_jsonl_schema_report=Path(args.official_jsonl_schema_report) if args.official_jsonl_schema_report else None,
            real_jixia_dependency_graph_status=args.real_jixia_dependency_graph_status,
            gpu_usage_status=args.gpu_usage_status,
            cuda_visible_devices=args.cuda_visible_devices or None,
            local_rerank_attempted=args.local_rerank_attempted,
            local_rerank_status=args.local_rerank_status,
        )
        output = report["paths"]["summary"]
    print(
        json.dumps(
            {
                "output": output,
                "endpoint_status": report.get("endpoint_status"),
                "graph_eval_status": report.get("graph_eval_status"),
                "summary": report["summary"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
