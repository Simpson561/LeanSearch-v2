# SPDX-License-Identifier: MIT
"""Semantic kNN graph artifact helpers."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .artifact import GraphArtifact, _write_artifact, declaration_name
from .ppr import transition_matrix_from_adjacency


_EDGE_TYPES = ("dep", "rev_dep", "same_module", "semantic_knn", "co_premise")


def _edge_count_template() -> dict[str, int]:
    return {edge_type: 0 for edge_type in _EDGE_TYPES}


def _neighbor_name_score(item: Any) -> tuple[str, float]:
    if isinstance(item, dict):
        return str(item.get("name") or item.get("target")), float(item.get("score", item.get("similarity", 1.0)))
    if isinstance(item, (list, tuple)) and item:
        name = str(item[0])
        score = float(item[1]) if len(item) > 1 else 1.0
        return name, score
    return str(item), 1.0


def _filtered_neighbors(
    source_name: str,
    raw_neighbors: Iterable[Any],
    *,
    official_names: set[str],
    k: int,
    threshold: float,
) -> list[tuple[str, float]]:
    seen: set[str] = set()
    filtered: list[tuple[str, float]] = []
    for item in raw_neighbors:
        target_name, score = _neighbor_name_score(item)
        if (
            target_name == source_name
            or target_name in seen
            or target_name not in official_names
            or score < threshold
        ):
            continue
        seen.add(target_name)
        filtered.append((target_name, score))
        if len(filtered) >= k:
            break
    return filtered


def _quantiles(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {key: None for key in ["min", "p25", "p50", "p75", "p95", "max"]}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "min": float(np.min(arr)),
        "p25": float(np.quantile(arr, 0.25)),
        "p50": float(np.quantile(arr, 0.50)),
        "p75": float(np.quantile(arr, 0.75)),
        "p95": float(np.quantile(arr, 0.95)),
        "max": float(np.max(arr)),
    }


def _degree_quantiles(out_degree: list[int]) -> dict[str, float | int | None]:
    if not out_degree:
        return {"p50": None, "p90": None, "p99": None}
    arr = np.asarray(out_degree, dtype=np.float64)
    return {
        "p50": float(np.quantile(arr, 0.50)),
        "p90": float(np.quantile(arr, 0.90)),
        "p99": float(np.quantile(arr, 0.99)),
    }


def _artifact_from_edges(
    *,
    records: list[dict[str, Any]],
    node_names: list[str],
    adjacency: list[dict[int, float]],
    edge_types: dict[tuple[int, int], set[str]],
    edge_stats: dict[str, Any],
    output_dir: Path,
) -> GraphArtifact:
    out_degree = [len(neighbors) for neighbors in adjacency]
    in_degree = [0 for _ in records]
    for neighbors in adjacency:
        for target in neighbors:
            in_degree[target] += 1
    transition, dangling = transition_matrix_from_adjacency(adjacency)
    artifact = GraphArtifact(
        adjacency=adjacency,
        node_names=node_names,
        node_records=records,
        name_to_node={name: i for i, name in enumerate(node_names)},
        edge_stats=edge_stats,
        edge_types={key: sorted(value) for key, value in edge_types.items()},
        in_degree=in_degree,
        out_degree=out_degree,
        transition=transition,
        dangling=dangling,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_artifact(artifact, output_dir)
    return artifact


def build_semantic_knn_artifact(
    records: list[dict[str, Any]],
    neighbors_by_name: dict[str, Iterable[Any]],
    output_dir: str | Path,
    *,
    k: int = 16,
    mutual: bool = False,
    threshold: float = 0.0,
    embedding_model_path: str,
    embedding_manifest_path: str,
    semantic_source: str = "qwen3_embedding_8b_local",
) -> GraphArtifact:
    """Build a semantic-only graph artifact from precomputed nearest neighbors."""
    node_names = [declaration_name(record, i) for i, record in enumerate(records)]
    official_names = set(node_names)
    name_to_node = {name: i for i, name in enumerate(node_names)}
    filtered_by_source = {
        source: _filtered_neighbors(
            source,
            neighbors_by_name.get(source, []),
            official_names=official_names,
            k=k,
            threshold=threshold,
        )
        for source in node_names
    }

    raw_directed_edge_count = sum(len(neighbors) for neighbors in filtered_by_source.values())
    adjacency: list[dict[int, float]] = [dict() for _ in records]
    edge_types: dict[tuple[int, int], set[str]] = defaultdict(set)
    similarities: list[float] = []
    for source_name, neighbors in filtered_by_source.items():
        source = name_to_node[source_name]
        for target_name, similarity in neighbors:
            if mutual and source_name not in {name for name, _ in filtered_by_source.get(target_name, [])}:
                continue
            target = name_to_node[target_name]
            adjacency[source][target] = float(similarity)
            edge_types[(source, target)].add("semantic_knn")
            similarities.append(float(similarity))

    edge_counts = _edge_count_template()
    edge_counts["semantic_knn"] = sum(len(neighbors) for neighbors in adjacency)
    out_degree = [len(neighbors) for neighbors in adjacency]
    degree_quantiles = _degree_quantiles(out_degree)
    edge_stats: dict[str, Any] = {
        "num_nodes": len(records),
        "num_edges": edge_counts["semantic_knn"],
        "edge_counts": edge_counts,
        "edge_weights": {
            "dep": 0.0,
            "rev_dep": 0.0,
            "same_module": 0.0,
            "semantic_knn": 1.0,
            "co_premise": 0.0,
        },
        "graph_artifact_type": "SEMANTIC_KNN_GRAPH",
        "dependency_source": "none",
        "semantic_source": semantic_source,
        "semantic_knn_k": k,
        "semantic_knn_mutual": bool(mutual),
        "semantic_knn_threshold": threshold,
        "semantic_knn_raw_directed_edge_count": raw_directed_edge_count,
        "semantic_knn_edge_count": edge_counts["semantic_knn"],
        "semantic_knn_average_degree": (
            edge_counts["semantic_knn"] / len(records) if records else 0.0
        ),
        "semantic_knn_degree_p50": degree_quantiles["p50"],
        "semantic_knn_degree_p90": degree_quantiles["p90"],
        "semantic_knn_degree_p99": degree_quantiles["p99"],
        "semantic_knn_similarity_quantiles": _quantiles(similarities),
        "semantic_knn_mutual_retention_rate": (
            edge_counts["semantic_knn"] / raw_directed_edge_count if raw_directed_edge_count else 0.0
        ),
        "embedding_model_path": embedding_model_path,
        "embedding_manifest_path": embedding_manifest_path,
        "structured_dependency_edge_count": 0,
        "text_inferred_edge_count": 0,
        "reverse_edge_count": 0,
        "same_module_edge_count": 0,
        "co_premise_edge_count": 0,
    }
    return _artifact_from_edges(
        records=records,
        node_names=node_names,
        adjacency=adjacency,
        edge_types=edge_types,
        edge_stats=edge_stats,
        output_dir=Path(output_dir),
    )


def build_mixed_graph_artifact(
    base_artifact: GraphArtifact,
    semantic_artifact: GraphArtifact,
    output_dir: str | Path,
    *,
    semantic_weight: float,
    graph_artifact_type: str = "MIXED_DEP_ONLY_SEMANTIC_KNN_GRAPH",
) -> GraphArtifact:
    """Combine an existing dependency graph artifact with semantic kNN edges."""
    if base_artifact.node_names != semantic_artifact.node_names:
        raise ValueError("base and semantic artifacts must use identical node ordering")

    adjacency: list[dict[int, float]] = [dict(neighbors) for neighbors in base_artifact.adjacency]
    edge_types: dict[tuple[int, int], set[str]] = defaultdict(set)
    for key, values in base_artifact.edge_types.items():
        edge_types[key].update(values)

    edge_counts = _edge_count_template()
    for key, value in (base_artifact.edge_stats.get("edge_counts") or {}).items():
        if key in edge_counts:
            edge_counts[key] = int(value)

    for source, neighbors in enumerate(semantic_artifact.adjacency):
        for target, similarity in neighbors.items():
            adjacency[source][target] = adjacency[source].get(target, 0.0) + semantic_weight * float(similarity)
            edge_types[(source, target)].add("semantic_knn")
            edge_counts["semantic_knn"] += 1

    edge_weights = dict(base_artifact.edge_stats.get("edge_weights") or {})
    edge_weights.setdefault("dep", 0.0)
    edge_weights.setdefault("rev_dep", 0.0)
    edge_weights.setdefault("same_module", 0.0)
    edge_weights.setdefault("co_premise", 0.0)
    edge_weights["semantic_knn"] = float(semantic_weight)

    edge_stats: dict[str, Any] = {
        **base_artifact.edge_stats,
        "num_nodes": len(base_artifact.node_names),
        "num_edges": int(sum(len(neighbors) for neighbors in adjacency)),
        "edge_counts": edge_counts,
        "edge_weights": edge_weights,
        "graph_artifact_type": graph_artifact_type,
        "dependency_source": base_artifact.edge_stats.get("dependency_source", "unknown"),
        "semantic_source": semantic_artifact.edge_stats.get("semantic_source", "unknown"),
        "semantic_knn_edge_count": edge_counts["semantic_knn"],
        "semantic_knn_weight": float(semantic_weight),
        "semantic_artifact_type": semantic_artifact.edge_stats.get("graph_artifact_type"),
        "semantic_embedding_model_path": semantic_artifact.edge_stats.get("embedding_model_path"),
        "semantic_embedding_manifest_path": semantic_artifact.edge_stats.get("embedding_manifest_path"),
        "reverse_edge_count": edge_counts["rev_dep"],
        "same_module_edge_count": edge_counts["same_module"],
        "co_premise_edge_count": edge_counts["co_premise"],
        "text_inferred_edge_count": int(base_artifact.edge_stats.get("text_inferred_edge_count", 0) or 0),
    }
    return _artifact_from_edges(
        records=base_artifact.node_records,
        node_names=base_artifact.node_names,
        adjacency=adjacency,
        edge_types=edge_types,
        edge_stats=edge_stats,
        output_dir=Path(output_dir),
    )
