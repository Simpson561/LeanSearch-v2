"""Deterministic, bounded declaration-graph expansion for proof tools."""

from __future__ import annotations

from collections import defaultdict
from typing import Any


INTENTS = ("prerequisites", "concept", "generalization", "bridge")
TOP_K_VALUES = (10, 20, 50)


def _record_name(record: dict[str, Any]) -> str:
    value = record.get("name")
    return ".".join(str(x) for x in value) if isinstance(value, list) else str(value or "")


def _kind_multiplier(intent: str, kind: str) -> float:
    normalized = kind.lower()
    if intent == "concept":
        return 1.5 if normalized in {"definition", "class", "structure", "inductive"} else 1.0
    if intent in {"generalization", "bridge"}:
        return 1.25 if normalized in {"theorem", "lemma"} else 1.0
    return 1.0


def expand_declaration_graph(
    *,
    artifact: Any,
    metadata: list[dict[str, Any]],
    reverse_adjacency: Any,
    seeds: list[str],
    intent: str,
    max_hops: int,
    top_k: int,
) -> list[dict[str, Any]]:
    """Expand 1--2 hops using only the artifact's stored ``dep`` relation.

    ``reverse_adjacency`` is the CSR transpose view of the existing directed
    adjacency.  It is not an additional graph edge family.
    """

    if not 1 <= len(seeds) <= 3 or any(type(seed) is not str or not seed for seed in seeds):
        raise ValueError("seeds must contain 1 to 3 non-empty declaration names")
    if len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be distinct")
    if intent not in INTENTS:
        raise ValueError(f"intent must be one of: {', '.join(INTENTS)}")
    if max_hops not in {1, 2}:
        raise ValueError("max_hops must be 1 or 2")
    if top_k not in TOP_K_VALUES:
        raise ValueError("top_k must be 10, 20, or 50")
    missing = [seed for seed in seeds if seed not in artifact.name_to_node]
    if missing:
        raise ValueError("unknown declaration seed(s): " + ", ".join(missing))

    directions = {
        "prerequisites": (("dependency", 1.0),),
        "concept": (("dependency", 1.0),),
        "generalization": (("dependent", 1.0),),
        "bridge": (("dependency", 1.0), ("dependent", 1.0)),
    }[intent]
    seed_nodes = {artifact.name_to_node[name] for name in seeds}
    scores: dict[int, float] = defaultdict(float)
    reached_by: dict[int, set[str]] = defaultdict(set)
    best: dict[int, tuple[float, str, int, str]] = {}

    def neighbors(node: int, relation: str) -> list[int]:
        if relation == "dependency":
            return list(artifact.adjacency[node])
        start, end = reverse_adjacency.indptr[node : node + 2]
        return [int(x) for x in reverse_adjacency.indices[start:end]]

    for seed in seeds:
        frontier = {artifact.name_to_node[seed]: 1.0}
        for hop in range(1, max_hops + 1):
            next_frontier: dict[int, float] = defaultdict(float)
            for source, mass in frontier.items():
                for relation, direction_weight in directions:
                    adjacent = neighbors(source, relation)
                    if not adjacent:
                        continue
                    contribution = mass * direction_weight * (0.5 ** (hop - 1)) / len(adjacent)
                    for target in adjacent:
                        next_frontier[target] += contribution
                        if target in seed_nodes:
                            continue
                        scores[target] += contribution
                        reached_by[target].add(seed)
                        candidate = (contribution, seed, hop, relation)
                        if target not in best or candidate[0] > best[target][0]:
                            best[target] = candidate
            frontier = dict(next_frontier)

    ranked: list[tuple[float, int]] = []
    for node, score in scores.items():
        record = metadata[node]
        adjusted = score * _kind_multiplier(intent, str(record.get("kind") or ""))
        if intent == "bridge":
            adjusted *= 1.0 + 0.5 * (len(reached_by[node]) - 1)
        ranked.append((adjusted, node))
    ranked.sort(
        key=lambda item: (
            -item[0],
            best[item[1]][2],
            _record_name(metadata[item[1]]),
        )
    )

    results: list[dict[str, Any]] = []
    for rank, (score, node) in enumerate(ranked[:top_k], 1):
        record = metadata[node]
        _, seed, hops, relation = best[node]
        results.append(
            {
                "declaration": _record_name(record),
                "type": str(record.get("type") or record.get("signature") or ""),
                "kind": str(record.get("kind") or ""),
                "graph_rank": rank,
                "graph_score": score,
                "seed": seed,
                "hops": hops,
                "relation_type": relation,
                "reached_by_seeds": sorted(reached_by[node]),
            }
        )
    return results
