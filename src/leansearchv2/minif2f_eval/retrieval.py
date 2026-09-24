"""Schema-identical local LeanSearch tools for MiniF2F trajectories."""

from __future__ import annotations

import asyncio
import ipaddress
import json
import time
from typing import Any
from urllib.parse import urlsplit

import httpx

from leansearchv2.standard_client import SearchResult, StandardClient

from .schema import QueryToolResult


QUERY_TOOL_NAME = "search_mathlib"
VIEW_SEARCH_RESULTS_TOOL_NAME = "view_search_results"
GRAPH_EXPAND_TOOL_NAME = "graph_expand"
GRAPH_EXPAND_SYSTEMS = frozenset(
    {
        "compiler_plus_graph_query_expand_g1",
        "compiler_plus_graph_query_expand_g2",
    }
)
RESPONSE_MODES = frozenset({"flat", "balanced", "balanced_evidence"})
QUERY_SYSTEMS = frozenset(
    {"compiler_plus_standard_query", "compiler_plus_graph_query"}
) | GRAPH_EXPAND_SYSTEMS


def query_mode_for_system(system: str) -> str:
    """Map an evaluation system label to its hidden retrieval backend."""

    if system == "compiler_plus_standard_query":
        return "standard"
    if system == "compiler_plus_graph_query" or system in GRAPH_EXPAND_SYSTEMS:
        return "graph"
    raise ValueError(
        "query system must be compiler_plus_standard_query or "
        "compiler_plus_graph_query"
    )


def validate_local_retriever_url(url: str) -> str:
    """Accept loopback/private literal HTTP endpoints and reject public hosts."""

    parsed = urlsplit(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError("retriever URL must be an absolute HTTP(S) URL")
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError("retriever URL must not contain credentials, query, or fragment")
    host = parsed.hostname.lower()
    if host == "localhost":
        return url.rstrip("/")
    try:
        address = ipaddress.ip_address(host)
    except ValueError as exc:
        raise ValueError("retriever host must be localhost or a private IP literal") from exc
    if not (address.is_loopback or address.is_private):
        raise ValueError("retriever host must not be a public address")
    return url.rstrip("/")


def query_tool_definition() -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": QUERY_TOOL_NAME,
            "description": (
                "Search local Mathlib declarations relevant to a Lean proof step. "
                "Use concise mathematical or Lean-oriented queries."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The theorem, definition, or proof fact to search for.",
                    }
                },
                "required": ["query"],
                "additionalProperties": False,
            },
        },
    }


def view_search_results_tool_definition() -> dict[str, Any]:
    """Define the tool-side indexed-result viewer used by Stage 2.

    This tool performs no retrieval request.  It only re-exposes selected
    cards from a complete search response already stored in the trajectory.
    """

    return {
        "type": "function",
        "function": {
            "name": VIEW_SEARCH_RESULTS_TOOL_NAME,
            "description": (
                "Re-open selected numbered declarations from an earlier "
                "search_mathlib result_id without issuing another search."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "result_id": {
                        "type": "string",
                        "description": "The exact result_id returned by search_mathlib.",
                    },
                    "numbers": {
                        "type": "array",
                        "items": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": 50,
                        },
                        "minItems": 1,
                        "maxItems": 50,
                        "description": (
                            "One or more declaration numbers from that stored result."
                        ),
                    },
                },
                "required": ["result_id", "numbers"],
                "additionalProperties": False,
            },
        },
    }


def tool_definition(system: str) -> dict[str, Any] | None:
    if system == "compiler_only":
        return None
    if system not in QUERY_SYSTEMS:
        raise ValueError(f"unknown MiniF2F system: {system}")
    # Standard and graph backends intentionally expose byte-identical schemas.
    return query_tool_definition()


def graph_expand_tool_definition(system: str) -> dict[str, Any] | None:
    if system not in GRAPH_EXPAND_SYSTEMS:
        return None
    intents = (
        ["prerequisites"]
        if system.endswith("_g1")
        else ["prerequisites", "concept", "generalization", "bridge"]
    )
    return {
        "type": "function",
        "function": {
            "name": GRAPH_EXPAND_TOOL_NAME,
            "description": (
                "Expand 1-3 known Mathlib declaration names through the local "
                "dependency graph. This is a separate tool from semantic search."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "seeds": {
                        "type": "array",
                        "items": {"type": "string"},
                        "minItems": 1,
                        "maxItems": 3,
                        "description": "Exact legal Mathlib declaration names.",
                    },
                    "intent": {"type": "string", "enum": intents},
                    "max_hops": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 2,
                        "description": "Choose exactly 1 or 2.",
                    },
                    "top_k": {
                        "type": "integer",
                        "minimum": 10,
                        "maximum": 50,
                        "description": "Choose exactly 10, 20, or 50.",
                    },
                },
                "required": ["seeds", "intent", "max_hops", "top_k"],
                "additionalProperties": False,
            },
        },
    }


def _string_name(value: list[str] | str) -> str:
    return ".".join(value) if isinstance(value, list) else str(value)


def _result_payload(
    result: SearchResult,
    *,
    original_rank: int | None = None,
    retrieval_group: str | None = None,
    group_rank: int | None = None,
) -> dict[str, Any]:
    extra = result.model_dump()
    seed_source = extra.get("seed_source")
    graph_only = seed_source == "graph_only"
    payload = {
        "name": _string_name(result.result.name),
        "module_name": _string_name(result.result.module_name),
        "kind": result.result.kind,
        "signature": result.result.signature,
        "type": result.result.type,
        "informal_name": result.result.informal_name,
        "informal_description": result.result.informal_description,
        "distance": None if graph_only else float(result.distance),
        "distance_semantics": (
            "not_available_for_graph_only" if graph_only else "embedding_distance"
        ),
        "seed_source": seed_source,
        "graph_score": extra.get("graph_score"),
        "graph_evidence": extra.get("graph_evidence"),
    }
    if original_rank is not None:
        payload["original_rank"] = int(original_rank)
    if retrieval_group is not None:
        payload["retrieval_group"] = retrieval_group
    if group_rank is not None:
        payload["group_rank"] = int(group_rank)
    return payload


def _balanced_payloads(
    rows: list[SearchResult],
    *,
    semantic_anchor_k: int,
    graph_only_k: int,
) -> list[dict[str, Any]]:
    """Select a fixed semantic/graph mix without another retrieval request.

    The graph endpoint already reranks the union and retains the Qwen score as
    metadata.  Semantic anchors are therefore selected by that score among
    non-graph-only rows, while graph-only rows retain the fused backend order.
    This makes the B/C arms differ from flat top-K in response composition, not
    in retriever request count or candidate generation.
    """

    indexed = list(enumerate(rows, 1))

    def semantic_key(item: tuple[int, SearchResult]) -> tuple[float, int]:
        original_rank, row = item
        extra = row.model_dump()
        score = extra.get("graph_rerank_score")
        return (-(float(score) if score is not None else float("-inf")), original_rank)

    semantic_rows = sorted(
        (
            (rank, row)
            for rank, row in indexed
            if row.model_dump().get("seed_source") != "graph_only"
        ),
        key=semantic_key,
    )[:semantic_anchor_k]
    graph_rows = [
        (rank, row)
        for rank, row in indexed
        if row.model_dump().get("seed_source") == "graph_only"
    ][:graph_only_k]

    payloads = [
        _result_payload(
            row,
            original_rank=original_rank,
            retrieval_group="semantic_anchor",
            group_rank=group_rank,
        )
        for group_rank, (original_rank, row) in enumerate(semantic_rows, 1)
    ]
    payloads.extend(
        _result_payload(
            row,
            original_rank=original_rank,
            retrieval_group="graph_candidate",
            group_rank=group_rank,
        )
        for group_rank, (original_rank, row) in enumerate(graph_rows, 1)
    )
    return payloads


class LeanSearchQueryTool:
    """One hidden backend behind the shared model-visible query tool."""

    def __init__(
        self,
        *,
        mode: str,
        retriever_url: str = "http://127.0.0.1:8000",
        query_top_k: int = 10,
        timeout_s: float = 120.0,
        retrieve_k: int = 50,
        graph_initial_top_n: int = 50,
        graph_expand_m: int = 200,
        graph_final_top_k: int = 100,
        rank_fusion: str = "none",
        response_mode: str = "flat",
        semantic_anchor_k: int = 8,
        graph_only_k: int = 4,
        operation_retries: int = 0,
        client: StandardClient | None = None,
    ) -> None:
        if mode not in {"standard", "graph"}:
            raise ValueError("query tool mode must be standard or graph")
        if type(query_top_k) is not int or query_top_k < 1:
            raise ValueError("query_top_k must be a positive integer")
        positive_budgets = {
            "retrieve_k": retrieve_k,
            "graph_initial_top_n": graph_initial_top_n,
            "graph_final_top_k": graph_final_top_k,
        }
        for name, value in positive_budgets.items():
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if type(graph_expand_m) is not int or graph_expand_m < 0:
            raise ValueError("graph_expand_m must be a non-negative integer")
        if type(operation_retries) is not int or operation_retries < 0:
            raise ValueError("operation_retries must be a non-negative integer")
        if response_mode not in RESPONSE_MODES:
            raise ValueError(
                "response_mode must be flat, balanced, or balanced_evidence"
            )
        if type(semantic_anchor_k) is not int or semantic_anchor_k < 1:
            raise ValueError("semantic_anchor_k must be a positive integer")
        if type(graph_only_k) is not int or graph_only_k < 1:
            raise ValueError("graph_only_k must be a positive integer")
        if response_mode != "flat" and mode != "graph":
            raise ValueError("balanced response modes require graph query mode")
        self.mode = mode
        self.query_top_k = query_top_k
        self.retrieve_k = int(retrieve_k)
        self.graph_initial_top_n = int(graph_initial_top_n)
        self.graph_expand_m = int(graph_expand_m)
        self.graph_final_top_k = int(graph_final_top_k)
        self.rank_fusion = str(rank_fusion)
        self.response_mode = str(response_mode)
        self.semantic_anchor_k = int(semantic_anchor_k)
        self.graph_only_k = int(graph_only_k)
        self.operation_retries = operation_retries
        self.retriever_url = validate_local_retriever_url(retriever_url)
        self.client = client or StandardClient(self.retriever_url, timeout=timeout_s)

    async def search(self, query: str) -> QueryToolResult:
        started = time.perf_counter()
        if type(query) is not str or not query.strip():
            return QueryToolResult(
                tool_name=QUERY_TOOL_NAME,
                query=query if isinstance(query, str) else "",
                results=[],
                elapsed_s=time.perf_counter() - started,
                error="query must be a non-empty string",
                failure_kind="validation",
            )
        retries_used = 0
        try:
            for attempt in range(self.operation_retries + 1):
                try:
                    if self.mode == "standard":
                        rows = await self.client.search(
                            query,
                            top_k=self.query_top_k,
                            rerank=True,
                            retrieve_k=self.retrieve_k,
                            graph_augment=False,
                            return_metadata=True,
                        )
                    else:
                        rows = await self.client.search(
                            query,
                            top_k=self.graph_final_top_k,
                            rerank=True,
                            retrieve_k=self.retrieve_k,
                            graph_augment=True,
                            graph_initial_top_n=self.graph_initial_top_n,
                            graph_expand_m=self.graph_expand_m,
                            graph_final_top_k=self.graph_final_top_k,
                            rank_fusion=self.rank_fusion,
                            return_metadata=True,
                        )
                    break
                except Exception as retry_error:
                    retryable = isinstance(
                        retry_error, (httpx.TimeoutException, httpx.TransportError)
                    )
                    if isinstance(retry_error, httpx.HTTPStatusError):
                        retryable = retry_error.response.status_code in {
                            408,
                            429,
                            500,
                            502,
                            503,
                            504,
                        }
                    if not retryable or attempt >= self.operation_retries:
                        raise
                    retries_used += 1
                    await asyncio.sleep(min(2**attempt, 4))
            if self.response_mode == "flat":
                results = [
                    _result_payload(row, original_rank=rank)
                    for rank, row in enumerate(rows[: self.query_top_k], 1)
                ]
            else:
                results = _balanced_payloads(
                    rows,
                    semantic_anchor_k=self.semantic_anchor_k,
                    graph_only_k=self.graph_only_k,
                )
            return QueryToolResult(
                tool_name=QUERY_TOOL_NAME,
                query=query,
                results=results,
                elapsed_s=time.perf_counter() - started,
                operation_retries=retries_used,
            )
        except Exception as exc:
            return QueryToolResult(
                tool_name=QUERY_TOOL_NAME,
                query=query,
                results=[],
                elapsed_s=time.perf_counter() - started,
                error=f"{type(exc).__name__}: {exc}",
                operation_retries=retries_used,
                failure_kind="infrastructure",
            )

    async def graph_expand(
        self, *, seeds: Any, intent: Any, max_hops: Any, top_k: Any
    ) -> dict[str, Any]:
        started = time.perf_counter()
        if (
            not isinstance(seeds, list)
            or not 1 <= len(seeds) <= 3
            or any(type(seed) is not str or not seed for seed in seeds)
            or len(set(seeds)) != len(seeds)
            or intent not in {"prerequisites", "concept", "generalization", "bridge"}
            or max_hops not in {1, 2}
            or top_k not in {10, 20, 50}
        ):
            return {
                "tool_name": GRAPH_EXPAND_TOOL_NAME,
                "results": [],
                "elapsed_s": time.perf_counter() - started,
                "error": "invalid graph_expand arguments",
                "failure_kind": "validation",
                "operation_retries": 0,
            }
        retries_used = 0
        try:
            for attempt in range(self.operation_retries + 1):
                try:
                    payload = await self.client.graph_expand(
                        seeds=seeds,
                        intent=intent,
                        max_hops=max_hops,
                        top_k=top_k,
                    )
                    break
                except httpx.HTTPStatusError as exc:
                    if exc.response.status_code == 400:
                        return {
                            "tool_name": GRAPH_EXPAND_TOOL_NAME,
                            "results": [],
                            "elapsed_s": time.perf_counter() - started,
                            "error": str(exc.response.json().get("detail", exc)),
                            "failure_kind": "validation",
                            "operation_retries": retries_used,
                        }
                    if attempt >= self.operation_retries or exc.response.status_code not in {408, 429, 500, 502, 503, 504}:
                        raise
                    retries_used += 1
                    await asyncio.sleep(min(2**attempt, 4))
                except (httpx.TimeoutException, httpx.TransportError):
                    if attempt >= self.operation_retries:
                        raise
                    retries_used += 1
                    await asyncio.sleep(min(2**attempt, 4))
            return {
                "tool_name": GRAPH_EXPAND_TOOL_NAME,
                "seeds": list(seeds),
                "intent": intent,
                "max_hops": max_hops,
                "top_k": top_k,
                "results": list(payload.get("results") or []),
                "elapsed_s": time.perf_counter() - started,
                "error": None,
                "failure_kind": "none",
                "operation_retries": retries_used,
            }
        except Exception as exc:
            return {
                "tool_name": GRAPH_EXPAND_TOOL_NAME,
                "results": [],
                "elapsed_s": time.perf_counter() - started,
                "error": f"{type(exc).__name__}: {exc}",
                "failure_kind": "infrastructure",
                "operation_retries": retries_used,
            }


def _model_visible_graph_evidence(row: dict[str, Any]) -> list[dict[str, Any]]:
    evidence = []
    for item in row.get("graph_evidence") or []:
        if not isinstance(item, dict):
            continue
        edge_types = [str(value) for value in item.get("edge_types") or []]
        evidence.append(
            {
                "source": item.get("source"),
                "target": item.get("target"),
                "relations": edge_types,
                "meaning": (
                    "the source declaration references the target declaration"
                    if "dep" in edge_types
                    else "the declarations are connected in the Mathlib graph"
                ),
            }
        )
    return evidence[:2]


def format_retrieval_context(
    result: QueryToolResult,
    *,
    response_mode: str = "flat",
) -> str:
    """Render the response-mode-specific context for the model conversation.

    Flat mode remains backend-blind. Balanced mode exposes only the fixed
    semantic/graph group label and rank; balanced-evidence additionally exposes
    compact graph relations. Numeric retrieval scores and latency stay hidden.
    """

    if response_mode not in RESPONSE_MODES:
        raise ValueError("unknown retrieval response mode")
    flat_keys = (
        "name",
        "module_name",
        "kind",
        "signature",
        "type",
        "informal_name",
        "informal_description",
    )
    results = []
    for row in result.results:
        if response_mode == "flat":
            results.append({key: row.get(key) for key in flat_keys})
            continue
        card = {
            "name": row.get("name"),
            "module_name": row.get("module_name"),
            "kind": row.get("kind"),
            "type": row.get("type") or row.get("signature"),
            "informal_description": row.get("informal_description"),
            "retrieval_group": row.get("retrieval_group"),
            "group_rank": row.get("group_rank"),
        }
        if response_mode == "balanced_evidence" and row.get("retrieval_group") == "graph_candidate":
            card["graph_evidence"] = _model_visible_graph_evidence(row)
        results.append(card)
    payload = {
        "tool_name": result.tool_name,
        "query": result.query,
        "response_mode": response_mode,
        "results": results,
        "error": result.error,
    }
    return json.dumps(payload, ensure_ascii=False, sort_keys=True)
