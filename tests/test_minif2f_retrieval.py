from __future__ import annotations

import json
import unittest
from unittest import mock

import httpx

from leansearchv2.minif2f_eval.retrieval import (
    LeanSearchQueryTool,
    format_retrieval_context,
    tool_definition,
    validate_local_retriever_url,
)
from leansearchv2.standard_client import SearchResult


def _row(
    *,
    graph_only: bool = False,
    name: str = "Nat.add_comm",
    rerank_score: float | None = None,
    source: str = "Nat.mul_comm",
) -> SearchResult:
    payload = {
        "result": {
            "module_name": ["Mathlib", "Algebra"],
            "kind": "theorem",
            "name": name.split("."),
            "signature": "theorem Nat.add_comm",
            "type": "∀ a b : Nat, a + b = b + a",
            "informal_name": "commutativity of addition",
            "informal_description": "Natural-number addition is commutative.",
        },
        "distance": 0.125,
    }
    if graph_only:
        payload.update(
            {
                "seed_source": "graph_only",
                "graph_score": 0.75,
                "graph_evidence": [
                    {
                        "source": source,
                        "target": name,
                        "edge_types": ["dep"],
                    }
                ],
            }
        )
    else:
        payload["seed_source"] = "standard"
    if rerank_score is not None:
        payload["graph_rerank_score"] = rerank_score
    return SearchResult.model_validate(payload)


class _FakeClient:
    def __init__(self, rows=None, error: Exception | None = None) -> None:
        self.rows = list(rows or [])
        self.error = error
        self.calls: list[tuple[str, dict]] = []

    async def search(self, query: str, **kwargs):
        self.calls.append((query, kwargs))
        if self.error is not None:
            raise self.error
        return list(self.rows)


class MiniF2FRetrievalTests(unittest.IsolatedAsyncioTestCase):
    def test_only_loopback_and_private_literal_retrievers_are_accepted(self) -> None:
        accepted = (
            "http://127.0.0.1:8000",
            "http://localhost:8000/",
            "http://10.1.2.3:8000",
            "http://[::1]:8000",
        )
        for url in accepted:
            with self.subTest(url=url):
                self.assertTrue(validate_local_retriever_url(url))
        rejected = (
            "https://leansearch.net",
            "https://8.8.8.8",
            "http://example.test:8000",
            "file:///tmp/search",
        )
        for url in rejected:
            with self.subTest(url=url):
                with self.assertRaises(ValueError):
                    validate_local_retriever_url(url)

    def test_standard_and_graph_tools_expose_identical_schema(self) -> None:
        self.assertEqual(
            tool_definition("compiler_plus_standard_query"),
            tool_definition("compiler_plus_graph_query"),
        )
        self.assertIsNone(tool_definition("compiler_only"))

    async def test_standard_backend_uses_fixed_request_contract(self) -> None:
        client = _FakeClient([_row()])
        tool = LeanSearchQueryTool(mode="standard", query_top_k=10, client=client)

        result = await tool.search("commutativity of Nat addition")

        self.assertIsNone(result.error)
        self.assertEqual(
            client.calls[0][1],
            {
                "top_k": 10,
                "rerank": True,
                "retrieve_k": 50,
                "graph_augment": False,
                "return_metadata": True,
            },
        )
        self.assertEqual(result.results[0]["name"], "Nat.add_comm")
        self.assertEqual(result.results[0]["distance_semantics"], "embedding_distance")

    async def test_graph_backend_uses_fixed_budget_and_slices_model_results(self) -> None:
        rows = [_row(graph_only=True) for _ in range(12)]
        client = _FakeClient(rows)
        tool = LeanSearchQueryTool(mode="graph", query_top_k=3, client=client)

        result = await tool.search("commutativity of Nat addition")

        self.assertEqual(len(result.results), 3)
        self.assertEqual(
            client.calls[0][1],
            {
                "top_k": 100,
                "rerank": True,
                "retrieve_k": 50,
                "graph_augment": True,
                "graph_initial_top_n": 50,
                "graph_expand_m": 200,
                "graph_final_top_k": 100,
                "rank_fusion": "none",
                "return_metadata": True,
            },
        )
        self.assertIsNone(result.results[0]["distance"])
        self.assertEqual(
            result.results[0]["distance_semantics"],
            "not_available_for_graph_only",
        )

    async def test_balanced_mode_selects_eight_semantic_and_four_graph_rows(self) -> None:
        semantic = [
            _row(name=f"Demo.semantic{i}", rerank_score=float(i))
            for i in range(10)
        ]
        graph = [
            _row(graph_only=True, name=f"Demo.graph{i}")
            for i in range(6)
        ]
        # Interleave rows to prove semantic anchors use Qwen score rather than
        # the fused response position, while graph rows retain fused order.
        rows = [semantic[0], graph[0], *semantic[1:], *graph[1:]]
        tool = LeanSearchQueryTool(
            mode="graph",
            query_top_k=12,
            response_mode="balanced",
            semantic_anchor_k=8,
            graph_only_k=4,
            client=_FakeClient(rows),
        )

        result = await tool.search("demo")

        self.assertEqual(len(result.results), 12)
        self.assertEqual(
            [row["name"] for row in result.results[:8]],
            [f"Demo.semantic{i}" for i in range(9, 1, -1)],
        )
        self.assertEqual(
            [row["name"] for row in result.results[8:]],
            [f"Demo.graph{i}" for i in range(4)],
        )
        self.assertEqual(
            {row["retrieval_group"] for row in result.results[:8]},
            {"semantic_anchor"},
        )
        self.assertEqual(
            {row["retrieval_group"] for row in result.results[8:]},
            {"graph_candidate"},
        )
        self.assertEqual(len(client_calls := tool.client.calls), 1)
        self.assertEqual(client_calls[0][1]["top_k"], 100)

    async def test_balanced_and_evidence_modes_share_selected_declarations(self) -> None:
        rows = [
            _row(name="Demo.anchor", rerank_score=1.0),
            _row(graph_only=True, name="Demo.graph", source="Demo.anchor"),
        ]
        balanced = LeanSearchQueryTool(
            mode="graph",
            query_top_k=12,
            response_mode="balanced",
            semantic_anchor_k=8,
            graph_only_k=4,
            client=_FakeClient(rows),
        )
        evidence = LeanSearchQueryTool(
            mode="graph",
            query_top_k=12,
            response_mode="balanced_evidence",
            semantic_anchor_k=8,
            graph_only_k=4,
            client=_FakeClient(rows),
        )

        balanced_result = await balanced.search("demo")
        evidence_result = await evidence.search("demo")
        self.assertEqual(
            [row["name"] for row in balanced_result.results],
            [row["name"] for row in evidence_result.results],
        )
        balanced_visible = json.loads(
            format_retrieval_context(balanced_result, response_mode="balanced")
        )
        evidence_visible = json.loads(
            format_retrieval_context(
                evidence_result, response_mode="balanced_evidence"
            )
        )
        self.assertNotIn("graph_evidence", balanced_visible["results"][1])
        self.assertEqual(
            evidence_visible["results"][1]["graph_evidence"][0]["source"],
            "Demo.anchor",
        )
        self.assertEqual(
            evidence_visible["results"][1]["graph_evidence"][0]["relations"],
            ["dep"],
        )

    def test_balanced_mode_requires_graph_backend(self) -> None:
        with self.assertRaisesRegex(ValueError, "require graph"):
            LeanSearchQueryTool(
                mode="standard",
                response_mode="balanced",
                client=_FakeClient(),
            )

    async def test_backend_errors_are_returned_as_structured_tool_results(self) -> None:
        tool = LeanSearchQueryTool(
            mode="standard",
            client=_FakeClient(error=RuntimeError("reranker failed")),
        )

        result = await tool.search("query")

        self.assertEqual(result.results, [])
        self.assertIn("RuntimeError: reranker failed", result.error or "")
        self.assertIn('"tool_name": "search_mathlib"', format_retrieval_context(result))
        self.assertEqual(result.failure_kind, "infrastructure")

    async def test_transient_backend_error_retries_and_records_count(self) -> None:
        class _TransientClient(_FakeClient):
            async def search(self, query: str, **kwargs):
                self.calls.append((query, kwargs))
                if len(self.calls) == 1:
                    request = httpx.Request("POST", "http://127.0.0.1:18002/search")
                    response = httpx.Response(503, request=request)
                    raise httpx.HTTPStatusError(
                        "busy", request=request, response=response
                    )
                return [_row()]

        client = _TransientClient()
        tool = LeanSearchQueryTool(
            mode="standard", client=client, operation_retries=1
        )
        with mock.patch(
            "leansearchv2.minif2f_eval.retrieval.asyncio.sleep", new=mock.AsyncMock()
        ):
            result = await tool.search("query")

        self.assertIsNone(result.error)
        self.assertEqual(result.operation_retries, 1)
        self.assertEqual(len(client.calls), 2)

    async def test_exhausted_transient_backend_error_is_infrastructure(self) -> None:
        client = _FakeClient(error=httpx.ReadTimeout("timeout"))
        tool = LeanSearchQueryTool(
            mode="standard", client=client, operation_retries=2
        )
        with mock.patch(
            "leansearchv2.minif2f_eval.retrieval.asyncio.sleep", new=mock.AsyncMock()
        ):
            result = await tool.search("query")

        self.assertEqual(len(client.calls), 3)
        self.assertEqual(result.operation_retries, 2)
        self.assertEqual(result.failure_kind, "infrastructure")

    async def test_validation_error_does_not_call_backend_or_claim_infrastructure(self) -> None:
        client = _FakeClient([_row()])
        result = await LeanSearchQueryTool(
            mode="standard", client=client
        ).search("   ")
        self.assertEqual(client.calls, [])
        self.assertEqual(result.failure_kind, "validation")

    def test_negative_operation_retries_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "non-negative"):
            LeanSearchQueryTool(
                mode="standard", client=_FakeClient(), operation_retries=-1
            )

    async def test_model_visible_context_hides_backend_metadata_and_latency(self) -> None:
        tool = LeanSearchQueryTool(
            mode="graph",
            query_top_k=1,
            client=_FakeClient([_row(graph_only=True)]),
        )

        result = await tool.search("commutativity")
        visible = json.loads(format_retrieval_context(result))

        self.assertNotIn("elapsed_s", visible)
        self.assertEqual(visible["results"][0]["name"], "Nat.add_comm")
        for hidden in (
            "distance",
            "distance_semantics",
            "seed_source",
            "graph_score",
            "graph_evidence",
        ):
            self.assertNotIn(hidden, visible["results"][0])


if __name__ == "__main__":
    unittest.main()
