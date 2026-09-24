import unittest
from types import SimpleNamespace

from leansearchv2.prove.run import ProveResult, _batch_search
from scripts.reproduce_prove import _select_problems


class _FakeRetriever:
    def __init__(self, result_count: int = 0) -> None:
        self.calls = []
        self.result_count = result_count

    async def search(self, query, **kwargs):
        self.calls.append((query, kwargs))
        return [
            SimpleNamespace(
                result=SimpleNamespace(module_name=["Demo"], name=[f"item_{i}"])
            )
            for i in range(self.result_count)
        ]


class ProveGraphRetrievalTest(unittest.IsolatedAsyncioTestCase):
    async def test_offset_five_selects_only_the_remaining_95(self) -> None:
        problems = list(range(100))

        selected = _select_problems(
            problems,  # type: ignore[arg-type]
            offset=5,
            limit=None,
            smoke=False,
        )

        assert selected == list(range(5, 100))

    async def test_strict_success_requires_the_exact_statement_prefix(self) -> None:
        valid = ProveResult(
            problem_id="p",
            success=True,
            rounds_used=0,
            final_proof="theorem p : True := by trivial",
            final_error="",
            statement_prefix_valid=True,
        )
        bypass = ProveResult(
            problem_id="p",
            success=True,
            rounds_used=0,
            final_proof="axiom hidden : True\ntheorem p : True := hidden",
            final_error="",
            statement_prefix_valid=False,
        )

        assert valid.to_dict()["strict_success"] is True
        assert bypass.to_dict()["strict_success"] is False

    async def test_graph_mode_uses_frozen_fusion_profile(self) -> None:
        retriever = _FakeRetriever(result_count=100)

        results = await _batch_search(
            retriever,
            ["query"],
            top_k=50,
            concurrency=1,
            graph_augment=True,
        )

        assert retriever.calls == [
            (
                "query",
                {
                    "top_k": 50,
                    "graph_augment": True,
                    "graph_initial_top_n": 50,
                    "graph_expand_m": 200,
                    "graph_final_top_k": 100,
                    "rank_fusion": "qwen_ppr_zscore",
                },
            )
        ]
        assert len(results) == 50

    async def test_standard_mode_preserves_graph_off_request(self) -> None:
        retriever = _FakeRetriever()

        await _batch_search(retriever, ["query"], top_k=50, concurrency=1)

        assert retriever.calls[0][1]["top_k"] == 50
        assert retriever.calls[0][1]["graph_augment"] is False
        assert retriever.calls[0][1]["rank_fusion"] is None
