from __future__ import annotations

import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from analyze_imo_optional_search_ab import (  # noqa: E402
    _trajectory_metrics,
    is_substantive_proof,
)


def _call(name: str, values: dict[str, str]) -> dict:
    return {
        "id": name,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(values)},
    }


def _proof(marker: str, lines: list[str]) -> str:
    padding = " -- " + marker * 260
    return "by\n" + "\n".join(lines) + padding


def test_substantive_proof_definition_is_exact() -> None:
    assert not is_substantive_proof("by\n  exact True.intro")
    assert not is_substantive_proof("x" * 300)
    assert is_substantive_proof(_proof("a", ["  have h : True := by trivial", "  have h2 : True := h", "  exact h2"]))


def test_trajectory_metrics_use_query_bounded_before_after_proofs() -> None:
    before = _proof("a", ["  have h : True := by trivial", "  have h2 : True := h", "  exact h2"])
    after = _proof("z", ["  constructor", "  · trivial", "  · trivial"])
    record = {
        "events": [
            {"type": "model", "tool_calls": [_call("compile_lean", {"proof": before})]},
            {"type": "model", "tool_calls": [_call("search_mathlib", {"query": "a bridge"})]},
            {"type": "model", "tool_calls": [_call("compile_lean", {"proof": after})]},
            {"type": "model", "tool_calls": [_call("search_mathlib", {"query": "another"})]},
        ]
    }
    result = _trajectory_metrics(record)
    assert result["first_query_model_round"] == 2
    assert result["first_substantive_proof_model_round"] == 1
    assert result["assessable_queries"] == 1
    assert result["route_change_queries"] == 1
    assert result["query_route_assessments"][1]["route_changed"] is None


def test_query_before_any_proof_is_not_assessable() -> None:
    proof = _proof("a", ["  have h : True := by trivial", "  have h2 : True := h", "  exact h2"])
    record = {
        "events": [
            {"type": "model", "tool_calls": [_call("search_mathlib", {"query": "first"})]},
            {"type": "model", "tool_calls": [_call("compile_lean", {"proof": proof})]},
        ]
    }
    result = _trajectory_metrics(record)
    assert result["first_query_model_round"] == 1
    assert result["first_substantive_proof_model_round"] == 2
    assert result["assessable_queries"] == 0
    assert result["any_assessable_query_changed_route"] is None


def test_problem_id_like_local_query_is_audited() -> None:
    record = {
        "problem_id": "PB-Advanced-002",
        "events": [
            {"type": "model", "tool_calls": [_call("search_mathlib", {"query": "PBAdvanced002"})]},
        ],
    }
    result = _trajectory_metrics(record)
    assert result["benchmark_id_like_queries"] == [
        {"model_round": 1, "query": "PBAdvanced002"}
    ]
