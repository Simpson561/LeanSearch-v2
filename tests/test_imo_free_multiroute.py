from __future__ import annotations

import asyncio
import copy
import json
from pathlib import Path

import pytest
import yaml

from leansearchv2.imo_eval.free_multiroute import (
    compare_formal_progress,
    formal_snapshot,
)
from leansearchv2.imo_eval.prompts import (
    free_multiroute_initial_messages,
    tools_for_system,
)
from leansearchv2.minif2f_eval.model import NativeToolCall, QwenCompletion
from leansearchv2.minif2f_eval.schema import (
    CompilerResult,
    MiniF2FProblem,
    ProtocolConfig,
    QueryToolResult,
)
from leansearchv2.minif2f_eval.trajectory import AttemptRunner


def _problem() -> MiniF2FProblem:
    return MiniF2FProblem(
        problem_id="free-multiroute-demo",
        split="basic",
        formal_statement="theorem free_multiroute_demo : True := sorry",
        header="import Mathlib\n",
        informal_statement="Prove True.",
        source_index=0,
    )


def _tool_call(name: str, arguments: dict[str, str], index: int) -> NativeToolCall:
    return NativeToolCall(
        call_id=f"{name}-{index}",
        name=name,
        arguments=json.dumps(arguments),
    )


def _compile_completion(proof: str, index: int) -> QwenCompletion:
    return QwenCompletion(
        tool_calls=(_tool_call("compile_lean", {"proof": proof}, index),)
    )


def _query_completion(query: str, index: int) -> QwenCompletion:
    return QwenCompletion(
        tool_calls=(_tool_call("search_mathlib", {"query": query}, index),)
    )


def _compiler_result(success: bool, error: str = "") -> CompilerResult:
    return CompilerResult(
        success=success,
        complete=success,
        has_sorry=False,
        timed_out=False,
        rejected=False,
        error=error,
        stdout="",
        stderr="",
        exit_code=0 if success else 1,
        elapsed_s=0.01,
        failure_kind="none" if success else "proof",
    )


def _diagnostic(line: int, goal: str = "True") -> str:
    return f"line {line}, column 2: error: unsolved goals\n⊢ {goal}"


class _Model:
    def __init__(self, completions: list[QwenCompletion]) -> None:
        self.completions = list(completions)
        self.calls: list[dict[str, object]] = []

    async def complete(self, messages, tools, sampling, seed, *, deadline=None):
        self.calls.append(
            {
                "messages": copy.deepcopy(messages),
                "tools": copy.deepcopy(tools),
                "sampling": copy.deepcopy(sampling),
                "seed": seed,
            }
        )
        return self.completions.pop(0)


class _Compiler:
    def __init__(self, results: list[CompilerResult]) -> None:
        self.results = list(results)
        self.proofs: list[str] = []

    async def compile(self, problem, proof, timeout_s):
        self.proofs.append(proof)
        return self.results.pop(0)


class _QueryTool:
    response_mode = "flat"

    def __init__(self) -> None:
        self.queries: list[str] = []

    async def search(self, query: str) -> QueryToolResult:
        self.queries.append(query)
        return QueryToolResult(
            tool_name="search_mathlib",
            query=query,
            results=[{"name": "True.intro", "kind": "theorem"}],
            elapsed_s=0.01,
        )


def _protocol(**overrides) -> ProtocolConfig:
    values = {
        "model": {"tool_choice": "required"},
        "max_model_calls_per_attempt": 32,
        "max_compiler_calls_per_attempt": 32,
        "max_query_calls_per_attempt": 8,
        "repair_strategy": {
            "mode": "free_multiroute",
            "initial_routes": 4,
            "no_progress_demote_after": 2,
            "route_similarity_threshold": 0.70,
            "restore_best_after_no_progress": True,
            "deduplicate_queries_by_state": True,
        },
    }
    values.update(overrides)
    return ProtocolConfig(**values)


def _summary(record):
    return next(
        event for event in record.events if event["type"] == "free_multiroute_summary"
    )


def _runner(model, compiler, query_tool=None) -> AttemptRunner:
    return AttemptRunner(
        model=model,
        compiler=compiler,
        query_tool=query_tool,
        protocol=_protocol(),
        stage="imo_basic",
        initial_messages_builder=free_multiroute_initial_messages,
        tool_definitions_builder=tools_for_system,
    )


def test_formal_progress_uses_goals_error_position_and_prefix() -> None:
    first = formal_snapshot(
        "by\n  have h : True := by trivial\n  exact h",
        {"success": False, "failure_kind": "proof", "error": _diagnostic(2)},
    )
    second = formal_snapshot(
        "by\n  have h : True := by trivial\n  have h2 : True := h\n  exact h2",
        {"success": False, "failure_kind": "proof", "error": _diagnostic(4)},
    )
    progress = compare_formal_progress(first, second)

    assert progress["made_progress"] is True
    assert "error_position_moved_forward" in progress["reasons"]
    assert "longer_elaborated_prefix" in progress["reasons"]
    assert second["unresolved_goals"] == ["True"]


def test_initializes_four_independent_routes_before_scheduling() -> None:
    proofs = [f"by\n  have h{i} : True := by trivial\n  exact h{i}" for i in range(1, 5)]
    model = _Model(
        [_compile_completion(proof, i) for i, proof in enumerate(proofs, 1)]
        + [
            _compile_completion(
                proofs[3].replace("exact h4", "simpa using h4"), 5
            )
        ]
    )
    compiler = _Compiler(
        [_compiler_result(False, _diagnostic(i + 3)) for i in range(4)]
        + [_compiler_result(True)]
    )
    record = asyncio.run(_runner(model, compiler).run(_problem(), "compiler_only", 0, seed=7))

    assert record.success is True
    assert record.model_calls == 5
    assert record.compiler_calls == 5
    assert [
        event["route_id"]
        for event in record.events
        if event["type"] == "model"
    ][:4] == [1, 2, 3, 4]
    assert all(
        len(call["tools"]) == 1
        and call["tools"][0]["function"]["name"] == "compile_lean"
        for call in model.calls[:4]
    )
    summary = _summary(record)
    assert summary["initial_routes_requested"] == 4
    assert summary["routes_explored"] == 4


def test_early_kernel_success_is_preserved_but_all_four_routes_initialize() -> None:
    proofs = [f"by\n  have h{i} : True := by trivial\n  exact h{i}" for i in range(1, 5)]
    model = _Model(
        [_compile_completion(proof, i) for i, proof in enumerate(proofs, 1)]
    )
    compiler = _Compiler(
        [_compiler_result(True)]
        + [_compiler_result(False, _diagnostic(i + 4)) for i in range(3)]
    )
    record = asyncio.run(_runner(model, compiler).run(_problem(), "compiler_only", 0, seed=8))

    assert record.success is True
    assert record.final_proof == proofs[0]
    assert record.model_calls == 4
    assert record.compiler_calls == 4
    summary = _summary(record)
    assert summary["initial_routes_requested"] == 4
    assert summary["initial_routes_completed"] == 4
    assert summary["routes_explored"] == 4
    assert summary["winning_route_id"] == 1


def test_initial_route_without_tool_call_is_retried_until_it_has_code() -> None:
    proofs = [f"by\n  have h{i} : True := by trivial\n  exact h{i}" for i in range(1, 5)]
    model = _Model(
        [QwenCompletion()]
        + [_compile_completion(proof, i) for i, proof in enumerate(proofs, 1)]
    )
    compiler = _Compiler(
        [_compiler_result(True)]
        + [_compiler_result(False, _diagnostic(i + 4)) for i in range(3)]
    )
    record = asyncio.run(_runner(model, compiler).run(_problem(), "compiler_only", 0, seed=10))

    assert record.success is True
    assert record.model_calls == 5
    assert record.compiler_calls == 4
    summary = _summary(record)
    assert summary["initial_routes_completed"] == 4
    assert summary["routes_explored"] == 4


def test_repeated_error_demotes_route_and_switch_can_rescue() -> None:
    initial_proofs = [
        f"by\n  have h{i} : True := by trivial\n  exact h{i}" for i in range(1, 5)
    ]
    repeated = _diagnostic(20, "False")
    model = _Model(
        [
            *[
                _compile_completion(proof, i)
                for i, proof in enumerate(initial_proofs, 1)
            ],
            _compile_completion(initial_proofs[3] + "\n", 5),
            _compile_completion(
                initial_proofs[2].replace("exact h3", "simpa using h3"), 6
            ),
        ]
    )
    compiler = _Compiler(
        [
            _compiler_result(False, _diagnostic(5)),
            _compiler_result(False, _diagnostic(6)),
            _compiler_result(False, _diagnostic(7)),
            _compiler_result(False, repeated),
            _compiler_result(False, repeated),
            _compiler_result(True),
        ]
    )
    record = asyncio.run(_runner(model, compiler).run(_problem(), "compiler_only", 0, seed=9))

    assert record.success is True
    switches = [event for event in record.events if event["type"] == "free_route_switch"]
    assert switches[-1]["from_route_id"] == 4
    assert switches[-1]["to_route_id"] == 3
    summary = _summary(record)
    assert summary["post_initial_route_switches"] == 1
    assert summary["winning_route_id"] == 3
    assert summary["success_after_scheduler_switch"] is True


def test_duplicate_query_same_state_is_suppressed_without_spending_budget() -> None:
    initial_proofs = [
        f"by\n  have h{i} : True := by trivial\n  exact h{i}" for i in range(1, 5)
    ]
    model = _Model(
        [
            *[
                _compile_completion(proof, i)
                for i, proof in enumerate(initial_proofs, 1)
            ],
            _query_completion("theorem proving True", 5),
            _query_completion("  theorem   proving true  ", 6),
            _compile_completion(initial_proofs[3] + "\n  ", 7),
        ]
    )
    compiler = _Compiler(
        [_compiler_result(False, _diagnostic(i + 3)) for i in range(4)]
        + [_compiler_result(True)]
    )
    query_tool = _QueryTool()
    record = asyncio.run(
        _runner(model, compiler, query_tool).run(
            _problem(), "compiler_plus_graph_query", 0, seed=11
        )
    )

    assert record.success is True
    assert record.query_calls == 1
    assert query_tool.queries == ["theorem proving True"]
    suppressed = [
        event
        for event in record.events
        if event["type"] == "duplicate_query_suppressed"
    ]
    assert len(suppressed) == 1
    assert _summary(record)["duplicate_queries_suppressed"] == 1


def test_complete_rewrite_forks_and_preserves_parent_route() -> None:
    initial_proofs = [
        f"by\n  have h{i} : True := by trivial\n  have h{i}b : True := h{i}\n  exact h{i}b"
        for i in range(1, 5)
    ]
    rewritten = "by\n  exact True.intro"
    model = _Model(
        [
            *[
                _compile_completion(proof, i)
                for i, proof in enumerate(initial_proofs, 1)
            ],
            _compile_completion(rewritten, 5),
        ]
    )
    compiler = _Compiler(
        [_compiler_result(False, _diagnostic(i + 3)) for i in range(4)]
        + [_compiler_result(True)]
    )
    record = asyncio.run(_runner(model, compiler).run(_problem(), "compiler_only", 0, seed=13))

    assert record.success is True
    forks = [event for event in record.events if event["type"] == "free_route_fork"]
    assert len(forks) == 1
    assert forks[0]["from_route_id"] == 4
    assert forks[0]["to_route_id"] == 5
    summary = _summary(record)
    assert summary["routes_explored"] == 5
    assert summary["winning_route_id"] == 5
    assert summary["success_after_scheduler_switch"] is True


def test_all_stagnant_routes_create_a_fifth_free_route() -> None:
    initial_proofs = [
        f"by\n  have h{i} : True := by trivial\n  exact h{i}" for i in range(1, 5)
    ]
    repeated_proofs = [
        proof.replace(f"exact h{i}", f"exact x{i}")
        for i, proof in enumerate(initial_proofs, 1)
    ]
    diagnostic = _diagnostic(9, "False")
    model = _Model(
        [
            *[
                _compile_completion(proof, i)
                for i, proof in enumerate(initial_proofs, 1)
            ],
            *[
                _compile_completion(proof, i)
                for i, proof in enumerate(repeated_proofs, 5)
            ],
            _compile_completion("by\n  exact True.intro", 9),
        ]
    )
    compiler = _Compiler(
        [_compiler_result(False, diagnostic) for _ in range(8)]
        + [_compiler_result(True)]
    )
    record = asyncio.run(_runner(model, compiler).run(_problem(), "compiler_only", 0, seed=17))

    assert record.success is True
    expansions = [
        event for event in record.events if event["type"] == "free_all_routes_stagnant"
    ]
    assert len(expansions) == 1
    assert expansions[0]["new_route_id"] == 5
    summary = _summary(record)
    assert summary["routes_explored"] == 5
    assert summary["winning_route_id"] == 5


def test_free_multiroute_protocol_validation_and_fair_a1_config() -> None:
    with pytest.raises(ValueError, match="initial_routes"):
        ProtocolConfig(
            repair_strategy={"mode": "free_multiroute", "initial_routes": 1}
        )
    with pytest.raises(ValueError, match="route_similarity_threshold"):
        ProtocolConfig(
            repair_strategy={
                "mode": "free_multiroute",
                "route_similarity_threshold": 1.0,
            }
        )

    root = Path(__file__).resolve().parents[1]
    baseline = yaml.safe_load(
        (
            root
            / "configs/imo_basic_gemini31pro_graph_top50_free32_noweb_20260807.yaml"
        ).read_text(encoding="utf-8")
    )
    a1 = yaml.safe_load(
        (
            root
            / "configs/imo_basic_gemini31pro_graph_top50_free_multiroute32_noweb_20260808.yaml"
        ).read_text(encoding="utf-8")
    )
    base_protocol = ProtocolConfig.from_dict(baseline["protocol"])
    a1_protocol = ProtocolConfig.from_dict(a1["protocol"])

    assert baseline["dataset"] == a1["dataset"]
    assert baseline["experiment"]["system"] == a1["experiment"]["system"]
    assert baseline["experiment"]["limit"] == a1["experiment"]["limit"] == 30
    assert baseline["experiment"]["parallelism"] == a1["experiment"]["parallelism"]
    assert base_protocol.model == a1_protocol.model
    assert base_protocol.retrieval == a1_protocol.retrieval
    assert base_protocol.compiler == a1_protocol.compiler
    assert base_protocol.max_model_calls_per_attempt == a1_protocol.max_model_calls_per_attempt == 32
    assert base_protocol.max_compiler_calls_per_attempt == a1_protocol.max_compiler_calls_per_attempt == 32
    assert base_protocol.max_query_calls_per_attempt == a1_protocol.max_query_calls_per_attempt == 8
    assert base_protocol.query_top_k == a1_protocol.query_top_k == 50
    assert base_protocol.temperature is a1_protocol.temperature is None
    assert base_protocol.base_seed == a1_protocol.base_seed
    assert base_protocol.repair_strategy == {"mode": "free"}
    assert a1_protocol.repair_strategy["mode"] == "free_multiroute"
    assert a1_protocol.repair_strategy["initial_routes"] == 4
