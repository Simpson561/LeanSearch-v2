from __future__ import annotations

import asyncio
import copy
import json
from pathlib import Path

import pytest
import yaml

from leansearchv2.imo_eval.failure_memory import formal_failure_state
from leansearchv2.imo_eval.prompts import (
    free_failure_memory_initial_messages,
    tools_for_system,
)
from leansearchv2.minif2f_eval.model import NativeToolCall, QwenCompletion
from leansearchv2.minif2f_eval.artifacts import canonical_json_hash
from leansearchv2.minif2f_eval.schema import (
    CompilerResult,
    MiniF2FProblem,
    ProtocolConfig,
    QueryToolResult,
)
from leansearchv2.minif2f_eval.trajectory import AttemptRunner


def _problem() -> MiniF2FProblem:
    return MiniF2FProblem(
        problem_id="free-failure-memory-demo",
        split="basic",
        formal_statement="theorem free_failure_memory_demo : True := sorry",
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


def _view_completion(result_id: str, numbers: list[int], index: int) -> QwenCompletion:
    return QwenCompletion(
        tool_calls=(
            _tool_call(
                "view_search_results",
                {"result_id": result_id, "numbers": numbers},
                index,
            ),
        )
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


def _diagnostic(line: int = 10) -> str:
    return (
        f"line {line}, column 3: error: tactic 'linarith' failed\n"
        "case h\n"
        "x : ℝ\n"
        "hx : 0 < x\n"
        "⊢ False"
    )


def _long_bad_proof(first_name: str) -> str:
    return (
        "by\n"
        f"  have {first_name} : True := by trivial\n"
        "  have h2 : True := by trivial\n"
        "  have h3 : True := by trivial\n"
        "  have h4 : True := by trivial\n"
        "  have h5 : True := by trivial\n"
        "  have h6 : True := by trivial\n"
        "  linarith"
    )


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


def _protocol() -> ProtocolConfig:
    return ProtocolConfig(
        model={"tool_choice": "required"},
        max_model_calls_per_attempt=32,
        max_compiler_calls_per_attempt=32,
        max_query_calls_per_attempt=8,
        repair_strategy={
            "mode": "free_failure_memory",
            "failure_memory_repeat_threshold": 2,
            "failure_memory_summary_max_states": 3,
            "deduplicate_queries_by_state": True,
            "block_exact_failed_proofs": True,
        },
    )


def _runner(model, compiler, query_tool=None) -> AttemptRunner:
    return AttemptRunner(
        model=model,
        compiler=compiler,
        query_tool=query_tool,
        protocol=_protocol(),
        stage="imo_basic",
        initial_messages_builder=free_failure_memory_initial_messages,
        tool_definitions_builder=tools_for_system,
    )


def _summary(record):
    return next(
        event
        for event in record.events
        if event["type"] == "free_failure_memory_summary"
    )


def test_formal_failure_fingerprint_contains_required_material() -> None:
    state = formal_failure_state(
        _problem(),
        _long_bad_proof("h1"),
        {"success": False, "failure_kind": "proof", "error": _diagnostic()},
    )

    assert state["primary_error_category"]
    assert "linarith" in state["normalized_error"]
    assert state["unresolved_goals"] == ["False"]
    assert "hx : 0 < x" in state["key_local_context"]
    assert state["failed_tactic"] == "linarith"
    assert state["failed_declarations"] == ["linarith"]
    assert any("linarith" in line for line in state["related_code_snippet"])
    assert len(state["state_fingerprint"]) == 64


def test_exact_failed_proof_is_blocked_without_compiler_budget() -> None:
    bad = _long_bad_proof("h1")
    good = "by\n  exact True.intro"
    model = _Model(
        [
            _compile_completion(bad, 1),
            _compile_completion(bad, 2),
            _compile_completion(good, 3),
        ]
    )
    compiler = _Compiler(
        [_compiler_result(False, _diagnostic()), _compiler_result(True)]
    )

    record = asyncio.run(
        _runner(model, compiler).run(_problem(), "compiler_only", 0, seed=31)
    )

    assert record.success is True
    assert record.model_calls == 3
    assert record.compiler_calls == 2
    assert compiler.proofs == [bad, good]
    assert len(
        [e for e in record.events if e["type"] == "failure_memory_action_blocked"]
    ) == 1
    assert _summary(record)["prevented_repeated_actions"] == 1
    assert not any("route" in e["type"] for e in record.events)


def test_second_formal_dead_end_prompts_then_changed_action_succeeds() -> None:
    bad1 = _long_bad_proof("first")
    bad2 = _long_bad_proof("different")
    good = "by\n  exact True.intro"
    model = _Model(
        [
            _compile_completion(bad1, 1),
            _compile_completion(bad2, 2),
            _compile_completion(good, 3),
        ]
    )
    compiler = _Compiler(
        [
            _compiler_result(False, _diagnostic()),
            _compiler_result(False, _diagnostic()),
            _compiler_result(True),
        ]
    )

    record = asyncio.run(
        _runner(model, compiler).run(_problem(), "compiler_only", 0, seed=37)
    )

    prompts = [
        e for e in record.events if e["type"] == "failure_memory_dead_end_prompt"
    ]
    success = next(
        e for e in record.events if e["type"] == "failure_memory_success"
    )
    assert record.success is True
    assert len(prompts) == 1
    assert prompts[0]["occurrence"] == 2
    assert "DEAD_END_REPEATED" in prompts[0]["summary"]["directive"]
    assert success["after_dead_end_prompt"] is True
    assert success["changed_action_after_dead_end"] is True
    assert _summary(record)["dead_end_prompts"] == 1


def test_query_cache_uses_normalized_query_and_proof_state() -> None:
    bad = _long_bad_proof("h1")
    good = "by\n  exact True.intro"
    model = _Model(
        [
            _compile_completion(bad, 1),
            _query_completion("theorem proving True", 2),
            _query_completion("  theorem   proving true  ", 3),
            _compile_completion(good, 4),
        ]
    )
    compiler = _Compiler(
        [_compiler_result(False, _diagnostic()), _compiler_result(True)]
    )
    query_tool = _QueryTool()

    record = asyncio.run(
        _runner(model, compiler, query_tool).run(
            _problem(), "compiler_plus_graph_query", 0, seed=41
        )
    )

    assert record.success is True
    assert record.query_calls == 1
    assert query_tool.queries == ["theorem proving True"]
    assert len(
        [e for e in record.events if e["type"] == "duplicate_query_suppressed"]
    ) == 1
    assert _summary(record)["duplicate_queries_suppressed"] == 1


def test_forced_first_query_exposes_only_search_on_turn_zero() -> None:
    good = "by\n  exact True.intro"
    model = _Model(
        [
            _query_completion("True introduction", 1),
            _compile_completion(good, 2),
        ]
    )
    compiler = _Compiler([_compiler_result(True)])
    query_tool = _QueryTool()
    protocol = ProtocolConfig(
        model={
            "tool_choice": "required",
            "initial_search_policy": "forced_first_query",
        },
        max_model_calls_per_attempt=32,
        max_compiler_calls_per_attempt=32,
        max_query_calls_per_attempt=8,
        repair_strategy={"mode": "free_failure_memory"},
    )
    runner = AttemptRunner(
        model=model,
        compiler=compiler,
        query_tool=query_tool,
        protocol=protocol,
        stage="imo_advanced",
        initial_messages_builder=free_failure_memory_initial_messages,
        tool_definitions_builder=tools_for_system,
    )

    record = asyncio.run(
        runner.run(_problem(), "compiler_plus_graph_query", 0, seed=43)
    )

    assert record.success is True
    assert record.model_calls == 2
    assert record.query_calls == 1
    assert [
        tool["function"]["name"] for tool in model.calls[0]["tools"]
    ] == ["search_mathlib"]
    assert model.calls[0]["sampling"]["tool_choice"] == {
        "type": "function",
        "function": {"name": "search_mathlib"},
    }
    assert "must call search_mathlib" in model.calls[0]["messages"][0]["content"]
    assert record.events[0] == {
        "type": "initial_search_policy",
        "policy": "forced_first_query",
    }


def test_optional_gap_only_can_compile_on_first_turn() -> None:
    good = "by\n  exact True.intro"
    model = _Model([_compile_completion(good, 1)])
    compiler = _Compiler([_compiler_result(True)])
    query_tool = _QueryTool()
    protocol = ProtocolConfig(
        model={
            "tool_choice": "required",
            "initial_search_policy": "optional_gap_only",
        },
        max_model_calls_per_attempt=32,
        max_compiler_calls_per_attempt=32,
        max_query_calls_per_attempt=8,
        repair_strategy={"mode": "free_failure_memory"},
    )
    runner = AttemptRunner(
        model=model,
        compiler=compiler,
        query_tool=query_tool,
        protocol=protocol,
        stage="imo_advanced",
        initial_messages_builder=free_failure_memory_initial_messages,
        tool_definitions_builder=tools_for_system,
    )

    record = asyncio.run(
        runner.run(_problem(), "compiler_plus_graph_query", 0, seed=47)
    )

    assert record.success is True
    assert record.model_calls == record.compiler_calls == 1
    assert record.query_calls == 0
    assert {
        tool["function"]["name"] for tool in model.calls[0]["tools"]
    } == {"compile_lean", "search_mathlib"}
    assert "first action is not required to be a search" in model.calls[0][
        "messages"
    ][0]["content"]
    assert record.events[0] == {
        "type": "initial_search_policy",
        "policy": "optional_gap_only",
    }


def test_protocol_validation_and_a2_config_are_fair() -> None:
    with pytest.raises(ValueError, match="initial_search_policy"):
        ProtocolConfig(model={"initial_search_policy": "unknown"})

    with pytest.raises(ValueError, match="failure_memory_repeat_threshold"):
        ProtocolConfig(
            repair_strategy={
                "mode": "free_failure_memory",
                "failure_memory_repeat_threshold": 1,
            }
        )

    root = Path(__file__).resolve().parents[1]
    baseline = yaml.safe_load(
        (
            root
            / "configs/imo_basic_gemini31pro_graph_top50_free32_noweb_20260807.yaml"
        ).read_text(encoding="utf-8")
    )
    a2 = yaml.safe_load(
        (
            root
            / "configs/imo_basic_gemini31pro_graph_top50_free_failure_memory32_noweb_20260808.yaml"
        ).read_text(encoding="utf-8")
    )
    left = ProtocolConfig.from_dict(baseline["protocol"])
    right = ProtocolConfig.from_dict(a2["protocol"])

    assert baseline["dataset"] == a2["dataset"]
    assert baseline["experiment"]["system"] == a2["experiment"]["system"]
    assert baseline["experiment"]["limit"] == a2["experiment"]["limit"] == 30
    assert baseline["experiment"]["parallelism"] == a2["experiment"]["parallelism"]
    assert left.model == right.model
    assert left.retrieval == right.retrieval
    assert left.compiler == right.compiler
    assert left.max_model_calls_per_attempt == right.max_model_calls_per_attempt == 32
    assert left.max_compiler_calls_per_attempt == right.max_compiler_calls_per_attempt == 32
    assert left.max_query_calls_per_attempt == right.max_query_calls_per_attempt == 8
    assert left.query_top_k == right.query_top_k == 50
    assert left.temperature is right.temperature is None
    assert left.base_seed == right.base_seed
    assert left.repair_strategy == {"mode": "free"}
    assert right.repair_strategy["mode"] == "free_failure_memory"


def test_stage2_proof_model_budget_excludes_valid_search_only_calls() -> None:
    bad1 = "by\n  exact False.elim (by contradiction)"
    bad2 = "by\n  exact Classical.choice (show Nonempty True from inferInstance)"
    model = _Model(
        [
            _query_completion("first missing bridge", 1),
            _compile_completion(bad1, 2),
            _query_completion("second missing bridge", 3),
            _compile_completion(bad2, 4),
            _compile_completion("by exact True.intro", 5),
        ]
    )
    compiler = _Compiler(
        [_compiler_result(False, _diagnostic(10)), _compiler_result(False, _diagnostic(11))]
    )
    protocol = ProtocolConfig(
        model={"tool_choice": "required"},
        max_model_calls_per_attempt=5,
        max_proof_model_calls_per_attempt=2,
        max_compiler_calls_per_attempt=5,
        max_query_calls_per_attempt=2,
        repair_strategy={"mode": "free_failure_memory"},
    )
    runner = AttemptRunner(
        model=model,
        compiler=compiler,
        query_tool=_QueryTool(),
        protocol=protocol,
        stage="imo_advanced",
        initial_messages_builder=free_failure_memory_initial_messages,
        tool_definitions_builder=tools_for_system,
    )

    record = asyncio.run(
        runner.run(_problem(), "compiler_plus_graph_query", 0, seed=53)
    )

    assert record.success is False
    assert record.model_calls == 4
    assert record.compiler_calls == 2
    assert record.query_calls == 2
    classes = [
        event["model_call_class"]
        for event in record.events
        if event.get("type") == "model"
    ]
    assert classes == [
        "retrieval_only",
        "proof_repair",
        "retrieval_only",
        "proof_repair",
    ]
    stage2 = next(
        event
        for event in record.events
        if event.get("type") == "stage2_budget_context_summary"
    )
    assert stage2["proof_model_calls"] == 2
    assert stage2["proof_model_call_limit"] == 2
    assert record.final_error == "proof/repair model call budget exhausted"
    assert len(model.completions) == 1


def test_indexed_retrieval_keeps_latest_full_and_old_results_viewable() -> None:
    class IndexedQueryTool(_QueryTool):
        async def search(self, query: str) -> QueryToolResult:
            self.queries.append(query)
            name = "Foo.bar" if query == "first bridge" else "Baz.qux"
            return QueryToolResult(
                tool_name="search_mathlib",
                query=query,
                results=[
                    {
                        "name": name,
                        "module_name": "Mathlib.Test",
                        "kind": "theorem",
                        "signature": f"{name} : True",
                        "type": "True",
                        "informal_name": name,
                        "informal_description": "A test declaration.",
                    }
                ],
                elapsed_s=0.01,
            )

    bad = "by\n  exact Foo.bar"
    good = "by\n  exact True.intro"
    model = _Model(
        [
            _query_completion("first bridge", 1),
            _compile_completion(bad, 2),
            _query_completion("second bridge", 3),
            _view_completion("R1", [1], 4),
            _compile_completion(good, 5),
        ]
    )
    compiler = _Compiler(
        [_compiler_result(False, "unknown declaration 'Foo.bar'"), _compiler_result(True)]
    )
    protocol = ProtocolConfig(
        model={
            "tool_choice": "required",
            "initial_search_policy": "optional_gap_only",
            "retrieval_context_policy": "indexed_adopted_failed",
        },
        max_model_calls_per_attempt=5,
        max_proof_model_calls_per_attempt=2,
        max_compiler_calls_per_attempt=2,
        max_query_calls_per_attempt=2,
        repair_strategy={"mode": "free_failure_memory"},
    )
    runner = AttemptRunner(
        model=model,
        compiler=compiler,
        query_tool=IndexedQueryTool(),
        protocol=protocol,
        stage="imo_advanced",
        initial_messages_builder=free_failure_memory_initial_messages,
        tool_definitions_builder=tools_for_system,
    )

    record = asyncio.run(
        runner.run(_problem(), "compiler_plus_graph_query", 0, seed=59)
    )

    assert record.success is True
    assert record.model_calls == 5
    assert record.compiler_calls == 2
    assert record.query_calls == 2
    assert "view_search_results" in {
        tool["function"]["name"] for tool in model.calls[0]["tools"]
    }
    assert "result_id and declaration numbers" in model.calls[0]["messages"][0][
        "content"
    ]

    messages_for_view = model.calls[3]["messages"]
    search_payloads = []
    for message in messages_for_view:
        if message.get("role") != "tool":
            continue
        payload = json.loads(message["content"])
        if payload.get("tool_name") == "search_mathlib":
            search_payloads.append(payload)
    by_id = {payload["result_id"]: payload for payload in search_payloads}
    assert "results" not in by_id["R1"]
    assert by_id["R1"]["query"] == "first bridge"
    assert by_id["R1"]["adopted_declarations"] == ["Foo.bar"]
    assert by_id["R1"]["failed_declarations"] == ["Foo.bar"]
    assert by_id["R2"]["results"][0]["number"] == 1
    assert by_id["R2"]["results"][0]["name"] == "Baz.qux"

    messages_for_final_compile = model.calls[4]["messages"]
    viewed = [
        json.loads(message["content"])
        for message in messages_for_final_compile
        if message.get("role") == "tool"
        and json.loads(message["content"]).get("tool_name")
        == "view_search_results"
    ]
    assert viewed[-1]["success"] is True
    assert viewed[-1]["result_id"] == "R1"
    assert viewed[-1]["results"][0]["name"] == "Foo.bar"

    stored = [
        event
        for event in record.events
        if event.get("type") == "indexed_search_result_stored"
    ]
    assert [event["result_id"] for event in stored] == ["R1", "R2"]
    assert stored[0]["payload"]["results"][0]["signature"] == "Foo.bar : True"
    summary = next(
        event
        for event in record.events
        if event.get("type") == "stage2_budget_context_summary"
    )
    assert summary["proof_model_calls"] == 2
    assert summary["view_search_results_calls"] == 1
    assert summary["stored_search_result_sets"] == 2


def test_new_optional_budget_field_preserves_stage1_protocol_hash() -> None:
    root = Path(__file__).resolve().parents[1]
    config = yaml.safe_load(
        (
            root
            / "configs/imo_advanced_gemini31pro_graph_a2_current_legacy32_noweb_20260810.yaml"
        ).read_text(encoding="utf-8")
    )
    protocol = ProtocolConfig.from_dict(config["protocol"])

    assert protocol.max_proof_model_calls_per_attempt is None
    assert "max_proof_model_calls_per_attempt" not in protocol.to_dict()
    assert canonical_json_hash(protocol.to_dict()) == (
        "9ef7356a38c7ab69bc6d260d5a8dea4ebe1e9af180245ffe2dbf8d9aae8a553e"
    )
    with pytest.raises(ValueError, match="max_proof_model_calls_per_attempt"):
        ProtocolConfig(max_proof_model_calls_per_attempt=-1)
