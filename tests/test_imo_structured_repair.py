from __future__ import annotations

import asyncio
import copy
import json
from pathlib import Path

import pytest
import yaml

from leansearchv2.imo_eval.prompts import structured_initial_messages, tools_for_system
from leansearchv2.minif2f_eval.model import NativeToolCall, QwenCompletion
from leansearchv2.minif2f_eval.schema import (
    CompilerResult,
    MiniF2FProblem,
    ProtocolConfig,
)
from leansearchv2.minif2f_eval.trajectory import AttemptRunner


def _problem() -> MiniF2FProblem:
    return MiniF2FProblem(
        problem_id="structured-demo",
        split="basic",
        formal_statement="theorem structured_demo : True := sorry",
        header="import Mathlib\n",
        informal_statement="Prove True.",
        source_index=0,
    )


def _call(proof: str, index: int) -> NativeToolCall:
    return NativeToolCall(
        call_id=f"compile-{index}",
        name="compile_lean",
        arguments=json.dumps({"proof": proof}),
    )


def _completion(proof: str, index: int) -> QwenCompletion:
    return QwenCompletion(tool_calls=(_call(proof, index),))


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


class _Model:
    def __init__(self, completions: list[QwenCompletion]) -> None:
        self.completions = list(completions)
        self.calls: list[list[dict[str, object]]] = []

    async def complete(self, messages, tools, sampling, seed, *, deadline=None):
        self.calls.append(copy.deepcopy(messages))
        return self.completions.pop(0)


class _Compiler:
    def __init__(self, results: list[CompilerResult]) -> None:
        self.results = list(results)
        self.proofs: list[str] = []

    async def compile(self, problem, proof, timeout_s):
        self.proofs.append(proof)
        return self.results.pop(0)


def _protocol(**overrides) -> ProtocolConfig:
    values = {
        "max_model_calls_per_attempt": 32,
        "max_compiler_calls_per_attempt": 32,
        "max_query_calls_per_attempt": 8,
        "repair_strategy": {
            "mode": "structured",
            "same_error_repeat_limit": 2,
            "max_compiler_calls_per_route": 8,
            "max_routes": 4,
            "reset_context_on_route_switch": True,
        },
    }
    values.update(overrides)
    return ProtocolConfig(**values)


def test_failed_compile_exposes_local_patch_feedback() -> None:
    diagnostic = "error: unsolved goals\n⊢ True"
    model = _Model([_completion("by\n  simp", 1), _completion("by\n  trivial", 2)])
    runner = AttemptRunner(
        model=model,
        compiler=_Compiler(
            [_compiler_result(False, diagnostic), _compiler_result(True)]
        ),
        protocol=_protocol(),
        stage="imo_basic",
        initial_messages_builder=structured_initial_messages,
        tool_definitions_builder=tools_for_system,
    )

    record = asyncio.run(runner.run(_problem(), "compiler_only", 0, seed=7))

    assert record.success is True
    tool_payload = json.loads(str(model.calls[1][-1]["content"]))
    feedback = tool_payload["structured_feedback"]
    assert feedback["action"] == "local_patch"
    assert feedback["primary_error_category"] == "unsolved_goals"
    assert feedback["constraints"]["modify_smallest_failing_fragment"] is True
    assert [event["route_id"] for event in record.events if event["type"] == "model"] == [1, 1]


def test_same_error_switches_route_and_resets_context() -> None:
    diagnostic = "Main.lean:4:2: error: unsolved goals\n⊢ True"
    model = _Model(
        [
            _completion("by\n  exact False.elim (by contradiction)", 1),
            _completion("by\n  have h : False := by contradiction\n  exact h.elim", 2),
            _completion("by\n  trivial", 3),
        ]
    )
    runner = AttemptRunner(
        model=model,
        compiler=_Compiler(
            [
                _compiler_result(False, diagnostic),
                _compiler_result(False, diagnostic),
                _compiler_result(True),
            ]
        ),
        protocol=_protocol(),
        stage="imo_basic",
        initial_messages_builder=structured_initial_messages,
        tool_definitions_builder=tools_for_system,
    )

    record = asyncio.run(runner.run(_problem(), "compiler_only", 0, seed=9))

    assert record.success is True
    switches = [
        event for event in record.events if event["type"] == "structured_route_switch"
    ]
    assert [(event["from_route_id"], event["to_route_id"]) for event in switches] == [
        (1, 2)
    ]
    assert [message["role"] for message in model.calls[2]] == [
        "system",
        "user",
        "user",
    ]
    assert "repeated_error_without_progress" in str(model.calls[2][-1]["content"])
    assert [event["route_id"] for event in record.events if event["type"] == "model"] == [1, 1, 2]


def test_exhausted_structured_routes_stop_without_extra_model_call() -> None:
    diagnostic = "error: type mismatch\n  x\nhas type Nat but is expected to have type Int"
    model = _Model([_completion(f"by\n  exact bad{i}", i) for i in range(1, 6)])
    runner = AttemptRunner(
        model=model,
        compiler=_Compiler([_compiler_result(False, diagnostic) for _ in range(4)]),
        protocol=_protocol(
            repair_strategy={
                "mode": "structured",
                "same_error_repeat_limit": 2,
                "max_compiler_calls_per_route": 8,
                "max_routes": 2,
                "reset_context_on_route_switch": True,
            }
        ),
        stage="imo_basic",
        initial_messages_builder=structured_initial_messages,
        tool_definitions_builder=tools_for_system,
    )

    record = asyncio.run(runner.run(_problem(), "compiler_only", 0, seed=11))

    assert record.success is False
    assert record.model_calls == 4
    assert record.compiler_calls == 4
    assert record.final_error == "structured repair routes exhausted after 2 routes"
    assert record.events[-1]["type"] == "structured_routes_exhausted"


def test_model_budget_counts_no_tool_responses() -> None:
    model = _Model([QwenCompletion(), QwenCompletion(), QwenCompletion()])
    runner = AttemptRunner(
        model=model,
        compiler=_Compiler([]),
        protocol=ProtocolConfig(
            model={"no_tool_response_attempts": 3},
            max_model_calls_per_attempt=2,
        ),
        stage="imo_basic",
    )

    record = asyncio.run(runner.run(_problem(), "compiler_only", 0, seed=13))

    assert record.success is False
    assert record.model_calls == 2
    assert record.final_error == "model call budget exhausted"
    assert record.events[-1] == {
        "type": "budget_exhausted",
        "name": "model",
        "limit": 2,
    }


def test_structured_protocol_validation_rejects_typos_and_bad_limits() -> None:
    with pytest.raises(ValueError, match="unknown repair_strategy keys"):
        ProtocolConfig(repair_strategy={"mode": "structured", "max_route": 4})
    with pytest.raises(ValueError, match="same_error_repeat_limit"):
        ProtocolConfig(
            repair_strategy={"mode": "structured", "same_error_repeat_limit": 1}
        )
    with pytest.raises(ValueError, match="max_model_calls_per_attempt"):
        ProtocolConfig(max_model_calls_per_attempt=-1)


def test_preregistered_ab_configs_match_all_scientific_budgets() -> None:
    root = Path(__file__).resolve().parents[1]
    free = yaml.safe_load(
        (root / "configs/imo_basic_gemini31pro_graph_top50_free32_noweb_20260807.yaml")
        .read_text(encoding="utf-8")
    )
    structured = yaml.safe_load(
        (
            root
            / "configs/imo_basic_gemini31pro_graph_top50_structured32_noweb_20260807.yaml"
        ).read_text(encoding="utf-8")
    )
    free_protocol = ProtocolConfig.from_dict(free["protocol"])
    structured_protocol = ProtocolConfig.from_dict(structured["protocol"])

    assert free["dataset"] == structured["dataset"]
    assert free["dataset"]["subset"] == "basic"
    assert free_protocol.model == structured_protocol.model
    assert free_protocol.model["enable_google_search"] is False
    assert free_protocol.retrieval == structured_protocol.retrieval
    assert free_protocol.compiler == structured_protocol.compiler
    assert free_protocol.max_model_calls_per_attempt == 32
    assert structured_protocol.max_model_calls_per_attempt == 32
    assert free_protocol.max_compiler_calls_per_attempt == 32
    assert structured_protocol.max_compiler_calls_per_attempt == 32
    assert free_protocol.max_query_calls_per_attempt == 8
    assert structured_protocol.max_query_calls_per_attempt == 8
    assert free_protocol.query_top_k == structured_protocol.query_top_k == 50
    assert free_protocol.temperature is structured_protocol.temperature is None
    assert free_protocol.base_seed == structured_protocol.base_seed
    assert free_protocol.repair_strategy == {"mode": "free"}
    assert structured_protocol.repair_strategy["mode"] == "structured"
    assert (
        structured_protocol.repair_strategy["max_compiler_calls_per_route"]
        * structured_protocol.repair_strategy["max_routes"]
        == structured_protocol.max_compiler_calls_per_attempt
    )
