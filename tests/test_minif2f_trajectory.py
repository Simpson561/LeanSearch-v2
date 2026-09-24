from __future__ import annotations

import asyncio
import copy
import json
import unittest
from unittest import mock

import httpx

from leansearchv2.minif2f_eval.model import (
    NativeToolCall,
    QwenCompletion,
    QwenToolClient,
)
from leansearchv2.minif2f_eval.prompts import initial_messages, tools_for_system
from leansearchv2.minif2f_eval.schema import (
    CompilerResult,
    MiniF2FProblem,
    ProtocolConfig,
    QueryToolResult,
)
from leansearchv2.minif2f_eval.trajectory import (
    AttemptRunner,
    _compact_old_retrieval_contexts,
    _stagnation_signature,
    sample_seed,
)
from leansearchv2.imo_eval.prompts import tools_for_system as imo_tools_for_system


def _problem() -> MiniF2FProblem:
    return MiniF2FProblem(
        problem_id="demo",
        split="valid",
        formal_statement="theorem demo : True := sorry",
        header="import Mathlib\n\n",
        informal_statement="Prove True.",
        source_index=0,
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


class _Model:
    def __init__(self, completions: list[QwenCompletion]) -> None:
        self.completions = list(completions)
        self.calls = []

    async def complete(self, messages, tools, sampling, seed, *, deadline=None):
        self.calls.append(
            (
                copy.deepcopy(messages),
                copy.deepcopy(tools),
                copy.deepcopy(sampling),
                seed,
                deadline,
            )
        )
        return self.completions.pop(0)


class _Compiler:
    def __init__(self, results: list[CompilerResult]) -> None:
        self.results = list(results)
        self.proofs: list[str] = []

    async def compile(self, problem, proof, timeout_s):
        self.proofs.append(proof)
        return self.results.pop(0)


class _Query:
    def __init__(self, result: QueryToolResult | None = None) -> None:
        self.result = result
        self.queries: list[object] = []

    async def search(self, query):
        self.queries.append(query)
        return self.result or QueryToolResult(
            tool_name="search_mathlib",
            query=query,
            results=[{"name": "True.intro", "type": "True"}],
            elapsed_s=0.1,
        )

    async def graph_expand(self, **arguments):
        return {
            "tool_name": "graph_expand",
            **arguments,
            "results": [
                {
                    "declaration": "True.intro",
                    "type": "True",
                    "kind": "theorem",
                    "graph_rank": 1,
                    "seed": arguments["seeds"][0],
                    "hops": 1,
                    "relation_type": "dependency",
                }
            ],
            "error": None,
            "failure_kind": "none",
        }


def _call(name: str, arguments: dict, call_id: str = "c1") -> NativeToolCall:
    return NativeToolCall(call_id, name, json.dumps(arguments))


class MiniF2FTrajectoryTests(unittest.IsolatedAsyncioTestCase):
    def test_old_retrieval_context_is_compacted_but_latest_stays_full(self) -> None:
        def tool_message(call_id: str, suffix: str) -> dict[str, object]:
            return {
                "role": "tool",
                "tool_call_id": call_id,
                "content": json.dumps(
                    {
                        "tool_name": "search_mathlib",
                        "query": suffix,
                        "results": [
                            {
                                "name": f"Demo.{suffix}",
                                "module_name": "Demo",
                                "kind": "theorem",
                                "signature": "x" * 20_000,
                                "type": "y" * 20_000,
                                "informal_description": "z" * 20_000,
                            }
                        ],
                        "error": None,
                    }
                ),
            }

        messages = [
            {"role": "system", "content": "system"},
            tool_message("q1", "old"),
            tool_message("q2", "latest"),
        ]
        latest_before = messages[-1]["content"]

        events = _compact_old_retrieval_contexts(messages, keep_full=1)

        old = json.loads(str(messages[1]["content"]))
        self.assertTrue(old["context_compacted"])
        self.assertEqual(old["results"], [{
            "kind": "theorem",
            "module_name": "Demo",
            "name": "Demo.old",
        }])
        self.assertEqual(messages[-1]["content"], latest_before)
        self.assertEqual(len(events), 1)
        self.assertLess(events[0]["compacted_chars"], events[0]["original_chars"])
        self.assertNotIn("signature", json.dumps(old))

    def test_prompt_is_immutable_and_excludes_natural_language_proof(self) -> None:
        problem = MiniF2FProblem(
            problem_id="demo",
            split="valid",
            formal_statement="theorem demo : True := sorry",
            header="import Mathlib\n",
            informal_statement="Prove True.",
            source_index=0,
        )

        messages = initial_messages(problem)

        self.assertEqual([message["role"] for message in messages], ["system", "user"])
        self.assertIn(problem.formal_statement, messages[1]["content"])
        self.assertIn("Immutable theorem statement", messages[1]["content"])
        self.assertIn("complete proof body", messages[0]["content"])
        self.assertNotIn("nl_proof", json.dumps(messages))

    def test_systems_share_compiler_and_query_tool_schemas(self) -> None:
        compiler_only = tools_for_system("compiler_only")
        standard = tools_for_system("compiler_plus_standard_query")
        graph = tools_for_system("compiler_plus_graph_query")

        self.assertEqual(compiler_only, standard[:1])
        self.assertEqual(compiler_only, graph[:1])
        self.assertEqual(standard[1], graph[1])

    async def test_compiler_only_success_requires_verified_tool_result(self) -> None:
        model = _Model(
            [QwenCompletion(tool_calls=(_call("compile_lean", {"proof": "by trivial"}),))]
        )
        compiler = _Compiler([_compiler_result(True)])
        runner = AttemptRunner(
            model=model,
            compiler=compiler,
            protocol=ProtocolConfig(base_seed=7),
            stage="smoke",
        )

        record = await runner.run(_problem(), "compiler_only", 0)

        self.assertTrue(record.success)
        self.assertEqual(record.final_proof, "by trivial")
        self.assertEqual(record.compiler_calls, 1)
        self.assertEqual(record.query_calls, 0)
        self.assertEqual(record.seed, sample_seed(7, "demo", 0))

    async def test_query_then_failed_compile_then_success_is_logged(self) -> None:
        model = _Model(
            [
                QwenCompletion(
                    tool_calls=(_call("search_mathlib", {"query": "prove True"}),)
                ),
                QwenCompletion(
                    tool_calls=(_call("compile_lean", {"proof": "by omega"}, "c2"),)
                ),
                QwenCompletion(
                    tool_calls=(_call("compile_lean", {"proof": "by trivial"}, "c3"),)
                ),
            ]
        )
        compiler = _Compiler(
            [_compiler_result(False, "unknown tactic"), _compiler_result(True)]
        )
        runner = AttemptRunner(
            model=model,
            compiler=compiler,
            query_tool=_Query(),
            protocol=ProtocolConfig(),
            stage="smoke",
        )

        record = await runner.run(
            _problem(), "compiler_plus_graph_query", 0, seed=11
        )

        self.assertTrue(record.success)
        self.assertEqual(record.compiler_calls, 2)
        self.assertEqual(record.query_calls, 1)
        self.assertEqual(len({event["seed"] for event in record.events if event["type"] == "model"}), 3)
        self.assertEqual(record.retrieved_results[0]["name"], "True.intro")
        self.assertEqual([event["type"] for event in record.events].count("query"), 1)

    async def test_graph_expand_has_a_separate_call_budget(self) -> None:
        model = _Model(
            [
                QwenCompletion(
                    tool_calls=(
                        _call(
                            "graph_expand",
                            {
                                "seeds": ["True.intro"],
                                "intent": "prerequisites",
                                "max_hops": 1,
                                "top_k": 10,
                            },
                            "g1",
                        ),
                    )
                ),
                QwenCompletion(
                    tool_calls=(_call("compile_lean", {"proof": "by trivial"}, "c2"),)
                ),
            ]
        )
        protocol = ProtocolConfig.from_dict(
            {
                "retrieval": {"max_graph_expand_calls_per_attempt": 32},
                "max_query_calls_per_attempt": 0,
                "max_compiler_calls_per_attempt": 32,
                "max_model_calls_per_attempt": 32,
            }
        )
        runner = AttemptRunner(
            model=model,
            compiler=_Compiler([_compiler_result(True)]),
            query_tool=_Query(),
            protocol=protocol,
            stage="smoke",
            tool_definitions_builder=imo_tools_for_system,
        )

        record = await runner.run(
            _problem(), "compiler_plus_graph_query_expand_g1", 0, seed=11
        )

        self.assertTrue(record.success)
        self.assertEqual(record.query_calls, 0)
        expands = [event for event in record.events if event["type"] == "graph_expand"]
        self.assertEqual(len(expands), 1)
        self.assertEqual(expands[0]["result"]["results"][0]["declaration"], "True.intro")
        second_turn_tools = [tool["function"]["name"] for tool in model.calls[1][1]]
        self.assertNotIn("search_mathlib", second_turn_tools)
        self.assertIn("graph_expand", second_turn_tools)

    async def test_multiple_tool_calls_execute_sequentially(self) -> None:
        query = _Query()
        model = _Model(
            [
                QwenCompletion(
                    tool_calls=(
                        _call("search_mathlib", {"query": "True intro"}, "q"),
                        _call("compile_lean", {"proof": "by trivial"}, "c"),
                    )
                )
            ]
        )
        runner = AttemptRunner(
            model=model,
            compiler=_Compiler([_compiler_result(True)]),
            query_tool=query,
            protocol=ProtocolConfig(),
            stage="smoke",
        )

        record = await runner.run(_problem(), "compiler_plus_standard_query", 0)

        self.assertTrue(record.success)
        self.assertEqual(query.queries, ["True intro"])
        self.assertEqual(
            [event["type"] for event in record.events],
            ["model", "query", "compiler"],
        )

    async def test_compile_and_query_budgets_stop_before_execution(self) -> None:
        compile_model = _Model(
            [QwenCompletion(tool_calls=(_call("compile_lean", {"proof": "by trivial"}),))]
        )
        compile_runner = AttemptRunner(
            model=compile_model,
            compiler=_Compiler([]),
            protocol=ProtocolConfig(max_compiler_calls_per_attempt=0),
            stage="smoke",
        )
        compile_record = await compile_runner.run(_problem(), "compiler_only", 0)

        query = _Query()
        query_model = _Model(
            [
                QwenCompletion(
                    tool_calls=(_call("search_mathlib", {"query": "True"}),)
                ),
                QwenCompletion(
                    tool_calls=(_call("compile_lean", {"proof": "by trivial"}, "c2"),)
                ),
            ]
        )
        query_runner = AttemptRunner(
            model=query_model,
            compiler=_Compiler([_compiler_result(True)]),
            query_tool=query,
            protocol=ProtocolConfig(max_query_calls_per_attempt=0),
            stage="smoke",
        )
        query_record = await query_runner.run(
            _problem(), "compiler_plus_graph_query", 0
        )

        self.assertEqual(compile_record.compiler_calls, 0)
        self.assertEqual(query_record.query_calls, 0)
        self.assertEqual(query.queries, [])
        self.assertEqual(compile_record.events[-1]["type"], "budget_exhausted")
        self.assertTrue(query_record.success)
        self.assertTrue(
            any(event["type"] == "budget_exhausted" for event in query_record.events)
        )

    async def test_query_budget_hides_search_and_prompts_for_compile(self) -> None:
        model = _Model(
            [
                QwenCompletion(
                    tool_calls=(_call("search_mathlib", {"query": "prove True"}),)
                ),
                QwenCompletion(
                    tool_calls=(_call("compile_lean", {"proof": "by trivial"}, "c2"),)
                ),
            ]
        )
        runner = AttemptRunner(
            model=model,
            compiler=_Compiler([_compiler_result(True)]),
            query_tool=_Query(),
            protocol=ProtocolConfig(max_query_calls_per_attempt=1),
            stage="smoke",
        )

        record = await runner.run(
            _problem(), "compiler_plus_standard_query", 0
        )

        self.assertTrue(record.success)
        self.assertEqual(record.query_calls, 1)
        self.assertEqual(record.compiler_calls, 1)
        self.assertEqual(
            [tool["function"]["name"] for tool in model.calls[1][1]],
            ["compile_lean"],
        )
        self.assertIn(
            "The search budget is exhausted",
            model.calls[1][0][-1]["content"],
        )

    async def test_null_tool_budgets_allow_multi_round_repair(self) -> None:
        query = _Query()
        model = _Model(
            [
                QwenCompletion(
                    tool_calls=(_call("search_mathlib", {"query": "first"}, "q1"),)
                ),
                QwenCompletion(
                    tool_calls=(_call("compile_lean", {"proof": "by omega"}, "c1"),)
                ),
                QwenCompletion(
                    tool_calls=(_call("search_mathlib", {"query": "repair"}, "q2"),)
                ),
                QwenCompletion(
                    tool_calls=(_call("compile_lean", {"proof": "by trivial"}, "c2"),)
                ),
            ]
        )
        runner = AttemptRunner(
            model=model,
            compiler=_Compiler(
                [_compiler_result(False, "unknown tactic"), _compiler_result(True)]
            ),
            query_tool=query,
            protocol=ProtocolConfig(
                max_query_calls_per_attempt=None,
                max_compiler_calls_per_attempt=None,
            ),
            stage="smoke",
        )

        record = await runner.run(_problem(), "compiler_plus_graph_query", 0)

        self.assertTrue(record.success)
        self.assertEqual(record.query_calls, 2)
        self.assertEqual(record.compiler_calls, 2)
        self.assertEqual(query.queries, ["first", "repair"])
        self.assertFalse(
            any(event["type"] == "budget_exhausted" for event in record.events)
        )

    async def test_identical_failed_proof_terminates_at_stagnation_limit(self) -> None:
        repeated = [
            QwenCompletion(
                tool_calls=(
                    _call("compile_lean", {"proof": "by omega"}, f"c{index}"),
                )
            )
            for index in range(3)
        ]
        compiler = _Compiler([_compiler_result(False, "unknown tactic")])
        runner = AttemptRunner(
            model=_Model(repeated),
            compiler=compiler,
            protocol=ProtocolConfig(
                max_compiler_calls_per_attempt=None,
                stagnation_repeat_limit=3,
            ),
            stage="smoke",
        )

        record = await runner.run(_problem(), "compiler_only", 0)

        self.assertFalse(record.success)
        self.assertFalse(record.timed_out)
        self.assertEqual(record.status, "complete")
        self.assertEqual(record.compiler_calls, 3)
        self.assertEqual(compiler.proofs, ["by omega"])
        event = record.events[-1]
        self.assertEqual(event["type"], "stagnation_termination")
        self.assertEqual(event["repeat_count"], 3)
        self.assertEqual(event["limit"], 3)
        self.assertEqual(event["compiler_failure_kind"], "proof")
        self.assertNotIn("by omega", json.dumps(event))

    async def test_materially_different_failures_reset_stagnation_counter(self) -> None:
        proofs = ["by omega", "by omega", "by aesop", "by omega", "by omega", "by trivial"]
        model = _Model(
            [
                QwenCompletion(
                    tool_calls=(
                        _call("compile_lean", {"proof": proof}, f"c{index}"),
                    )
                )
                for index, proof in enumerate(proofs)
            ]
        )
        runner = AttemptRunner(
            model=model,
            compiler=_Compiler(
                [
                    _compiler_result(False, "unknown tactic"),
                    _compiler_result(False, "unsolved goals"),
                    _compiler_result(True),
                ]
            ),
            protocol=ProtocolConfig(
                max_compiler_calls_per_attempt=None,
                stagnation_repeat_limit=3,
            ),
            stage="smoke",
        )

        record = await runner.run(_problem(), "compiler_only", 0)

        self.assertTrue(record.success)
        self.assertEqual(record.compiler_calls, 6)
        self.assertFalse(
            any(event["type"] == "stagnation_termination" for event in record.events)
        )

    async def test_null_stagnation_limit_preserves_unlimited_repair(self) -> None:
        proofs = ["by omega", "by omega", "by omega", "by trivial"]
        runner = AttemptRunner(
            model=_Model(
                [
                    QwenCompletion(
                        tool_calls=(
                            _call("compile_lean", {"proof": proof}, f"c{index}"),
                        )
                    )
                    for index, proof in enumerate(proofs)
                ]
            ),
            compiler=_Compiler(
                [_compiler_result(False, "unknown tactic"), _compiler_result(True)]
            ),
            protocol=ProtocolConfig(
                max_compiler_calls_per_attempt=None,
                stagnation_repeat_limit=None,
            ),
            stage="smoke",
        )

        record = await runner.run(_problem(), "compiler_only", 0)

        self.assertTrue(record.success)
        self.assertEqual(record.compiler_calls, 4)
        self.assertFalse(
            any(event["type"] == "stagnation_termination" for event in record.events)
        )

    async def test_resource_failures_do_not_count_as_stagnation(self) -> None:
        resource_failure = CompilerResult(
            success=False,
            complete=False,
            has_sorry=False,
            timed_out=False,
            rejected=False,
            error="compiler memory limit reached",
            stdout="",
            stderr="",
            exit_code=None,
            elapsed_s=0.01,
            failure_kind="resource",
        )
        proofs = ["by omega", "by omega", "by omega", "by trivial"]
        runner = AttemptRunner(
            model=_Model(
                [
                    QwenCompletion(
                        tool_calls=(
                            _call("compile_lean", {"proof": proof}, f"c{index}"),
                        )
                    )
                    for index, proof in enumerate(proofs)
                ]
            ),
            compiler=_Compiler(
                [resource_failure, resource_failure, resource_failure, _compiler_result(True)]
            ),
            protocol=ProtocolConfig(stagnation_repeat_limit=3),
            stage="smoke",
        )

        record = await runner.run(_problem(), "compiler_only", 0)

        self.assertTrue(record.success)
        compiler_events = [
            event for event in record.events if event["type"] == "compiler"
        ]
        self.assertTrue(all(not event["result"]["cached"] for event in compiler_events))
        self.assertFalse(
            any(event["type"] == "stagnation_termination" for event in record.events)
        )

    async def test_repeated_rejected_proof_counts_as_stagnation(self) -> None:
        rejected = CompilerResult(
            success=False,
            complete=False,
            has_sorry=True,
            timed_out=False,
            rejected=True,
            error="proof contains forbidden placeholder",
            stdout="",
            stderr="",
            exit_code=None,
            elapsed_s=0.01,
            failure_kind="rejected",
        )
        runner = AttemptRunner(
            model=_Model(
                [
                    QwenCompletion(
                        tool_calls=(
                            _call("compile_lean", {"proof": "by sorry"}, f"c{index}"),
                        )
                    )
                    for index in range(3)
                ]
            ),
            compiler=_Compiler([rejected]),
            protocol=ProtocolConfig(stagnation_repeat_limit=3),
            stage="smoke",
        )

        record = await runner.run(_problem(), "compiler_only", 0)

        self.assertEqual(record.events[-1]["type"], "stagnation_termination")
        self.assertEqual(record.events[-1]["compiler_failure_kind"], "rejected")

    def test_stagnation_signature_changes_with_compiler_error(self) -> None:
        first = _compiler_result(False, "first error").to_dict()
        second = _compiler_result(False, "second error").to_dict()

        self.assertNotEqual(
            _stagnation_signature("by omega", first),
            _stagnation_signature("by omega", second),
        )
        resource = dict(first, failure_kind="resource")
        self.assertIsNone(_stagnation_signature("by omega", resource))

    def test_stagnation_limit_validation_and_serialization(self) -> None:
        protocol = ProtocolConfig(stagnation_repeat_limit=3)

        self.assertEqual(protocol.to_dict()["stagnation_repeat_limit"], 3)
        self.assertEqual(
            ProtocolConfig.from_dict(protocol.to_dict()).stagnation_repeat_limit,
            3,
        )
        for invalid in (True, 0, 1, -1):
            with self.subTest(invalid=invalid):
                with self.assertRaisesRegex(ValueError, "stagnation_repeat_limit"):
                    ProtocolConfig(stagnation_repeat_limit=invalid)

    def test_max_tokens_accepts_null_and_rejects_nonpositive_values(self) -> None:
        protocol = ProtocolConfig(max_tokens=None)

        self.assertIsNone(protocol.to_dict()["max_tokens"])
        self.assertIsNone(ProtocolConfig.from_dict(protocol.to_dict()).max_tokens)
        for invalid in (True, 0, -1):
            with self.subTest(invalid=invalid):
                with self.assertRaisesRegex(ValueError, "max_tokens"):
                    ProtocolConfig(max_tokens=invalid)

    async def test_budget_guard_follows_all_tool_results_in_same_turn(self) -> None:
        model = _Model(
            [
                QwenCompletion(
                    tool_calls=(
                        _call("search_mathlib", {"query": "prove True"}, "q"),
                        _call("compile_lean", {"proof": "by omega"}, "c"),
                    )
                ),
                QwenCompletion(
                    tool_calls=(_call("compile_lean", {"proof": "by trivial"}, "c2"),)
                ),
            ]
        )
        runner = AttemptRunner(
            model=model,
            compiler=_Compiler(
                [_compiler_result(False, "unknown tactic"), _compiler_result(True)]
            ),
            query_tool=_Query(),
            protocol=ProtocolConfig(max_query_calls_per_attempt=1),
            stage="smoke",
        )

        record = await runner.run(
            _problem(), "compiler_plus_graph_query", 0
        )

        self.assertTrue(record.success)
        self.assertEqual(
            [message["role"] for message in model.calls[1][0][-4:]],
            ["assistant", "tool", "tool", "user"],
        )
        self.assertEqual(
            [message.get("tool_call_id") for message in model.calls[1][0][-3:-1]],
            ["q", "c"],
        )

    async def test_over_budget_search_does_not_skip_later_compile(self) -> None:
        query = _Query()
        model = _Model(
            [
                QwenCompletion(
                    tool_calls=(
                        _call("search_mathlib", {"query": "first"}, "q1"),
                        _call("search_mathlib", {"query": "second"}, "q2"),
                        _call("compile_lean", {"proof": "by trivial"}, "c"),
                    )
                )
            ]
        )
        runner = AttemptRunner(
            model=model,
            compiler=_Compiler([_compiler_result(True)]),
            query_tool=query,
            protocol=ProtocolConfig(max_query_calls_per_attempt=1),
            stage="smoke",
        )

        record = await runner.run(
            _problem(), "compiler_plus_standard_query", 0
        )

        self.assertTrue(record.success)
        self.assertEqual(query.queries, ["first"])
        self.assertEqual(record.query_calls, 1)
        self.assertEqual(record.compiler_calls, 1)
        self.assertTrue(
            any(event["type"] == "budget_exhausted" for event in record.events)
        )

    async def test_invalid_query_argument_does_not_reach_backend(self) -> None:
        query = _Query()
        model = _Model(
            [
                QwenCompletion(
                    tool_calls=(
                        _call("search_mathlib", {"query": None}, "q"),
                        _call("compile_lean", {"proof": "by trivial"}, "c"),
                    )
                )
            ]
        )
        runner = AttemptRunner(
            model=model,
            compiler=_Compiler([_compiler_result(True)]),
            query_tool=query,
            protocol=ProtocolConfig(max_query_calls_per_attempt=1),
            stage="smoke",
        )

        record = await runner.run(
            _problem(), "compiler_plus_graph_query", 0
        )

        self.assertTrue(record.success)
        self.assertEqual(query.queries, [])
        self.assertEqual(record.query_calls, 1)
        self.assertTrue(
            any(
                event["type"] == "tool_error"
                and event.get("name") == "search_mathlib"
                for event in record.events
            )
        )

    async def test_retrieval_failure_is_an_infrastructure_error(self) -> None:
        query = _Query(
            QueryToolResult(
                tool_name="search_mathlib",
                query="prove True",
                results=[],
                elapsed_s=0.1,
                error="HTTPStatusError: 503 Service Unavailable",
                failure_kind="infrastructure",
            )
        )
        runner = AttemptRunner(
            model=_Model(
                [
                    QwenCompletion(
                        tool_calls=(
                            _call("search_mathlib", {"query": "prove True"}),
                        )
                    )
                ]
            ),
            compiler=_Compiler([]),
            query_tool=query,
            protocol=ProtocolConfig(),
            stage="smoke",
        )

        record = await runner.run(
            _problem(), "compiler_plus_standard_query", 0
        )

        self.assertEqual(record.status, "infrastructure_error")
        self.assertFalse(record.success)
        self.assertEqual(record.query_calls, 1)
        self.assertIn("503 Service Unavailable", record.final_error)
        self.assertEqual(
            [event["type"] for event in record.events],
            ["model", "query"],
        )

    async def test_attempt_timeout_is_terminal_failure_but_exception_is_infrastructure(self) -> None:
        class _SlowModel:
            async def complete(self, *_args, **_kwargs):
                await asyncio.sleep(1)

        timeout_runner = AttemptRunner(
            model=_SlowModel(),
            compiler=_Compiler([]),
            protocol=ProtocolConfig(attempt_timeout_s=0.01),
            stage="smoke",
        )
        timeout_record = await timeout_runner.run(_problem(), "compiler_only", 0)

        exception_runner = AttemptRunner(
            model=_Model([]),
            compiler=_Compiler([]),
            protocol=ProtocolConfig(),
            stage="smoke",
        )
        exception_record = await exception_runner.run(
            _problem(), "compiler_only", 0
        )

        self.assertTrue(timeout_record.timed_out)
        self.assertEqual(timeout_record.status, "complete")
        self.assertFalse(timeout_record.success)
        self.assertEqual(timeout_record.events[-1]["type"], "attempt_timeout")
        self.assertEqual(exception_record.status, "infrastructure_error")
        self.assertIn("IndexError", exception_record.final_error)

    async def test_attempt_timeout_rejects_late_result_after_cancel_is_suppressed(self) -> None:
        class _CancellationSuppressingModel:
            async def complete(self, *_args, **_kwargs):
                try:
                    await asyncio.sleep(1)
                except asyncio.CancelledError:
                    # HTTP transports are allowed to finish a response while
                    # cancellation is being delivered.  Simulate a late proof
                    # that must not escape the enclosing scientific deadline.
                    return QwenCompletion(
                        tool_calls=(
                            _call("compile_lean", {"proof": "by trivial"}),
                        )
                    )

        compiler = _Compiler([_compiler_result(True)])
        runner = AttemptRunner(
            model=_CancellationSuppressingModel(),
            compiler=compiler,
            protocol=ProtocolConfig(attempt_timeout_s=0.01),
            stage="smoke",
        )

        record = await runner.run(_problem(), "compiler_only", 0)

        self.assertTrue(record.timed_out)
        self.assertEqual(record.status, "complete")
        self.assertFalse(record.success)
        self.assertEqual(record.final_proof, "")
        self.assertEqual(compiler.proofs, [])
        self.assertEqual(record.events[-1]["type"], "attempt_timeout")

    async def test_attempt_timeout_classifies_late_transport_exception_as_timeout(self) -> None:
        class _CancellationSuppressingModel:
            async def complete(self, *_args, **_kwargs):
                try:
                    await asyncio.sleep(1)
                except asyncio.CancelledError:
                    # Model clients can retry after cancellation and finally
                    # surface a transport exception beyond the attempt budget.
                    await asyncio.sleep(0.01)
                    raise RuntimeError("late transport failure")

        runner = AttemptRunner(
            model=_CancellationSuppressingModel(),
            compiler=_Compiler([]),
            protocol=ProtocolConfig(attempt_timeout_s=0.01),
            stage="smoke",
        )

        record = await runner.run(_problem(), "compiler_only", 0)

        self.assertTrue(record.timed_out)
        self.assertEqual(record.status, "complete")
        self.assertFalse(record.success)
        self.assertEqual(record.final_proof, "")
        self.assertEqual(record.events[-1]["type"], "attempt_timeout")
        self.assertNotIn("late transport failure", record.final_error)

    async def test_compiler_infrastructure_failure_is_fully_logged(self) -> None:
        result = CompilerResult(
            success=False,
            complete=False,
            has_sorry=False,
            timed_out=False,
            rejected=False,
            error="compiler unavailable",
            stdout="",
            stderr="",
            exit_code=None,
            elapsed_s=0.01,
            failure_kind="infrastructure",
        )
        runner = AttemptRunner(
            model=_Model(
                [QwenCompletion(tool_calls=(_call("compile_lean", {"proof": "by trivial"}),))]
            ),
            compiler=_Compiler([result]),
            protocol=ProtocolConfig(),
            stage="smoke",
        )

        record = await runner.run(_problem(), "compiler_only", 0)

        self.assertEqual(record.status, "infrastructure_error")
        compiler_events = [event for event in record.events if event["type"] == "compiler"]
        self.assertEqual(len(compiler_events), 1)
        self.assertEqual(compiler_events[0]["result"]["failure_kind"], "infrastructure")

    async def test_compiler_infrastructure_failure_retries_same_operation(self) -> None:
        infrastructure = CompilerResult(
            success=False,
            complete=False,
            has_sorry=False,
            timed_out=False,
            rejected=False,
            error="temporary compiler failure",
            stdout="",
            stderr="",
            exit_code=None,
            elapsed_s=0.01,
            failure_kind="infrastructure",
        )
        compiler = _Compiler([infrastructure, _compiler_result(True)])
        runner = AttemptRunner(
            model=_Model(
                [QwenCompletion(tool_calls=(_call("compile_lean", {"proof": "by trivial"}),))]
            ),
            compiler=compiler,
            protocol=ProtocolConfig(compiler={"operation_retries": 1}),
            stage="smoke",
        )

        record = await runner.run(_problem(), "compiler_only", 0)

        self.assertTrue(record.success)
        self.assertEqual(record.compiler_calls, 1)
        self.assertEqual(compiler.proofs, ["by trivial", "by trivial"])
        event = next(event for event in record.events if event["type"] == "compiler")
        self.assertEqual(event["result"]["operation_retries"], 1)

    async def test_systems_send_identical_sampling_and_seed(self) -> None:
        captured = []
        for system in (
            "compiler_only",
            "compiler_plus_standard_query",
            "compiler_plus_graph_query",
        ):
            model = _Model([QwenCompletion(content="stop")])
            runner = AttemptRunner(
                model=model,
                compiler=_Compiler([]),
                query_tool=None if system == "compiler_only" else _Query(),
                protocol=ProtocolConfig(
                    temperature=0.7,
                    top_p=0.9,
                    max_tokens=321,
                    sampling_top_k=17,
                    model={"chat_template_kwargs": {"enable_thinking": False}},
                ),
                stage="smoke",
            )
            await runner.run(_problem(), system, 0, seed=99)
            sampling = dict(model.calls[0][2])
            tool_choice = sampling.pop("tool_choice")
            captured.append((sampling, model.calls[0][3], tool_choice))

        self.assertEqual(
            [(sampling, seed) for sampling, seed, _choice in captured],
            [(captured[0][0], captured[0][1])] * 3,
        )
        self.assertEqual(
            captured[0][2],
            {"type": "function", "function": {"name": "compile_lean"}},
        )
        self.assertEqual(captured[1][2:], ("auto",))
        self.assertEqual(captured[2][2:], ("auto",))

    async def test_repeated_proof_uses_per_attempt_compiler_cache(self) -> None:
        compiler = _Compiler([_compiler_result(False, "same failure")])
        runner = AttemptRunner(
            model=_Model(
                [
                    QwenCompletion(
                        tool_calls=(_call("compile_lean", {"proof": "by omega"}, "c1"),)
                    ),
                    QwenCompletion(
                        tool_calls=(_call("compile_lean", {"proof": "by omega"}, "c2"),)
                    ),
                ]
            ),
            compiler=compiler,
            protocol=ProtocolConfig(max_compiler_calls_per_attempt=2),
            stage="smoke",
        )

        record = await runner.run(_problem(), "compiler_only", 0)

        self.assertFalse(record.success)
        self.assertEqual(record.compiler_calls, 2)
        self.assertEqual(compiler.proofs, ["by omega"])
        compiler_events = [event for event in record.events if event["type"] == "compiler"]
        self.assertFalse(compiler_events[0]["result"]["cached"])
        self.assertTrue(compiler_events[1]["result"]["cached"])
        self.assertIn("materially different", compiler_events[1]["result"]["guidance"])

    async def test_compiler_history_is_compact_but_artifact_keeps_full_result(self) -> None:
        long_error = "prefix\n" + "goal detail " * 1000 + "\nrepair-relevant tail"
        failed = _compiler_result(False, long_error)
        failed = CompilerResult(**{**failed.to_dict(), "stdout": "raw output " * 2000})
        model = _Model(
            [
                QwenCompletion(
                    tool_calls=(_call("compile_lean", {"proof": "by omega"}, "c1"),)
                ),
                QwenCompletion(
                    tool_calls=(_call("compile_lean", {"proof": "by trivial"}, "c2"),)
                ),
            ]
        )
        runner = AttemptRunner(
            model=model,
            compiler=_Compiler([failed, _compiler_result(True)]),
            protocol=ProtocolConfig(max_compiler_calls_per_attempt=2),
            stage="smoke",
        )

        record = await runner.run(_problem(), "compiler_only", 0)

        self.assertTrue(record.success)
        context = json.loads(model.calls[1][0][-1]["content"])
        self.assertNotIn("stdout", context)
        self.assertNotIn("source_hash", context)
        self.assertTrue(context["diagnostic_truncated"])
        self.assertIn("repair-relevant tail", context["error"])
        self.assertLessEqual(len(context["error"]), 4000)
        compiler_event = next(
            event for event in record.events if event["type"] == "compiler"
        )
        self.assertEqual(compiler_event["result"]["stdout"], "raw output " * 2000)

    async def test_final_text_without_compile_is_not_accepted(self) -> None:
        runner = AttemptRunner(
            model=_Model([QwenCompletion(content="by trivial", finish_reason="stop")]),
            compiler=_Compiler([]),
            protocol=ProtocolConfig(),
            stage="smoke",
        )

        record = await runner.run(_problem(), "compiler_only", 0)

        self.assertFalse(record.success)
        self.assertIn("without a successful compile_lean", record.final_error)

    async def test_malformed_and_disallowed_tools_do_not_execute(self) -> None:
        model = _Model(
            [
                QwenCompletion(
                    tool_calls=(NativeToolCall("bad", "compile_lean", "not-json"),)
                ),
                QwenCompletion(
                    tool_calls=(_call("search_mathlib", {"query": "x"}),)
                ),
                QwenCompletion(content="stop"),
            ]
        )
        runner = AttemptRunner(
            model=model,
            compiler=_Compiler([]),
            protocol=ProtocolConfig(),
            stage="smoke",
        )

        record = await runner.run(_problem(), "compiler_only", 0)

        self.assertFalse(record.success)
        self.assertEqual(record.compiler_calls, 1)
        self.assertEqual(record.query_calls, 0)
        self.assertGreaterEqual(
            [event["type"] for event in record.events].count("tool_error"), 2
        )

    async def test_malformed_tool_arguments_are_sanitized_only_in_model_history(
        self,
    ) -> None:
        malformed = '{"proof":"unterminated'
        model = _Model(
            [
                QwenCompletion(
                    tool_calls=(NativeToolCall("bad", "compile_lean", malformed),)
                ),
                QwenCompletion(
                    tool_calls=(
                        _call("compile_lean", {"proof": "by trivial"}, "good"),
                    )
                ),
            ]
        )
        compiler = _Compiler([_compiler_result(True)])
        runner = AttemptRunner(
            model=model,
            compiler=compiler,
            protocol=ProtocolConfig(max_compiler_calls_per_attempt=2),
            stage="smoke",
        )

        record = await runner.run(_problem(), "compiler_only", 0)

        self.assertTrue(record.success)
        self.assertEqual(compiler.proofs, ["by trivial"])
        replayed_messages = model.calls[1][0]
        assistant = replayed_messages[-2]
        tool_response = replayed_messages[-1]
        self.assertEqual(assistant["role"], "assistant")
        self.assertEqual(assistant["tool_calls"][0]["id"], "bad")
        self.assertEqual(
            assistant["tool_calls"][0]["function"],
            {"name": "compile_lean", "arguments": "{}"},
        )
        self.assertEqual(tool_response["role"], "tool")
        self.assertEqual(tool_response["tool_call_id"], "bad")
        self.assertIn("invalid tool arguments", tool_response["content"])
        first_model_event = next(
            event for event in record.events if event["type"] == "model"
        )
        self.assertEqual(
            first_model_event["tool_calls"][0]["function"]["arguments"],
            malformed,
        )

    async def test_malformed_compile_call_consumes_the_sample_candidate_budget(
        self,
    ) -> None:
        malformed = '{"proof":"unterminated'
        model = _Model(
            [
                QwenCompletion(
                    tool_calls=(NativeToolCall("bad", "compile_lean", malformed),)
                ),
                QwenCompletion(
                    tool_calls=(_call("compile_lean", {"proof": "by trivial"}, "extra"),)
                ),
            ]
        )
        compiler = _Compiler([])
        runner = AttemptRunner(
            model=model,
            compiler=compiler,
            protocol=ProtocolConfig(max_compiler_calls_per_attempt=1),
            stage="smoke",
        )

        record = await runner.run(_problem(), "compiler_only", 0)

        self.assertFalse(record.success)
        self.assertEqual(record.compiler_calls, 1)
        self.assertEqual(record.model_calls, 1)
        self.assertEqual(compiler.proofs, [])
        self.assertIn("invalid compile_lean arguments", record.final_error)

    async def test_non_object_tool_arguments_are_sanitized_in_model_history(self) -> None:
        for index, raw_arguments in enumerate(("[]", '"text"', "null")):
            with self.subTest(raw_arguments=raw_arguments):
                model = _Model(
                    [
                        QwenCompletion(
                            tool_calls=(
                                NativeToolCall(
                                    f"bad-{index}", "compile_lean", raw_arguments
                                ),
                            )
                        ),
                        QwenCompletion(
                            tool_calls=(
                                _call(
                                    "compile_lean",
                                    {"proof": "by trivial"},
                                    f"good-{index}",
                                ),
                            )
                        ),
                    ]
                )
                runner = AttemptRunner(
                    model=model,
                    compiler=_Compiler([_compiler_result(True)]),
                    protocol=ProtocolConfig(max_compiler_calls_per_attempt=2),
                    stage="smoke",
                )

                record = await runner.run(_problem(), "compiler_only", 0)

                self.assertTrue(record.success)
                self.assertEqual(
                    model.calls[1][0][-2]["tool_calls"][0]["function"]["arguments"],
                    "{}",
                )

    async def test_valid_tool_arguments_are_preserved_in_model_history(self) -> None:
        raw_arguments = '{ "proof" : "by omega" }'
        model = _Model(
            [
                QwenCompletion(
                    tool_calls=(
                        NativeToolCall("first", "compile_lean", raw_arguments),
                    )
                ),
                QwenCompletion(content="stop"),
            ]
        )
        runner = AttemptRunner(
            model=model,
            compiler=_Compiler([_compiler_result(False, "failed")]),
            protocol=ProtocolConfig(max_compiler_calls_per_attempt=2),
            stage="smoke",
        )

        await runner.run(_problem(), "compiler_only", 0)

        self.assertEqual(
            model.calls[1][0][-2]["tool_calls"][0]["function"]["arguments"],
            raw_arguments,
        )


class QwenToolClientTests(unittest.IsolatedAsyncioTestCase):
    async def test_attempt_deadline_prevents_full_budget_model_retry(self) -> None:
        calls = 0
        clock = 0.0

        async def timeout_at_deadline(request: httpx.Request) -> httpx.Response:
            nonlocal calls, clock
            calls += 1
            clock = 5.0
            raise httpx.ReadTimeout("late response", request=request)

        http_client = httpx.AsyncClient(
            transport=httpx.MockTransport(timeout_at_deadline)
        )
        client = QwenToolClient(
            base_url="http://127.0.0.1:18001",
            model="Qwen/Qwen3.6-27B",
            timeout_s=100.0,
            operation_retries=2,
            client=http_client,
        )
        with mock.patch(
            "leansearchv2.minif2f_eval.model.time.perf_counter",
            side_effect=lambda: clock,
        ):
            with self.assertRaises(asyncio.TimeoutError):
                await client.complete(
                    [],
                    [],
                    {"temperature": 0, "top_p": 1, "max_tokens": None},
                    0,
                    deadline=5.0,
                )
        self.assertEqual(calls, 1)
        await http_client.aclose()

    async def test_null_max_tokens_omits_request_field(self) -> None:
        captured: dict = {}

        async def handler(request: httpx.Request) -> httpx.Response:
            captured.update(json.loads(request.content))
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {"content": "done", "tool_calls": []},
                        }
                    ],
                    "usage": {},
                },
            )

        http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        client = QwenToolClient(
            base_url="http://127.0.0.1:18001",
            model="Qwen/Qwen3.6-27B",
            client=http_client,
        )
        await client.complete(
            [],
            [],
            {"temperature": 0, "top_p": 1, "max_tokens": None},
            0,
        )
        await http_client.aclose()

        self.assertNotIn("max_tokens", captured)

    async def test_request_and_response_preserve_native_tool_details(self) -> None:
        captured: dict = {}

        async def handler(request: httpx.Request) -> httpx.Response:
            captured.update(json.loads(request.content))
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "finish_reason": "tool_calls",
                            "message": {
                                "content": None,
                                "reasoning_content": "try trivial",
                                "tool_calls": [
                                    {
                                        "id": "call_7",
                                        "type": "function",
                                        "function": {
                                            "name": "compile_lean",
                                            "arguments": {"proof": "by trivial"},
                                        },
                                    }
                                ],
                            },
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 10,
                        "completion_tokens": 4,
                        "total_tokens": 14,
                    },
                },
            )

        transport = httpx.MockTransport(handler)
        http_client = httpx.AsyncClient(transport=transport)
        client = QwenToolClient(
            base_url="http://127.0.0.1:18001",
            model="Qwen/Qwen3.6-27B",
            client=http_client,
        )
        completion = await client.complete(
            [{"role": "user", "content": "prove"}],
            tools_for_system("compiler_only"),
            {
                "temperature": 0.6,
                "top_p": 0.95,
                "max_tokens": 128,
                "top_k": 20,
                "tool_choice": "required",
                "chat_template_kwargs": {"enable_thinking": True},
            },
            123,
        )
        await http_client.aclose()

        self.assertEqual(captured["seed"], 123)
        self.assertEqual(captured["top_k"], 20)
        self.assertEqual(captured["tool_choice"], "required")
        self.assertEqual(
            captured["chat_template_kwargs"], {"enable_thinking": True}
        )
        self.assertEqual(completion.reasoning_content, "try trivial")
        self.assertEqual(completion.finish_reason, "tool_calls")
        self.assertEqual(completion.usage["total_tokens"], 14)
        self.assertEqual(completion.tool_calls[0].name, "compile_lean")
        self.assertEqual(
            json.loads(completion.tool_calls[0].arguments),
            {"proof": "by trivial"},
        )

    async def test_missing_choices_is_rejected(self) -> None:
        async def handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json={"choices": []})

        http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        client = QwenToolClient(
            base_url="http://127.0.0.1:18001",
            model="Qwen/Qwen3.6-27B",
            client=http_client,
        )
        with self.assertRaisesRegex(ValueError, "no choices"):
            await client.complete(
                [],
                [],
                {"temperature": 0, "top_p": 1, "max_tokens": 1},
                0,
            )
        await http_client.aclose()

    async def test_transient_http_error_is_retried_but_bad_request_is_not(self) -> None:
        calls = 0

        async def transient(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            if calls == 1:
                return httpx.Response(503, request=request, text="busy")
            return httpx.Response(
                200,
                request=request,
                json={
                    "choices": [
                        {"finish_reason": "stop", "message": {"content": "done"}}
                    ]
                },
            )

        http_client = httpx.AsyncClient(transport=httpx.MockTransport(transient))
        client = QwenToolClient(
            base_url="http://127.0.0.1:18001",
            model="Qwen/Qwen3.6-27B",
            operation_retries=1,
            client=http_client,
        )
        with mock.patch(
            "leansearchv2.minif2f_eval.model.asyncio.sleep", new=mock.AsyncMock()
        ):
            completion = await client.complete(
                [], [], {"temperature": 0, "top_p": 1, "max_tokens": 1}, 0
            )
        self.assertEqual(calls, 2)
        self.assertEqual(completion.operation_retries, 1)
        await http_client.aclose()

        bad_calls = 0

        async def bad_request(request: httpx.Request) -> httpx.Response:
            nonlocal bad_calls
            bad_calls += 1
            return httpx.Response(400, request=request, text="bad")

        bad_http = httpx.AsyncClient(transport=httpx.MockTransport(bad_request))
        bad_client = QwenToolClient(
            base_url="http://127.0.0.1:18001",
            model="Qwen/Qwen3.6-27B",
            operation_retries=2,
            client=bad_http,
        )
        with self.assertRaisesRegex(httpx.HTTPStatusError, "response body: bad"):
            await bad_client.complete(
                [], [], {"temperature": 0, "top_p": 1, "max_tokens": 1}, 0
            )
        self.assertEqual(bad_calls, 1)
        await bad_http.aclose()

    def test_negative_operation_retries_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "non-negative"):
            QwenToolClient(
                base_url="http://127.0.0.1:18001",
                model="Qwen/Qwen3.6-27B",
                operation_retries=-1,
            )
        with self.assertRaisesRegex(ValueError, "compiler.operation_retries"):
            ProtocolConfig(compiler={"operation_retries": -1})


if __name__ == "__main__":
    unittest.main()
