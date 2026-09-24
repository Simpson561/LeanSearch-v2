from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]


def _load_script(name: str, relative_path: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / relative_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_draining_before_first_task_does_not_wait_on_empty_set(tmp_path):
    import asyncio
    from leansearchv2.prove.run import ProveProblem
    runner = _load_script("drain_runner", "scripts/reproduce_mathlibmpr_prop_gemini31pro_a2_table3.py")
    drain = tmp_path / "drain"
    drain.touch()
    result = asyncio.run(runner._run_mode(
        "none", [ProveProblem(problem_id="demo", formal_statement="example : True := by")],
        output=tmp_path, retriever=None, parallelism=1, verifier=None,
        recorder=None, benchmark="MathlibMPR-Prop", resume=False,
        max_trajectory_retries=0, max_model_calls=63, max_query_calls=32,
        max_compiler_calls=32, strict_integrity=True, drain_file=drain,
        failure_memory=False,
    ))
    assert result["drained"] is True
    assert result["complete"] is False


def test_invalidated_output_is_rejected_before_manifest_write(tmp_path, monkeypatch):
    import asyncio
    from types import SimpleNamespace
    runner = _load_script("invalid_runner", "scripts/reproduce_mathlibmpr_prop_gemini31pro_a2_table3.py")
    monkeypatch.setattr(runner, "_load_mathlibmpr_prop", lambda: [])
    (tmp_path / "INVALIDATED.md").touch()
    args = SimpleNamespace(benchmark="mathlibmpr_prop", ids=None, offset=0, limit=None, output=str(tmp_path))
    with pytest.raises(RuntimeError, match="invalidated"):
        asyncio.run(runner.run(args))
    assert not (tmp_path / "run_manifest.json").exists()


def test_fate_corrected_success_requires_integrity_and_no_escape() -> None:
    analysis = _load_script(
        "fate_analysis", "scripts/analyze_fate_h_gemini31pro_table3.py"
    )
    row = {
        "attempts": [
            {
                "round": 0,
                "success": True,
                "integrity_valid": False,
                "proof": "example : True := by trivial",
            }
        ]
    }
    assert analysis._success_round(row, no_escape=False) == 0
    assert analysis._success_round(row, no_escape=True) is None

    row["attempts"][0]["integrity_valid"] = True
    assert analysis._success_round(row, no_escape=True) == 0

    row["attempts"][0]["proof"] = "example : True := by sorry"
    assert analysis._success_round(row, no_escape=True) is None


def test_legacy_cost_reconstruction_uses_client_maxima_without_double_counting() -> None:
    analysis = _load_script(
        "fate_cost_analysis", "scripts/analyze_fate_h_gemini31pro_table3.py"
    )

    def event(phase, role, branch, requests, input_tokens, output_tokens):
        return {
            "phase": phase,
            "role": role,
            "branch_index": branch,
            "usage_after": {
                "requests": requests,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "cache_creation_input_tokens": 0,
                "cache_read_input_tokens": 0,
            },
        }

    events = [
        # Query and prover share the same proof client, so only its cumulative
        # maximum is retained rather than adding both wrappers.
        event("proof_stage", "query", None, 1, 10, 20),
        event("proof_stage", "prover", None, 2, 30, 40),
        # Two overlapping filter completions expose cumulative snapshots.  The
        # second already includes the first and must not be summed with it.
        event("reasoning_prefetch", "filter", 0, 1, 100, 10),
        event("reasoning_prefetch", "filter", 0, 2, 220, 25),
        # A distinct role is a distinct underlying client and is additive.
        event("reasoning_prefetch", "judge", 0, 1, 50, 5),
    ]
    assert analysis._reconstruct_client_aggregate_usage(events) == {
        "requests": 5,
        "input_tokens": 300,
        "output_tokens": 70,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": 0,
    }

def test_frozen_benchmark_loaders_have_exact_unique_sizes() -> None:
    runner = _load_script(
        "fate_runner", "scripts/reproduce_mathlibmpr_prop_gemini31pro_a2_table3.py"
    )
    mpr = runner._load_mathlibmpr_prop()
    fate = runner._load_fate_h()
    assert len(mpr) == len({problem.problem_id for problem in mpr}) == 50
    assert len(fate) == len({problem.problem_id for problem in fate}) == 100


def test_query31_corrected_success_requires_integrity_and_no_escape() -> None:
    analysis = _load_script(
        "query31_analysis", "scripts/analyze_query31_five_cells.py"
    )
    row = {
        "attempts": [{
            "round": 3,
            "success": True,
            "integrity_valid": False,
            "proof": "example : True := by trivial",
        }]
    }
    assert analysis._success_round(row, corrected=False) == 3
    assert analysis._success_round(row, corrected=True) is None
    row["attempts"][0]["integrity_valid"] = True
    assert analysis._success_round(row, corrected=True) == 3
    row["attempts"][0]["proof"] = "example : True := by sorry"
    assert analysis._success_round(row, corrected=True) is None


def test_query31_dual_renderer_accepts_two_complete_audited_benchmarks() -> None:
    renderer = _load_script(
        "query31_renderer", "scripts/render_query31_dual_report.py"
    )

    def analysis(name: str, n: int):
        def cell():
            scores = {
                str(k): {
                    "solved": min(k, n),
                    "accuracy": min(k, n) / n,
                    "solved_ids": [f"p{i}" for i in range(min(k, n))],
                }
                for k in (8, 16, 32)
            }
            costs = {
                str(k): {"total_api_cost_usd": float(k)}
                for k in (8, 16, 32)
            }
            return {
                "n": n,
                "pass_at_k": scores,
                "pass_at_k_corrected": scores,
                "cost_at_k": costs,
                "failure_memory_statistics": {
                    "failure_state_observations": 1,
                    "repeated_state_observations": 2,
                    "dead_end_prompts": 3,
                    "prevented_repeated_actions": 4,
                    "duplicate_queries_suppressed": 5,
                },
            }

        return {
            "benchmark": name,
            "expected_n": n,
            "complete": True,
            "audit_pass": True,
            "compiler_integrity_enforced": False,
            "cells": {key: cell() for key in renderer.LABELS},
            "global_cost_ledger": {
                "selected_normal_cost_usd": 10.0,
                "unselected_or_incomplete_cost_usd": 1.0,
            },
        }

    def audit(name: str):
        return {
            "benchmark": name,
            "status": "PASS",
            "successful_records": 10,
            "corrected_records": 9,
            "unexpected_recheck_failures": 0,
        }

    report = renderer._render(
        analysis("MathlibMPR-Prop", 50), audit("MathlibMPR-Prop"),
        analysis("FATE-H", 100), audit("FATE-H"),
    )
    assert "Failure Memory 32+8" in report
    assert "阻止重复候选" in report
    assert "唯一处理变量是 Failure Memory" in report
    assert "paper_raw" in report
    assert "两种分数允许不同" in report
    assert "严格 gate 下两种分数应完全相同" not in report
    assert "MathlibMPR-Prop" in report
    assert "FATE-H" in report


def test_final_report_renderer_refuses_incomplete_input_and_renders_audited_cells() -> None:
    renderer = _load_script(
        "fate_report", "scripts/render_fate_h_gemini31pro_table3_report.py"
    )

    def cell():
        scores = {
            str(k): {
                "solved": k,
                "accuracy": k / 100,
                "solved_ids": [f"p{i}" for i in range(k)],
            }
            for k in (8, 16, 32)
        }
        costs = {
            str(k): {
                "total_api_cost_usd": float(k),
                "cost_per_no_escape_success_usd": 1.0,
            }
            for k in (8, 16, 32)
        }
        return {
            "n": 100,
            "pass_at_k": scores,
            "pass_at_k_no_escape": scores,
            "cost_at_k": costs,
        }

    analysis = {
        "benchmark": "FATE-H",
        "expected_n": 100,
        "complete": False,
        "audit_pass": True,
        "cells": {key: cell() for key in renderer.LABELS},
        "global_cost_ledger": {
            "selected_normal_cost_usd": 10.0,
            "unselected_or_incomplete_cost_usd": 1.0,
            "selected_normal_events": 50,
        },
    }
    audit = {
        "benchmark": "FATE-H",
        "status": "PASS",
        "successful_records": 10,
        "corrected_records": 9,
        "excluded_raw_successes": 1,
        "unexpected_recheck_failures": 0,
    }
    with pytest.raises(ValueError, match="incomplete"):
        renderer._render(analysis, audit)

    analysis["complete"] = True
    report = renderer._render(analysis, audit)
    assert "Graph Search Reasoning" in report
    assert "8/100 (8.0%)" in report
    assert "$32.0000" in report
