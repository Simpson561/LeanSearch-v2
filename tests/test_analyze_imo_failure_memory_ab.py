from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))


def _load(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / filename)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


analysis = _load(
    "analyze_imo_failure_memory_ab", "analyze_imo_failure_memory_ab.py"
)
verification = _load(
    "verify_imo_failure_memory_ab_kernel",
    "verify_imo_failure_memory_ab_kernel.py",
)
audit_module = _load(
    "audit_imo_compile_trajectories_a2", "audit_imo_compile_trajectories.py"
)


def _memory_summary() -> dict:
    return {
        "type": "free_failure_memory_summary",
        "single_trajectory": True,
        "unique_failure_states": 1,
        "failure_state_observations": 2,
        "repeated_state_observations": 1,
        "dead_end_prompts": 1,
        "prevented_repeated_actions": 1,
        "duplicate_queries_suppressed": 1,
        "best_proof": "by\n  omega",
        "best_snapshot": {"success": False},
        "latest_compiler_feedback": {"error": "failed"},
        "failure_states": [],
    }


def test_a2_validity_requires_single_trajectory_and_full_state_material() -> None:
    state = {
        "primary_error_category": "unsolved_goals",
        "normalized_error": "unsolved goals",
        "unresolved_goals": ["False"],
        "key_local_context": ["h : True"],
        "failed_tactic": "exact",
        "failed_declarations": ["False.elim"],
        "related_code_snippet": ["exact False.elim ?_"],
        "state_fingerprint": "a" * 64,
    }
    row = {
        "problem_id": "PB-Basic-001",
        "success": False,
        "events": [
            {
                "type": "failure_memory_observation",
                "state": state,
                "modification": {"edit_kind": "local_patch"},
            },
            _memory_summary(),
        ],
    }

    payload = analysis._a2_validity([row])

    assert payload["pass"] is True
    assert all(payload["checks"].values())


def test_success_extraction_skips_blocked_compile_tool_submission() -> None:
    failed = "by\n  omega"
    good = "by\n  trivial"

    def model(proof: str, call_id: str) -> dict:
        return {
            "type": "model",
            "tool_calls": [
                {
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": "compile_lean",
                        "arguments": json.dumps({"proof": proof}),
                    },
                }
            ],
        }

    record = {
        "events": [
            model(failed, "first"),
            {"type": "compiler", "result": {"success": False}},
            model(failed, "blocked"),
            {"type": "failure_memory_action_blocked"},
            model(good, "good"),
            {"type": "compiler", "result": {"success": True}},
        ]
    }

    assert verification._successful_event_proof(record) == good
    attempts = audit_module._compile_attempts(record)
    assert len(attempts) == 2
    assert attempts[-1]["proof"] == good
    assert attempts[-1]["success"] is True
    assert attempts[-1]["model_call"] == 3


def test_success_must_have_no_later_model_or_tool_work() -> None:
    clean = {
        "success": True,
        "events": [
            {"type": "model"},
            {"type": "compiler", "result": {"success": True}},
            _memory_summary(),
        ],
    }
    dirty = {
        **clean,
        "events": clean["events"]
        + [{"type": "model"}],
    }

    assert analysis._stops_immediately_after_success(clean) is True
    assert analysis._stops_immediately_after_success(dirty) is False
