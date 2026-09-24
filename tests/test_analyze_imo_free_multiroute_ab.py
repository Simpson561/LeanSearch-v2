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
    "analyze_imo_free_multiroute_ab", "analyze_imo_free_multiroute_ab.py"
)
verification = _load(
    "verify_imo_free_multiroute_ab_kernel",
    "verify_imo_free_multiroute_ab_kernel.py",
)


def test_record_cost_matches_gemini_cached_token_formula() -> None:
    record = {
        "token_usage": {
            "input_tokens": 1_000_000,
            "cache_read_input_tokens": 400_000,
            "output_tokens": 100_000,
        }
    }
    summary = {
        "api_pricing_usd_per_mtok": {"input": 2.0, "output": 12.0}
    }
    # 600k uncached * $2/M + 400k cached * $0.2/M + 100k output * $12/M.
    assert analysis._record_cost(record, summary) == 2.48


def test_paired_bootstrap_reports_observed_difference() -> None:
    payload = analysis._paired_bootstrap(
        [1.0, 1.0, 0.0, 0.0],
        [1.0, 0.0, 1.0, 0.0],
        resamples=100,
        seed=7,
    )
    assert payload["direction"] == "A1_minus_A"
    assert payload["observed_mean_delta"] == 0.0
    assert payload["resamples"] == 100


def test_route_statistics_separate_within_route_repeats() -> None:
    route_summary = {
        "type": "free_multiroute_summary",
        "routes_explored": 5,
        "materially_distinct_routes": 4,
        "post_initial_route_switches": 3,
        "winning_route_id": 5,
        "success_after_scheduler_switch": True,
        "duplicate_queries_suppressed": 2,
    }
    feedback = lambda repeat, progress: {
        "type": "compiler",
        "result": {
            "success": False,
            "free_multiroute_feedback": {
                "same_error_repeat_count": repeat,
                "formal_progress": {"made_progress": progress},
            },
        },
    }
    payload = analysis._a1_route_statistics(
        [
            {
                "problem_id": "PB-Basic-001",
                "success": True,
                "events": [
                    feedback(1, True),
                    feedback(2, False),
                    {
                        "type": "free_route_switch",
                        "from_route_id": 4,
                        "to_route_id": 5,
                    },
                    route_summary,
                ],
            }
        ]
    )
    assert payload["within_route_failed_compiles"] == 2
    assert payload["within_route_repeated_error_occurrences"] == 1
    assert payload["within_route_repeated_error_ratio"] == 0.5
    assert payload["successes_after_scheduler_switch"] == ["PB-Basic-001"]
    assert payload["successes_on_route_reached_after_switch"] == [
        "PB-Basic-001"
    ]
    assert payload["post_initial_route_switches"] == 3


def test_success_extraction_keeps_early_success_before_later_failures() -> None:
    good = "by\n  trivial"
    bad = "by\n  contradiction"

    def model(proof: str, index: int) -> dict:
        return {
            "type": "model",
            "tool_calls": [
                {
                    "id": f"c{index}",
                    "type": "function",
                    "function": {
                        "name": "compile_lean",
                        "arguments": json.dumps({"proof": proof}),
                    },
                }
            ],
        }

    record = {
        "final_proof": good,
        "events": [
            model(good, 1),
            {"type": "compiler", "result": {"success": True}},
            model(bad, 2),
            {"type": "compiler", "result": {"success": False}},
        ],
    }
    assert verification._successful_event_proof(record) == good


def test_normalized_config_allows_only_preregistered_strategy_differences() -> None:
    base = {
        "dataset": {"subset": "basic"},
        "experiment": {"arm": "A", "output_dir": "a", "parallelism": 3},
        "protocol": {
            "prompt_template": "free",
            "repair_strategy": {"mode": "free"},
            "max_model_calls_per_attempt": 32,
        },
    }
    a1 = {
        "dataset": {"subset": "basic"},
        "experiment": {"arm": "A1", "output_dir": "a1", "parallelism": 3},
        "protocol": {
            "prompt_template": "multiroute",
            "repair_strategy": {"mode": "free_multiroute"},
            "max_model_calls_per_attempt": 32,
        },
    }
    assert analysis._normalized_config(base) == analysis._normalized_config(a1)
