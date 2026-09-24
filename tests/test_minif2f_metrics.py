from __future__ import annotations

import unittest

from leansearchv2.minif2f_eval.metrics import (
    aggregate_per_problem,
    paired_bootstrap_ci,
    paired_rescue_loss,
    pass_at_k,
    textual_retrieved_usage,
)
from leansearchv2.minif2f_eval.schema import TrajectoryRecord


PASS_K_VALUES = (1, 8, 16, 32, 64, 128)


def _record(
    problem_id: str,
    sample_index: int,
    *,
    stage: str = "valid_full_pass128",
    split: str = "valid",
    system: str = "compiler_plus_standard_query",
    config_hash: str = "config-sha256",
    success: bool = False,
    status: str = "complete",
    compiler_calls: int = 1,
    query_calls: int = 0,
    timed_out: bool = False,
    final_proof: str = "",
    retrieved_results: list[dict] | None = None,
    seed: int | None = None,
) -> TrajectoryRecord:
    return TrajectoryRecord(
        stage=stage,
        split=split,
        problem_id=problem_id,
        system=system,
        sample_index=sample_index,
        config_hash=config_hash,
        seed=10_000 + sample_index if seed is None else seed,
        status=status,
        success=success,
        final_proof=final_proof,
        final_error="",
        compiler_calls=compiler_calls,
        query_calls=query_calls,
        timed_out=timed_out,
        retrieved_results=retrieved_results or [],
        events=[],
    )


class PassAtKTests(unittest.TestCase):
    def test_prefix_pass_at_all_reported_k_values(self) -> None:
        first_successes = {
            "p_at_1": 0,
            "p_at_8": 7,
            "p_at_16": 15,
            "p_at_32": 31,
            "p_at_64": 63,
            "p_at_128": 127,
            "p_never": None,
        }
        records = [
            _record(problem_id, sample_index, success=sample_index == first_success)
            for problem_id, first_success in first_successes.items()
            for sample_index in range(128)
        ]

        for expected_solved, k in enumerate(PASS_K_VALUES, start=1):
            with self.subTest(k=k):
                result = pass_at_k(records, k)
                self.assertEqual(result["k"], k)
                self.assertEqual(result["n"], 7)
                self.assertEqual(result["solved"], expected_solved)
                self.assertAlmostEqual(result["rate"], expected_solved / 7)
                self.assertEqual(
                    result["solved_problem_ids"],
                    sorted(list(first_successes)[:expected_solved]),
                )
                self.assertEqual(
                    result["solved_problem_keys"],
                    [["valid", problem_id] for problem_id in result["solved_problem_ids"]],
                )

    def test_empty_missing_duplicate_and_incomplete_prefixes_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "empty"):
            pass_at_k([], 1)

        missing = [_record("p", 0), _record("p", 2)]
        with self.assertRaisesRegex(ValueError, "missing.*1"):
            pass_at_k(missing, 3)

        duplicate = [_record("p", 0), _record("p", 0)]
        with self.assertRaisesRegex(ValueError, "duplicate.*0"):
            pass_at_k(duplicate, 1)

        incomplete = [_record("p", 0, status="infrastructure_error")]
        with self.assertRaisesRegex(ValueError, "incomplete"):
            pass_at_k(incomplete, 1)

    def test_early_success_makes_every_larger_prefix_exactly_known(self) -> None:
        records = [_record("p", 0), _record("p", 1, success=True)]

        self.assertFalse(pass_at_k(records, 1)["rate"])
        for k in (8, 16, 32, 64, 128):
            with self.subTest(k=k):
                result = pass_at_k(records, k)
                self.assertEqual(result["solved"], 1)
                self.assertEqual(result["rate"], 1.0)

    def test_unsolved_short_prefix_and_gap_after_success_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "missing.*2"):
            pass_at_k([_record("p", 0), _record("p", 1)], 8)

        with self.assertRaisesRegex(ValueError, "missing.*1"):
            pass_at_k(
                [_record("p", 0, success=True), _record("p", 2)],
                8,
            )


class AggregateTests(unittest.TestCase):
    def test_per_problem_aggregation_exposes_first_success_calls_timeouts_and_usage(self) -> None:
        records = [
            _record("algebra_demo", 0, compiler_calls=1),
            _record(
                "algebra_demo",
                1,
                success=True,
                compiler_calls=2,
                query_calls=1,
                final_proof="by simpa [Nat.add_comm]",
                retrieved_results=[{"name": "Nat.add_comm"}, {"name": "Nat.mul_comm"}],
            ),
            _record(
                "algebra_demo",
                2,
                success=True,
                compiler_calls=3,
                query_calls=2,
                timed_out=True,
                final_proof="by exact Nat.mul_comm _ _",
                retrieved_results=[{"name": ["Nat", "mul_comm"]}],
            ),
        ]

        summary = aggregate_per_problem(records)["algebra_demo"]

        self.assertTrue(summary["solved"])
        self.assertEqual(summary["problem_key"], ["valid", "algebra_demo"])
        self.assertEqual(summary["first_success_sample_index"], 1)
        self.assertEqual(summary["sample_count"], 3)
        self.assertEqual(summary["compiler_calls"], 6)
        self.assertEqual(summary["query_calls"], 3)
        self.assertEqual(summary["timed_out_attempts"], 1)
        self.assertAlmostEqual(summary["timeout_rate"], 1 / 3)
        self.assertEqual(
            summary["success_by_k"],
            {
                "1": False,
                "8": True,
                "16": True,
                "32": True,
                "64": True,
                "128": True,
            },
        )
        self.assertEqual(summary["usage_heuristic"], "textual_identifier_match")
        self.assertEqual(summary["usage_attempts"], 2)
        self.assertEqual(summary["usage_matches"], 2)

    def test_empty_aggregation_is_empty_and_incomplete_records_are_rejected(self) -> None:
        self.assertEqual(aggregate_per_problem([]), {})
        with self.assertRaisesRegex(ValueError, "incomplete"):
            aggregate_per_problem([_record("p", 0, status="infrastructure_error")])

    def test_cross_split_aggregation_fails_before_duplicate_ids_can_merge(self) -> None:
        records = [
            _record("duplicate_id", 0, split="valid"),
            _record("different_id", 0, split="test"),
        ]
        with self.assertRaisesRegex(ValueError, "homogeneous.*split"):
            aggregate_per_problem(records)


class MetricInputValidationTests(unittest.TestCase):
    def test_single_system_metrics_reject_mixed_stage_system_and_config(self) -> None:
        cases = {
            "stage": {"stage": "valid_50_pass32"},
            "system": {"system": "compiler_plus_graph_query"},
            "config_hash": {"config_hash": "different-config"},
        }
        for field_name, override in cases.items():
            with self.subTest(field=field_name):
                records = [_record("p", 0), _record("p", 1, **override)]
                with self.assertRaisesRegex(ValueError, rf"homogeneous.*{field_name}"):
                    pass_at_k(records, 2)

    def test_mapping_inputs_require_exact_trajectory_field_types(self) -> None:
        valid = _record("p", 0).to_dict()
        cases = {
            "missing success": ({key: value for key, value in valid.items() if key != "success"}, "success.*required"),
            "string success": ({**valid, "success": "false"}, "success.*bool"),
            "bool sample index": ({**valid, "sample_index": True}, "sample_index.*int"),
            "invalid status": ({**valid, "status": "failed"}, "status.*complete.*infrastructure_error"),
            "retrieved results object": ({**valid, "retrieved_results": {}}, "retrieved_results.*list"),
            "malformed event": ({**valid, "events": [[]]}, "events.*object"),
            "token usage list": ({**valid, "token_usage": []}, "token_usage.*dict"),
            "bool token count": ({**valid, "token_usage": {"prompt_tokens": True}}, "token_usage.*int"),
        }
        for case_name, (payload, message) in cases.items():
            with self.subTest(case=case_name):
                with self.assertRaisesRegex(ValueError, message):
                    pass_at_k([payload], 1)


class PairedMetricTests(unittest.TestCase):
    def test_standard_vs_graph_rescues_and_losses_are_paired_by_problem(self) -> None:
        standard = [
            _record(problem_id, 0, success=problem_id in {"both", "lost"})
            for problem_id in ("both", "rescued", "lost", "neither")
        ]
        graph = [
            _record(
                problem_id,
                0,
                system="compiler_plus_graph_query",
                success=problem_id in {"both", "rescued"},
            )
            for problem_id in ("both", "rescued", "lost", "neither")
        ]

        result = paired_rescue_loss(standard, graph, k=1)

        self.assertEqual(result["n"], 4)
        self.assertEqual(result["rescued"], 1)
        self.assertEqual(result["lost"], 1)
        self.assertEqual(result["net"], 0)
        self.assertEqual(result["rescued_problem_ids"], ["rescued"])
        self.assertEqual(result["lost_problem_ids"], ["lost"])
        self.assertEqual(result["rescued_problem_keys"], [["valid", "rescued"]])
        self.assertEqual(result["lost_problem_keys"], [["valid", "lost"]])

    def test_paired_bootstrap_is_deterministic_and_resamples_theorems(self) -> None:
        problem_ids = [f"p{i}" for i in range(6)]
        standard = [
            _record(problem_id, 0, success=problem_id in {"p0", "p1"})
            for problem_id in problem_ids
        ]
        graph = [
            _record(
                problem_id,
                0,
                system="compiler_plus_graph_query",
                success=problem_id in {"p0", "p1", "p2", "p3"},
            )
            for problem_id in problem_ids
        ]

        first = paired_bootstrap_ci(standard, graph, k=1, n_resamples=250, seed=73)
        second = paired_bootstrap_ci(standard, graph, k=1, n_resamples=250, seed=73)

        self.assertEqual(first, second)
        self.assertEqual(first["n"], len(problem_ids))
        self.assertEqual(first["n_resamples"], 250)
        self.assertAlmostEqual(first["observed_delta"], 2 / 6)
        self.assertLessEqual(first["ci_low"], first["observed_delta"])
        self.assertGreaterEqual(first["ci_high"], first["observed_delta"])

    def test_paired_metrics_reject_different_problem_sets(self) -> None:
        standard = [_record("standard_only", 0)]
        graph = [
            _record("graph_only", 0, system="compiler_plus_graph_query")
        ]
        with self.assertRaisesRegex(ValueError, "problem sets"):
            paired_rescue_loss(standard, graph, k=1)

    def test_paired_metrics_reject_different_sample_seeds(self) -> None:
        standard = [_record("p", 0, seed=101)]
        graph = [
            _record("p", 0, system="compiler_plus_graph_query", seed=102)
        ]
        with self.assertRaisesRegex(ValueError, "seed"):
            paired_bootstrap_ci(standard, graph, k=1, n_resamples=10, seed=7)

    def test_paired_metrics_allow_different_justified_tails_and_check_shared_seeds(self) -> None:
        standard = [
            _record("p", 0),
            _record("p", 1, seed=201),
            _record("p", 2, success=True, seed=202),
        ]
        graph_early = [
            _record(
                "p",
                0,
                system="compiler_plus_graph_query",
                success=True,
            )
        ]
        result = paired_rescue_loss(standard, graph_early, k=8)
        self.assertEqual(result["both_solved"], 1)

        graph_wrong_shared_seed = [
            _record(
                "p",
                0,
                system="compiler_plus_graph_query",
                success=True,
                seed=999,
            )
        ]
        with self.assertRaisesRegex(ValueError, "seed"):
            paired_rescue_loss(standard, graph_wrong_shared_seed, k=8)

    def test_paired_unsolved_side_still_requires_full_prefix(self) -> None:
        standard = [_record("p", index) for index in range(8)]
        graph_short_failure = [
            _record("p", 0, system="compiler_plus_graph_query")
        ]
        with self.assertRaisesRegex(ValueError, "missing"):
            paired_rescue_loss(standard, graph_short_failure, k=8)

    def test_paired_metrics_require_matching_stage_config_and_split(self) -> None:
        standard = [_record("p", 0)]
        cases = {
            "stage": {"stage": "valid_50_pass32"},
            "config_hash": {"config_hash": "different-config"},
            "split": {"split": "test"},
        }
        for field_name, override in cases.items():
            with self.subTest(field=field_name):
                graph = [
                    _record(
                        "p",
                        0,
                        system="compiler_plus_graph_query",
                        **override,
                    )
                ]
                with self.assertRaisesRegex(ValueError, rf"paired.*{field_name}"):
                    paired_rescue_loss(standard, graph, k=1)

    def test_each_paired_side_must_be_homogeneous(self) -> None:
        standard = [_record("p0", 0), _record("p1", 0)]
        graph = [
            _record("p0", 0, system="compiler_plus_graph_query"),
            _record("p1", 0, system="compiler_plus_standard_query"),
        ]
        with self.assertRaisesRegex(ValueError, "homogeneous.*system"):
            paired_rescue_loss(standard, graph, k=1)


class TextualUsageTests(unittest.TestCase):
    def test_identifier_matches_respect_lean_identifier_boundaries(self) -> None:
        proof = "by simpa [Nat.add_comm, exact_name, foo'] using exact_name2"
        usage = textual_retrieved_usage(
            proof,
            ["Nat.add_comm", "Nat.add", "add_comm", "exact_name", "exact", "foo", "foo'"],
        )

        self.assertEqual(usage["heuristic"], "textual_identifier_match")
        self.assertEqual(
            usage["matched_identifiers"],
            ["Nat.add_comm", "exact_name", "foo'"],
        )
        self.assertEqual(usage["matched_count"], 3)
        self.assertTrue(usage["used"])

    def test_empty_proof_or_identifier_list_has_no_usage(self) -> None:
        self.assertFalse(textual_retrieved_usage("", ["foo"])["used"])
        self.assertFalse(textual_retrieved_usage("by exact foo", [])["used"])


if __name__ == "__main__":
    unittest.main()
