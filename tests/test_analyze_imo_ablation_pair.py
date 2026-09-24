from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path


SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "analyze_imo_ablation_pair.py"
SPEC = importlib.util.spec_from_file_location("analyze_imo_ablation_pair", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
analysis = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(analysis)


class AnalyzeImoAblationPairTests(unittest.TestCase):
    def test_exact_mcnemar_matches_small_binomial_cases(self) -> None:
        self.assertEqual(analysis._exact_mcnemar(0, 0), 1.0)
        self.assertEqual(analysis._exact_mcnemar(1, 3), 0.625)
        self.assertEqual(analysis._exact_mcnemar(0, 6), 0.03125)

    def test_paired_bootstrap_is_deterministic_and_uses_candidate_minus_baseline(self) -> None:
        baseline = [1, 0, 1, 0]
        candidate = [1, 1, 0, 1]
        first = analysis._paired_bootstrap(
            baseline, candidate, resamples=500, seed=73
        )
        second = analysis._paired_bootstrap(
            baseline, candidate, resamples=500, seed=73
        )
        self.assertEqual(first, second)
        self.assertEqual(first["observed_delta"], 0.25)

    def test_balanced_shape_check_enforces_group_limits_and_contiguous_ranks(self) -> None:
        rows = [
            {"retrieval_group": "semantic_anchor", "group_rank": rank}
            for rank in range(1, 9)
        ] + [
            {"retrieval_group": "graph_candidate", "group_rank": rank}
            for rank in range(1, 5)
        ]
        records = [{"events": [{"type": "query", "result": {"results": rows}}]}]
        summary = {
            "retrieval": {
                "response_mode": "balanced",
                "semantic_anchor_k": 8,
                "graph_only_k": 4,
            }
        }
        check = analysis._retrieval_shape_checks(records, summary)
        self.assertTrue(check["all_queries_within_balanced_limits"])
        self.assertTrue(check["all_group_ranks_contiguous"])
        self.assertEqual(check["max_results_in_query"], 12)


if __name__ == "__main__":
    unittest.main()
