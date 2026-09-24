from __future__ import annotations

import importlib.util
import json
import math
import tempfile
import unittest
from pathlib import Path


SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "reproduce_mathlibqr_fixed_budget_dep_optimization.py"
SPEC = importlib.util.spec_from_file_location("reproduce_mathlibqr_fixed_budget_dep_optimization", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
fixed_opt = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(fixed_opt)


def _record(query_id: str, gt: str, metadata: list[dict]) -> dict:
    ordered = sorted(metadata, key=lambda item: -float(item.get("reranker_score", 0.0)))
    for rank, item in enumerate(ordered, 1):
        item.setdefault("rank", rank)
    return {
        "id": query_id,
        "query": f"find {gt}",
        "full_name": gt,
        "kind": "theorem",
        "difficulty": "Easy",
        "query_type": "q1a_lean",
        "retrieved": [str(item["name"]) for item in ordered[:100]],
        "candidate_metadata": ordered,
    }


class MathlibQRFixedBudgetDepOptimizationTests(unittest.TestCase):
    def test_fixed_budget_summary_enforcement(self) -> None:
        summary = {
            "status": "PASSED",
            "config": {
                "candidate_top_k_before_rerank": 50,
                "graph_expand_m": 200,
                "final_top_k": 100,
                "graph_artifact": "/repo/artifacts/graph_standard_real/jixia_merged_graph_dep_only",
            },
            "candidate_union_size": {"average": 197.3, "p95": 200.0},
        }

        audit = fixed_opt.validate_fixed_budget_summary(summary)

        self.assertEqual(audit["status"], "PASSED")
        self.assertEqual(audit["local_cuvs_seed_top_k"], 50)
        self.assertFalse(audit["semantic_knn_enabled"])

        bad = json.loads(json.dumps(summary))
        bad["config"]["graph_expand_m"] = 500
        self.assertEqual(fixed_opt.validate_fixed_budget_summary(bad)["status"], "FAILED")

    def test_feature_extraction_backfills_rank_discounts_and_percentiles(self) -> None:
        records = [
            _record(
                "q1",
                "GraphHit",
                [
                    {
                        "name": "Seed",
                        "source": "local_cuvs",
                        "reranker_score": 0.90,
                        "retriever_score": 1.0,
                        "graph_score": 0.0,
                        "kind": "definition",
                    },
                    {
                        "name": "GraphHit",
                        "source": "graph_only",
                        "reranker_score": 0.80,
                        "graph_score": 0.30,
                        "kind": "theorem",
                    },
                    {
                        "name": "Both",
                        "source": "seed_and_graph",
                        "reranker_score": 0.70,
                        "retriever_score": 0.5,
                        "graph_score": 0.10,
                        "kind": "instance",
                    },
                ],
            )
        ]

        rows = fixed_opt.feature_rows_from_fixed_graph_records(records)
        by_name = {row["candidate_name"]: row for row in rows}

        self.assertAlmostEqual(by_name["Seed"]["cuvs_rank_discount"], 1.0 / math.log2(3.0))
        self.assertEqual(by_name["GraphHit"]["ppr_rank"], 1)
        self.assertGreater(by_name["GraphHit"]["ppr_score_percentile_within_query"], by_name["Both"]["ppr_score_percentile_within_query"])
        self.assertGreater(by_name["Seed"]["qwen_score_zscore_within_query"], 0.0)
        self.assertTrue(by_name["Both"]["is_seed_and_graph"])
        self.assertEqual(by_name["GraphHit"]["declaration_kind"], "theorem")
        self.assertEqual(by_name["GraphHit"]["query_style_label"], "q1a_lean")

    def test_fusion_scoring_variants_are_deterministic(self) -> None:
        candidates = [
            {"candidate_name": "Seed", "qwen_score": 0.90, "qwen_rank": 1, "ppr_rank": None, "cuvs_rank": 1, "source": "local_cuvs"},
            {"candidate_name": "Graph", "qwen_score": 0.88, "qwen_rank": 2, "ppr_rank": 1, "cuvs_rank": None, "source": "graph_only"},
            {"candidate_name": "WeakGraph", "qwen_score": 0.30, "qwen_rank": 3, "ppr_rank": 2, "cuvs_rank": None, "source": "graph_only"},
        ]

        boosted = fixed_opt.rank_fixed_budget_candidates(
            candidates,
            variant="Qwen_plus_PPR_rank_discount",
            ppr_lambda=0.1,
        )
        self.assertEqual(boosted[0]["candidate_name"], "Graph")

        penalized = fixed_opt.rank_fixed_budget_candidates(
            candidates,
            variant="Qwen_plus_PPR_with_graph_only_penalty",
            ppr_lambda=0.1,
            graph_only_penalty=0.05,
        )
        self.assertEqual(penalized[0]["candidate_name"], "Seed")

        rrf = fixed_opt.rank_fixed_budget_candidates(candidates, variant="RRF_cuVS_PPR")
        self.assertEqual({item["candidate_name"] for item in rrf[:2]}, {"Seed", "Graph"})

    def test_candidate_pruning_summary_schema(self) -> None:
        records = [
            _record(
                "q1",
                "GT",
                [
                    {"name": "GT", "source": "graph_only", "reranker_score": 0.7, "graph_score": 0.5},
                    {"name": "Seed", "source": "local_cuvs", "reranker_score": 0.9, "retriever_score": 1.0},
                    {"name": "Both", "source": "seed_and_graph", "reranker_score": 0.8, "retriever_score": 0.5, "graph_score": 0.4},
                    {"name": "Other", "source": "graph_only", "reranker_score": 0.1, "graph_score": 0.1},
                ],
            )
        ]
        split = fixed_opt.split_by_ground_truth_declaration(records, seed=20260628, dev_fraction=1.0)

        summary, selected_eval, full = fixed_opt.build_candidate_pruning_summary(records, split=split)

        self.assertIn("current_fixed_pool", summary["variants"])
        self.assertIn("graph_top100_pruned", summary["variants"])
        self.assertEqual(summary["status"], "PASSED")
        self.assertIsInstance(selected_eval, list)
        self.assertIsInstance(full, list)
        self.assertIn("average_candidate_count_before_rerank", summary["variants"]["current_fixed_pool"])

    def test_graph_evidence_prompt_formatting_is_compact(self) -> None:
        text = fixed_opt.format_graph_evidence_doc(
            {
                "name": "Nat.add_comm",
                "type": "∀ a b : Nat, a + b = b + a",
                "informal_description": "Commutativity of addition.",
                "source": "graph_only",
                "ppr_rank": 7,
                "best_seed_rank": 3,
                "type_reference_count": 2,
                "value_reference_count": 1,
            },
            variant="doc_plus_compact_graph_evidence",
        )

        self.assertIn("source=graph_only", text)
        self.assertIn("ppr_rank_bucket=top10", text)
        self.assertLess(len(text), 500)

    def test_combined_best_and_bootstrap_schemas(self) -> None:
        baseline = {"metrics": {"ndcg@10": 0.50, "ndcg@50": 0.55, "recall@50": 0.7}}
        fusion = {
            "selected": {
                "name": "Qwen_plus_PPR_rank_discount_0.03",
                "recommended_by_rule": True,
                "fair810_delta_vs_qwen_only": {"ndcg@10": 0.006, "ndcg@50": 0.006, "recall@50": 0.0},
            }
        }

        combined = fixed_opt.build_combined_best_summary(baseline_snapshot=baseline, fusion_summary=fusion)

        self.assertEqual(combined["status"], "PASSED")
        self.assertEqual(combined["recommended_variant"], "Qwen_plus_PPR_rank_discount_0.03")

        before = [_record("q1", "A", [{"name": "x", "reranker_score": 0.9}, {"name": "A", "reranker_score": 0.8}])]
        after = [_record("q1", "A", [{"name": "A", "reranker_score": 0.9}, {"name": "x", "reranker_score": 0.8}])]
        boot = fixed_opt.build_fixed_budget_bootstrap_summary(before, after, resamples=50, seed=11)
        self.assertEqual(boot["status"], "PASSED")
        self.assertIn("bootstrap_interpretation", boot)


if __name__ == "__main__":
    unittest.main()
