from __future__ import annotations

import importlib.util
import math
import unittest
from pathlib import Path


SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "reproduce_dep_semantic_fusion.py"
SPEC = importlib.util.spec_from_file_location("reproduce_dep_semantic_fusion", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
fusion = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(fusion)


class DepSemanticFusionTests(unittest.TestCase):
    def test_source_label_merging_covers_all_combinations(self) -> None:
        endpoint = [{"name": "E"}, {"name": "ED"}, {"name": "ES"}, {"name": "EDS"}]
        dep = [{"name": "D"}, {"name": "ED"}, {"name": "DS"}, {"name": "EDS"}]
        semantic = [{"name": "S"}, {"name": "ES"}, {"name": "DS"}, {"name": "EDS"}]

        pool = fusion.merge_source_labeled_pool(endpoint=endpoint, dep=dep, semantic=semantic)
        labels = {item["name"]: item["source_label"] for item in pool}

        self.assertEqual(labels["E"], "endpoint")
        self.assertEqual(labels["D"], "dep_only")
        self.assertEqual(labels["S"], "semantic_only")
        self.assertEqual(labels["ED"], "endpoint_and_dep")
        self.assertEqual(labels["ES"], "endpoint_and_semantic")
        self.assertEqual(labels["DS"], "dep_and_semantic")
        self.assertEqual(labels["EDS"], "endpoint_dep_semantic")

    def test_semantic_budget_cap_limits_semantic_channel_only(self) -> None:
        endpoint = [{"name": "A"}]
        dep = [{"name": "D1"}, {"name": "D2"}]
        semantic = [{"name": "S1"}, {"name": "S2"}, {"name": "S3"}]

        pool = fusion.merge_source_labeled_pool(
            endpoint=endpoint,
            dep=dep,
            semantic=semantic,
            dep_limit=1,
            semantic_limit=2,
        )

        self.assertEqual([item["name"] for item in pool], ["A", "D1", "S1", "S2"])
        self.assertNotIn("D2", {item["name"] for item in pool})
        self.assertNotIn("S3", {item["name"] for item in pool})

    def test_rank_discount_feature_extraction(self) -> None:
        item = {
            "name": "Mathlib.Foo",
            "qwen_score": 0.75,
            "qwen_rank": 2,
            "cuvs_rank": 3,
            "dep_ppr_rank": 4,
            "dep_ppr_score": 0.2,
            "semantic_rank": 5,
            "semantic_similarity_score": 0.9,
            "source_label": "dep_and_semantic",
        }

        features = fusion.extract_rank_features(item, qwen_zscore=1.25, dep_zscore=-0.5, semantic_percentile=0.8)

        self.assertAlmostEqual(features["cuvs_rank_discount"], 1.0 / math.log2(5))
        self.assertAlmostEqual(features["dep_rank_discount"], 1.0 / math.log2(6))
        self.assertAlmostEqual(features["semantic_rank_discount"], 1.0 / math.log2(7))
        self.assertEqual(features["is_dep_and_semantic"], 1)
        self.assertEqual(features["is_semantic_only"], 0)
        self.assertEqual(features["semantic_score_percentile"], 0.8)

    def test_dev_eval_split_is_by_ground_truth_declaration(self) -> None:
        rows = [
            {"id": "a1", "full_name": "A"},
            {"id": "a2", "full_name": "A"},
            {"id": "b1", "full_name": "B"},
            {"id": "c1", "full_name": "C"},
        ]

        split = fusion.split_by_ground_truth_declaration(rows, seed=7, dev_fraction=0.5)

        dev_decls = {row["full_name"] for row in split["dev"]}
        eval_decls = {row["full_name"] for row in split["eval"]}
        self.assertTrue(dev_decls)
        self.assertTrue(eval_decls)
        self.assertTrue(dev_decls.isdisjoint(eval_decls))
        self.assertEqual(len(split["dev"]) + len(split["eval"]), len(rows))

    def test_fusion_score_computation(self) -> None:
        features = {
            "qwen_score_zscore_within_query": 1.0,
            "dep_rank_discount": 0.5,
            "semantic_rank_discount": 0.25,
            "is_semantic_only": 1,
        }

        score = fusion.fusion_score(
            features,
            variant="qwen_dep_sem_penalty",
            lambda_dep=0.2,
            lambda_sem=0.1,
            penalty=0.05,
        )

        self.assertAlmostEqual(score, 1.0 + 0.2 * 0.5 + 0.1 * 0.25 - 0.05)

    def test_conditional_semantic_gating(self) -> None:
        pool = [
            {"name": "A", "source_label": "endpoint"},
            {"name": "B", "source_label": "dep_only"},
            {"name": "C", "source_label": "semantic_only"},
            {"name": "D", "source_label": "dep_and_semantic"},
        ]

        gated_off = fusion.apply_conditional_semantic_gate(pool, activate_semantic=False)
        gated_on = fusion.apply_conditional_semantic_gate(pool, activate_semantic=True)

        self.assertEqual([item["name"] for item in gated_off], ["A", "B"])
        self.assertEqual([item["name"] for item in gated_on], ["A", "B", "C", "D"])

    def test_semantic_anchor_then_dep_seed_construction(self) -> None:
        endpoint = [{"node": 10, "weight": 0.8}, {"node": 11, "weight": 0.2}]
        anchors = [{"node": 20, "weight": 0.6}, {"node": 10, "weight": 0.4}]

        seeds = fusion.semantic_anchor_seed_distribution(endpoint, anchors, semantic_anchor_k=2)

        self.assertAlmostEqual(sum(seeds.values()), 1.0)
        self.assertIn(10, seeds)
        self.assertIn(11, seeds)
        self.assertIn(20, seeds)
        self.assertGreater(seeds[20], 0.0)


if __name__ == "__main__":
    unittest.main()
