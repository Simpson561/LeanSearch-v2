from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path


SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "reproduce_mathlibqr_10h_standard_optimization.py"
SPEC = importlib.util.spec_from_file_location("reproduce_mathlibqr_10h_standard_optimization", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
tenh = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(tenh)


class MathlibQR10hStandardOptimizationTests(unittest.TestCase):
    def test_feature_extraction_adds_rank_discounts_zscores_and_source_flags(self) -> None:
        record = {
            "id": "q1",
            "query": "find foo",
            "full_name": "Foo",
            "candidate_metadata": [
                {
                    "name": "Seed",
                    "rank": 1,
                    "reranker_score": 0.9,
                    "retriever_score": 0.5,
                    "graph_score": 0.1,
                    "source": "local_cuvs",
                },
                {
                    "name": "Graph",
                    "rank": 2,
                    "reranker_score": 0.8,
                    "graph_score": 0.3,
                    "source": "graph_only",
                },
                {
                    "name": "Both",
                    "rank": 3,
                    "reranker_score": 0.7,
                    "retriever_score": 0.25,
                    "graph_score": 0.2,
                    "source": "endpoint_and_graph",
                    "candidate_degree_penalty": 0.125,
                },
            ],
        }

        rows = tenh.feature_rows_from_records([record])
        by_name = {row["candidate_name"]: row for row in rows}

        self.assertEqual(by_name["Graph"]["ppr_rank"], 1)
        self.assertEqual(by_name["Seed"]["cuvs_rank"], 2)
        self.assertGreater(by_name["Graph"]["ppr_score_zscore_within_query"], by_name["Seed"]["ppr_score_zscore_within_query"])
        self.assertTrue(by_name["Seed"]["is_cuvs_seed"])
        self.assertTrue(by_name["Graph"]["is_graph_only"])
        self.assertTrue(by_name["Both"]["is_seed_and_graph"])
        self.assertEqual(by_name["Both"]["candidate_degree_penalty"], 0.125)

    def test_graph_budget_normalization_adds_default_and_high_recall_recommendations(self) -> None:
        source = {
            "status": "PASSED",
            "seed_pool": "L50",
            "entries": [
                {"graph_expand_m": 50, "metrics": {"ndcg@10": 0.5, "ndcg@50": 0.6, "recall@50": 0.7, "recall@100": 0.8}},
                {"graph_expand_m": 200, "metrics": {"ndcg@10": 0.6, "ndcg@50": 0.7, "recall@50": 0.8, "recall@100": 0.85}},
                {"graph_expand_m": 500, "metrics": {"ndcg@10": 0.59, "ndcg@50": 0.69, "recall@50": 0.8, "recall@100": 0.9}},
            ],
        }

        summary = tenh.normalize_graph_budget_sweep(source)

        self.assertEqual(summary["status"], "PASSED")
        self.assertEqual(summary["recommendations"]["default_graph_expand_m"], 200)
        self.assertEqual(summary["recommendations"]["high_recall_graph_expand_m"], 500)
        self.assertEqual(summary["recommendations"]["seed_pool"], "L50")

    def test_top_level_summary_passes_when_required_phases_pass(self) -> None:
        summary = tenh.build_top_level_summary(
            ndcg50={"status": "PASSED"},
            candidate_stage={"status": "PASSED"},
            candidate_fair={"status": "PASSED", "decision": {"LG50_g200_beats_or_matches_L200_on_primary_metrics": True}},
            graph_sweep={"status": "PASSED", "recommendations": {"default_graph_expand_m": 200}},
            dep_edge={"status": "PASSED", "recommendation": {"recommended_by_rule": False}},
            rank_fusion={"status": "PASSED", "selected": {"name": "Qwen_plus_PPR_0.03", "recommended_by_rule": True}},
            bootstrap={"status": "PASSED"},
            conditional={"status": "PASSED"},
            artifacts={"ndcg50_summary": "ndcg50.json"},
            gpu_policy={"approved_physical_gpus": [0, 1, 2, 3, 4]},
        )

        self.assertEqual(summary["status"], "PASSED")
        self.assertEqual(summary["recommended_default_config"]["graph_expand_m"], 200)
        self.assertEqual(summary["recommended_default_config"]["rank_fusion_variant"], "Qwen_plus_PPR_0.03")
        self.assertTrue(summary["phase_statuses"]["candidate_budget_fair810"])

    def test_write_existing_artifacts_creates_required_namespace_outputs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sources = root / "sources"
            output = root / "out"
            sources.mkdir()

            def write_json(name: str, payload: dict) -> Path:
                path = sources / name
                path.write_text(json.dumps(payload), encoding="utf-8")
                return path

            ndcg = write_json("ndcg.json", {"status": "PASSED"})
            stage = write_json("stage.json", {"status": "PASSED", "systems": {}})
            fair = write_json(
                "fair.json",
                {
                    "status": "PASSED",
                    "systems": {},
                    "decision": {"LG50_g200_beats_or_matches_L200_on_primary_metrics": True},
                },
            )
            graph = write_json(
                "graph.json",
                {
                    "status": "PASSED",
                    "seed_pool": "L50",
                    "entries": [
                        {"graph_expand_m": 200, "metrics": {"ndcg@10": 0.6, "ndcg@50": 0.7, "recall@50": 0.8, "recall@100": 0.9}}
                    ],
                },
            )
            dep = write_json("dep.json", {"status": "PASSED", "profiles": {}, "recommendation": {"recommended_by_rule": False}})
            profile = write_json("profile.json", {"status": "PASSED", "profiles": {}})
            rank = write_json("rank.json", {"status": "PASSED", "selected": {"name": "QwenOnly_current_default"}})
            boot = write_json("boot.json", {"status": "PASSED"})
            cond = write_json("cond.json", {"status": "PASSED"})
            graph_records = sources / "graph_records.jsonl"
            graph_records.write_text(
                json.dumps(
                    {
                        "id": "q1",
                        "query": "find Foo",
                        "full_name": "Foo",
                        "candidate_metadata": [{"name": "Foo", "rank": 1, "reranker_score": 1.0, "source": "local_cuvs"}],
                    }
                )
                + "\n",
                encoding="utf-8",
            )

            written = tenh.write_existing_artifacts(
                output_dir=output,
                ndcg50_summary_path=ndcg,
                candidate_stage_path=stage,
                candidate_fair_path=fair,
                graph_sweep_path=graph,
                dep_edge_fair_path=dep,
                dep_edge_profile_path=profile,
                rank_fusion_path=rank,
                bootstrap_path=boot,
                conditional_path=cond,
                graph_records_path=graph_records,
                per_query_sources={},
                gpu_policy={"approved_physical_gpus": [0, 1, 2, 3, 4]},
            )

            self.assertTrue((output / "summary.json").exists())
            self.assertTrue((output / "dep_rank_fusion" / "features_fair810.jsonl").exists())
            self.assertIn("candidate_budget_fair810", written)


if __name__ == "__main__":
    unittest.main()
