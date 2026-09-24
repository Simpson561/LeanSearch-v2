from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from leansearchv2.graph.artifact import build_graph_artifact
from leansearchv2.graph.config import GraphConfig, GraphEdgeWeights


SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "reproduce_dep_edge_refinement.py"
SPEC = importlib.util.spec_from_file_location("reproduce_dep_edge_refinement", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
dep_opt = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(dep_opt)


def _write_records(path: Path, records: list[dict]) -> None:
    path.write_text("\n".join(json.dumps(row) for row in records) + "\n", encoding="utf-8")


def _tiny_dependency_records() -> list[dict]:
    return [
        {
            "name": "Alpha",
            "kind": "def",
            "typeReferences": ["TypeOnly", "Both"],
            "valueReferences": ["ValueOnly", "Both", "Hub"],
        },
        {
            "name": "Beta",
            "kind": "def",
            "typeReferences": ["Hub"],
            "valueReferences": ["ValueOnly"],
        },
        {"name": "TypeOnly", "kind": "def"},
        {"name": "ValueOnly", "kind": "def"},
        {"name": "Both", "kind": "def", "isGenerated": True},
        {"name": "Hub", "kind": "def"},
    ]


def _record(query_id: str, gt: str, retrieved: list[str], *, metadata: list[dict] | None = None) -> dict:
    metadata = metadata or [{"name": name, "rank": idx, "source": "local_cuvs"} for idx, name in enumerate(retrieved, 1)]
    return {
        "id": query_id,
        "query": f"find {gt}",
        "full_name": gt,
        "retrieved": retrieved,
        "candidate_metadata": metadata,
    }


class DepEdgeRefinementTests(unittest.TestCase):
    def test_type_and_value_reference_profiles_filter_edges(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            records_path = root / "records.jsonl"
            _write_records(records_path, _tiny_dependency_records())

            type_graph = build_graph_artifact(
                records_path,
                root / "type",
                GraphConfig(
                    dependency_fields=("typeReferences",),
                    edge_weights=GraphEdgeWeights(dep=1.0, rev_dep=0.0, same_module=0.0),
                ),
            )
            value_graph = build_graph_artifact(
                records_path,
                root / "value",
                GraphConfig(
                    dependency_fields=("valueReferences",),
                    edge_weights=GraphEdgeWeights(dep=1.0, rev_dep=0.0, same_module=0.0),
                ),
            )

            alpha = type_graph.name_to_node["Alpha"]
            self.assertIn(type_graph.name_to_node["TypeOnly"], type_graph.adjacency[alpha])
            self.assertNotIn(type_graph.name_to_node["ValueOnly"], type_graph.adjacency[alpha])
            self.assertEqual(type_graph.edge_stats["type_reference_edge_count"], 3)
            self.assertEqual(type_graph.edge_stats["value_reference_edge_count"], 0)

            alpha = value_graph.name_to_node["Alpha"]
            self.assertIn(value_graph.name_to_node["ValueOnly"], value_graph.adjacency[alpha])
            self.assertNotIn(value_graph.name_to_node["TypeOnly"], value_graph.adjacency[alpha])
            self.assertEqual(value_graph.edge_stats["type_reference_edge_count"], 0)
            self.assertEqual(value_graph.edge_stats["value_reference_edge_count"], 4)

    def test_idf_weighting_hub_filtering_and_generated_penalty_stats(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            records_path = root / "records.jsonl"
            _write_records(records_path, _tiny_dependency_records())

            artifact = build_graph_artifact(
                records_path,
                root / "idf",
                GraphConfig(
                    dependency_fields=("typeReferences", "valueReferences"),
                    dependency_field_weights={"typeReferences": 0.25, "valueReferences": 1.0},
                    dependency_idf_fields=("valueReferences",),
                    dependency_hub_max_frequency=1,
                    generated_declaration_weight=0.5,
                    edge_weights=GraphEdgeWeights(dep=1.0, rev_dep=0.0, same_module=0.0),
                ),
            )

            alpha = artifact.name_to_node["Alpha"]
            beta = artifact.name_to_node["Beta"]
            both = artifact.name_to_node["Both"]
            hub = artifact.name_to_node["Hub"]
            value_only = artifact.name_to_node["ValueOnly"]

            self.assertNotIn(hub, artifact.adjacency[alpha])
            self.assertNotIn(value_only, artifact.adjacency[beta])
            self.assertLess(artifact.adjacency[alpha][both], 1.25)
            self.assertEqual(artifact.edge_stats["hub_filter_stats"]["hub_target_count"], 2)
            self.assertGreaterEqual(artifact.edge_stats["hub_filter_stats"]["filtered_edge_count"], 2)
            self.assertTrue(artifact.edge_stats["generated_declaration_filter_stats"]["metadata_available"])
            self.assertGreater(artifact.edge_stats["generated_declaration_filter_stats"]["penalized_edge_count"], 0)
            self.assertIn("p50", artifact.edge_stats["weight_quantiles"])

    def test_candidate_budget_summary_schema_includes_required_comparisons(self) -> None:
        source = {
            "status": "PASSED",
            "systems": {
                "L50": {
                    "metrics": {"ndcg@10": 0.5, "ndcg@50": 0.55, "recall@50": 0.6, "recall@100": 0.7},
                    "average_candidate_pool_size_before_rerank": 50,
                    "runtime": {"average_retrieval_runtime_s": 0.01, "average_rerank_runtime_s": 0.2},
                    "peak_gpu_memory_bytes": 100,
                },
                "L200": {
                    "metrics": {"ndcg@10": 0.6, "ndcg@50": 0.65, "recall@50": 0.7, "recall@100": 0.8},
                    "average_candidate_pool_size_before_rerank": 200,
                    "runtime": {"average_retrieval_runtime_s": 0.02, "average_rerank_runtime_s": 0.4},
                    "peak_gpu_memory_bytes": 200,
                },
                "LG50_g200": {
                    "metrics": {"ndcg@10": 0.62, "ndcg@50": 0.67, "recall@50": 0.72, "recall@100": 0.9},
                    "average_candidate_pool_size_before_rerank": 210,
                    "runtime": {
                        "average_retrieval_runtime_s": 0.01,
                        "average_graph_ppr_runtime_s": 0.03,
                        "average_rerank_runtime_s": 0.5,
                    },
                    "peak_gpu_memory_bytes": 300,
                },
            },
        }

        summary = dep_opt.build_candidate_budget_fairness_summary(source)

        self.assertEqual(summary["status"], "PASSED")
        self.assertIn("LG50_g200_minus_L200", summary["comparisons"])
        self.assertTrue(summary["decision"]["graph_beats_larger_cuvs_pool"])
        self.assertEqual(summary["systems"]["LG50_g200"]["peak_gpu_memory_bytes"], 300)
        self.assertIn("average_graph_ppr_runtime_s", summary["systems"]["LG50_g200"]["runtime"])

    def test_rank_fusion_scoring_and_promotion_threshold(self) -> None:
        candidates = [
            {"name": "seed", "qwen_score": 0.90, "qwen_rank": 1, "cuvs_rank": 1, "dep_ppr_rank": None, "source": "local_cuvs"},
            {"name": "graph", "qwen_score": 0.88, "qwen_rank": 2, "cuvs_rank": None, "dep_ppr_rank": 1, "source": "graph_only"},
            {"name": "weak_graph", "qwen_score": 0.40, "qwen_rank": 3, "cuvs_rank": None, "dep_ppr_rank": 2, "source": "graph_only"},
        ]

        boosted = dep_opt.rank_dep_fusion_candidates(candidates, variant="qwen_plus_ppr", lambda_ppr=0.1)
        self.assertEqual(boosted[0]["name"], "graph")

        gated = dep_opt.rank_dep_fusion_candidates(
            candidates,
            variant="promotion_threshold",
            margin=0.01,
        )
        self.assertEqual(gated[0]["name"], "seed")
        self.assertEqual(gated[1]["name"], "graph")

    def test_dev_eval_split_by_declaration_has_no_target_leakage(self) -> None:
        rows = [
            {"id": "q1", "full_name": "A"},
            {"id": "q2", "full_name": "A"},
            {"id": "q3", "full_name": "B"},
            {"id": "q4", "full_name": "C"},
        ]

        split = dep_opt.split_by_ground_truth_declaration(rows, seed=20260626, dev_fraction=0.5)

        dev = {row["full_name"] for row in split["dev"]}
        eval_ = {row["full_name"] for row in split["eval"]}
        self.assertTrue(dev)
        self.assertTrue(eval_)
        self.assertTrue(dev.isdisjoint(eval_))
        self.assertEqual(set(split["dev_declarations"]) | set(split["eval_declarations"]), {"A", "B", "C"})

    def test_bootstrap_summary_schema(self) -> None:
        before = [_record("q1", "A", ["x", "A"]), _record("q2", "B", ["B"])]
        after = [_record("q1", "A", ["A", "x"]), _record("q2", "B", ["B"])]

        summary = dep_opt.build_bootstrap_summary(
            before_records=before,
            after_records=after,
            comparison_name="after_minus_before",
            resamples=200,
            seed=7,
        )

        self.assertEqual(summary["status"], "PASSED")
        self.assertEqual(summary["comparison"], "after_minus_before")
        self.assertIn("ndcg@10", summary["metrics"])
        self.assertGreater(summary["metrics"]["ndcg@10"]["mean_delta"], 0.0)


if __name__ == "__main__":
    unittest.main()
