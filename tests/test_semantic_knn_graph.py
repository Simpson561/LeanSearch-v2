# SPDX-License-Identifier: MIT
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from leansearchv2.graph.artifact import build_graph_artifact, load_graph_artifact
from leansearchv2.graph.config import GraphConfig, GraphEdgeWeights
from leansearchv2.graph.semantic import (
    build_mixed_graph_artifact,
    build_semantic_knn_artifact,
)


def _records() -> list[dict]:
    return [
        {"name": "A", "kind": "theorem", "typeReferences": ["B"], "isProp": True},
        {"name": "B", "kind": "definition"},
        {"name": "C", "kind": "definition"},
        {"name": "D", "kind": "definition"},
    ]


class SemanticKnnGraphTests(unittest.TestCase):
    def test_semantic_knn_graph_excludes_self_edges_and_respects_k_cap(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            output_dir = root / "semantic"
            neighbors = {
                "A": [("A", 1.0), ("B", 0.91), ("C", 0.82), ("D", 0.73)],
                "B": [("A", 0.91), ("C", 0.81), ("D", 0.72)],
            }

            artifact = build_semantic_knn_artifact(
                _records(),
                neighbors,
                output_dir,
                k=2,
                mutual=False,
                embedding_model_path="/models/Qwen3-Embedding-8B",
                embedding_manifest_path="artifacts/semantic_knn/qwen3_embedding_8b/manifest.json",
            )

            a = artifact.name_to_node["A"]
            b = artifact.name_to_node["B"]
            c = artifact.name_to_node["C"]
            d = artifact.name_to_node["D"]
            self.assertNotIn(a, artifact.adjacency[a])
            self.assertIn(b, artifact.adjacency[a])
            self.assertIn(c, artifact.adjacency[a])
            self.assertNotIn(d, artifact.adjacency[a])
            self.assertLessEqual(len(artifact.adjacency[a]), 2)
            self.assertEqual(artifact.edge_stats["semantic_knn_edge_count"], 4)
            self.assertEqual(artifact.edge_stats["edge_counts"]["semantic_knn"], 4)
            self.assertEqual(artifact.edge_stats["graph_artifact_type"], "SEMANTIC_KNN_GRAPH")
            self.assertEqual(artifact.edge_stats["semantic_source"], "qwen3_embedding_8b_local")
            self.assertEqual(artifact.edge_stats["text_inferred_edge_count"], 0)

            loaded = load_graph_artifact(output_dir)
            self.assertEqual(loaded.edge_stats["semantic_knn_k"], 2)
            self.assertEqual(loaded.edge_types[(a, b)], ["semantic_knn"])

    def test_mutual_semantic_knn_keeps_only_reciprocal_edges(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            output_dir = root / "semantic_mutual"
            neighbors = {
                "A": [("B", 0.9), ("C", 0.8)],
                "B": [("A", 0.9), ("C", 0.7)],
                "C": [("D", 0.6)],
                "D": [("C", 0.6)],
            }

            artifact = build_semantic_knn_artifact(
                _records(),
                neighbors,
                output_dir,
                k=2,
                mutual=True,
                embedding_model_path="/models/Qwen3-Embedding-8B",
                embedding_manifest_path="artifacts/semantic_knn/qwen3_embedding_8b/manifest.json",
            )

            a = artifact.name_to_node["A"]
            b = artifact.name_to_node["B"]
            c = artifact.name_to_node["C"]
            d = artifact.name_to_node["D"]
            self.assertIn(b, artifact.adjacency[a])
            self.assertIn(a, artifact.adjacency[b])
            self.assertNotIn(c, artifact.adjacency[a])
            self.assertIn(d, artifact.adjacency[c])
            self.assertIn(c, artifact.adjacency[d])
            self.assertEqual(artifact.edge_stats["semantic_knn_mutual"], True)
            self.assertEqual(artifact.edge_stats["semantic_knn_edge_count"], 4)
            self.assertAlmostEqual(artifact.edge_stats["semantic_knn_mutual_retention_rate"], 4 / 6)

    def test_mixed_graph_keeps_edge_counts_and_metadata_separate(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            records_path = root / "records.jsonl"
            records_path.write_text("\n".join(json.dumps(r) for r in _records()) + "\n")
            dep_dir = root / "dep"
            semantic_dir = root / "semantic"
            mixed_dir = root / "mixed"
            dep_artifact = build_graph_artifact(
                records_path,
                dep_dir,
                GraphConfig(
                    dependency_source="jixia_merged_jsonl",
                    edge_weights=GraphEdgeWeights(dep=1.0, rev_dep=0.0, same_module=0.0),
                ),
            )
            semantic_artifact = build_semantic_knn_artifact(
                _records(),
                {"A": [("C", 0.8)], "C": [("A", 0.8)]},
                semantic_dir,
                k=1,
                mutual=False,
                embedding_model_path="/models/Qwen3-Embedding-8B",
                embedding_manifest_path="artifacts/semantic_knn/qwen3_embedding_8b/manifest.json",
            )

            mixed = build_mixed_graph_artifact(
                dep_artifact,
                semantic_artifact,
                mixed_dir,
                semantic_weight=0.05,
                graph_artifact_type="MIXED_DEP_ONLY_SEMANTIC_KNN_GRAPH",
            )

            self.assertEqual(mixed.edge_stats["edge_counts"]["dep"], 1)
            self.assertEqual(mixed.edge_stats["edge_counts"]["semantic_knn"], 2)
            self.assertEqual(mixed.edge_stats["reverse_edge_count"], 0)
            self.assertEqual(mixed.edge_stats["same_module_edge_count"], 0)
            self.assertEqual(mixed.edge_stats["co_premise_edge_count"], 0)
            self.assertEqual(mixed.edge_stats["text_inferred_edge_count"], 0)
            self.assertEqual(mixed.edge_stats["graph_artifact_type"], "MIXED_DEP_ONLY_SEMANTIC_KNN_GRAPH")
            self.assertEqual(mixed.edge_stats["dependency_source"], "jixia_merged_jsonl")
            self.assertEqual(mixed.edge_stats["semantic_source"], "qwen3_embedding_8b_local")
            self.assertEqual(mixed.edge_stats["edge_weights"]["semantic_knn"], 0.05)
            a = mixed.name_to_node["A"]
            c = mixed.name_to_node["C"]
            self.assertEqual(mixed.edge_types[(a, c)], ["semantic_knn"])
            self.assertTrue((mixed_dir / "edge_stats.json").exists())


    def test_semantic_graph_writes_unicode_records_as_utf8(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            output_dir = root / "semantic_unicode"
            records = [
                {"name": "Alpha", "kind": "theorem", "type": "α = α"},
                {"name": "Beta", "kind": "definition", "type": "β"},
            ]

            artifact = build_semantic_knn_artifact(
                records,
                {"Alpha": [("Beta", 0.9)], "Beta": [("Alpha", 0.9)]},
                output_dir,
                k=1,
                mutual=False,
                embedding_model_path="/models/Qwen3-Embedding-8B",
                embedding_manifest_path="artifacts/semantic_knn/qwen3_embedding_8b/manifest.json",
            )

            self.assertEqual(artifact.edge_stats["semantic_knn_edge_count"], 2)
            saved = json.loads((output_dir / "nodes.json").read_text(encoding="utf-8"))
            self.assertEqual(saved[0]["record"]["type"], "α = α")


if __name__ == "__main__":
    unittest.main()
