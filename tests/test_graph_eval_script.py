from __future__ import annotations

import importlib.util
import json
import pickle
import tempfile
import unittest
from pathlib import Path

from leansearchv2.public_endpoint import PublicEndpointResult


SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "reproduce_graph_standard.py"
SPEC = importlib.util.spec_from_file_location("reproduce_graph_standard", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
reproduce_graph_standard = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(reproduce_graph_standard)


class _FakePublicClient:
    calls: list[dict] = []
    manifests: list[Path] = []

    def __init__(self, **kwargs) -> None:
        self.kwargs = kwargs

    def search(self, query: str, num_results: int):
        self.__class__.calls.append({"query": query, "num_results": num_results})
        if "beta" in query:
            return [
                PublicEndpointResult(name="Beta", kind="theorem", score=0.9, statement="beta statement"),
                PublicEndpointResult(name="Alpha", kind="theorem", score=0.3),
            ]
        return [PublicEndpointResult(name="Alpha", kind="theorem", score=0.4)]

    def write_manifest(self, path: str | Path) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps(
                {
                    "endpoint_status": "PUBLIC_ENDPOINT_AVAILABLE",
                    "entries": self.__class__.calls,
                },
                indent=2,
            )
        )
        self.__class__.manifests.append(out)


class GraphEvalScriptTests(unittest.TestCase):
    def test_public_eval_writes_baseline_artifacts_and_skips_missing_graph(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            benchmark = root / "bench.json"
            shared = root / "shared.json"
            output_dir = root / "public_eval"
            cache_dir = root / "cache"
            benchmark.write_text(
                json.dumps(
                    [
                        {
                            "id": "q",
                            "full_name": "Beta",
                            "kind": "theorem",
                            "difficulty": "hard",
                            "q1a_lean": "find beta",
                        }
                    ]
                )
            )
            shared.write_text(json.dumps({"shared_declarations": ["Beta"]}))
            _FakePublicClient.calls = []
            _FakePublicClient.manifests = []

            report = reproduce_graph_standard.run_public_endpoint_eval(
                benchmark_path=benchmark,
                shared_path=shared,
                output_dir=output_dir,
                cache_dir=cache_dir,
                limit=1,
                num_results=100,
                rate_limit_s=1.0,
                graph_alpha=0.5,
                graph_beta=2.0,
                graph_gamma=0.0,
                graph_preserve_standard_top_k=3,
                graph_only_slots_after_preserved=2,
                graph_expand_m=77,
                client_factory=_FakePublicClient,
            )

            config = json.loads((output_dir / "config.json").read_text())
            self.assertEqual(config["graph_alpha"], 0.5)
            self.assertEqual(config["graph_beta"], 2.0)
            self.assertEqual(config["graph_gamma"], 0.0)
            self.assertEqual(config["graph_preserve_standard_top_k"], 3)
            self.assertEqual(config["graph_only_slots_after_preserved"], 2)
            self.assertEqual(config["graph_expand_m"], 77)
            self.assertEqual(report["endpoint_status"], "PUBLIC_ENDPOINT_AVAILABLE")
            self.assertEqual(report["graph_eval_status"], "SKIPPED_MISSING_REAL_GRAPH_ARTIFACT")
            self.assertEqual(report["summary"]["baseline"]["recall@5"], 1.0)
            self.assertIsNone(report["summary"]["graph_augment"])
            self.assertIsNone(report["deltas"])
            self.assertTrue((output_dir / "smoke_result.json").exists())
            self.assertTrue((output_dir / "baseline_per_query.jsonl").exists())
            self.assertTrue((output_dir / "config.json").exists())
            self.assertTrue((output_dir / "endpoint_cache_manifest.json").exists())
            self.assertTrue((cache_dir / "manifest.json").exists())
            self.assertFalse((output_dir / "graph_per_query.jsonl").exists())
            self.assertEqual([call["num_results"] for call in _FakePublicClient.calls], [100, 100])
            self.assertTrue(all("graph_augment" not in call for call in _FakePublicClient.calls))

    def test_public_eval_uses_shared_rows_from_query_benchmark(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            benchmark = root / "bench.json"
            shared = root / "shared.json"
            benchmark.write_text(
                json.dumps(
                    [
                        {"id": "a", "full_name": "Alpha", "q1a_lean": "find alpha"},
                        {"id": "b", "full_name": "Beta", "q1a_lean": "find beta"},
                    ]
                )
            )
            shared.write_text(json.dumps({"shared_declarations": ["Beta"]}))
            _FakePublicClient.calls = []
            _FakePublicClient.manifests = []

            report = reproduce_graph_standard.run_public_endpoint_eval(
                benchmark_path=benchmark,
                shared_path=shared,
                output_dir=root / "out",
                cache_dir=root / "cache",
                limit=1,
                client_factory=_FakePublicClient,
            )

            self.assertEqual(report["per_query"][0]["full_name"], "Beta")
            self.assertEqual(_FakePublicClient.calls[0]["query"], "find beta")

    def test_public_eval_reports_slices_and_edge_type_ablations(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            benchmark = root / "bench.json"
            shared = root / "shared.json"
            metadata = root / "metadata.pkl"
            graph_dir = root / "graph"
            benchmark.write_text(
                json.dumps(
                    [
                        {
                            "id": "q",
                            "full_name": "Beta",
                            "kind": "theorem",
                            "difficulty": "Hard",
                            "q1a_lean": "find beta",
                        }
                    ]
                )
            )
            shared.write_text(json.dumps({"shared_declarations": ["Beta"]}))
            with metadata.open("wb") as f:
                pickle.dump(
                    {
                        "data": [
                            {
                                "name": ["Alpha"],
                                "module_name": ["M"],
                                "kind": "theorem",
                                "typeReferences": [["Beta"]],
                                "isProp": True,
                            },
                            {
                                "name": ["Beta"],
                                "module_name": ["M"],
                                "kind": "theorem",
                                "typeReferences": [],
                                "isProp": True,
                            },
                        ]
                    },
                    f,
                )
            reproduce_graph_standard.build_graph_artifact(metadata, graph_dir, reproduce_graph_standard.GraphConfig())
            _FakePublicClient.calls = []
            _FakePublicClient.manifests = []

            report = reproduce_graph_standard.run_public_endpoint_eval(
                benchmark_path=benchmark,
                shared_path=shared,
                output_dir=root / "out",
                cache_dir=root / "cache",
                graph_artifact_dir=graph_dir,
                limit=1,
                num_results=5,
                graph_beta=5.0,
                run_ablation=True,
                client_factory=_FakePublicClient,
            )

            self.assertEqual(report["slices"]["difficulty"]["Hard"]["baseline"]["n"], 1)
            self.assertEqual(report["slices"]["query_type"]["q1a_lean"]["graph_augment"]["n"], 1)
            self.assertEqual(report["slices"]["kind"]["theorem"]["deltas"]["recall@50"], 0.0)
            self.assertIn("graph_only_queries@50", report["graph_diagnostics"])
            self.assertIn("graph_only_query_fraction@50", report["graph_diagnostics"])
            ablations = report["graph_diagnostics"]["ablation_by_edge_type"]
            self.assertEqual(ablations["dep_only"]["status"], "PASSED")
            self.assertIn("summary", ablations["dep_only"])
            self.assertIn("dep_rev_dep", ablations)
            self.assertIn("dep_rev_dep_same_module", ablations)


    def test_cap_aware_interpretation_reports_endpoint_depth_and_slots(self) -> None:
        baseline_names = [f"b{i}" for i in range(50)]
        graph_names = (
            baseline_names[:10]
            + [f"g{i}" for i in range(30)]
            + baseline_names[10:20]
            + [f"g{i}" for i in range(30, 50)]
            + baseline_names[20:50]
        )
        row = {"id": "q", "query": "find g35", "full_name": "g35"}
        baseline = reproduce_graph_standard._score_row(row, baseline_names, "baseline")
        graph = reproduce_graph_standard._score_row(row, graph_names, "graph_augment")
        baseline["kind"] = "theorem"
        graph["kind"] = "theorem"
        baseline["candidate_metadata"] = [{"name": name} for name in baseline_names]
        graph["candidate_metadata"] = [
            {"name": name, "seed_source": "graph_only" if name.startswith("g") else "standard"}
            for name in graph_names
        ]

        report = reproduce_graph_standard._cap_aware_interpretation(
            baseline_records=[baseline],
            graph_records=[graph],
            endpoint_requested_num_results=100,
            ppr_configured_seed_top_n=200,
            ppr_actual_seed_counts=[50],
            preserve_top_k=10,
            graph_expand_m=1000,
            final_top_k=100,
        )

        self.assertEqual(report["endpoint_requested_num_results"], 100)
        self.assertEqual(report["endpoint_actual_min_results"], 50)
        self.assertEqual(report["endpoint_actual_median_results"], 50)
        self.assertEqual(report["endpoint_actual_max_results"], 50)
        self.assertFalse(report["endpoint_has_true_top100"])
        self.assertEqual(report["ppr_configured_seed_top_n"], 200)
        self.assertEqual(report["ppr_actual_seed_count_min"], 50)
        self.assertEqual(report["ppr_actual_seed_count_median"], 50)
        self.assertEqual(report["ppr_actual_seed_count_max"], 50)
        self.assertEqual(report["same_depth_recall@50"]["baseline"], 0.0)
        self.assertEqual(report["same_depth_recall@50"]["graph"], 0.0)
        self.assertEqual(report["expanded_depth_recall@100_from_endpoint_top50_seed"]["graph"], 1.0)
        self.assertEqual(report["baseline_available_recall@100"], 0.0)
        slots = report["slot_composition_diagnostics"]
        self.assertEqual(slots["graph_only_count_ranks_1_10"]["max"], 0)
        self.assertEqual(slots["graph_only_count_ranks_11_50"]["max"], 30)
        self.assertEqual(slots["graph_only_count_ranks_51_100"]["max"], 20)
        self.assertEqual(slots["endpoint_count_ranks_11_50"]["max"], 10)
        self.assertEqual(slots["endpoint_count_ranks_51_100"]["max"], 30)
        self.assertIn("theorem", report["ground_truth_kind_recall_diagnostics"])

    def test_append_only_records_preserve_endpoint_top50_and_fill_graph_tail(self) -> None:
        baseline_names = [f"b{i}" for i in range(50)]
        graph_names = (
            baseline_names[:10]
            + [f"g{i}" for i in range(30)]
            + baseline_names[10:20]
            + [f"g{i}" for i in range(30, 50)]
            + baseline_names[20:50]
        )
        row = {"id": "q", "query": "find g49", "full_name": "g49"}
        baseline = reproduce_graph_standard._score_row(row, baseline_names, "baseline")
        graph = reproduce_graph_standard._score_row(row, graph_names, "graph_augment")
        baseline["kind"] = "def"
        graph["kind"] = "def"
        baseline["candidate_metadata"] = [{"name": name} for name in baseline_names]
        graph["candidate_metadata"] = [
            {"name": name, "seed_source": "graph_only" if name.startswith("g") else "standard"}
            for name in graph_names
        ]

        append_records = reproduce_graph_standard._append_only_records_from_replace_tail(
            baseline_records=[baseline],
            graph_records=[graph],
            final_top_k=100,
        )

        self.assertEqual(len(append_records), 1)
        append_record = append_records[0]
        self.assertEqual(append_record["retrieved"][:50], baseline_names)
        self.assertEqual(append_record["retrieved"][50:], [f"g{i}" for i in range(50)])
        self.assertEqual(append_record["recall"]["50"], 0.0)
        self.assertEqual(append_record["recall"]["100"], 1.0)
        append_report = reproduce_graph_standard._cap_aware_interpretation(
            baseline_records=[baseline],
            graph_records=append_records,
            endpoint_requested_num_results=100,
            ppr_configured_seed_top_n=200,
            ppr_actual_seed_counts=[50],
            preserve_top_k=50,
            graph_expand_m=1000,
            final_top_k=100,
        )
        slots = append_report["slot_composition_diagnostics"]
        self.assertEqual(slots["graph_only_count_ranks_1_10"]["max"], 0)
        self.assertEqual(slots["graph_only_count_ranks_11_50"]["max"], 0)
        self.assertEqual(slots["graph_only_count_ranks_51_100"]["max"], 50)
        self.assertEqual(slots["endpoint_count_ranks_11_50"]["max"], 40)
        self.assertEqual(slots["endpoint_count_ranks_51_100"]["max"], 0)

    def test_text_inferred_graph_is_labeled_separately_from_authoritative_dependencies(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            metadata = root / "metadata.pkl"
            graph_dir = root / "graph"
            with metadata.open("wb") as f:
                pickle.dump(
                    {
                        "data": [
                            {"name": ["Alpha"], "kind": "theorem", "type": "Beta -> Prop"},
                            {"name": ["Beta"], "kind": "def"},
                        ]
                    },
                    f,
                )
            reproduce_graph_standard.build_graph_artifact(
                metadata,
                graph_dir,
                reproduce_graph_standard.GraphConfig(
                    infer_text_references=True,
                    edge_weights=reproduce_graph_standard.GraphEdgeWeights(
                        dep=1.0, rev_dep=0.7, same_module=0.0
                    ),
                ),
            )

            artifact, artifact_type, skip_reason = reproduce_graph_standard._load_real_graph_artifact(graph_dir)

            self.assertIsNotNone(artifact)
            self.assertIsNone(skip_reason)
            self.assertEqual(artifact_type, "REAL_GRAPH_TEXT_INFERRED_REFS")
            self.assertEqual(artifact.edge_stats["structured_dependency_edge_count"], 0)
            self.assertEqual(artifact.edge_stats["text_inferred_edge_count"], 1)


if __name__ == "__main__":
    unittest.main()
