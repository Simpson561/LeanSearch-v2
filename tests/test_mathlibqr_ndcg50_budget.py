from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path


SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "reproduce_mathlibqr_ndcg50_budget.py"
SPEC = importlib.util.spec_from_file_location("reproduce_mathlibqr_ndcg50_budget", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
budget = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(budget)


def _record(query_id: str, gt: str, retrieved: list[str], *, graph_sources: dict[str, str] | None = None) -> dict:
    graph_sources = graph_sources or {}
    return {
        "id": query_id,
        "query": f"find {gt}",
        "full_name": gt,
        "retrieved": retrieved,
        "candidate_metadata": [
            {"name": name, "source": graph_sources.get(name, "local_cuvs"), "rank": idx}
            for idx, name in enumerate(retrieved, 1)
        ],
        "ndcg": {str(k): budget.ndcg_at_k(retrieved, gt, k) for k in [1, 5, 10, 50, 100]},
        "recall": {str(k): budget.recall_at_k(retrieved, gt, k) for k in [1, 5, 10, 50, 100]},
    }


class MathlibQRNdcg50BudgetTests(unittest.TestCase):
    def test_ndcg50_summary_schema_contains_required_systems_and_deltas(self) -> None:
        endpoint_summary = {
            "systems": {
                "A_public_order_baseline": {"metrics": {"ndcg@1": 0.1, "ndcg@5": 0.2, "ndcg@10": 0.3, "ndcg@50": 0.4, "recall@10": 0.5, "recall@50": 0.6, "recall@100": 0.7}},
                "B_local_rerank_endpoint_top50": {"metrics": {"ndcg@1": 0.2, "ndcg@5": 0.3, "ndcg@10": 0.4, "ndcg@50": 0.5, "recall@10": 0.6, "recall@50": 0.7, "recall@100": 0.8}},
                "C_local_rerank_dep_only": {"metrics": {"ndcg@1": 0.3, "ndcg@5": 0.4, "ndcg@10": 0.5, "ndcg@50": 0.6, "recall@10": 0.7, "recall@50": 0.8, "recall@100": 0.9}},
            }
        }
        local_standard = {"summary": {"ndcg@1": 0.4, "ndcg@5": 0.5, "ndcg@10": 0.6, "ndcg@50": 0.7, "recall@10": 0.8, "recall@50": 0.9, "recall@100": 1.0}}
        local_graph = {
            "systems": {
                "local_paper_style_standard_dep_only_graph": {
                    "summary": {"ndcg@1": 0.5, "ndcg@5": 0.6, "ndcg@10": 0.7, "ndcg@50": 0.8, "recall@10": 0.9, "recall@50": 1.0, "recall@100": 1.0}
                }
            }
        }

        summary = budget.build_ndcg50_summary(
            endpoint_summary=endpoint_summary,
            local_standard_summary=local_standard,
            local_graph_summary=local_graph,
        )

        self.assertEqual(summary["status"], "PASSED")
        self.assertEqual(summary["metric_names"], budget.NDCG50_METRICS)
        self.assertIn("A_public_order_baseline", summary["systems"])
        self.assertIn("LG_local_paper_style_standard_dep_only_graph", summary["systems"])
        self.assertAlmostEqual(summary["deltas"]["C_minus_B"]["ndcg@50"], 0.1)
        self.assertAlmostEqual(summary["deltas"]["LG_minus_L"]["ndcg@50"], 0.1)
        self.assertIsNone(summary["paper_reference_only"]["metrics"]["ndcg@50"])

    def test_ndcg50_diagnostics_classifies_wins_losses_and_rank_changes(self) -> None:
        local_records = [
            _record("q1", "GT1", [f"x{i}" for i in range(60)]),
            _record("q2", "GT2", ["GT2", "a", "b"]),
            _record("q3", "GT3", ["a", "GT3", "b"]),
        ]
        graph_records = [
            _record("q1", "GT1", ["g0", "GT1"] + [f"x{i}" for i in range(58)], graph_sources={"GT1": "graph_only", "g0": "graph_only"}),
            _record("q2", "GT2", ["g0", "GT2", "a"], graph_sources={"g0": "graph_only"}),
            _record("q3", "GT3", ["a", "GT3", "b"]),
        ]

        diagnostics = budget.build_ndcg50_diagnostics(local_records=local_records, graph_records=graph_records)

        self.assertEqual(diagnostics["status"], "PASSED")
        self.assertEqual(diagnostics["win_loss_tie_counts"]["ndcg@50"]["wins"], 1)
        self.assertEqual(diagnostics["win_loss_tie_counts"]["ndcg@50"]["losses"], 1)
        self.assertEqual(diagnostics["win_loss_tie_counts"]["ndcg@50"]["ties"], 1)
        self.assertEqual(diagnostics["ndcg@50_win_categories"]["wins_captured_by_recall@50_wins"], 1)
        self.assertEqual(diagnostics["ndcg@50_loss_categories"]["rank_degradations_within_top50_without_recall@50_loss"], 1)
        self.assertTrue(diagnostics["top30_largest_ndcg@50_wins"][0]["graph_only_candidate_introduced_ground_truth_into_top50"])

    def test_bootstrap_ci_includes_ndcg50_for_multiple_comparisons(self) -> None:
        before = [_record("q1", "GT", ["x", "GT"]), _record("q2", "GT", ["GT"])]
        after = [_record("q1", "GT", ["GT", "x"]), _record("q2", "GT", ["GT"])]

        ci = budget.build_bootstrap_ci(
            comparisons={"after_minus_before": (before, after)},
            resamples=200,
            random_seed=11,
        )

        self.assertEqual(ci["status"], "PASSED")
        self.assertIn("ndcg@50", ci["comparisons"]["after_minus_before"]["metrics"])
        self.assertGreater(ci["comparisons"]["after_minus_before"]["metrics"]["ndcg@50"]["mean_delta"], 0.0)

    def test_candidate_budget_summary_schema_and_cross_budget_delta(self) -> None:
        systems = {
            "L50": {"metrics": {"ndcg@10": 0.5, "ndcg@50": 0.55, "recall@50": 0.6}, "average_candidate_pool_size_before_rerank": 50},
            "L200": {"metrics": {"ndcg@10": 0.6, "ndcg@50": 0.65, "recall@50": 0.7}, "average_candidate_pool_size_before_rerank": 200},
            "LG50_g200": {"metrics": {"ndcg@10": 0.62, "ndcg@50": 0.66, "recall@50": 0.72}, "average_candidate_pool_size_before_rerank": 210},
        }

        summary = budget.build_candidate_budget_summary(systems=systems, stage_name="stage_50")

        self.assertEqual(summary["status"], "PASSED")
        self.assertIn("LG50_g200_minus_L200", summary["comparisons"])
        self.assertAlmostEqual(summary["comparisons"]["LG50_g200_minus_L200"]["ndcg@50"], 0.01)
        self.assertTrue(summary["decision"]["LG50_g200_beats_or_matches_L200_on_primary_metrics"])

    def test_candidate_budget_summary_reads_local_runner_stage_layout(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            standard_dir = root / "top50_g200" / "standard" / "stage_50"
            graph_dir = root / "top50_g200" / "graph" / "stage_50"
            standard_dir.mkdir(parents=True)
            graph_dir.mkdir(parents=True)
            (standard_dir / "local_standard_summary.json").write_text(
                json.dumps(
                    {
                        "summary": {"ndcg@1": 0.1, "ndcg@5": 0.2, "ndcg@10": 0.3, "ndcg@50": 0.4, "recall@10": 0.5, "recall@50": 0.6, "recall@100": 0.7},
                        "candidate_top_k_before_rerank": 50,
                        "runtime": {"average_retrieval_runtime_s": 0.01},
                        "max_gpu_memory_bytes": 123,
                    }
                )
            )
            (standard_dir / "local_standard_per_query.jsonl").write_text(
                json.dumps(_record("q1", "GT", ["GT", "x"])) + "\n"
            )
            (graph_dir / "summary.json").write_text(
                json.dumps(
                    {
                        "systems": {
                            "local_paper_style_standard_dep_only_graph": {
                                "summary": {"ndcg@1": 0.2, "ndcg@5": 0.3, "ndcg@10": 0.4, "ndcg@50": 0.5, "recall@10": 0.6, "recall@50": 0.7, "recall@100": 0.8}
                            }
                        },
                        "candidate_union_size": {"average": 201.0, "p95": 220.0},
                        "runtime": {"average_graph_ppr_runtime_s": 0.02},
                        "peak_gpu_memory_bytes": 456,
                    }
                )
            )

            summary = budget.build_candidate_budget_summary_from_run_dirs(runs_root=root, stage_name="stage_50")

            self.assertEqual(summary["status"], "PASSED")
            self.assertEqual(summary["systems"]["L50"]["metrics"]["ndcg@50"], 0.4)
            self.assertEqual(summary["systems"]["L50"]["average_candidate_pool_size_before_rerank"], 50)
            self.assertEqual(summary["systems"]["LG50_g200"]["average_candidate_pool_size_before_rerank"], 201.0)

    def test_candidate_budget_summary_keeps_first_shared_standard_baseline(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for run_name, standard_ndcg50, graph_ndcg50 in [
                ("top100_g200", 0.6, 0.7),
                ("top100_g500", 0.5, 0.8),
            ]:
                standard_dir = root / run_name / "standard"
                graph_dir = root / run_name / "graph"
                standard_dir.mkdir(parents=True)
                graph_dir.mkdir(parents=True)
                (standard_dir / "local_standard_summary.json").write_text(
                    json.dumps(
                        {
                            "summary": {
                                "ndcg@1": 0.1,
                                "ndcg@5": 0.2,
                                "ndcg@10": 0.3,
                                "ndcg@50": standard_ndcg50,
                                "recall@10": 0.5,
                                "recall@50": 0.6,
                                "recall@100": 0.7,
                            },
                            "candidate_top_k_before_rerank": 100,
                        }
                    )
                )
                (graph_dir / "summary.json").write_text(
                    json.dumps(
                        {
                            "systems": {
                                "local_paper_style_standard_dep_only_graph": {
                                    "summary": {
                                        "ndcg@1": 0.2,
                                        "ndcg@5": 0.3,
                                        "ndcg@10": 0.4,
                                        "ndcg@50": graph_ndcg50,
                                        "recall@10": 0.6,
                                        "recall@50": 0.7,
                                        "recall@100": 0.8,
                                    }
                                }
                            },
                            "candidate_union_size": {"average": 200.0, "p95": 220.0},
                        }
                    )
                )

            summary = budget.build_candidate_budget_summary_from_run_dirs(runs_root=root, stage_name="fair810")

            self.assertEqual(summary["systems"]["L100"]["metrics"]["ndcg@50"], 0.6)
            self.assertEqual(summary["systems"]["LG100_g200"]["metrics"]["ndcg@50"], 0.7)
            self.assertEqual(summary["systems"]["LG100_g500"]["metrics"]["ndcg@50"], 0.8)
            self.assertAlmostEqual(summary["comparisons"]["LG100_g500_minus_L100"]["ndcg@50"], 0.2)

    def test_alignment_audit_schema_records_local_standard_invariants(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            metadata = root / "metadata.pkl"
            texts = root / "texts.pkl"
            index = root / "cuvs_index.bin"
            official = root / "records.jsonl"
            for path in [metadata, texts, index, official]:
                path.write_text("placeholder")

            audit = budget.build_alignment_audit(
                cuvs_dir=root,
                official_jsonl=official,
                fair_query_count=810,
                local_corpus_node_count=310579,
                candidate_top_k_before_rerank=100,
            )

            self.assertEqual(audit["status"], "PASSED")
            self.assertEqual(audit["audit"]["query_embedding_template_instruction_used"], budget.EMBEDDING_TEMPLATE_VERSION)
            self.assertTrue(audit["audit"]["fair810_query_set_exactly_matches_paper_fair810"])
            self.assertTrue(audit["audit"]["local_corpus_has_exactly_310579_nodes"])
            self.assertIn("theorem_proof_values_excluded_from_reranker_input", audit["audit"])

    def test_graph_budget_sweep_summary_schema_selects_pareto_default(self) -> None:
        summary = budget.build_graph_budget_sweep_summary(
            seed_pool="L100",
            entries=[
                {"graph_expand_m": 50, "metrics": {"ndcg@10": 0.5, "ndcg@50": 0.55, "recall@50": 0.6, "recall@100": 0.7}, "runtime": {"average_rerank_runtime_s": 0.2}, "average_union_size": 130},
                {"graph_expand_m": 200, "metrics": {"ndcg@10": 0.6, "ndcg@50": 0.65, "recall@50": 0.7, "recall@100": 0.8}, "runtime": {"average_rerank_runtime_s": 0.4}, "average_union_size": 210},
                {"graph_expand_m": 1000, "metrics": {"ndcg@10": 0.6, "ndcg@50": 0.65, "recall@50": 0.7, "recall@100": 0.81}, "runtime": {"average_rerank_runtime_s": 1.6}, "average_union_size": 900},
            ],
        )

        self.assertEqual(summary["status"], "PASSED")
        self.assertEqual(summary["recommendation"]["graph_expand_m"], 200)
        self.assertEqual(summary["recommendation"]["reason"], "pareto_first_best_primary_metric_tuple")

    def test_graph_budget_sweep_reads_topk_run_layout(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            graph_dir = root / "top100_g200" / "graph"
            graph_dir.mkdir(parents=True)
            (graph_dir / "summary.json").write_text(
                json.dumps(
                    {
                        "systems": {
                            "local_paper_style_standard_dep_only_graph": {
                                "summary": {"ndcg@1": 0.1, "ndcg@5": 0.2, "ndcg@10": 0.3, "ndcg@50": 0.4, "recall@10": 0.5, "recall@50": 0.6, "recall@100": 0.7}
                            }
                        },
                        "candidate_union_size": {"average": 205.0, "p95": 230.0},
                        "runtime": {"average_rerank_runtime_s": 0.4},
                        "diagnostics": {"graph_only_candidates_entering_top50": 9},
                        "cache": {"cache_misses_scored_this_run": 12},
                    }
                )
            )

            entries = budget._graph_sweep_entries_from_run_dirs(
                runs_root=root,
                stage_name="fair810",
                seed_pool="L100",
            )

            self.assertEqual(len(entries), 1)
            self.assertEqual(entries[0]["graph_expand_m"], 200)
            self.assertEqual(entries[0]["metrics"]["ndcg@50"], 0.4)
            self.assertEqual(entries[0]["average_union_size"], 205.0)
            self.assertEqual(entries[0]["cache"]["cache_misses_scored_this_run"], 12)


if __name__ == "__main__":
    unittest.main()
