from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path


SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "reproduce_local_dual_server_ab.py"
SPEC = importlib.util.spec_from_file_location("reproduce_local_dual_server_ab", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
reproduce_local_dual_server_ab = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(reproduce_local_dual_server_ab)


class LocalDualServerABTests(unittest.TestCase):
    def test_load_fair_queries_uses_shared_declarations_and_nonempty_fields(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            benchmark = root / "MathlibQR.json"
            shared = root / "MathlibQR_shared171.json"
            benchmark.write_text(
                json.dumps(
                    [
                        {
                            "id": "a",
                            "full_name": "Alpha",
                            "kind": "theorem",
                            "difficulty": "Easy",
                            "q1a_lean": "find alpha lean",
                            "q1b_latex": "",
                            "q1c_natural": "find alpha natural",
                        },
                        {
                            "id": "b",
                            "full_name": "Beta",
                            "q1a_lean": "find beta",
                        },
                    ]
                ),
                encoding="utf-8",
            )
            shared.write_text(json.dumps({"shared_declarations": ["Alpha"]}), encoding="utf-8")

            rows = reproduce_local_dual_server_ab.load_fair810_queries(
                benchmark_path=benchmark,
                shared_path=shared,
                limit=None,
            )

            self.assertEqual([row["id"] for row in rows], ["a_q1a_lean", "a_q1c_natural"])
            self.assertEqual(rows[0]["full_name"], "Alpha")
            self.assertEqual(rows[0]["kind"], "theorem")
            self.assertEqual(rows[0]["difficulty"], "Easy")

    def test_build_per_query_record_scores_response_and_preserves_graph_metadata(self) -> None:
        query = {
            "id": "q_q1",
            "original_id": "q",
            "query_type": "q1a_lean",
            "query": "find beta",
            "full_name": "Beta.hit",
            "difficulty": "Hard",
            "kind": "theorem",
        }
        response = {
            "results": [
                [
                    {
                        "distance": 0.1,
                        "graph_score": 0.7,
                        "seed_source": "graph_only",
                        "graph_rerank_score": 0.9,
                        "result": {"name": ["Alpha"], "kind": "theorem", "module_name": ["M"], "type": "α"},
                    },
                    {
                        "distance": 0.2,
                        "seed_source": "standard",
                        "result": {"name": ["Beta", "hit"], "kind": "theorem", "module_name": ["M"], "type": "β"},
                    },
                ]
            ],
            "profiles": [{"total_time": 1.25, "graph_augmented": True, "graph_candidates": 2}],
            "total_request_time": 1.3,
        }
        request_body = {"num_results": 100, "graph_augment": True}

        record = reproduce_local_dual_server_ab.build_per_query_record(
            query,
            response=response,
            request_body=request_body,
            mode="graph_server",
            client_latency_s=1.4,
            url="http://127.0.0.1:8001/search_with_profile",
        )

        self.assertEqual(record["retrieved"], ["Alpha", "Beta.hit"])
        self.assertEqual(record["actual_returned_depth"], 2)
        self.assertEqual(record["ndcg"]["5"], 1.0 / reproduce_local_dual_server_ab.math.log2(3))
        self.assertEqual(record["recall"]["10"], 1.0)
        self.assertEqual(record["server_profile"]["graph_candidates"], 2)
        self.assertEqual(record["candidate_metadata"][0]["name"], "Alpha")
        self.assertEqual(record["candidate_metadata"][0]["source"], "graph_only")
        self.assertEqual(record["candidate_metadata"][0]["graph_score"], 0.7)
        self.assertEqual(record["candidate_metadata"][1]["source"], "standard")

    def test_summarize_ab_reports_metrics_depth_latency_and_graph_diagnostics(self) -> None:
        def record(row_id: str, gt: str, retrieved: list[str], sources: list[str], latency: float) -> dict:
            return reproduce_local_dual_server_ab.score_record(
                {
                    "id": row_id,
                    "full_name": gt,
                    "retrieved": retrieved,
                    "candidate_metadata": [
                        {"name": name, "source": source, "seed_source": source}
                        for name, source in zip(retrieved, sources)
                    ],
                    "actual_returned_depth": len(retrieved),
                    "client_latency_s": latency,
                    "server_profile": {"total_time": latency - 0.1},
                },
                mode="baseline",
            )

        baseline = [
            record("q1", "Target", ["A", "B"], ["standard", "standard"], 1.0),
            record("q2", "Hit", ["Hit", "C"], ["standard", "standard"], 3.0),
        ]
        graph = [
            record("q1", "Target", ["G", "Target"], ["graph_only", "graph_only"], 2.0),
            record("q2", "Hit", ["G2", "C"], ["graph_only", "standard"], 4.0),
        ]

        summary = reproduce_local_dual_server_ab.build_ab_summary(
            baseline_records=baseline,
            graph_records=graph,
            stage_name="stage_test",
            baseline_request={"retrieve_k": 100},
            graph_request={"retrieve_k": 100, "graph_augment": True},
            gpu_memory_before=[],
            gpu_memory_after=[],
        )

        self.assertEqual(summary["status"], "PASSED")
        self.assertEqual(summary["systems"]["baseline_server"]["metrics"]["n"], 2)
        self.assertEqual(summary["systems"]["baseline_server"]["candidate_depth"]["min"], 2)
        self.assertEqual(summary["systems"]["baseline_server"]["latency_s"]["p50"], 2.0)
        self.assertEqual(summary["comparisons"]["graph_minus_baseline"]["recall@10"], 0.0)
        self.assertEqual(summary["diagnostics"]["rescued@10"], 1)
        self.assertEqual(summary["diagnostics"]["lost@10"], 1)
        self.assertEqual(summary["diagnostics"]["graph_only_candidates@1"], 2)
        self.assertEqual(summary["diagnostics"]["graph_only_candidates@5"], 3)


if __name__ == "__main__":
    unittest.main()
