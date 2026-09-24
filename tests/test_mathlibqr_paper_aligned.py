from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path


SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "reproduce_mathlibqr_paper_aligned.py"
SPEC = importlib.util.spec_from_file_location("reproduce_mathlibqr_paper_aligned", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
paper = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(paper)


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def _record(
    query_id: str,
    gt: str,
    retrieved: list[str],
    *,
    query_type: str = "q1a_lean",
    difficulty: str = "Easy",
    kind: str = "theorem",
) -> dict:
    return {
        "id": query_id,
        "query": f"find {gt}",
        "full_name": gt,
        "difficulty": difficulty,
        "kind": kind,
        "query_type": query_type,
        "retrieved": retrieved,
        "candidate_metadata": [{"name": name, "source": "endpoint"} for name in retrieved],
    }


class MathlibQRPaperAlignedTests(unittest.TestCase):
    def test_backfill_summary_from_per_query_adds_head_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            summary_path = root / "summary.json"
            summary_path.write_text(json.dumps({"summary": {"baseline": {}, "graph_augment": {}}}))
            _write_jsonl(
                root / "baseline_per_query.jsonl",
                [
                    _record("q1", "A", ["A", "B"]),
                    _record("q2", "C", ["X", "C"]),
                ],
            )
            _write_jsonl(
                root / "graph_per_query.jsonl",
                [
                    _record("q1", "A", ["B", "A"]),
                    _record("q2", "C", ["C", "X"]),
                ],
            )

            out = paper.backfill_summary_from_per_query(summary_path)

            self.assertEqual(out["summary"]["baseline"]["n"], 2)
            self.assertEqual(out["summary"]["baseline"]["ndcg@1"], 0.5)
            self.assertIn("ndcg@5", out["summary"]["graph_augment"])
            self.assertIn("ndcg@50", out["summary"]["graph_augment"])
            self.assertEqual(out["summary"]["graph_augment"]["recall@10"], 1.0)
            self.assertIn("paper_aligned_metrics", out)
            self.assertIn("ndcg@50", out["paper_aligned_metrics"]["metric_names"])
            self.assertIn("baseline", out["paper_aligned_metrics"]["systems"])

    def test_paper_aligned_summary_schema_and_cap_fields(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rerank_dir = root / "rerank"
            output_dir = root / "paper"
            rerank_dir.mkdir()
            _write_jsonl(
                rerank_dir / "public_order_baseline_per_query.jsonl",
                [
                    _record("q1", "A", ["X", "A"]),
                    _record("q2", "B", ["Y", "Z"]),
                ],
            )
            _write_jsonl(
                rerank_dir / "local_rerank_endpoint_top50_per_query.jsonl",
                [
                    _record("q1", "A", ["A", "X"]),
                    _record("q2", "B", ["Y", "Z"]),
                ],
            )
            _write_jsonl(
                rerank_dir / "local_rerank_dep_only_per_query.jsonl",
                [
                    _record("q1", "A", ["A", "X"]),
                    _record("q2", "B", ["Y", "B"]),
                ],
            )
            (rerank_dir / "summary.json").write_text(
                json.dumps(
                    {
                        "endpoint_requested_num_results": 100,
                        "endpoint_actual_top_n": 2,
                        "dep_graph_artifact": "artifacts/graph_standard_real/jixia_merged_graph_dep_only",
                        "reranker_model_path": "/data2/yihan/models/Qwen3-Reranker-8B",
                        "gpu_device_used": "physical_gpu_5_visible_as_cuda_0",
                    }
                )
            )

            summary = paper.write_paper_aligned_artifacts(
                rerank_dir=rerank_dir,
                output_dir=output_dir,
                bootstrap_resamples=200,
                random_seed=7,
            )

            self.assertEqual(summary["benchmark"], "MathlibQR")
            self.assertEqual(summary["endpoint_requested_num_results"], 100)
            self.assertEqual(summary["endpoint_actual_min_results"], 2)
            self.assertFalse(summary["endpoint_has_true_top100"])
            self.assertIn("A_public_order_baseline", summary["systems"])
            self.assertIn("C_minus_B", summary["deltas"])
            self.assertIn("ndcg@1", summary["deltas"]["C_minus_B"])
            self.assertIn("ndcg@50", summary["deltas"]["C_minus_B"])
            self.assertIn("ndcg@50", summary["metric_names"])
            self.assertIsNone(summary["paper_reference_only"]["metrics"]["ndcg@50"])
            self.assertTrue((output_dir / "head_metric_diagnostics.json").exists())
            self.assertTrue((output_dir / "slice_summary.json").exists())
            self.assertTrue((output_dir / "bootstrap_ci.json").exists())

    def test_slice_summary_generation_on_tiny_fixture(self) -> None:
        systems = {
            "A_public_order_baseline": [
                _record("q1", "A", ["A"], query_type="q1a_lean", difficulty="Easy", kind="theorem"),
                _record("q2", "B", ["X"], query_type="q1b_latex", difficulty="Hard", kind="def"),
            ],
            "B_local_rerank_endpoint_top50": [
                _record("q1", "A", ["A"], query_type="q1a_lean", difficulty="Easy", kind="theorem"),
                _record("q2", "B", ["B"], query_type="q1b_latex", difficulty="Hard", kind="def"),
            ],
            "C_local_rerank_dep_only": [
                _record("q1", "A", ["A"], query_type="q1a_lean", difficulty="Easy", kind="theorem"),
                _record("q2", "B", ["B"], query_type="q1b_latex", difficulty="Hard", kind="def"),
            ],
        }

        summary = paper.build_slice_summary(systems)

        self.assertEqual(summary["status"], "PASSED")
        self.assertEqual(summary["slices"]["difficulty"]["Easy"]["n"], 1)
        self.assertEqual(
            summary["slices"]["query_style"]["LaTeX"]["systems"]["B_local_rerank_endpoint_top50"]["recall@10"],
            1.0,
        )
        self.assertIn("other", summary["slices"]["ground_truth_kind"])


if __name__ == "__main__":
    unittest.main()
