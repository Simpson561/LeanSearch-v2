from __future__ import annotations

import importlib.util
import json
import os
import sys
import tempfile
import unittest
from types import SimpleNamespace
from pathlib import Path


SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "reproduce_mathlibqr_local_paper_style.py"
SPEC = importlib.util.spec_from_file_location("reproduce_mathlibqr_local_paper_style", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
local_paper = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(local_paper)


def _source(query_id: str, gt: str = "B") -> dict:
    return {
        "id": query_id,
        "query": f"find {gt}",
        "full_name": gt,
        "difficulty": "Easy",
        "kind": "theorem",
        "query_type": "q1a_lean",
    }


class MathlibQRLocalPaperStyleTests(unittest.TestCase):
    def test_local_standard_record_schema_contains_paper_metrics(self) -> None:
        record = local_paper.build_per_query_record(
            _source("q1"),
            [
                {"name": "A", "source": "local_cuvs", "distance": 0.2, "reranker_score": 0.8},
                {"name": "B", "source": "local_cuvs", "distance": 0.3, "reranker_score": 0.7},
            ],
            mode="local_paper_style_standard",
        )

        self.assertEqual(record["mode"], "local_paper_style_standard")
        self.assertEqual(record["retrieved"], ["A", "B"])
        self.assertEqual(record["candidate_metadata"][0]["rank"], 1)
        self.assertEqual(record["candidate_metadata"][0]["source"], "local_cuvs")
        self.assertEqual(record["recall"]["10"], 1.0)
        self.assertEqual(record["ndcg"]["1"], 0.0)
        self.assertIn("5", record["ndcg"])

    def test_local_graph_summary_schema_and_lg_minus_l_delta(self) -> None:
        local_records = [
            local_paper.build_per_query_record(
                _source("q1"),
                [{"name": "A", "source": "local_cuvs", "reranker_score": 0.8}],
                mode="local_paper_style_standard",
            )
        ]
        graph_records = [
            local_paper.build_per_query_record(
                _source("q1"),
                [
                    {"name": "B", "source": "graph_only", "reranker_score": 0.9},
                    {"name": "A", "source": "local_cuvs", "reranker_score": 0.8},
                ],
                mode="local_paper_style_standard_dep_only_graph",
            )
        ]

        summary = local_paper.build_local_graph_summary(
            local_records=local_records,
            graph_records=graph_records,
            config={"graph_expand_m": 200, "final_top_k": 100},
            retrieval_runtimes_s=[0.01],
            graph_runtimes_s=[0.02],
            rerank_runtimes_s=[0.03],
            candidate_union_sizes=[2],
            peak_gpu_memory_bytes=1234,
        )

        self.assertEqual(summary["status"], "PASSED")
        self.assertIn("local_paper_style_standard", summary["systems"])
        self.assertIn("local_paper_style_standard_dep_only_graph", summary["systems"])
        self.assertEqual(summary["deltas"]["LG_minus_L"]["recall@10"], 1.0)
        self.assertEqual(summary["diagnostics"]["rescued@10"], 1)
        self.assertEqual(summary["diagnostics"]["lost@10"], 0)
        self.assertEqual(summary["diagnostics"]["graph_only_candidates@1"], 1)
        self.assertEqual(summary["runtime"]["average_graph_ppr_runtime_s"], 0.02)
        self.assertEqual(summary["peak_gpu_memory_bytes"], 1234)

    def test_cuvs_unavailable_skip_behavior_writes_summary(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            output_dir = Path(td)

            payload = local_paper.write_skip_summary(
                output_dir,
                status="SKIPPED_LOCAL_PAPER_STYLE_STANDARD_CUVS_QUERY_UNAVAILABLE",
                reason="cuvs load failed",
                details={"error": "boom"},
            )

            self.assertEqual(payload["status"], "SKIPPED_LOCAL_PAPER_STYLE_STANDARD_CUVS_QUERY_UNAVAILABLE")
            written = json.loads((output_dir / "summary.json").read_text())
            self.assertEqual(written["details"]["error"], "boom")
            self.assertFalse((output_dir / "local_standard_per_query.jsonl").exists())

    def test_cuvs_reexec_adds_nvidia_library_path_once(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fake_prefix = root / "env"
            lib_dir = fake_prefix / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages" / "nvidia" / "cuda_nvrtc" / "lib"
            lib_dir.mkdir(parents=True)
            (lib_dir / "libnvrtc.so.12").write_text("fake")

            original_prefix = local_paper.sys.prefix
            original_execvpe = local_paper.os.execvpe
            original_ld = local_paper.os.environ.get("LD_LIBRARY_PATH")
            original_marker = local_paper.os.environ.get("MATHLIBQR_LOCAL_NVRTC_REEXEC")
            captured: dict = {}

            def fake_execvpe(file, args, env):
                captured["file"] = file
                captured["args"] = args
                captured["env"] = env
                raise RuntimeError("reexec requested")

            try:
                local_paper.sys.prefix = str(fake_prefix)
                local_paper.os.execvpe = fake_execvpe
                local_paper.os.environ.pop("LD_LIBRARY_PATH", None)
                local_paper.os.environ.pop("MATHLIBQR_LOCAL_NVRTC_REEXEC", None)

                with self.assertRaisesRegex(RuntimeError, "reexec requested"):
                    local_paper._maybe_reexec_with_nvidia_library_path()

                self.assertIn(str(lib_dir), captured["env"]["LD_LIBRARY_PATH"])
                self.assertEqual(captured["env"]["MATHLIBQR_LOCAL_NVRTC_REEXEC"], "1")

                local_paper.os.environ["MATHLIBQR_LOCAL_NVRTC_REEXEC"] = "1"
                self.assertFalse(local_paper._maybe_reexec_with_nvidia_library_path())
            finally:
                local_paper.sys.prefix = original_prefix
                local_paper.os.execvpe = original_execvpe
                if original_ld is None:
                    local_paper.os.environ.pop("LD_LIBRARY_PATH", None)
                else:
                    local_paper.os.environ["LD_LIBRARY_PATH"] = original_ld
                if original_marker is None:
                    local_paper.os.environ.pop("MATHLIBQR_LOCAL_NVRTC_REEXEC", None)
                else:
                    local_paper.os.environ["MATHLIBQR_LOCAL_NVRTC_REEXEC"] = original_marker

    def test_gpu_env_helper_can_target_gpu4_without_losing_gpu5_default(self) -> None:
        original_visible = local_paper.os.environ.get("CUDA_VISIBLE_DEVICES")
        original_index = local_paper.os.environ.get("MATHLIBQR_PHYSICAL_GPU_INDEX")
        try:
            local_paper._force_offline_gpu_env(4)
            self.assertEqual(local_paper.os.environ["CUDA_VISIBLE_DEVICES"], "4")
            self.assertEqual(local_paper.os.environ["MATHLIBQR_PHYSICAL_GPU_INDEX"], "4")
            payload = local_paper._gpu_status_payload(4, {"available": True, "index": 4})
            self.assertEqual(payload["gpu_device_used"], "physical_gpu_4_visible_as_cuda_0")
            self.assertIn("gpu4_status_before_load", payload)

            local_paper.os.environ.pop("MATHLIBQR_PHYSICAL_GPU_INDEX", None)
            local_paper._force_offline_gpu5_env()
            self.assertEqual(local_paper.os.environ["CUDA_VISIBLE_DEVICES"], "5")
        finally:
            if original_visible is None:
                local_paper.os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            else:
                local_paper.os.environ["CUDA_VISIBLE_DEVICES"] = original_visible
            if original_index is None:
                local_paper.os.environ.pop("MATHLIBQR_PHYSICAL_GPU_INDEX", None)
            else:
                local_paper.os.environ["MATHLIBQR_PHYSICAL_GPU_INDEX"] = original_index

    def test_bootstrap_ci_generation_on_tiny_fixture(self) -> None:
        local_records = [
            local_paper.build_per_query_record(_source("q1"), [{"name": "A", "source": "local_cuvs"}], mode="L"),
            local_paper.build_per_query_record(_source("q2"), [{"name": "B", "source": "local_cuvs"}], mode="L"),
        ]
        graph_records = [
            local_paper.build_per_query_record(_source("q1"), [{"name": "B", "source": "graph_only"}], mode="LG"),
            local_paper.build_per_query_record(_source("q2"), [{"name": "B", "source": "local_cuvs"}], mode="LG"),
        ]

        ci = local_paper.build_bootstrap_ci(
            local_records=local_records,
            graph_records=graph_records,
            resamples=200,
            random_seed=17,
        )

        self.assertEqual(ci["status"], "PASSED")
        self.assertEqual(ci["comparison"], "LG_minus_L")
        self.assertEqual(ci["metrics"]["recall@10"]["mean_delta"], 0.5)
        self.assertEqual(ci["metrics"]["recall@10"]["wins"], 1)
        self.assertEqual(ci["metrics"]["recall@10"]["losses"], 0)
        self.assertEqual(ci["metrics"]["recall@10"]["ties"], 1)


if __name__ == "__main__":
    unittest.main()
