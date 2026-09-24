from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path


SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "reproduce_semantic_knn.py"
SPEC = importlib.util.spec_from_file_location("reproduce_semantic_knn", SCRIPT_PATH)
assert SPEC is not None and SPEC.loader is not None
reproduce_semantic_knn = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(reproduce_semantic_knn)


class SemanticKnnScriptTests(unittest.TestCase):
    def test_reranker_smoke_reports_missing_local_model_without_gpu_use(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            output = root / "model_smoke.json"
            missing = root / "missing-reranker"

            code = reproduce_semantic_knn.main(
                [
                    "reranker-smoke",
                    "--model-path",
                    str(missing),
                    "--output",
                    str(output),
                ]
            )

            self.assertEqual(code, 2)
            payload = json.loads(output.read_text())
            self.assertEqual(payload["status"], "SKIPPED_SEMANTIC_KNN_RERANK_LOCAL_MODEL_NOT_FOUND")
            self.assertEqual(payload["model_path"], str(missing))


    def test_model_smoke_records_traceback_on_model_load_error(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            output = root / "model_smoke.json"
            model_dir = root / "local-model"
            model_dir.mkdir()

            original_gpu5_status = reproduce_semantic_knn._gpu5_status
            original_gpu5_is_empty = reproduce_semantic_knn._gpu5_is_empty
            original_torch = sys.modules.get("torch")
            original_sentence_transformers = sys.modules.get("sentence_transformers")

            fake_torch = types.SimpleNamespace(
                cuda=types.SimpleNamespace(
                    is_available=lambda: True,
                    reset_peak_memory_stats=lambda device: None,
                ),
                __version__="fake-torch",
            )

            class _FailingSentenceTransformer:
                def __init__(self, *args, **kwargs) -> None:
                    raise RuntimeError("boom")

            fake_sentence_transformers = types.SimpleNamespace(
                SentenceTransformer=_FailingSentenceTransformer
            )

            try:
                reproduce_semantic_knn._gpu5_status = lambda: {
                    "available": True,
                    "memory_used_mib": 1,
                    "utilization_gpu_percent": 0,
                }
                reproduce_semantic_knn._gpu5_is_empty = lambda *args, **kwargs: True
                sys.modules["torch"] = fake_torch
                sys.modules["sentence_transformers"] = fake_sentence_transformers

                code = reproduce_semantic_knn.main(
                    [
                        "model-smoke",
                        "--model-path",
                        str(model_dir),
                        "--output",
                        str(output),
                    ]
                )
            finally:
                reproduce_semantic_knn._gpu5_status = original_gpu5_status
                reproduce_semantic_knn._gpu5_is_empty = original_gpu5_is_empty
                if original_torch is None:
                    sys.modules.pop("torch", None)
                else:
                    sys.modules["torch"] = original_torch
                if original_sentence_transformers is None:
                    sys.modules.pop("sentence_transformers", None)
                else:
                    sys.modules["sentence_transformers"] = original_sentence_transformers

            self.assertEqual(code, 1)
            payload = json.loads(output.read_text())
            self.assertEqual(payload["status"], "SKIPPED_SEMANTIC_KNN_MODEL_LOAD_ERROR")
            self.assertIn("RuntimeError: boom", payload["traceback"])


    def test_model_smoke_treats_peak_memory_reset_failure_as_nonfatal(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            output = root / "model_smoke.json"
            model_dir = root / "local-model"
            model_dir.mkdir()

            original_gpu5_status = reproduce_semantic_knn._gpu5_status
            original_gpu5_is_empty = reproduce_semantic_knn._gpu5_is_empty
            original_torch = sys.modules.get("torch")
            original_sentence_transformers = sys.modules.get("sentence_transformers")

            class _FakeCuda:
                @staticmethod
                def is_available() -> bool:
                    return True

                @staticmethod
                def set_device(device: int) -> None:
                    return None

                @staticmethod
                def get_device_name(device: int) -> str:
                    return "fake-gpu"

                @staticmethod
                def reset_peak_memory_stats(device: int) -> None:
                    raise RuntimeError("invalid device")

                @staticmethod
                def max_memory_allocated(device: int) -> int:
                    return 123

            fake_torch = types.SimpleNamespace(cuda=_FakeCuda, __version__="fake-torch")

            class _PassingSentenceTransformer:
                def __init__(self, *args, **kwargs) -> None:
                    return None

                def encode(self, *args, **kwargs):
                    import numpy as np
                    return np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)

            fake_sentence_transformers = types.SimpleNamespace(
                SentenceTransformer=_PassingSentenceTransformer
            )

            try:
                reproduce_semantic_knn._gpu5_status = lambda: {
                    "available": True,
                    "memory_used_mib": 1,
                    "utilization_gpu_percent": 0,
                }
                reproduce_semantic_knn._gpu5_is_empty = lambda *args, **kwargs: True
                sys.modules["torch"] = fake_torch
                sys.modules["sentence_transformers"] = fake_sentence_transformers

                code = reproduce_semantic_knn.main(
                    [
                        "model-smoke",
                        "--model-path",
                        str(model_dir),
                        "--output",
                        str(output),
                    ]
                )
            finally:
                reproduce_semantic_knn._gpu5_status = original_gpu5_status
                reproduce_semantic_knn._gpu5_is_empty = original_gpu5_is_empty
                if original_torch is None:
                    sys.modules.pop("torch", None)
                else:
                    sys.modules["torch"] = original_torch
                if original_sentence_transformers is None:
                    sys.modules.pop("sentence_transformers", None)
                else:
                    sys.modules["sentence_transformers"] = original_sentence_transformers

            self.assertEqual(code, 0)
            payload = json.loads(output.read_text())
            self.assertEqual(payload["status"], "PASSED")
            self.assertIn("invalid device", payload["peak_memory_reset_error"])
            self.assertEqual(payload["shape"], [2, 2])


    def test_peak_memory_reset_helper_reports_nonfatal_error(self) -> None:
        class _FakeCuda:
            @staticmethod
            def reset_peak_memory_stats(device: int) -> None:
                raise RuntimeError("invalid device")

        fake_torch = types.SimpleNamespace(cuda=_FakeCuda)

        error = reproduce_semantic_knn._reset_peak_memory_stats_nonfatal(fake_torch, 0)

        self.assertIn("invalid device", error)


    def test_build_knn_reexec_adds_nvidia_library_path_once(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fake_prefix = root / "env"
            lib_dir = fake_prefix / "lib" / "python3.11" / "site-packages" / "nvidia" / "cuda_nvrtc" / "lib"
            lib_dir.mkdir(parents=True)
            (lib_dir / "libnvrtc.so.12").write_text("fake")

            original_execvpe = reproduce_semantic_knn.os.execvpe
            original_prefix = reproduce_semantic_knn.sys.prefix
            original_argv = reproduce_semantic_knn.sys.argv
            original_ld = reproduce_semantic_knn.os.environ.get("LD_LIBRARY_PATH")
            original_marker = reproduce_semantic_knn.os.environ.get("SEMANTIC_KNN_NVRTC_REEXEC")
            captured = {}

            def fake_execvpe(file, args, env):
                captured["file"] = file
                captured["args"] = args
                captured["env"] = env
                raise RuntimeError("reexec requested")

            try:
                reproduce_semantic_knn.os.execvpe = fake_execvpe
                reproduce_semantic_knn.sys.prefix = str(fake_prefix)
                reproduce_semantic_knn.sys.argv = ["reproduce_semantic_knn.py", "build-knn"]
                reproduce_semantic_knn.os.environ.pop("LD_LIBRARY_PATH", None)
                reproduce_semantic_knn.os.environ.pop("SEMANTIC_KNN_NVRTC_REEXEC", None)

                with self.assertRaisesRegex(RuntimeError, "reexec requested"):
                    reproduce_semantic_knn._maybe_reexec_with_nvidia_library_path()
            finally:
                reproduce_semantic_knn.os.execvpe = original_execvpe
                reproduce_semantic_knn.sys.prefix = original_prefix
                reproduce_semantic_knn.sys.argv = original_argv
                if original_ld is None:
                    reproduce_semantic_knn.os.environ.pop("LD_LIBRARY_PATH", None)
                else:
                    reproduce_semantic_knn.os.environ["LD_LIBRARY_PATH"] = original_ld
                if original_marker is None:
                    reproduce_semantic_knn.os.environ.pop("SEMANTIC_KNN_NVRTC_REEXEC", None)
                else:
                    reproduce_semantic_knn.os.environ["SEMANTIC_KNN_NVRTC_REEXEC"] = original_marker

            self.assertIn(str(lib_dir), captured["env"]["LD_LIBRARY_PATH"])
            self.assertEqual(captured["env"]["SEMANTIC_KNN_NVRTC_REEXEC"], "1")

            reproduce_semantic_knn.os.environ["SEMANTIC_KNN_NVRTC_REEXEC"] = "1"
            self.assertFalse(reproduce_semantic_knn._maybe_reexec_with_nvidia_library_path())


    def test_embed_resumes_existing_memmap_from_progress(self) -> None:
        import numpy as np

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            passages = root / "passages.jsonl"
            output_dir = root / "embeddings"
            output_dir.mkdir()
            rows = [
                {"name": f"decl{i}", "text": f"text {i}"}
                for i in range(5)
            ]
            passages.write_text("".join(json.dumps(row) + "\n" for row in rows))

            mmap_path = output_dir / "embeddings.float16.memmap"
            existing = np.memmap(mmap_path, dtype=np.float16, mode="w+", shape=(5, 2))
            existing[:] = np.asarray(
                [[10, 10], [11, 11], [12, 12], [0, 0], [0, 0]], dtype=np.float16
            )
            existing.flush()
            (output_dir / "batch_progress.json").write_text(
                json.dumps({"completed_rows": 3, "total_rows": 5})
            )

            original_gpu5_status = reproduce_semantic_knn._gpu5_status
            original_gpu5_is_empty = reproduce_semantic_knn._gpu5_is_empty
            original_torch = sys.modules.get("torch")
            original_sentence_transformers = sys.modules.get("sentence_transformers")
            encoded_inputs = []

            class _FakeCuda:
                @staticmethod
                def reset_peak_memory_stats(device: int) -> None:
                    return None

                @staticmethod
                def max_memory_allocated(device: int) -> int:
                    return 456

            fake_torch = types.SimpleNamespace(cuda=_FakeCuda, __version__="fake-torch")

            class _FakeSentenceTransformer:
                def __init__(self, *args, **kwargs) -> None:
                    return None

                def encode(self, texts, **kwargs):
                    batch = list(texts)
                    encoded_inputs.append(batch)
                    values = []
                    for text in batch:
                        idx = int(text.rsplit(" ", 1)[1])
                        values.append([idx, idx + 100])
                    return np.asarray(values, dtype=np.float32)

            fake_sentence_transformers = types.SimpleNamespace(
                SentenceTransformer=_FakeSentenceTransformer
            )

            try:
                reproduce_semantic_knn._gpu5_status = lambda: {
                    "available": True,
                    "memory_used_mib": 1,
                    "utilization_gpu_percent": 0,
                }
                reproduce_semantic_knn._gpu5_is_empty = lambda *args, **kwargs: True
                sys.modules["torch"] = fake_torch
                sys.modules["sentence_transformers"] = fake_sentence_transformers

                code = reproduce_semantic_knn.main(
                    [
                        "embed",
                        "--passages-jsonl",
                        str(passages),
                        "--model-path",
                        str(root / "model"),
                        "--output-dir",
                        str(output_dir),
                        "--batch-size",
                        "2",
                    ]
                )
            finally:
                reproduce_semantic_knn._gpu5_status = original_gpu5_status
                reproduce_semantic_knn._gpu5_is_empty = original_gpu5_is_empty
                if original_torch is None:
                    sys.modules.pop("torch", None)
                else:
                    sys.modules["torch"] = original_torch
                if original_sentence_transformers is None:
                    sys.modules.pop("sentence_transformers", None)
                else:
                    sys.modules["sentence_transformers"] = original_sentence_transformers

            self.assertEqual(code, 0)
            final = np.memmap(mmap_path, dtype=np.float16, mode="r", shape=(5, 2))
            np.testing.assert_array_equal(final[:3], np.asarray([[10, 10], [11, 11], [12, 12]], dtype=np.float16))
            np.testing.assert_array_equal(final[3:], np.asarray([[3, 103], [4, 104]], dtype=np.float16))
            self.assertEqual(encoded_inputs, [["text 0"], ["text 3", "text 4"]])
            manifest = json.loads((output_dir / "manifest.json").read_text())
            self.assertEqual(manifest["status"], "PASSED")
            self.assertEqual(manifest["resumed_from_rows"], 3)


    def test_eval_config_omits_argparse_callable_func(self) -> None:
        import argparse

        args = argparse.Namespace(
            command="eval-ablation",
            output_dir="out",
            limit=50,
            graph_expand_m=1000,
            func=lambda parsed: 0,
        )

        config = reproduce_semantic_knn._serializable_argparse_config(args)

        self.assertNotIn("func", config)
        json.dumps(config)


    def test_rerank_pool_deduplicates_and_labels_graph_sources(self) -> None:
        endpoint = ["EndpointA", "SharedEndpoint", "EndpointC"]
        dep = ["SharedEndpoint", "DepOnly", "SharedGraph"]
        semantic = ["EndpointC", "SharedGraph", "SemanticOnly"]

        pool = reproduce_semantic_knn._combined_rerank_pool(
            endpoint_names=endpoint,
            dep_names=dep,
            semantic_names=semantic,
        )

        self.assertEqual(
            [item["name"] for item in pool],
            ["EndpointA", "SharedEndpoint", "EndpointC", "DepOnly", "SharedGraph", "SemanticOnly"],
        )
        self.assertEqual(pool[0]["source"], "endpoint")
        self.assertEqual(pool[1]["source"], "endpoint")
        self.assertEqual(pool[2]["source"], "endpoint")
        self.assertEqual(pool[3]["source"], "dep_only")
        self.assertEqual(pool[4]["source"], "dep_semantic")
        self.assertEqual(pool[5]["source"], "semantic_only")


    def test_rerank_order_can_preserve_endpoint_prefix_then_sort_rest(self) -> None:
        pool = [
            {"name": "EndpointA", "source": "endpoint"},
            {"name": "EndpointB", "source": "endpoint"},
            {"name": "DepOnly", "source": "dep_only"},
            {"name": "SemanticOnly", "source": "semantic_only"},
        ]
        scores = {
            "EndpointA": 0.1,
            "EndpointB": 0.2,
            "DepOnly": 0.9,
            "SemanticOnly": 0.8,
        }

        open_ranked = reproduce_semantic_knn._rank_rerank_pool(
            pool,
            scores,
            final_top_k=4,
            preserve_endpoint_top_k=0,
        )
        guarded_ranked = reproduce_semantic_knn._rank_rerank_pool(
            pool,
            scores,
            final_top_k=4,
            preserve_endpoint_top_k=1,
        )

        self.assertEqual([item["name"] for item in open_ranked], ["DepOnly", "SemanticOnly", "EndpointB", "EndpointA"])
        self.assertEqual([item["name"] for item in guarded_ranked], ["EndpointA", "DepOnly", "SemanticOnly", "EndpointB"])


    def test_source_survival_counts_top_k_candidates(self) -> None:
        records = [
            {
                "candidate_metadata": [
                    {"name": "A", "source": "endpoint"},
                    {"name": "B", "source": "dep_only"},
                    {"name": "C", "source": "semantic_only"},
                    {"name": "D", "source": "dep_semantic"},
                ]
            },
            {
                "candidate_metadata": [
                    {"name": "E", "source": "semantic_only"},
                    {"name": "F", "source": "endpoint"},
                ]
            },
        ]

        counts = reproduce_semantic_knn._source_survival_counts(records, ks=[1, 3, 100])

        self.assertEqual(counts["graph_only_candidates@1"], 1)
        self.assertEqual(counts["dep_only_candidates@3"], 1)
        self.assertEqual(counts["semantic_only_candidates@3"], 2)
        self.assertEqual(counts["graph_only_candidates@100"], 4)


if __name__ == "__main__":
    unittest.main()
