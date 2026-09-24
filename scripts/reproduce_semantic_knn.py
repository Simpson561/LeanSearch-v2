"""Reproduce semantic kNN graph artifacts for standard-mode graph augmentation.

This script is intentionally offline/local-model only. Heavy GPU work is split
into stages so the semantic kNN goal can stop after a named blocker or resume
without discarding completed batches.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pickle
import shutil
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Iterable

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np

from leansearchv2.corpus.build_cuvs import construct_lean_representation
from leansearchv2.eval.search_metrics import ndcg_at_k, recall_at_k
from leansearchv2.graph.artifact import GraphArtifact, declaration_name, load_graph_artifact
from leansearchv2.graph.augment import CandidateScore, augment_candidates
from leansearchv2.graph.config import GraphConfig
from leansearchv2.graph.semantic import build_mixed_graph_artifact, build_semantic_knn_artifact


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_JSONL = REPO_ROOT / "data/jsonl/mathlib-v4.28.0-rc1/lsv2-mathlib-v4.28.0-rc1.jsonl"
DEFAULT_SEMANTIC_DIR = REPO_ROOT / "artifacts/semantic_knn"
DEFAULT_EMBED_DIR = DEFAULT_SEMANTIC_DIR / "qwen3_embedding_8b"
DEFAULT_MODEL = Path("/data2/yihan/models/Qwen3-Embedding-8B")
DEFAULT_RERANKER_MODEL = Path("/data2/yihan/models/Qwen3-Reranker-8B")
DEFAULT_DEP_GRAPH = REPO_ROOT / "artifacts/graph_standard_real/jixia_merged_graph_dep_only"
DEFAULT_FAIR810_BASELINE = REPO_ROOT / "artifacts/public_endpoint_graph_eval_fair810_jixia_graph/baseline_per_query.jsonl"
DEFAULT_SEMANTIC_EVAL_DIR = REPO_ROOT / "artifacts/public_endpoint_graph_eval_fair810_semantic_knn_ablation"
DEFAULT_RERANK_EVAL_DIR = REPO_ROOT / "artifacts/public_endpoint_graph_eval_fair810_semantic_knn_gpu5_rerank"
EXPECTED_STANDARD_NODES = 310_579
TEMPLATE_VERSION = "leansearchv2_construct_lean_representation_v1"
RERANK_TEMPLATE_VERSION = "leansearchv2_pipeline_qwen3_reranker_prompt_v1"
RERANK_PREFIX = (
    "<|im_start|>system\n"
    "Judge whether the Document meets the requirements based on the Query and the Instruct provided. "
    'Note that the answer can only be "yes" or "no".<|im_end|>\n'
    "<|im_start|>user\n"
)
RERANK_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
RERANK_INSTRUCTION = (
    "Retrieve the informal + formal representation of items in Mathlib4 "
    "that is mathematically relevant to the query. If the query ask for "
    "theorem or lemma, you shall try to find the entry that starts with "
    "theorem. If the query ask for a definition, you shall try to find "
    "the entry that starts with either definition or instance."
)


def _iter_jsonl(path: Path, limit: int | None = None) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if limit is not None and i >= limit:
                break
            line = line.strip()
            if line:
                yield json.loads(line)


def _write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def _record_kind(record: dict[str, Any]) -> str:
    return str(record.get("kind") or "")


def _theorem_value_excluded(record: dict[str, Any], text: str) -> bool:
    if _record_kind(record) != "theorem":
        return True
    value = record.get("value")
    return not value or str(value) not in text


def _force_offline_gpu5_env() -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = "5"


def _gpu5_status() -> dict[str, Any]:
    import subprocess

    proc = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=index,name,memory.used,memory.total,utilization.gpu",
            "--format=csv,noheader,nounits",
            "-i",
            "5",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if proc.returncode != 0:
        return {"available": False, "error": proc.stderr.strip(), "returncode": proc.returncode}
    parts = [part.strip() for part in proc.stdout.strip().split(",")]
    return {
        "available": True,
        "index": int(parts[0]),
        "name": parts[1],
        "memory_used_mib": int(parts[2]),
        "memory_total_mib": int(parts[3]),
        "utilization_gpu_percent": int(parts[4]),
    }


def _gpu5_is_empty(status: dict[str, Any], *, max_used_mib: int, max_utilization: int) -> bool:
    return bool(
        status.get("available")
        and int(status.get("memory_used_mib", 10**9)) <= max_used_mib
        and int(status.get("utilization_gpu_percent", 100)) <= max_utilization
    )


def _reset_peak_memory_stats_nonfatal(torch_module: Any, device: int) -> str | None:
    try:
        torch_module.cuda.reset_peak_memory_stats(device)
        return None
    except Exception as exc:
        return repr(exc)


def build_passages(args: argparse.Namespace) -> int:
    jsonl_path = Path(args.jsonl)
    output_dir = Path(args.output_dir)
    passages_path = output_dir / "passages.jsonl"
    names_path = output_dir / "passage_names.jsonl"
    manifest_path = output_dir / "passages_manifest.json"

    records = list(_iter_jsonl(jsonl_path, limit=args.limit))
    if args.limit is None and len(records) != EXPECTED_STANDARD_NODES:
        raise SystemExit(f"Expected {EXPECTED_STANDARD_NODES} rows, found {len(records)} in {jsonl_path}")

    distinct_names: set[str] = set()
    theorem_values_excluded = True

    def passage_rows() -> Iterable[dict[str, Any]]:
        nonlocal theorem_values_excluded
        for i, record in enumerate(records):
            name = declaration_name(record, i)
            distinct_names.add(name)
            text = construct_lean_representation(record)
            theorem_values_excluded = theorem_values_excluded and _theorem_value_excluded(record, text)
            yield {"index": i, "name": name, "text": text}

    row_count = _write_jsonl(passages_path, passage_rows())
    _write_jsonl(
        names_path,
        ({"index": i, "name": declaration_name(record, i)} for i, record in enumerate(records)),
    )
    manifest = {
        "corpus_jsonl_path": str(jsonl_path),
        "row_count": row_count,
        "distinct_declaration_names": len(distinct_names),
        "passage_template_version": TEMPLATE_VERSION,
        "field_inclusion_policy": {
            "uses_helper": "leansearchv2.corpus.build_cuvs.construct_lean_representation",
            "includes_declaration_name": True,
            "includes_kind": True,
            "includes_type_or_signature": True,
            "includes_informal_name": True,
            "includes_informal_description": True,
            "definition_and_instance_values_included": True,
            "theorem_values_excluded": theorem_values_excluded,
        },
        "passages_jsonl_path": str(passages_path),
        "passage_text_file_sha256": _sha256_file(passages_path),
        "names_jsonl_path": str(names_path),
        "created_at_unix": time.time(),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True))
    print(manifest_path)
    return 0


def model_smoke(args: argparse.Namespace) -> int:
    model_path = Path(args.model_path)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not model_path.exists():
        output_path.write_text(json.dumps({"status": "SKIPPED_SEMANTIC_KNN_LOCAL_MODEL_NOT_FOUND", "model_path": str(model_path)}, indent=2))
        return 2

    _force_offline_gpu5_env()
    start = time.time()
    result: dict[str, Any] = {
        "model_path": str(model_path),
        "HF_HUB_OFFLINE": os.environ.get("HF_HUB_OFFLINE"),
        "TRANSFORMERS_OFFLINE": os.environ.get("TRANSFORMERS_OFFLINE"),
        "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    gpu_status = _gpu5_status()
    result["gpu5_status_before_load"] = gpu_status
    if not _gpu5_is_empty(gpu_status, max_used_mib=args.max_gpu_used_mib, max_utilization=args.max_gpu_utilization):
        result.update({"status": "WAITING_SEMANTIC_KNN_GPU5_NOT_EMPTY"})
        output_path.write_text(json.dumps(result, indent=2, sort_keys=True))
        return 3

    try:
        import torch
        from sentence_transformers import SentenceTransformer

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available")
        if hasattr(torch.cuda, "set_device"):
            torch.cuda.set_device(0)
        if hasattr(torch.cuda, "get_device_name"):
            result["cuda_device_name"] = torch.cuda.get_device_name(0)
        peak_memory_reset_error = _reset_peak_memory_stats_nonfatal(torch, 0)
        if peak_memory_reset_error is not None:
            result["peak_memory_reset_error"] = peak_memory_reset_error
        model = SentenceTransformer(str(model_path), device="cuda:0", local_files_only=True)
        texts = ["additive identity in a monoid", "finite sum over a singleton"]
        embeddings = model.encode(texts, convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)
        finite = bool(np.isfinite(embeddings).all())
        result.update(
            {
                "status": "PASSED",
                "shape": list(embeddings.shape),
                "dtype": str(embeddings.dtype),
                "finite_values": finite,
                "elapsed_s": time.time() - start,
                "max_gpu_memory_bytes": int(torch.cuda.max_memory_allocated(0)) if hasattr(torch.cuda, "max_memory_allocated") else None,
                "torch_version": torch.__version__,
            }
        )
        output_path.write_text(json.dumps(result, indent=2, sort_keys=True))
        return 0 if finite else 1
    except Exception as exc:
        status = "SKIPPED_SEMANTIC_KNN_GPU5_OOM" if exc.__class__.__name__ == "OutOfMemoryError" else "SKIPPED_SEMANTIC_KNN_MODEL_LOAD_ERROR"
        result.update({"status": status, "error": repr(exc), "traceback": traceback.format_exc()})
    output_path.write_text(json.dumps(result, indent=2, sort_keys=True))
    return 1


def _format_reranker_pair(query: str, doc: str) -> str:
    return f"<Instruct>: {RERANK_INSTRUCTION}\n<Query>: {query}\n<Document>: {doc}"


def reranker_smoke(args: argparse.Namespace) -> int:
    model_path = Path(args.model_path)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not model_path.exists():
        output_path.write_text(
            json.dumps(
                {
                    "status": "SKIPPED_SEMANTIC_KNN_RERANK_LOCAL_MODEL_NOT_FOUND",
                    "model_path": str(model_path),
                },
                indent=2,
                sort_keys=True,
            )
        )
        return 2

    _force_offline_gpu5_env()
    result: dict[str, Any] = {
        "model_path": str(model_path),
        "HF_HUB_OFFLINE": os.environ.get("HF_HUB_OFFLINE"),
        "TRANSFORMERS_OFFLINE": os.environ.get("TRANSFORMERS_OFFLINE"),
        "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    gpu_status = _gpu5_status()
    result["gpu5_status_before_load"] = gpu_status
    if not _gpu5_is_empty(gpu_status, max_used_mib=args.max_gpu_used_mib, max_utilization=args.max_gpu_utilization):
        result.update({"status": "WAITING_SEMANTIC_KNN_RERANK_GPU5_NOT_EMPTY"})
        output_path.write_text(json.dumps(result, indent=2, sort_keys=True))
        return 0

    start = time.time()
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is not available")
        peak_memory_reset_error = _reset_peak_memory_stats_nonfatal(torch, 0)
        if peak_memory_reset_error is not None:
            result["peak_memory_reset_error"] = peak_memory_reset_error
        tokenizer = AutoTokenizer.from_pretrained(str(model_path), padding_side="left", local_files_only=True)
        yes_id = tokenizer.convert_tokens_to_ids("yes")
        no_id = tokenizer.convert_tokens_to_ids("no")
        model = AutoModelForCausalLM.from_pretrained(
            str(model_path),
            torch_dtype=torch.float16,
            local_files_only=True,
        ).to("cuda:0").eval()
        pairs = [
            _format_reranker_pair("additive identity in a monoid", "theorem one_mul : 1 * a = a"),
            _format_reranker_pair("finite sum over a singleton", "theorem Finset.sum_singleton : ..."),
        ]
        inputs = tokenizer(pairs, padding=True, truncation=True, return_tensors="pt", max_length=2048).to("cuda:0")
        with torch.no_grad():
            logits = model(**inputs).logits[:, -1, :]
            yes = logits[:, yes_id]
            no = logits[:, no_id]
            scores = torch.nn.functional.softmax(torch.stack([no, yes], dim=1), dim=1)[:, 1]
        result.update(
            {
                "status": "PASSED",
                "scores": [float(score) for score in scores.detach().cpu().tolist()],
                "elapsed_s": time.time() - start,
                "max_gpu_memory_bytes": int(torch.cuda.max_memory_allocated(0)),
                "torch_version": torch.__version__,
                "yes_token_id": int(yes_id),
                "no_token_id": int(no_id),
            }
        )
        output_path.write_text(json.dumps(result, indent=2, sort_keys=True))
        return 0
    except Exception as exc:
        status = "SKIPPED_SEMANTIC_KNN_RERANK_GPU5_OOM" if exc.__class__.__name__ == "OutOfMemoryError" else "SKIPPED_SEMANTIC_KNN_RERANK_MODEL_LOAD_ERROR"
        result.update({"status": status, "error": repr(exc), "traceback": traceback.format_exc(), "elapsed_s": time.time() - start})
        output_path.write_text(json.dumps(result, indent=2, sort_keys=True))
        return 1


def _read_passages(path: Path, limit: int | None = None) -> tuple[list[str], list[str]]:
    names: list[str] = []
    texts: list[str] = []
    for row in _iter_jsonl(path, limit=limit):
        names.append(str(row["name"]))
        texts.append(str(row["text"]))
    return names, texts


def embed_passages(args: argparse.Namespace) -> int:
    _force_offline_gpu5_env()
    from sentence_transformers import SentenceTransformer
    import torch

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    gpu_status = _gpu5_status()
    if not _gpu5_is_empty(gpu_status, max_used_mib=args.max_gpu_used_mib, max_utilization=args.max_gpu_utilization):
        (output_dir / "manifest.json").write_text(json.dumps({"status": "WAITING_SEMANTIC_KNN_GPU5_NOT_EMPTY", "gpu5_status_before_load": gpu_status}, indent=2, sort_keys=True))
        return 3
    names, texts = _read_passages(Path(args.passages_jsonl), limit=args.limit)
    if not texts:
        raise SystemExit("No passages to embed")

    model_path = Path(args.model_path)
    model = SentenceTransformer(str(model_path), device="cuda:0", local_files_only=True)
    first = model.encode(texts[:1], convert_to_numpy=True, normalize_embeddings=True, show_progress_bar=False)
    dim = int(first.shape[1])
    mmap_path = output_dir / "embeddings.float16.memmap"
    progress_path = output_dir / "batch_progress.json"
    failed_path = output_dir / "failed_batches.jsonl"
    names_path = output_dir / "names.jsonl"
    manifest_path = output_dir / "manifest.json"
    expected_bytes = len(texts) * dim * np.dtype(np.float16).itemsize
    resumed_from_rows = 0
    if mmap_path.exists() and progress_path.exists() and mmap_path.stat().st_size == expected_bytes:
        try:
            progress = json.loads(progress_path.read_text())
            completed_rows = int(progress.get("completed_rows", 0))
            if 0 <= completed_rows <= len(texts):
                resumed_from_rows = completed_rows
        except Exception:
            resumed_from_rows = 0

    mode = "r+" if resumed_from_rows > 0 else "w+"
    embeddings = np.memmap(mmap_path, dtype=np.float16, mode=mode, shape=(len(texts), dim))
    if resumed_from_rows > 0:
        completed = resumed_from_rows
    else:
        embeddings[0:1] = first.astype(np.float16)
        completed = 1
        progress_path.write_text(json.dumps({"completed_rows": completed, "total_rows": len(texts)}, indent=2))

    failed: list[dict[str, Any]] = []
    t0 = time.time()
    peak_memory_reset_error = None
    peak_memory_reset_error = _reset_peak_memory_stats_nonfatal(torch, 0)
    for start in range(completed, len(texts), args.batch_size):
        end = min(len(texts), start + args.batch_size)
        try:
            batch = model.encode(
                texts[start:end],
                batch_size=args.batch_size,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            embeddings[start:end] = batch.astype(np.float16)
            completed = end
            progress_path.write_text(json.dumps({"completed_rows": completed, "total_rows": len(texts)}, indent=2))
        except Exception as exc:
            failed.append({"start": start, "end": end, "error": repr(exc)})
            break
    embeddings.flush()
    _write_jsonl(names_path, ({"index": i, "name": name} for i, name in enumerate(names)))
    if failed:
        _write_jsonl(failed_path, failed)
    else:
        failed_path.write_text("")
    manifest = {
        "status": "PASSED" if not failed and completed == len(texts) else "FAILED_BATCHES_PRESENT",
        "model_path": str(model_path),
        "embedding_dimension": dim,
        "dtype": "float16",
        "normalization_compute_dtype": "float32",
        "batch_size": args.batch_size,
        "total_rows_embedded": completed,
        "requested_rows": len(texts),
        "elapsed_s": time.time() - t0,
        "resumed_from_rows": resumed_from_rows,
        "gpu_device": "physical_gpu_5_visible_as_cuda_0",
        "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "max_gpu_memory_bytes": int(torch.cuda.max_memory_allocated(0)),
        "embeddings_path": str(mmap_path),
        "names_jsonl_path": str(names_path),
        "failed_batches_jsonl_path": str(failed_path),
        "package_versions": {
            "torch": torch.__version__,
        },
    }
    if peak_memory_reset_error is not None:
        manifest["peak_memory_reset_error"] = peak_memory_reset_error
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True))
    print(manifest_path)
    return 0 if manifest["status"] == "PASSED" else 1


def _load_names(path: Path) -> list[str]:
    return [str(row["name"]) for row in _iter_jsonl(path)]


def _normalize_float32(arr: np.ndarray) -> np.ndarray:
    out = np.asarray(arr, dtype=np.float32)
    denom = np.linalg.norm(out, axis=1, keepdims=True)
    denom[denom == 0] = 1.0
    return out / denom


def _nvidia_library_dirs() -> list[Path]:
    site_root = Path(sys.prefix) / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages" / "nvidia"
    if not site_root.exists():
        return []
    dirs = []
    for path in sorted(site_root.glob("*/lib")):
        if path.is_dir() and any(path.glob("lib*.so*")):
            dirs.append(path)
    return dirs


def _maybe_reexec_with_nvidia_library_path() -> bool:
    if os.environ.get("SEMANTIC_KNN_NVRTC_REEXEC") == "1":
        return False
    lib_dirs = [str(path) for path in _nvidia_library_dirs()]
    if not lib_dirs:
        return False
    current = [part for part in os.environ.get("LD_LIBRARY_PATH", "").split(os.pathsep) if part]
    missing = [path for path in lib_dirs if path not in current]
    if not missing:
        return False
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = os.pathsep.join(missing + current)
    env["SEMANTIC_KNN_NVRTC_REEXEC"] = "1"
    os.execvpe(sys.executable, [sys.executable, *sys.argv], env)
    return True


def build_knn(args: argparse.Namespace) -> int:
    _maybe_reexec_with_nvidia_library_path()
    import cupy as cp
    from cuvs.neighbors import cagra

    manifest = _load_json(Path(args.embedding_manifest))
    names = _load_names(Path(manifest["names_jsonl_path"]))
    rows = int(manifest["total_rows_embedded"])
    dim = int(manifest["embedding_dimension"])
    if rows != len(names):
        raise SystemExit(f"Embedding rows {rows} do not match names {len(names)}")
    embeddings = np.memmap(manifest["embeddings_path"], dtype=np.float16, mode="r", shape=(rows, dim))
    vectors = _normalize_float32(np.asarray(embeddings, dtype=np.float32))
    vectors_gpu = cp.asarray(vectors)
    params = cagra.IndexParams(metric="inner_product", intermediate_graph_degree=128, graph_degree=64, build_algo="ivf_pq")
    index = cagra.build(params, vectors_gpu)
    search_params = cagra.SearchParams(itopk_size=1024, search_width=4, max_iterations=64)
    raw_k = max(args.raw_top_k + 1, args.k + 1)
    neighbors: dict[str, list[tuple[str, float]]] = {name: [] for name in names}
    for start in range(0, rows, args.query_batch_size):
        end = min(rows, start + args.query_batch_size)
        distances, indices = cagra.search(search_params, index, cp.asarray(vectors[start:end]), raw_k)
        distances_np = cp.asnumpy(distances)
        indices_np = cp.asnumpy(indices)
        for local_row, source_name in enumerate(names[start:end]):
            row_neighbors: list[tuple[str, float]] = []
            for score, idx in zip(distances_np[local_row], indices_np[local_row]):
                idx = int(idx)
                if idx < 0 or idx >= len(names):
                    continue
                row_neighbors.append((names[idx], float(score)))
            neighbors[source_name] = row_neighbors
    records = list(_iter_jsonl(Path(args.records_jsonl)))
    if len(records) != rows:
        raise SystemExit(f"Record rows {len(records)} do not match embeddings {rows}")
    directed_dir = Path(args.directed_output_dir)
    mutual_dir = Path(args.mutual_output_dir)
    build_semantic_knn_artifact(
        records,
        neighbors,
        directed_dir,
        k=args.k,
        mutual=False,
        threshold=args.threshold,
        embedding_model_path=str(manifest["model_path"]),
        embedding_manifest_path=str(Path(args.embedding_manifest)),
    )
    build_semantic_knn_artifact(
        records,
        neighbors,
        mutual_dir,
        k=args.k,
        mutual=True,
        threshold=args.threshold,
        embedding_model_path=str(manifest["model_path"]),
        embedding_manifest_path=str(Path(args.embedding_manifest)),
    )
    print(directed_dir)
    print(mutual_dir)
    return 0


def mix_graphs(args: argparse.Namespace) -> int:
    base = load_graph_artifact(args.dep_graph)
    semantic = load_graph_artifact(args.semantic_graph)
    build_mixed_graph_artifact(
        base,
        semantic,
        args.output_dir,
        semantic_weight=args.semantic_weight,
        graph_artifact_type=args.graph_artifact_type,
    )
    print(args.output_dir)
    return 0


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _serializable_argparse_config(args: argparse.Namespace) -> dict[str, Any]:
    config = vars(args).copy()
    config.pop("func", None)
    return config


def _score_for_seed(item: dict[str, Any], rank: int) -> float:
    score = item.get("score")
    if isinstance(score, (int, float)) and score > 0:
        return float(score)
    distance = item.get("distance")
    if isinstance(distance, (int, float)) and distance >= 0:
        return 1.0 / (1.0 + float(distance))
    return 1.0 / rank


def _baseline_candidates(record: dict[str, Any], artifact: GraphArtifact) -> list[CandidateScore]:
    metadata = record.get("candidate_metadata") or []
    if not metadata:
        metadata = [{"name": name, "rank": rank} for rank, name in enumerate(record.get("retrieved") or [], 1)]
    candidates: list[CandidateScore] = []
    seen: set[int] = set()
    for rank, item in enumerate(metadata, 1):
        name = item.get("name")
        index = artifact.name_to_node.get(str(name)) if name is not None else None
        if index is None or index in seen:
            continue
        seen.add(index)
        candidates.append(
            CandidateScore(
                index=index,
                standard_score=_score_for_seed(item, rank),
                distance=float(item.get("distance") or rank),
            )
        )
    return candidates


def _metric_record(source: dict[str, Any], retrieved: list[str], mode: str, metadata: list[dict[str, Any]]) -> dict[str, Any]:
    gt = source["full_name"]
    return {
        "id": source["id"],
        "query": source.get("query", ""),
        "full_name": gt,
        "mode": mode,
        "difficulty": source.get("difficulty", ""),
        "kind": source.get("kind", ""),
        "query_type": source.get("query_type", ""),
        "retrieved": retrieved,
        "candidate_metadata": metadata,
        "ndcg": {str(k): ndcg_at_k(retrieved, gt, k) for k in [1, 5, 10, 50, 100]},
        "recall": {str(k): recall_at_k(retrieved, gt, k) for k in [1, 5, 10, 50, 100]},
    }


def _summarize_records(records: list[dict[str, Any]]) -> dict[str, float | int]:
    out: dict[str, float | int] = {"n": len(records)}
    if not records:
        return out
    for k in [1, 5, 10, 50, 100]:
        out[f"ndcg@{k}"] = sum(float(r["ndcg"][str(k)]) for r in records) / len(records)
        out[f"recall@{k}"] = sum(float(r["recall"][str(k)]) for r in records) / len(records)
    return out


def _rescue_loss_records(reference: list[dict[str, Any]], profile: list[dict[str, Any]], k: int) -> tuple[int, int]:
    ref_by_id = {record["id"]: record for record in reference}
    rescued = 0
    lost = 0
    for record in profile:
        ref = ref_by_id[record["id"]]
        gt = record["full_name"]
        ref_hit = recall_at_k(ref["retrieved"], gt, k) > 0
        profile_hit = recall_at_k(record["retrieved"], gt, k) > 0
        rescued += int((not ref_hit) and profile_hit)
        lost += int(ref_hit and not profile_hit)
    return rescued, lost


def _candidate_metadata(artifact: GraphArtifact, candidates: list[CandidateScore], limit: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for rank, candidate in enumerate(candidates[:limit], 1):
        rows.append(
            {
                "rank": rank,
                "name": artifact.node_names[candidate.index],
                "seed_source": candidate.seed_source,
                "standard_score": candidate.standard_score,
                "graph_score": candidate.graph_score,
                "combined_score": candidate.combined_score,
            }
        )
    return rows


def _combined_rerank_pool(
    *,
    endpoint_names: list[str],
    dep_names: list[str] | None = None,
    semantic_names: list[str] | None = None,
) -> list[dict[str, str]]:
    dep_set = set(dep_names or [])
    semantic_set = set(semantic_names or [])
    rows: list[dict[str, str]] = []
    seen: set[str] = set()

    def add(name: str, source: str) -> None:
        if name in seen:
            return
        rows.append({"name": name, "source": source})
        seen.add(name)

    for name in endpoint_names:
        add(name, "endpoint")
    for name in dep_names or []:
        source = "dep_semantic" if name in semantic_set else "dep_only"
        add(name, source)
    for name in semantic_names or []:
        source = "dep_semantic" if name in dep_set else "semantic_only"
        add(name, source)
    return rows


def _rank_rerank_pool(
    pool: list[dict[str, Any]],
    scores_by_name: dict[str, float],
    *,
    final_top_k: int,
    preserve_endpoint_top_k: int = 0,
) -> list[dict[str, Any]]:
    preserve_endpoint_top_k = max(0, preserve_endpoint_top_k)
    preserved: list[dict[str, Any]] = []
    preserved_names: set[str] = set()
    if preserve_endpoint_top_k:
        for item in pool:
            if item.get("source") != "endpoint":
                continue
            name = str(item["name"])
            preserved.append({**item, "reranker_score": float(scores_by_name.get(name, 0.0))})
            preserved_names.add(name)
            if len(preserved) >= preserve_endpoint_top_k:
                break

    ranked_rest: list[tuple[int, dict[str, Any]]] = []
    for position, item in enumerate(pool):
        name = str(item["name"])
        if name in preserved_names:
            continue
        ranked_rest.append((position, {**item, "reranker_score": float(scores_by_name.get(name, 0.0))}))
    ranked_rest.sort(key=lambda pair: (-float(pair[1]["reranker_score"]), pair[0]))
    return (preserved + [item for _, item in ranked_rest])[:final_top_k]


def _source_survival_counts(records: list[dict[str, Any]], *, ks: list[int]) -> dict[str, int]:
    out: dict[str, int] = {}
    for k in ks:
        dep_only = 0
        semantic_only = 0
        dep_semantic = 0
        for record in records:
            for item in (record.get("candidate_metadata") or [])[:k]:
                source = item.get("source")
                dep_only += int(source == "dep_only")
                semantic_only += int(source == "semantic_only")
                dep_semantic += int(source == "dep_semantic")
        out[f"dep_only_candidates@{k}"] = dep_only
        out[f"semantic_only_candidates@{k}"] = semantic_only
        out[f"dep_semantic_candidates@{k}"] = dep_semantic
        out[f"graph_only_candidates@{k}"] = dep_only + semantic_only + dep_semantic
    return out


def _text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _endpoint_names(record: dict[str, Any], limit: int) -> list[str]:
    metadata = record.get("candidate_metadata") or []
    if metadata:
        names = [str(item["name"]) for item in metadata if item.get("name") is not None]
    else:
        names = [str(name) for name in record.get("retrieved") or []]
    seen: set[str] = set()
    out: list[str] = []
    for name in names:
        if name in seen:
            continue
        out.append(name)
        seen.add(name)
        if len(out) >= limit:
            break
    return out


def _endpoint_metadata(record: dict[str, Any], names: list[str]) -> list[dict[str, Any]]:
    metadata_by_name = {
        str(item.get("name")): item for item in record.get("candidate_metadata") or [] if item.get("name") is not None
    }
    rows = []
    for rank, name in enumerate(names, 1):
        item = dict(metadata_by_name.get(name, {}))
        item.update({"rank": rank, "name": name, "source": "endpoint"})
        rows.append(item)
    return rows


def _read_passage_texts(path: Path) -> dict[str, str]:
    return {str(row["name"]): str(row["text"]) for row in _iter_jsonl(path)}


def _expand_graph_names(
    *,
    source: dict[str, Any],
    artifact: GraphArtifact,
    graph_expand_m: int,
    endpoint_actual_top_n: int,
) -> tuple[list[str], float, int]:
    cfg = GraphConfig(
        graph_augment=True,
        graph_expand_m=graph_expand_m,
        preserve_standard_top_k=0,
        initial_top_n=endpoint_actual_top_n,
    )
    seeds = _baseline_candidates(source, artifact)[:endpoint_actual_top_n]
    t0 = time.time()
    expanded = augment_candidates(
        seeds,
        artifact=artifact,
        config=cfg,
        final_top_k=endpoint_actual_top_n + graph_expand_m,
    )
    runtime = time.time() - t0
    return [artifact.node_names[candidate.index] for candidate in expanded], runtime, len(expanded)


def _reranker_cache_key(
    *,
    query_id: str,
    query: str,
    name: str,
    candidate_text: str,
    model_path: str,
    template_version: str,
) -> tuple[str, dict[str, Any]]:
    query_sha = _text_hash(query)
    candidate_sha = _text_hash(candidate_text)
    payload = {
        "query_id": query_id,
        "query_sha256": query_sha,
        "name": name,
        "candidate_text_sha256": candidate_sha,
        "model_path": model_path,
        "template_version": template_version,
    }
    key = _text_hash(json.dumps(payload, sort_keys=True))
    return key, payload


def _load_reranker_cache(path: Path) -> dict[str, float]:
    cache: dict[str, float] = {}
    for row in _read_jsonl(path):
        key = row.get("key")
        score = row.get("score")
        if isinstance(key, str) and isinstance(score, (int, float)):
            cache[key] = float(score)
    return cache


def _tokenize_reranker_pairs(tokenizer: Any, pairs: list[str], *, device: str, max_model_len: int) -> Any:
    prefix_tokens = tokenizer.encode(RERANK_PREFIX, add_special_tokens=False)
    suffix_tokens = tokenizer.encode(RERANK_SUFFIX, add_special_tokens=False)
    body_max_len = max(1, max_model_len - len(prefix_tokens) - len(suffix_tokens))
    inputs = tokenizer(
        pairs,
        padding=False,
        truncation="longest_first",
        return_attention_mask=False,
        add_special_tokens=False,
        max_length=body_max_len,
    )
    for i, token_ids in enumerate(inputs["input_ids"]):
        inputs["input_ids"][i] = prefix_tokens + token_ids + suffix_tokens
    inputs = tokenizer.pad(inputs, padding=True, return_tensors="pt", max_length=max_model_len)
    for key in inputs:
        inputs[key] = inputs[key].to(device)
    return inputs


def _score_reranker_pairs_with_cache(
    *,
    pairs: list[dict[str, Any]],
    cache: dict[str, float],
    cache_path: Path,
    tokenizer: Any,
    model: Any,
    yes_id: int,
    no_id: int,
    batch_size: int,
    max_model_len: int,
    device: str,
) -> tuple[dict[str, float], int, float]:
    start_time = time.time()
    missing = [pair for pair in pairs if pair["key"] not in cache]
    if missing:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with cache_path.open("a", encoding="utf-8") as f:
            for start in range(0, len(missing), batch_size):
                batch = missing[start : start + batch_size]
                inputs = _tokenize_reranker_pairs(
                    tokenizer,
                    [str(item["pair_text"]) for item in batch],
                    device=device,
                    max_model_len=max_model_len,
                )
                import torch

                with torch.no_grad():
                    logits = model(**inputs).logits[:, -1, :]
                    yes = logits[:, yes_id]
                    no = logits[:, no_id]
                    scores = torch.nn.functional.softmax(torch.stack([no, yes], dim=1), dim=1)[:, 1]
                score_values = [float(score) for score in scores.detach().cpu().tolist()]
                for item, score in zip(batch, score_values):
                    cache[item["key"]] = score
                    payload = dict(item["cache_payload"])
                    payload.update(
                        {
                            "key": item["key"],
                            "score": score,
                            "created_at_unix": time.time(),
                        }
                    )
                    f.write(json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n")
                f.flush()
    return {str(item["name"]): float(cache[item["key"]]) for item in pairs}, len(missing), time.time() - start_time


def _rerank_pair_rows(
    *,
    source: dict[str, Any],
    pool: list[dict[str, Any]],
    passage_texts: dict[str, str],
    model_path: str,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    query = str(source.get("query") or "")
    query_id = str(source.get("id") or "")
    rows: list[dict[str, Any]] = []
    missing_texts: list[dict[str, Any]] = []
    for item in pool:
        name = str(item["name"])
        candidate_text = passage_texts.get(name)
        if candidate_text is None:
            candidate_text = name
            missing_texts.append({"id": query_id, "name": name, "reason": "candidate_text_missing_from_passages"})
        key, payload = _reranker_cache_key(
            query_id=query_id,
            query=query,
            name=name,
            candidate_text=candidate_text,
            model_path=model_path,
            template_version=RERANK_TEMPLATE_VERSION,
        )
        rows.append(
            {
                "key": key,
                "cache_payload": payload,
                "name": name,
                "pair_text": _format_reranker_pair(query, candidate_text),
            }
        )
    return rows, missing_texts


def _reranked_record(
    *,
    source: dict[str, Any],
    ranked_pool: list[dict[str, Any]],
    mode: str,
) -> dict[str, Any]:
    retrieved = [str(item["name"]) for item in ranked_pool]
    metadata = []
    for rank, item in enumerate(ranked_pool, 1):
        metadata.append(
            {
                "rank": rank,
                "name": str(item["name"]),
                "source": str(item.get("source") or ""),
                "reranker_score": float(item.get("reranker_score", 0.0)),
            }
        )
    return _metric_record(source, retrieved, mode, metadata)


def _metric_deltas(left: dict[str, Any], right: dict[str, Any]) -> dict[str, float]:
    return {
        metric: float(left.get(metric, 0.0)) - float(right.get(metric, 0.0))
        for metric in ["ndcg@1", "ndcg@5", "ndcg@10", "recall@10", "recall@50", "recall@100"]
    }


def _profile_rerank_summary(
    records: list[dict[str, Any]],
    *,
    union_sizes: list[int],
    ppr_runtimes: list[float],
    rerank_runtimes: list[float],
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "summary": _summarize_records(records),
        "average_candidate_union_size": sum(union_sizes) / len(union_sizes) if union_sizes else 0.0,
        "p95_candidate_union_size": float(np.quantile(np.asarray(union_sizes), 0.95)) if union_sizes else 0.0,
        "average_ppr_runtime_s": sum(ppr_runtimes) / len(ppr_runtimes) if ppr_runtimes else 0.0,
        "p95_ppr_runtime_s": float(np.quantile(np.asarray(ppr_runtimes), 0.95)) if ppr_runtimes else 0.0,
        "average_rerank_runtime_per_query_s": sum(rerank_runtimes) / len(rerank_runtimes) if rerank_runtimes else 0.0,
        "p95_rerank_runtime_per_query_s": float(np.quantile(np.asarray(rerank_runtimes), 0.95)) if rerank_runtimes else 0.0,
    }
    payload.update(_source_survival_counts(records, ks=[10, 50, 100]))
    return payload


def _package_versions_after_rerank_imports() -> dict[str, str]:
    versions: dict[str, str] = {}
    try:
        import torch

        versions["torch"] = torch.__version__
    except Exception as exc:
        versions["torch_error"] = repr(exc)
    try:
        import transformers

        versions["transformers"] = transformers.__version__
    except Exception as exc:
        versions["transformers_error"] = repr(exc)
    try:
        import huggingface_hub

        versions["huggingface_hub"] = huggingface_hub.__version__
    except Exception as exc:
        versions["huggingface_hub_error"] = repr(exc)
    try:
        import sentence_transformers

        versions["sentence_transformers"] = sentence_transformers.__version__
    except Exception as exc:
        versions["sentence_transformers_error"] = repr(exc)
    return versions


def _artifact_memory_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    if path.is_file():
        return path.stat().st_size
    return sum(item.stat().st_size for item in path.rglob("*") if item.is_file())


def _edge_counts_for_report(artifact: GraphArtifact) -> dict[str, int]:
    counts = {"dep": 0, "rev_dep": 0, "same_module": 0, "semantic_knn": 0, "co_premise": 0}
    for key, value in (artifact.edge_stats.get("edge_counts") or {}).items():
        if key in counts:
            counts[key] = int(value)
    counts["text_inferred"] = int(artifact.edge_stats.get("text_inferred_edge_count", 0) or 0)
    return counts


def _evaluate_profile(
    *,
    name: str,
    artifact_path: Path,
    baseline_records: list[dict[str, Any]],
    output_dir: Path,
    graph_expand_m: int,
    preserve_top_k: int,
    final_top_k: int,
) -> dict[str, Any]:
    artifact = load_graph_artifact(artifact_path)
    cfg = GraphConfig(
        graph_augment=True,
        graph_expand_m=graph_expand_m,
        preserve_standard_top_k=preserve_top_k,
    )
    records: list[dict[str, Any]] = []
    runtimes: list[float] = []
    union_sizes: list[int] = []
    for source in baseline_records:
        seeds = _baseline_candidates(source, artifact)
        t0 = time.time()
        expanded = augment_candidates(
            seeds,
            artifact=artifact,
            config=cfg,
            final_top_k=max(final_top_k, graph_expand_m + len(seeds)),
        )
        runtimes.append(time.time() - t0)
        union_sizes.append(len(expanded))
        top = expanded[:final_top_k]
        retrieved = [artifact.node_names[c.index] for c in top]
        records.append(_metric_record(source, retrieved, name, _candidate_metadata(artifact, top, final_top_k)))

    profile_dir = output_dir / name
    profile_dir.mkdir(parents=True, exist_ok=True)
    _write_jsonl(profile_dir / "graph_per_query.jsonl", records)
    summary = _summarize_records(records)
    graph_only_50 = sum(
        1
        for record in records
        for item in (record.get("candidate_metadata") or [])[:50]
        if item.get("seed_source") == "graph_only"
    )
    graph_only_queries_50 = sum(
        1
        for record in records
        if any(item.get("seed_source") == "graph_only" for item in (record.get("candidate_metadata") or [])[:50])
    )
    payload = {
        "status": "PASSED",
        "profile": name,
        "artifact_path": str(artifact_path),
        "summary": summary,
        "same_depth_recall@50": {"graph": summary.get("recall@50")},
        "expanded_depth_recall@100_from_endpoint_top50_seed": {"graph": summary.get("recall@100")},
        "graph_only_candidates@50": graph_only_50,
        "graph_only_queries@50": graph_only_queries_50,
        "average_ppr_runtime_s": sum(runtimes) / len(runtimes) if runtimes else 0.0,
        "p95_ppr_runtime_s": float(np.quantile(np.asarray(runtimes), 0.95)) if runtimes else 0.0,
        "average_candidate_union_size": sum(union_sizes) / len(union_sizes) if union_sizes else 0.0,
        "p95_candidate_union_size": float(np.quantile(np.asarray(union_sizes), 0.95)) if union_sizes else 0.0,
        "edge_counts_by_type": _edge_counts_for_report(artifact),
        "graph_artifact_memory_bytes": _artifact_memory_bytes(artifact_path),
    }
    (profile_dir / "summary.json").write_text(json.dumps(payload, indent=2, sort_keys=True))
    return payload


def eval_ablation(args: argparse.Namespace) -> int:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    baseline_records = _read_jsonl(Path(args.baseline_jsonl))
    if args.limit is not None:
        baseline_records = baseline_records[: args.limit]
    if not baseline_records:
        raise SystemExit(f"Missing or empty cached baseline JSONL: {args.baseline_jsonl}")
    baseline_summary = _summarize_records(baseline_records)
    profiles = {
        "dep_only": Path(args.dep_only_graph),
        "semantic_knn_directed_k16": Path(args.semantic_directed_graph),
        "semantic_knn_mutual_k16": Path(args.semantic_mutual_graph),
        "dep_only_semantic_directed_w001": Path(args.dep_semantic_directed_w001),
        "dep_only_semantic_directed_w005": Path(args.dep_semantic_directed_w005),
        "dep_only_semantic_mutual_w001": Path(args.dep_semantic_mutual_w001),
        "dep_only_semantic_mutual_w005": Path(args.dep_semantic_mutual_w005),
    }
    report_profiles: dict[str, Any] = {}
    per_query: dict[str, list[dict[str, Any]]] = {}
    for name, artifact_path in profiles.items():
        if not artifact_path.exists():
            report_profiles[name] = {"status": "SKIPPED_MISSING_GRAPH_ARTIFACT", "artifact_path": str(artifact_path)}
            continue
        payload = _evaluate_profile(
            name=name,
            artifact_path=artifact_path,
            baseline_records=baseline_records,
            output_dir=output_dir,
            graph_expand_m=args.graph_expand_m,
            preserve_top_k=args.preserve_top_k,
            final_top_k=args.final_top_k,
        )
        report_profiles[name] = payload
        per_query[name] = _read_jsonl(output_dir / name / "graph_per_query.jsonl")

    dep_records = per_query.get("dep_only")
    dep_summary = report_profiles.get("dep_only", {}).get("summary") if isinstance(report_profiles.get("dep_only"), dict) else None
    for name, payload in report_profiles.items():
        if payload.get("status") != "PASSED" or name == "dep_only" or not dep_records:
            continue
        profile_records = per_query[name]
        for k in [50]:
            rescued, lost = _rescue_loss_records(dep_records, profile_records, k)
            payload[f"rescued@{k}_vs_dep_only"] = rescued
            payload[f"lost@{k}_vs_dep_only"] = lost
            payload[f"rescue_loss_ratio@{k}_vs_dep_only"] = None if lost == 0 else rescued / lost
        if dep_summary:
            payload["deltas_vs_dep_only"] = {
                metric: float(payload["summary"].get(metric, 0.0)) - float(dep_summary.get(metric, 0.0))
                for metric in ["ndcg@1", "ndcg@5", "ndcg@10", "recall@10", "recall@50", "recall@100"]
            }

    summary = {
        "evaluation_mode": "semantic_knn_ablation_top10_preserved_cap_aware",
        "endpoint_requested_num_results": 100,
        "endpoint_actual_results_per_query": 50,
        "endpoint_has_true_top100": False,
        "ppr_actual_seed_count": 50,
        "preserve_top_k": args.preserve_top_k,
        "graph_expand_m": args.graph_expand_m,
        "final_top_k": args.final_top_k,
        "baseline_available_summary": baseline_summary,
        "profiles": report_profiles,
        "decision_note": "Compare semantic profiles against dep_only; Recall@100 is graph-expanded depth from endpoint-top50 seeds.",
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
    config = _serializable_argparse_config(args)
    (output_dir / "config.json").write_text(json.dumps(config, indent=2, sort_keys=True))
    print(output_dir / "summary.json")
    return 0


def eval_rerank(args: argparse.Namespace) -> int:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    baseline_path = Path(args.baseline_jsonl)
    baseline_records = _read_jsonl(baseline_path)
    if args.limit is not None:
        baseline_records = baseline_records[: args.limit]
    if not baseline_records:
        raise SystemExit(f"Missing or empty cached baseline JSONL: {baseline_path}")
    if args.limit is None and len(baseline_records) < 810:
        summary = {
            "status": "FAIR810_PUBLIC_ENDPOINT_CACHE_INCOMPLETE",
            "baseline_jsonl": str(baseline_path),
            "cached_rows": len(baseline_records),
            "expected_rows": 810,
        }
        (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
        return 2

    model_path = Path(args.reranker_model_path)
    if not model_path.exists():
        summary = {
            "status": "SKIPPED_SEMANTIC_KNN_RERANK_LOCAL_MODEL_NOT_FOUND",
            "model_path": str(model_path),
        }
        (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
        return 2

    _force_offline_gpu5_env()
    gpu_status = _gpu5_status()
    if not _gpu5_is_empty(gpu_status, max_used_mib=args.max_gpu_used_mib, max_utilization=args.max_gpu_utilization):
        summary = {
            "status": "WAITING_SEMANTIC_KNN_RERANK_GPU5_NOT_EMPTY",
            "gpu5_status_before_load": gpu_status,
        }
        (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
        return 3

    dep_artifact = load_graph_artifact(args.dep_graph)
    semantic_artifact = load_graph_artifact(args.semantic_graph)
    passage_texts = _read_passage_texts(Path(args.passages_jsonl))
    cache_path = output_dir / "reranker_scores_cache.jsonl"
    cache = _load_reranker_cache(cache_path)
    failed_queries: list[dict[str, Any]] = []

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.cuda.set_device(0)
    peak_memory_reset_error = _reset_peak_memory_stats_nonfatal(torch, 0)
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), padding_side="left", local_files_only=True)
    if tokenizer.pad_token_id is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token
    yes_id = tokenizer.convert_tokens_to_ids("yes")
    no_id = tokenizer.convert_tokens_to_ids("no")
    model = AutoModelForCausalLM.from_pretrained(
        str(model_path),
        torch_dtype=torch.float16,
        local_files_only=True,
    ).to("cuda:0").eval()

    public_records: list[dict[str, Any]] = []
    profile_records: dict[str, list[dict[str, Any]]] = {
        "local_rerank_endpoint_top50": [],
        "local_rerank_dep_only": [],
        "local_rerank_semantic_only": [],
        "local_rerank_dep_semantic": [],
    }
    union_sizes: dict[str, list[int]] = {name: [] for name in profile_records}
    ppr_runtimes: dict[str, list[float]] = {name: [] for name in profile_records}
    rerank_runtimes: dict[str, list[float]] = {name: [] for name in profile_records}
    cache_misses = 0

    for query_index, source in enumerate(baseline_records, 1):
        try:
            endpoint = _endpoint_names(source, args.endpoint_actual_top_n)
            public_records.append(
                _metric_record(
                    source,
                    endpoint,
                    "public_order_baseline",
                    _endpoint_metadata(source, endpoint),
                )
            )

            dep_names, dep_runtime, dep_union_size = _expand_graph_names(
                source=source,
                artifact=dep_artifact,
                graph_expand_m=args.graph_expand_m,
                endpoint_actual_top_n=args.endpoint_actual_top_n,
            )
            semantic_names, semantic_runtime, semantic_union_size = _expand_graph_names(
                source=source,
                artifact=semantic_artifact,
                graph_expand_m=args.graph_expand_m,
                endpoint_actual_top_n=args.endpoint_actual_top_n,
            )

            pools = {
                "local_rerank_endpoint_top50": _combined_rerank_pool(endpoint_names=endpoint),
                "local_rerank_dep_only": _combined_rerank_pool(endpoint_names=endpoint, dep_names=dep_names),
                "local_rerank_semantic_only": _combined_rerank_pool(endpoint_names=endpoint, semantic_names=semantic_names),
                "local_rerank_dep_semantic": _combined_rerank_pool(
                    endpoint_names=endpoint,
                    dep_names=dep_names,
                    semantic_names=semantic_names,
                ),
            }
            pair_rows, missing_texts = _rerank_pair_rows(
                source=source,
                pool=pools["local_rerank_dep_semantic"],
                passage_texts=passage_texts,
                model_path=str(model_path),
            )
            if missing_texts:
                failed_queries.extend(missing_texts)
            scores_by_name, missed, rerank_runtime = _score_reranker_pairs_with_cache(
                pairs=pair_rows,
                cache=cache,
                cache_path=cache_path,
                tokenizer=tokenizer,
                model=model,
                yes_id=yes_id,
                no_id=no_id,
                batch_size=args.rerank_batch_size,
                max_model_len=args.max_model_len,
                device="cuda:0",
            )
            cache_misses += missed

            profile_timing = {
                "local_rerank_endpoint_top50": (0.0, len(pools["local_rerank_endpoint_top50"])),
                "local_rerank_dep_only": (dep_runtime, dep_union_size),
                "local_rerank_semantic_only": (semantic_runtime, semantic_union_size),
                "local_rerank_dep_semantic": (dep_runtime + semantic_runtime, len(pools["local_rerank_dep_semantic"])),
            }
            for profile_name, pool in pools.items():
                ranked = _rank_rerank_pool(
                    pool,
                    scores_by_name,
                    final_top_k=args.final_top_k,
                    preserve_endpoint_top_k=args.preserve_endpoint_top_k,
                )
                profile_records[profile_name].append(
                    _reranked_record(source=source, ranked_pool=ranked, mode=profile_name)
                )
                ppr_runtime, union_size = profile_timing[profile_name]
                union_sizes[profile_name].append(union_size)
                ppr_runtimes[profile_name].append(ppr_runtime)
                rerank_runtimes[profile_name].append(rerank_runtime)
        except Exception as exc:
            failed_queries.append(
                {
                    "id": source.get("id"),
                    "query_index": query_index,
                    "status": "FAILED_QUERY",
                    "error": repr(exc),
                    "traceback": traceback.format_exc(),
                }
            )

    _write_jsonl(output_dir / "public_order_baseline_per_query.jsonl", public_records)
    for profile_name, records in profile_records.items():
        _write_jsonl(output_dir / f"{profile_name}_per_query.jsonl", records)
    _write_jsonl(output_dir / "failed_queries.jsonl", failed_queries)

    public_summary = _summarize_records(public_records)
    profiles = {
        name: _profile_rerank_summary(
            records,
            union_sizes=union_sizes[name],
            ppr_runtimes=ppr_runtimes[name],
            rerank_runtimes=rerank_runtimes[name],
        )
        for name, records in profile_records.items()
    }
    b_summary = profiles["local_rerank_endpoint_top50"]["summary"]
    c_summary = profiles["local_rerank_dep_only"]["summary"]
    d_summary = profiles["local_rerank_semantic_only"]["summary"]
    e_summary = profiles["local_rerank_dep_semantic"]["summary"]
    deltas = {
        "B_minus_A": _metric_deltas(b_summary, public_summary),
        "C_minus_B": _metric_deltas(c_summary, b_summary),
        "D_minus_B": _metric_deltas(d_summary, b_summary),
        "E_minus_C": _metric_deltas(e_summary, c_summary),
        "E_minus_B": _metric_deltas(e_summary, b_summary),
        "E_minus_A": _metric_deltas(e_summary, public_summary),
    }
    rescued_c_vs_b: dict[str, Any] = {}
    rescued_e_vs_c: dict[str, Any] = {}
    for k in [10, 50, 100]:
        rescued, lost = _rescue_loss_records(
            profile_records["local_rerank_endpoint_top50"],
            profile_records["local_rerank_dep_only"],
            k,
        )
        rescued_c_vs_b[f"rescued@{k}"] = rescued
        rescued_c_vs_b[f"lost@{k}"] = lost
        if k == 50:
            rescued_c_vs_b["rescue_loss_ratio@50"] = None if lost == 0 else rescued / lost
        rescued, lost = _rescue_loss_records(
            profile_records["local_rerank_dep_only"],
            profile_records["local_rerank_dep_semantic"],
            k,
        )
        rescued_e_vs_c[f"rescued@{k}"] = rescued
        rescued_e_vs_c[f"lost@{k}"] = lost
        if k == 50:
            rescued_e_vs_c["rescue_loss_ratio@50"] = None if lost == 0 else rescued / lost

    profiles["local_rerank_dep_only"]["diagnostics_vs_local_rerank_endpoint_top50"] = rescued_c_vs_b
    profiles["local_rerank_dep_semantic"]["diagnostics_vs_local_rerank_dep_only"] = rescued_e_vs_c

    max_gpu_memory = int(torch.cuda.max_memory_allocated(0)) if hasattr(torch.cuda, "max_memory_allocated") else None
    status = "PASSED" if not any(row.get("status") == "FAILED_QUERY" for row in failed_queries) else "FAILED_QUERIES_PRESENT"
    summary = {
        "status": status,
        "evaluation_mode": "semantic_knn_local_rerank_candidate_union",
        "variant": args.variant_name,
        "baseline_jsonl": str(baseline_path),
        "n_queries": len(baseline_records),
        "endpoint_requested_num_results": 100,
        "endpoint_actual_top_n": args.endpoint_actual_top_n,
        "endpoint_has_true_top100": False,
        "final_top_k": args.final_top_k,
        "graph_expand_m": args.graph_expand_m,
        "preserve_endpoint_top_k": args.preserve_endpoint_top_k,
        "dep_graph_artifact": str(Path(args.dep_graph)),
        "semantic_graph_artifact": str(Path(args.semantic_graph)),
        "semantic_graph_choice_note": args.semantic_graph_choice_note,
        "reranker_model_path": str(model_path),
        "reranker_template_version": RERANK_TEMPLATE_VERSION,
        "reranker_max_model_len": args.max_model_len,
        "reranker_batch_size": args.rerank_batch_size,
        "gpu_device_used": "physical_gpu_5_visible_as_cuda_0",
        "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "gpu5_status_before_load": gpu_status,
        "max_gpu_memory_bytes": max_gpu_memory,
        "peak_memory_reset_error": peak_memory_reset_error,
        "package_versions_after_repair": _package_versions_after_rerank_imports(),
        "cache": {
            "path": str(cache_path),
            "entries_loaded_or_written": len(cache),
            "cache_misses_scored_this_run": cache_misses,
        },
        "public_order_baseline": {"summary": public_summary},
        "profiles": profiles,
        "deltas": deltas,
        "primary_semantic_knn_rerank_delta_E_minus_C": deltas["E_minus_C"],
        "decision_note": (
            "Primary semantic-kNN rerank claim is local_rerank_dep_semantic - "
            "local_rerank_dep_only; public-order comparisons mix reranker quality with graph expansion."
        ),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
    config = _serializable_argparse_config(args)
    (output_dir / "config.json").write_text(json.dumps(config, indent=2, sort_keys=True))
    cache_manifest = {
        "cache_path": str(cache_path),
        "entries": len(cache),
        "cache_misses_scored_this_run": cache_misses,
        "key_fields": [
            "query_id",
            "query_sha256",
            "name",
            "candidate_text_sha256",
            "model_path",
            "template_version",
        ],
        "reranker_model_path": str(model_path),
        "reranker_template_version": RERANK_TEMPLATE_VERSION,
    }
    (output_dir / "reranker_cache_manifest.json").write_text(json.dumps(cache_manifest, indent=2, sort_keys=True))
    smoke_path = Path(args.model_smoke_json)
    if smoke_path.exists():
        shutil.copyfile(smoke_path, output_dir / "model_smoke.json")
    print(output_dir / "summary.json")
    return 0 if status == "PASSED" else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Semantic kNN graph reproduction commands")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("build-passages")
    p.add_argument("--jsonl", default=str(DEFAULT_JSONL))
    p.add_argument("--output-dir", default=str(DEFAULT_SEMANTIC_DIR))
    p.add_argument("--limit", type=int, default=None)
    p.set_defaults(func=build_passages)

    p = sub.add_parser("model-smoke")
    p.add_argument("--model-path", default=str(DEFAULT_MODEL))
    p.add_argument("--output", default=str(DEFAULT_SEMANTIC_DIR / "model_smoke.json"))
    p.add_argument("--max-gpu-used-mib", type=int, default=1024)
    p.add_argument("--max-gpu-utilization", type=int, default=5)
    p.set_defaults(func=model_smoke)


    p = sub.add_parser("reranker-smoke")
    p.add_argument("--model-path", default=str(DEFAULT_RERANKER_MODEL))
    p.add_argument("--output", default=str(REPO_ROOT / "artifacts/semantic_knn_rerank/model_smoke.json"))
    p.add_argument("--max-gpu-used-mib", type=int, default=1024)
    p.add_argument("--max-gpu-utilization", type=int, default=5)
    p.set_defaults(func=reranker_smoke)

    p = sub.add_parser("embed")
    p.add_argument("--passages-jsonl", default=str(DEFAULT_SEMANTIC_DIR / "passages.jsonl"))
    p.add_argument("--model-path", default=str(DEFAULT_MODEL))
    p.add_argument("--output-dir", default=str(DEFAULT_EMBED_DIR))
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--max-gpu-used-mib", type=int, default=1024)
    p.add_argument("--max-gpu-utilization", type=int, default=5)
    p.set_defaults(func=embed_passages)

    p = sub.add_parser("build-knn")
    p.add_argument("--embedding-manifest", default=str(DEFAULT_EMBED_DIR / "manifest.json"))
    p.add_argument("--records-jsonl", default=str(DEFAULT_JSONL))
    p.add_argument("--directed-output-dir", default=str(REPO_ROOT / "artifacts/graph_standard_real/semantic_knn_directed_k16"))
    p.add_argument("--mutual-output-dir", default=str(REPO_ROOT / "artifacts/graph_standard_real/semantic_knn_mutual_k16"))
    p.add_argument("--raw-top-k", type=int, default=64)
    p.add_argument("--k", type=int, default=16)
    p.add_argument("--threshold", type=float, default=0.0)
    p.add_argument("--query-batch-size", type=int, default=4096)
    p.set_defaults(func=build_knn)


    p = sub.add_parser("eval-ablation")
    p.add_argument("--baseline-jsonl", default=str(DEFAULT_FAIR810_BASELINE))
    p.add_argument("--output-dir", default=str(DEFAULT_SEMANTIC_EVAL_DIR))
    p.add_argument("--dep-only-graph", default=str(DEFAULT_DEP_GRAPH))
    p.add_argument("--semantic-directed-graph", default=str(REPO_ROOT / "artifacts/graph_standard_real/semantic_knn_directed_k16"))
    p.add_argument("--semantic-mutual-graph", default=str(REPO_ROOT / "artifacts/graph_standard_real/semantic_knn_mutual_k16"))
    p.add_argument("--dep-semantic-directed-w001", default=str(REPO_ROOT / "artifacts/graph_standard_real/dep_only_semantic_directed_w001"))
    p.add_argument("--dep-semantic-directed-w005", default=str(REPO_ROOT / "artifacts/graph_standard_real/dep_only_semantic_directed_w005"))
    p.add_argument("--dep-semantic-mutual-w001", default=str(REPO_ROOT / "artifacts/graph_standard_real/dep_only_semantic_mutual_w001"))
    p.add_argument("--dep-semantic-mutual-w005", default=str(REPO_ROOT / "artifacts/graph_standard_real/dep_only_semantic_mutual_w005"))
    p.add_argument("--graph-expand-m", type=int, default=1000)
    p.add_argument("--preserve-top-k", type=int, default=10)
    p.add_argument("--final-top-k", type=int, default=100)
    p.add_argument("--limit", type=int, default=None)
    p.set_defaults(func=eval_ablation)

    p = sub.add_parser("eval-rerank")
    p.add_argument("--baseline-jsonl", default=str(DEFAULT_FAIR810_BASELINE))
    p.add_argument("--passages-jsonl", default=str(DEFAULT_SEMANTIC_DIR / "passages.jsonl"))
    p.add_argument("--output-dir", default=str(DEFAULT_RERANK_EVAL_DIR))
    p.add_argument("--dep-graph", default=str(DEFAULT_DEP_GRAPH))
    p.add_argument("--semantic-graph", default=str(REPO_ROOT / "artifacts/graph_standard_real/semantic_knn_mutual_k16"))
    p.add_argument(
        "--semantic-graph-choice-note",
        default=(
            "semantic_knn_mutual_k16 was the stronger semantic-only no-reranker profile; "
            "dep+semantic uses the union of dep-only and semantic-only graph expansions so E-C isolates added semantic candidates."
        ),
    )
    p.add_argument("--reranker-model-path", default=str(DEFAULT_RERANKER_MODEL))
    p.add_argument("--model-smoke-json", default=str(REPO_ROOT / "artifacts/semantic_knn_rerank/model_smoke.json"))
    p.add_argument("--endpoint-actual-top-n", type=int, default=50)
    p.add_argument("--graph-expand-m", type=int, default=200)
    p.add_argument("--final-top-k", type=int, default=100)
    p.add_argument("--preserve-endpoint-top-k", type=int, default=0)
    p.add_argument("--rerank-batch-size", type=int, default=4)
    p.add_argument("--max-model-len", type=int, default=2048)
    p.add_argument("--max-gpu-used-mib", type=int, default=1024)
    p.add_argument("--max-gpu-utilization", type=int, default=5)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--variant-name", default="open_rerank")
    p.set_defaults(func=eval_rerank)

    p = sub.add_parser("mix")
    p.add_argument("--dep-graph", default=str(DEFAULT_DEP_GRAPH))
    p.add_argument("--semantic-graph", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--semantic-weight", type=float, required=True)
    p.add_argument("--graph-artifact-type", default="MIXED_DEP_ONLY_SEMANTIC_KNN_GRAPH")
    p.set_defaults(func=mix_graphs)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
