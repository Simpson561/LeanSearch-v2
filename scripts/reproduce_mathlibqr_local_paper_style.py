"""Offline MathlibQR paper-style standard-mode and dep-graph evaluation.

The runner is deliberately server-free and endpoint-free. Heavy work is staged
so we can verify GPU/model/cuVS compatibility on tiny subsets before fair810.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import pickle
import random
import statistics
import subprocess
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


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BENCHMARK = REPO_ROOT / "benchmark/MathlibQR.json"
DEFAULT_SHARED = REPO_ROOT / "benchmark/MathlibQR_shared171.json"
DEFAULT_CUVS_DIR = REPO_ROOT / "data/cuvs/mathlib-v4.28.0-rc1"
DEFAULT_JSONL = REPO_ROOT / "data/jsonl/mathlib-v4.28.0-rc1/lsv2-mathlib-v4.28.0-rc1.jsonl"
DEFAULT_GRAPH = REPO_ROOT / "artifacts/graph_standard_real/jixia_merged_graph_dep_only"
DEFAULT_EMBEDDING_MODEL = Path("/data2/yihan/models/Qwen3-Embedding-8B")
DEFAULT_RERANKER_MODEL = Path("/data2/yihan/models/Qwen3-Reranker-8B")
DEFAULT_STANDARD_OUTPUT = REPO_ROOT / "artifacts/mathlibqr_local_paper_style"
DEFAULT_GRAPH_OUTPUT = REPO_ROOT / "artifacts/mathlibqr_local_paper_style_graph"
DEFAULT_ENDPOINT_PAPER_SUMMARY = REPO_ROOT / "artifacts/mathlibqr_standard_paper_aligned/summary.json"
DEFAULT_WARM_RERANK_CACHE = (
    REPO_ROOT / "artifacts/public_endpoint_graph_eval_fair810_semantic_knn_gpu5_rerank/reranker_scores_cache.jsonl"
)

QUERY_FIELDS = ["q1a_lean", "q1b_latex", "q1c_natural", "q2_slogan", "q3_nickname", "q4_special_case"]
K_VALUES = [1, 5, 10, 50, 100]
PAPER_METRICS = ["ndcg@1", "ndcg@5", "ndcg@10", "ndcg@50", "recall@10", "recall@50", "recall@100"]
EPS = 1e-12
RERANK_TEMPLATE_VERSION = "leansearchv2_pipeline_qwen3_reranker_prompt_v1"
EMBEDDING_TEMPLATE_VERSION = "leansearchv2_pipeline_standard_query_instruction_v1"
RERANK_PREFIX = (
    "<|im_start|>system\n"
    "Judge whether the Document meets the requirements based on the Query and the Instruct provided. "
    'Note that the answer can only be "yes" or "no".<|im_end|>\n'
    "<|im_start|>user\n"
)
RERANK_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
INSTRUCTION = (
    "Retrieve the informal + formal representation of items in Mathlib4 "
    "that is mathematically relevant to the query. If the query ask for "
    "theorem or lemma, you shall try to find the entry that starts with "
    "theorem. If the query ask for a definition, you shall try to find "
    "the entry that starts with either definition or instance."
)


def _force_offline_gpu_env(physical_gpu_index: int | str | None = None) -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    gpu_index = str(physical_gpu_index if physical_gpu_index is not None else os.environ.get("MATHLIBQR_PHYSICAL_GPU_INDEX", "5"))
    os.environ["MATHLIBQR_PHYSICAL_GPU_INDEX"] = gpu_index
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu_index


def _force_offline_gpu5_env() -> None:
    _force_offline_gpu_env(os.environ.get("MATHLIBQR_PHYSICAL_GPU_INDEX", "5"))


def _nvidia_library_dirs() -> list[Path]:
    site_root = (
        Path(sys.prefix)
        / "lib"
        / f"python{sys.version_info.major}.{sys.version_info.minor}"
        / "site-packages"
        / "nvidia"
    )
    if not site_root.exists():
        return []
    return [path for path in sorted(site_root.glob("*/lib")) if path.is_dir() and any(path.glob("lib*.so*"))]


def _maybe_reexec_with_nvidia_library_path() -> bool:
    if os.environ.get("MATHLIBQR_LOCAL_NVRTC_REEXEC") == "1":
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
    env["MATHLIBQR_LOCAL_NVRTC_REEXEC"] = "1"
    os.execvpe(sys.executable, [sys.executable, *sys.argv], env)
    return True


def _gpu_status(physical_gpu_index: int | str = 5) -> dict[str, Any]:
    gpu_index = str(physical_gpu_index)
    proc = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=index,name,memory.used,memory.total,utilization.gpu",
            "--format=csv,noheader,nounits",
            "-i",
            gpu_index,
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    if proc.returncode != 0:
        return {"available": False, "returncode": proc.returncode, "error": proc.stderr.strip()}
    parts = [part.strip() for part in proc.stdout.strip().split(",")]
    return {
        "available": True,
        "index": int(parts[0]),
        "name": parts[1],
        "memory_used_mib": int(parts[2]),
        "memory_total_mib": int(parts[3]),
        "utilization_gpu_percent": int(parts[4]),
    }


def _gpu5_status() -> dict[str, Any]:
    return _gpu_status(5)


def _gpu_is_empty(status: dict[str, Any], *, max_used_mib: int, max_utilization: int) -> bool:
    return bool(
        status.get("available")
        and int(status.get("memory_used_mib", 10**9)) <= max_used_mib
        and int(status.get("utilization_gpu_percent", 100)) <= max_utilization
    )


def _gpu5_is_empty(status: dict[str, Any], *, max_used_mib: int, max_utilization: int) -> bool:
    return _gpu_is_empty(status, max_used_mib=max_used_mib, max_utilization=max_utilization)


def _gpu_device_label(physical_gpu_index: int | str) -> str:
    return f"physical_gpu_{physical_gpu_index}_visible_as_cuda_0"


def _gpu_status_payload(physical_gpu_index: int | str, status: dict[str, Any]) -> dict[str, Any]:
    payload = {
        "gpu_device_used": _gpu_device_label(physical_gpu_index),
        "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "gpu_status_before_load": status,
        f"gpu{physical_gpu_index}_status_before_load": status,
    }
    if str(physical_gpu_index) == "5":
        payload["gpu5_status_before_load"] = status
    return payload


def _reset_peak_memory_stats_nonfatal(torch_module: Any, device: int) -> str | None:
    try:
        torch_module.cuda.reset_peak_memory_stats(device)
        return None
    except Exception as exc:
        return repr(exc)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            count += 1
    return count


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _iter_jsonl(path: Path) -> Iterable[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def _text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _as_rel(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def _percentile(values: list[float] | list[int], q: float) -> float:
    if not values:
        return 0.0
    return float(np.quantile(np.asarray(values, dtype=float), q))


def metric_value(record: dict[str, Any], metric: str) -> float:
    family, k = metric.split("@", 1)
    return float(record.get(family, {}).get(k, 0.0))


def metric_deltas(left: dict[str, Any], right: dict[str, Any]) -> dict[str, float]:
    return {metric: float(left.get(metric, 0.0)) - float(right.get(metric, 0.0)) for metric in PAPER_METRICS}


def _paper_metrics(summary: dict[str, Any]) -> dict[str, float]:
    return {metric: float(summary.get(metric, 0.0)) for metric in PAPER_METRICS}


def _summarize_records(records: list[dict[str, Any]]) -> dict[str, float | int]:
    out: dict[str, float | int] = {"n": len(records)}
    if not records:
        for k in K_VALUES:
            out[f"ndcg@{k}"] = 0.0
            out[f"recall@{k}"] = 0.0
        return out
    for k in K_VALUES:
        out[f"ndcg@{k}"] = sum(float(record["ndcg"][str(k)]) for record in records) / len(records)
        out[f"recall@{k}"] = sum(float(record["recall"][str(k)]) for record in records) / len(records)
    return out


def build_per_query_record(source: dict[str, Any], ranked_candidates: list[dict[str, Any]], *, mode: str) -> dict[str, Any]:
    retrieved = [str(item["name"]) for item in ranked_candidates if item.get("name") is not None]
    gt = str(source["full_name"])
    metadata: list[dict[str, Any]] = []
    for rank, item in enumerate(ranked_candidates, 1):
        row = {k: v for k, v in item.items() if k != "text"}
        row["rank"] = rank
        row["name"] = str(row.get("name", ""))
        metadata.append(row)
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
        "ndcg": {str(k): ndcg_at_k(retrieved, gt, k) for k in K_VALUES},
        "recall": {str(k): recall_at_k(retrieved, gt, k) for k in K_VALUES},
    }


def _rescue_loss(reference: list[dict[str, Any]], profile: list[dict[str, Any]], k: int) -> tuple[int, int]:
    ref_by_id = {record["id"]: record for record in reference}
    rescued = 0
    lost = 0
    for record in profile:
        ref = ref_by_id[record["id"]]
        gt = str(record["full_name"])
        ref_hit = recall_at_k(ref["retrieved"], gt, k) > 0
        profile_hit = recall_at_k(record["retrieved"], gt, k) > 0
        rescued += int((not ref_hit) and profile_hit)
        lost += int(ref_hit and not profile_hit)
    return rescued, lost


def _source_counts(records: list[dict[str, Any]], ks: list[int]) -> dict[str, int]:
    out: dict[str, int] = {}
    for k in ks:
        graph_only = 0
        local_cuvs = 0
        for record in records:
            for item in (record.get("candidate_metadata") or [])[:k]:
                source = item.get("source")
                graph_only += int(source == "graph_only")
                local_cuvs += int(source == "local_cuvs")
        out[f"graph_only_candidates@{k}"] = graph_only
        out[f"local_cuvs_candidates@{k}"] = local_cuvs
    return out


def build_local_graph_summary(
    *,
    local_records: list[dict[str, Any]],
    graph_records: list[dict[str, Any]],
    config: dict[str, Any],
    retrieval_runtimes_s: list[float],
    graph_runtimes_s: list[float],
    rerank_runtimes_s: list[float],
    candidate_union_sizes: list[int],
    peak_gpu_memory_bytes: int | None,
) -> dict[str, Any]:
    local_summary = _summarize_records(local_records)
    graph_summary = _summarize_records(graph_records)
    diagnostics: dict[str, Any] = {}
    for k in K_VALUES:
        rescued, lost = _rescue_loss(local_records, graph_records, k)
        diagnostics[f"rescued@{k}"] = rescued
        diagnostics[f"lost@{k}"] = lost
    diagnostics.update(_source_counts(graph_records, K_VALUES))
    return {
        "status": "PASSED" if len(local_records) == len(graph_records) and local_records else "FAILED_INCOMPLETE_RECORDS",
        "evaluation_mode": "local_paper_style_standard_dep_only_graph",
        "n_queries": len(local_records),
        "metric_names": PAPER_METRICS,
        "systems": {
            "local_paper_style_standard": {"summary": local_summary},
            "local_paper_style_standard_dep_only_graph": {"summary": graph_summary},
        },
        "deltas": {"LG_minus_L": metric_deltas(graph_summary, local_summary)},
        "diagnostics": diagnostics,
        "runtime": {
            "average_retrieval_runtime_s": sum(retrieval_runtimes_s) / len(retrieval_runtimes_s) if retrieval_runtimes_s else 0.0,
            "p95_retrieval_runtime_s": _percentile(retrieval_runtimes_s, 0.95),
            "average_graph_ppr_runtime_s": sum(graph_runtimes_s) / len(graph_runtimes_s) if graph_runtimes_s else 0.0,
            "p95_graph_ppr_runtime_s": _percentile(graph_runtimes_s, 0.95),
            "average_rerank_runtime_s": sum(rerank_runtimes_s) / len(rerank_runtimes_s) if rerank_runtimes_s else 0.0,
            "p95_rerank_runtime_s": _percentile(rerank_runtimes_s, 0.95),
        },
        "candidate_union_size": {
            "average": sum(candidate_union_sizes) / len(candidate_union_sizes) if candidate_union_sizes else 0.0,
            "p95": _percentile(candidate_union_sizes, 0.95),
        },
        "peak_gpu_memory_bytes": peak_gpu_memory_bytes,
        "config": config,
    }


def write_skip_summary(
    output_dir: Path,
    *,
    status: str,
    reason: str,
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload = {
        "status": status,
        "reason": reason,
        "details": details or {},
        "created_at_unix": time.time(),
    }
    _write_json(output_dir / "summary.json", payload)
    return payload


def build_bootstrap_ci(
    *,
    local_records: list[dict[str, Any]],
    graph_records: list[dict[str, Any]],
    resamples: int,
    random_seed: int,
) -> dict[str, Any]:
    local_by_id = {record["id"]: record for record in local_records}
    graph_by_id = {record["id"]: record for record in graph_records}
    ids = [record["id"] for record in local_records if record["id"] in graph_by_id]
    rng = random.Random(random_seed)
    metrics: dict[str, Any] = {}
    for metric in PAPER_METRICS:
        deltas = [metric_value(graph_by_id[query_id], metric) - metric_value(local_by_id[query_id], metric) for query_id in ids]
        n = len(deltas)
        if not n:
            metrics[metric] = {"mean_delta": 0.0, "ci95": [0.0, 0.0], "wins": 0, "losses": 0, "ties": 0}
            continue
        means = []
        for _ in range(resamples):
            means.append(sum(deltas[rng.randrange(n)] for _ in range(n)) / n)
        means.sort()
        lower_idx = max(0, int(0.025 * resamples) - 1)
        upper_idx = min(resamples - 1, int(0.975 * resamples) - 1)
        metrics[metric] = {
            "mean_delta": sum(deltas) / n,
            "ci95": [means[lower_idx], means[upper_idx]],
            "wins": sum(1 for delta in deltas if delta > EPS),
            "losses": sum(1 for delta in deltas if delta < -EPS),
            "ties": sum(1 for delta in deltas if abs(delta) <= EPS),
        }
    return {
        "status": "PASSED",
        "comparison": "LG_minus_L",
        "n_queries": len(ids),
        "resamples": resamples,
        "random_seed": random_seed,
        "metrics": metrics,
    }


def _flatten_mathlibqr(payload: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for entry in payload:
        for field in QUERY_FIELDS:
            query = (entry.get(field) or "").strip()
            if not query:
                continue
            rows.append(
                {
                    "id": f"{entry['id']}_{field}",
                    "original_id": entry["id"],
                    "query_type": field,
                    "query": query,
                    "full_name": entry["full_name"],
                    "difficulty": entry.get("difficulty", ""),
                    "kind": entry.get("kind", ""),
                }
            )
    return rows


def _shared_declarations(path: Path) -> set[str]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        return {str(item) for item in payload.get("shared_declarations", [])}
    if isinstance(payload, list):
        return {str(item) for item in payload}
    return set()


def load_fair810_queries(benchmark_path: Path, shared_path: Path, limit: int | None) -> list[dict[str, Any]]:
    rows = _flatten_mathlibqr(json.loads(benchmark_path.read_text(encoding="utf-8")))
    shared = _shared_declarations(shared_path)
    fair_rows = [row for row in rows if row["full_name"] in shared] if shared else rows
    if limit is not None:
        fair_rows = fair_rows[:limit]
    return fair_rows


def _load_corpus(cuvs_dir: Path, jsonl_path: Path) -> tuple[list[dict[str, Any]], list[str], list[str], dict[str, str], dict[str, dict[str, Any]]]:
    with (cuvs_dir / "metadata.pkl").open("rb") as f:
        metadata_payload = pickle.load(f)
    records = metadata_payload["data"] if isinstance(metadata_payload, dict) else metadata_payload
    with (cuvs_dir / "texts.pkl").open("rb") as f:
        texts = pickle.load(f)
    names = [declaration_name(record, i) for i, record in enumerate(records)]
    text_by_name = {name: str(texts[i]) for i, name in enumerate(names) if i < len(texts)}
    hydration: dict[str, dict[str, Any]] = {}
    for i, record in enumerate(_iter_jsonl(jsonl_path)):
        name = declaration_name(record, i)
        hydration[name] = {
            "kind": record.get("kind", ""),
            "module_name": record.get("module_name", []),
            "signature": record.get("signature") or record.get("type") or "",
            "type": record.get("type", ""),
            "informal_name": record.get("informal_name"),
            "informal_description": record.get("informal_description"),
            "index": record.get("index", i),
        }
    return records, list(texts), names, text_by_name, hydration


def _query_prompt(query: str) -> str:
    return f"Instruction: {INSTRUCTION}. Query: {query}"


def _format_reranker_pair(query: str, doc: str) -> str:
    return f"<Instruct>: {INSTRUCTION}\n<Query>: {query}\n<Document>: {doc}"


def _embedding_manifest_path(output_dir: Path) -> Path:
    return output_dir / "query_embeddings_manifest.json"


def _embedding_npy_path(output_dir: Path) -> Path:
    return output_dir / "query_embeddings.npy"


def load_or_compute_query_embeddings(
    *,
    queries: list[dict[str, Any]],
    output_dir: Path,
    model_path: Path,
    batch_size: int,
) -> tuple[np.ndarray, dict[str, Any], int | None]:
    manifest_path = _embedding_manifest_path(output_dir)
    npy_path = _embedding_npy_path(output_dir)
    expected_ids = [str(row["id"]) for row in queries]
    if manifest_path.exists() and npy_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            manifest.get("query_ids") == expected_ids
            and manifest.get("model_path") == str(model_path)
            and manifest.get("template_version") == EMBEDDING_TEMPLATE_VERSION
        ):
            return np.load(npy_path), {**manifest, "cache_hit": True}, None

    _force_offline_gpu5_env()
    import torch
    from sentence_transformers import SentenceTransformer

    torch.cuda.set_device(0)
    peak_reset_error = _reset_peak_memory_stats_nonfatal(torch, 0)
    model = SentenceTransformer(str(model_path), device="cuda:0", local_files_only=True)
    prompts = [_query_prompt(str(row["query"])) for row in queries]
    embeddings = model.encode(
        prompts,
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    ).astype("float32")
    max_memory = int(torch.cuda.max_memory_allocated(0)) if hasattr(torch.cuda, "max_memory_allocated") else None
    del model
    gc.collect()
    torch.cuda.empty_cache()
    manifest = {
        "status": "PASSED",
        "query_ids": expected_ids,
        "model_path": str(model_path),
        "template_version": EMBEDDING_TEMPLATE_VERSION,
        "shape": list(embeddings.shape),
        "dtype": str(embeddings.dtype),
        "finite_values": bool(np.isfinite(embeddings).all()),
        "cache_hit": False,
        "peak_memory_reset_error": peak_reset_error,
        "max_gpu_memory_bytes": max_memory,
        "created_at_unix": time.time(),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    np.save(npy_path, embeddings)
    _write_json(manifest_path, manifest)
    return embeddings, manifest, max_memory


def search_cuvs(
    *,
    embeddings: np.ndarray,
    cuvs_dir: Path,
    top_k: int,
    query_batch_size: int,
) -> tuple[np.ndarray, np.ndarray, list[float]]:
    _force_offline_gpu5_env()
    _maybe_reexec_with_nvidia_library_path()
    import cupy as cp
    from cuvs.neighbors import cagra

    index = cagra.load(str(cuvs_dir / "cuvs_index.bin"))
    params = cagra.SearchParams(itopk_size=max(1024, top_k), search_width=4, max_iterations=64)
    all_distances: list[np.ndarray] = []
    all_indices: list[np.ndarray] = []
    runtimes: list[float] = []
    for start in range(0, len(embeddings), query_batch_size):
        batch = embeddings[start : start + query_batch_size]
        t0 = time.time()
        distances, indices = cagra.search(params, index, cp.asarray(batch, dtype=cp.float32), top_k)
        elapsed = time.time() - t0
        all_distances.append(cp.asnumpy(distances))
        all_indices.append(cp.asnumpy(indices))
        runtimes.extend([elapsed / max(1, len(batch))] * len(batch))
    del index
    cp.get_default_memory_pool().free_all_blocks()
    cp.get_default_pinned_memory_pool().free_all_blocks()
    return np.vstack(all_distances), np.vstack(all_indices), runtimes


def _hydrated_candidate(
    *,
    name: str,
    source: str,
    hydration: dict[str, dict[str, Any]],
    distance: float | None = None,
    retriever_score: float | None = None,
    graph_score: float | None = None,
    combined_score: float | None = None,
) -> dict[str, Any]:
    item = {
        "name": name,
        "source": source,
    }
    if distance is not None:
        item["distance"] = float(distance)
    if retriever_score is not None:
        item["retriever_score"] = float(retriever_score)
    if graph_score is not None:
        item["graph_score"] = float(graph_score)
    if combined_score is not None:
        item["combined_score"] = float(combined_score)
    item.update(hydration.get(name, {}))
    return item


def _standard_candidates_for_query(
    *,
    indices: np.ndarray,
    distances: np.ndarray,
    names: list[str],
    hydration: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for rank, (idx_value, distance_value) in enumerate(zip(indices, distances), 1):
        idx = int(idx_value)
        if idx < 0 or idx >= len(names):
            continue
        name = names[idx]
        if name in seen:
            continue
        seen.add(name)
        distance = float(distance_value)
        out.append(
            _hydrated_candidate(
                name=name,
                source="local_cuvs",
                hydration=hydration,
                distance=distance,
                retriever_score=1.0 / max(1, rank),
            )
        )
    return out


def _graph_seeds(candidates: list[dict[str, Any]], artifact: GraphArtifact) -> list[CandidateScore]:
    seeds: list[CandidateScore] = []
    seen: set[int] = set()
    for rank, item in enumerate(candidates, 1):
        node = artifact.name_to_node.get(str(item["name"]))
        if node is None or node in seen:
            continue
        seen.add(node)
        seeds.append(
            CandidateScore(
                index=node,
                standard_score=float(item.get("retriever_score") or 1.0 / rank),
                distance=float(item.get("distance") or rank),
            )
        )
    return seeds


def _graph_union_candidates(
    *,
    standard_candidates: list[dict[str, Any]],
    artifact: GraphArtifact,
    hydration: dict[str, dict[str, Any]],
    graph_expand_m: int,
    final_top_k: int,
) -> tuple[list[dict[str, Any]], float, int]:
    cfg = GraphConfig(graph_augment=True, initial_top_n=len(standard_candidates), graph_expand_m=graph_expand_m)
    seeds = _graph_seeds(standard_candidates, artifact)
    t0 = time.time()
    expanded = augment_candidates(
        seeds,
        artifact=artifact,
        config=cfg,
        final_top_k=max(final_top_k, len(standard_candidates) + graph_expand_m),
    )
    runtime = time.time() - t0
    by_name = {str(item["name"]): dict(item) for item in standard_candidates}
    for candidate in expanded:
        name = artifact.node_names[candidate.index]
        if name in by_name:
            by_name[name]["graph_score"] = candidate.graph_score
            by_name[name]["combined_score"] = candidate.combined_score
            continue
        by_name[name] = _hydrated_candidate(
            name=name,
            source="graph_only",
            hydration=hydration,
            distance=candidate.distance,
            graph_score=candidate.graph_score,
            combined_score=candidate.combined_score,
        )
    return list(by_name.values()), runtime, len(by_name)


def _reranker_cache_key(
    *,
    query_id: str,
    query: str,
    name: str,
    candidate_text: str,
    model_path: str,
) -> tuple[str, dict[str, Any]]:
    payload = {
        "query_id": query_id,
        "query_sha256": _text_hash(query),
        "name": name,
        "candidate_text_sha256": _text_hash(candidate_text),
        "model_path": model_path,
        "template_version": RERANK_TEMPLATE_VERSION,
    }
    return _text_hash(json.dumps(payload, sort_keys=True)), payload


def _load_reranker_cache(paths: list[Path]) -> dict[str, float]:
    cache: dict[str, float] = {}
    for path in paths:
        for row in _read_jsonl(path):
            key = row.get("key")
            score = row.get("score")
            if isinstance(key, str) and isinstance(score, (int, float)):
                cache[key] = float(score)
    return cache


def _tokenize_pairs(tokenizer: Any, pairs: list[str], *, device: str, max_model_len: int) -> Any:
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


def _pair_rows_for_pool(
    *,
    source: dict[str, Any],
    pool: list[dict[str, Any]],
    text_by_name: dict[str, str],
    model_path: Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    query = str(source.get("query") or "")
    query_id = str(source["id"])
    rows = []
    missing = []
    for item in pool:
        name = str(item["name"])
        text = text_by_name.get(name)
        if text is None:
            text = construct_lean_representation({"name": name, "kind": item.get("kind", "")})
            missing.append({"id": query_id, "name": name, "reason": "candidate_text_missing"})
        key, payload = _reranker_cache_key(
            query_id=query_id,
            query=query,
            name=name,
            candidate_text=text,
            model_path=str(model_path),
        )
        rows.append(
            {
                "key": key,
                "cache_payload": payload,
                "name": name,
                "pair_text": _format_reranker_pair(query, text),
            }
        )
    return rows, missing


def _score_pairs_with_cache(
    *,
    pair_rows: list[dict[str, Any]],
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
    t0 = time.time()
    missing = [row for row in pair_rows if row["key"] not in cache]
    if missing:
        import torch

        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with cache_path.open("a", encoding="utf-8") as f:
            for start in range(0, len(missing), batch_size):
                batch = missing[start : start + batch_size]
                inputs = _tokenize_pairs(
                    tokenizer,
                    [str(item["pair_text"]) for item in batch],
                    device=device,
                    max_model_len=max_model_len,
                )
                with torch.no_grad():
                    logits = model(**inputs).logits[:, -1, :]
                    yes = logits[:, yes_id]
                    no = logits[:, no_id]
                    scores = torch.nn.functional.softmax(torch.stack([no, yes], dim=1), dim=1)[:, 1]
                score_values = [float(score) for score in scores.detach().cpu().tolist()]
                for item, score in zip(batch, score_values):
                    cache[item["key"]] = score
                    payload = dict(item["cache_payload"])
                    payload.update({"key": item["key"], "score": score, "created_at_unix": time.time()})
                    f.write(json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n")
                f.flush()
    return {str(item["name"]): float(cache[item["key"]]) for item in pair_rows}, len(missing), time.time() - t0


def _rank_pool(pool: list[dict[str, Any]], scores_by_name: dict[str, float], final_top_k: int) -> list[dict[str, Any]]:
    ranked = []
    for position, item in enumerate(pool):
        name = str(item["name"])
        ranked.append((position, {**item, "reranker_score": float(scores_by_name.get(name, 0.0))}))
    ranked.sort(key=lambda pair: (-float(pair[1]["reranker_score"]), pair[0]))
    return [item for _, item in ranked[:final_top_k]]


def probe_assets(args: argparse.Namespace) -> dict[str, Any]:
    paths = {
        "metadata_pkl": Path(args.cuvs_dir) / "metadata.pkl",
        "texts_pkl": Path(args.cuvs_dir) / "texts.pkl",
        "cuvs_index_bin": Path(args.cuvs_dir) / "cuvs_index.bin",
        "embedding_model": Path(args.embedding_model_path),
        "reranker_model": Path(args.reranker_model_path),
        "graph_artifact": Path(args.graph_artifact),
        "official_jsonl": Path(args.official_jsonl),
    }
    files = {
        key: {
            "path": str(path),
            "exists": path.exists(),
            "size_bytes": path.stat().st_size if path.exists() and path.is_file() else None,
        }
        for key, path in paths.items()
    }
    return {"status": "PASSED" if all(item["exists"] for item in files.values()) else "MISSING_ASSETS", "files": files}


def cmd_model_smoke(args: argparse.Namespace) -> int:
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    result = probe_assets(args)
    _force_offline_gpu_env(args.physical_gpu_index)
    gpu_status = _gpu_status(args.physical_gpu_index)
    result.update(
        {
            "HF_HUB_OFFLINE": os.environ.get("HF_HUB_OFFLINE"),
            "TRANSFORMERS_OFFLINE": os.environ.get("TRANSFORMERS_OFFLINE"),
            **_gpu_status_payload(args.physical_gpu_index, gpu_status),
        }
    )
    if result["status"] != "PASSED":
        result["status"] = "SKIPPED_LOCAL_PAPER_STYLE_STANDARD_MISSING_ASSETS"
        _write_json(output, result)
        return 2
    if not _gpu_is_empty(gpu_status, max_used_mib=args.max_gpu_used_mib, max_utilization=args.max_gpu_utilization):
        result["status"] = f"WAITING_LOCAL_PAPER_STYLE_GPU{args.physical_gpu_index}_NOT_EMPTY"
        _write_json(output, result)
        return 3
    try:
        import torch
        from sentence_transformers import SentenceTransformer
        from transformers import AutoModelForCausalLM, AutoTokenizer

        torch.cuda.set_device(0)
        embedding_reset_error = _reset_peak_memory_stats_nonfatal(torch, 0)
        embedding_model = SentenceTransformer(str(args.embedding_model_path), device="cuda:0", local_files_only=True)
        embeddings = embedding_model.encode(
            ["additive identity in a monoid", "finite sum over a singleton"],
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        embedding_payload = {
            "status": "PASSED",
            "shape": list(embeddings.shape),
            "dtype": str(embeddings.dtype),
            "finite_values": bool(np.isfinite(embeddings).all()),
            "peak_memory_reset_error": embedding_reset_error,
            "max_gpu_memory_bytes": int(torch.cuda.max_memory_allocated(0)),
        }
        del embedding_model
        gc.collect()
        torch.cuda.empty_cache()

        rerank_reset_error = _reset_peak_memory_stats_nonfatal(torch, 0)
        tokenizer = AutoTokenizer.from_pretrained(str(args.reranker_model_path), padding_side="left", local_files_only=True)
        if tokenizer.pad_token_id is None and tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        yes_id = tokenizer.convert_tokens_to_ids("yes")
        no_id = tokenizer.convert_tokens_to_ids("no")
        model = AutoModelForCausalLM.from_pretrained(
            str(args.reranker_model_path),
            torch_dtype=torch.float16,
            local_files_only=True,
        ).to("cuda:0").eval()
        pairs = [
            _format_reranker_pair("additive identity in a monoid", "theorem one_mul : 1 * a = a"),
            _format_reranker_pair("finite sum over a singleton", "theorem Finset.sum_singleton : ..."),
        ]
        inputs = _tokenize_pairs(tokenizer, pairs, device="cuda:0", max_model_len=args.max_model_len)
        with torch.no_grad():
            logits = model(**inputs).logits[:, -1, :]
            scores = torch.nn.functional.softmax(torch.stack([logits[:, no_id], logits[:, yes_id]], dim=1), dim=1)[:, 1]
        reranker_payload = {
            "status": "PASSED",
            "scores": [float(score) for score in scores.detach().cpu().tolist()],
            "dtype": str(scores.dtype),
            "peak_memory_reset_error": rerank_reset_error,
            "max_gpu_memory_bytes": int(torch.cuda.max_memory_allocated(0)),
            "yes_token_id": int(yes_id),
            "no_token_id": int(no_id),
        }
        result.update(
            {
                "status": "PASSED",
                "embedding_model": embedding_payload,
                "reranker_model": reranker_payload,
                "gpu_device_used": _gpu_device_label(args.physical_gpu_index),
                "torch_version": torch.__version__,
            }
        )
        _write_json(output, result)
        return 0
    except Exception as exc:
        status = (
            "SKIPPED_LOCAL_PAPER_STYLE_STANDARD_ONE_GPU_PIPELINE_UNAVAILABLE"
            if exc.__class__.__name__ == "OutOfMemoryError"
            else "SKIPPED_LOCAL_PAPER_STYLE_STANDARD_MODEL_LOAD_ERROR"
        )
        result.update({"status": status, "error": repr(exc), "traceback": traceback.format_exc()})
        _write_json(output, result)
        return 1


def _run_stage(args: argparse.Namespace, *, output_dir: Path, graph_output_dir: Path) -> int:
    output_dir.mkdir(parents=True, exist_ok=True)
    graph_output_dir.mkdir(parents=True, exist_ok=True)
    config = vars(args).copy()
    config.pop("func", None)
    config["output_dir"] = str(output_dir)
    config["graph_output_dir"] = str(graph_output_dir)
    _write_json(output_dir / "config.json", config)
    _write_json(graph_output_dir / "config.json", config)

    asset_status = probe_assets(args)
    if asset_status["status"] != "PASSED":
        write_skip_summary(output_dir, status="SKIPPED_LOCAL_PAPER_STYLE_STANDARD_MISSING_ASSETS", reason="required local assets missing", details=asset_status)
        write_skip_summary(
            graph_output_dir,
            status="SKIPPED_LOCAL_PAPER_STYLE_STANDARD_MISSING_ASSETS",
            reason="required local assets missing",
            details=asset_status,
        )
        return 2
    _force_offline_gpu_env(args.physical_gpu_index)
    gpu_status = _gpu_status(args.physical_gpu_index)
    if not _gpu_is_empty(gpu_status, max_used_mib=args.max_gpu_used_mib, max_utilization=args.max_gpu_utilization):
        details = _gpu_status_payload(args.physical_gpu_index, gpu_status)
        status = f"WAITING_LOCAL_PAPER_STYLE_GPU{args.physical_gpu_index}_NOT_EMPTY"
        reason = f"physical GPU{args.physical_gpu_index} is not empty"
        write_skip_summary(output_dir, status=status, reason=reason, details=details)
        write_skip_summary(graph_output_dir, status=status, reason=reason, details=details)
        return 3

    queries = load_fair810_queries(Path(args.benchmark), Path(args.shared), args.limit)
    if args.limit is None and len(queries) != 810:
        write_skip_summary(
            output_dir,
            status="SKIPPED_LOCAL_PAPER_STYLE_STANDARD_FAIR810_QUERY_COUNT_MISMATCH",
            reason="fair810 query flattening did not produce 810 rows",
            details={"n_queries": len(queries)},
        )
        return 2

    try:
        embeddings, embedding_manifest, embedding_peak = load_or_compute_query_embeddings(
            queries=queries,
            output_dir=output_dir,
            model_path=Path(args.embedding_model_path),
            batch_size=args.embedding_batch_size,
        )
        distances, indices, retrieval_runtimes = search_cuvs(
            embeddings=embeddings,
            cuvs_dir=Path(args.cuvs_dir),
            top_k=args.candidate_top_k_before_rerank,
            query_batch_size=args.cuvs_query_batch_size,
        )
    except Exception as exc:
        details = {"error": repr(exc), "traceback": traceback.format_exc()}
        write_skip_summary(
            output_dir,
            status="SKIPPED_LOCAL_PAPER_STYLE_STANDARD_CUVS_QUERY_UNAVAILABLE",
            reason="local cuVS query path failed",
            details=details,
        )
        write_skip_summary(
            graph_output_dir,
            status="SKIPPED_LOCAL_PAPER_STYLE_STANDARD_CUVS_QUERY_UNAVAILABLE",
            reason="local cuVS query path failed",
            details=details,
        )
        return 2

    records, texts, names, text_by_name, hydration = _load_corpus(Path(args.cuvs_dir), Path(args.official_jsonl))
    del records, texts
    artifact = load_graph_artifact(args.graph_artifact)
    cache_paths = [Path(args.reranker_cache_path)]
    warm_path = Path(args.warm_reranker_cache_jsonl)
    if warm_path.exists():
        cache_paths.insert(0, warm_path)
    cache = _load_reranker_cache(cache_paths)
    failed_queries: list[dict[str, Any]] = []
    local_records: list[dict[str, Any]] = []
    graph_records: list[dict[str, Any]] = []
    graph_runtimes: list[float] = []
    rerank_runtimes: list[float] = []
    candidate_union_sizes: list[int] = []
    cache_misses = 0
    missing_texts: list[dict[str, Any]] = []

    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        torch.cuda.set_device(0)
        peak_reset_error = _reset_peak_memory_stats_nonfatal(torch, 0)
        tokenizer = AutoTokenizer.from_pretrained(str(args.reranker_model_path), padding_side="left", local_files_only=True)
        if tokenizer.pad_token_id is None and tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        yes_id = tokenizer.convert_tokens_to_ids("yes")
        no_id = tokenizer.convert_tokens_to_ids("no")
        model = AutoModelForCausalLM.from_pretrained(
            str(args.reranker_model_path),
            torch_dtype=torch.float16,
            local_files_only=True,
        ).to("cuda:0").eval()
    except Exception as exc:
        details = {"error": repr(exc), "traceback": traceback.format_exc()}
        write_skip_summary(
            output_dir,
            status="SKIPPED_LOCAL_PAPER_STYLE_STANDARD_ONE_GPU_PIPELINE_UNAVAILABLE",
            reason="reranker could not be loaded after embedding/cuVS stage",
            details=details,
        )
        write_skip_summary(
            graph_output_dir,
            status="SKIPPED_LOCAL_PAPER_STYLE_STANDARD_ONE_GPU_PIPELINE_UNAVAILABLE",
            reason="reranker could not be loaded after embedding/cuVS stage",
            details=details,
        )
        return 2

    for query_index, source in enumerate(queries):
        try:
            standard_pool = _standard_candidates_for_query(
                indices=indices[query_index],
                distances=distances[query_index],
                names=names,
                hydration=hydration,
            )
            graph_pool, graph_runtime, union_size = _graph_union_candidates(
                standard_candidates=standard_pool,
                artifact=artifact,
                hydration=hydration,
                graph_expand_m=args.graph_expand_m,
                final_top_k=args.final_top_k,
            )
            all_by_name: dict[str, dict[str, Any]] = {}
            for item in standard_pool + graph_pool:
                all_by_name.setdefault(str(item["name"]), item)
            pair_rows, missing = _pair_rows_for_pool(
                source=source,
                pool=list(all_by_name.values()),
                text_by_name=text_by_name,
                model_path=Path(args.reranker_model_path),
            )
            missing_texts.extend(missing)
            scores_by_name, missed, rerank_runtime = _score_pairs_with_cache(
                pair_rows=pair_rows,
                cache=cache,
                cache_path=Path(args.reranker_cache_path),
                tokenizer=tokenizer,
                model=model,
                yes_id=yes_id,
                no_id=no_id,
                batch_size=args.rerank_batch_size,
                max_model_len=args.max_model_len,
                device="cuda:0",
            )
            cache_misses += missed
            local_ranked = _rank_pool(standard_pool, scores_by_name, args.final_top_k)
            graph_ranked = _rank_pool(graph_pool, scores_by_name, args.final_top_k)
            local_records.append(build_per_query_record(source, local_ranked, mode="local_paper_style_standard"))
            graph_records.append(build_per_query_record(source, graph_ranked, mode="local_paper_style_standard_dep_only_graph"))
            graph_runtimes.append(graph_runtime)
            rerank_runtimes.append(rerank_runtime)
            candidate_union_sizes.append(union_size)
        except Exception as exc:
            failed_queries.append(
                {
                    "id": source.get("id"),
                    "query_index": query_index + 1,
                    "status": "FAILED_QUERY",
                    "error": repr(exc),
                    "traceback": traceback.format_exc(),
                }
            )

    max_gpu_memory = int(torch.cuda.max_memory_allocated(0)) if hasattr(torch.cuda, "max_memory_allocated") else None
    if embedding_peak is not None:
        max_gpu_memory = max(max_gpu_memory, int(embedding_peak))
    _write_jsonl(output_dir / "local_standard_per_query.jsonl", local_records)
    _write_jsonl(output_dir / "failed_queries.jsonl", failed_queries)
    _write_jsonl(graph_output_dir / "local_standard_per_query.jsonl", local_records)
    _write_jsonl(graph_output_dir / "local_standard_graph_per_query.jsonl", graph_records)
    _write_jsonl(graph_output_dir / "failed_queries.jsonl", failed_queries + missing_texts)

    local_summary = _summarize_records(local_records)
    standard_payload = {
        "status": "PASSED" if not failed_queries and local_records else "FAILED_QUERIES_PRESENT",
        "evaluation_mode": "local_paper_style_standard",
        "n_queries": len(local_records),
        "candidate_top_k_before_rerank": args.candidate_top_k_before_rerank,
        "final_top_k": args.final_top_k,
        "summary": local_summary,
        "metric_names": PAPER_METRICS,
        "cuvs_dir": str(args.cuvs_dir),
        "official_jsonl": str(args.official_jsonl),
        "embedding_model_path": str(args.embedding_model_path),
        "reranker_model_path": str(args.reranker_model_path),
        **_gpu_status_payload(args.physical_gpu_index, gpu_status),
        "embedding_manifest": embedding_manifest,
        "runtime": {
            "average_retrieval_runtime_s": sum(retrieval_runtimes) / len(retrieval_runtimes) if retrieval_runtimes else 0.0,
            "p95_retrieval_runtime_s": _percentile(retrieval_runtimes, 0.95),
            "average_rerank_runtime_s": sum(rerank_runtimes) / len(rerank_runtimes) if rerank_runtimes else 0.0,
            "p95_rerank_runtime_s": _percentile(rerank_runtimes, 0.95),
        },
        "max_gpu_memory_bytes": max_gpu_memory,
        "peak_memory_reset_error": peak_reset_error,
    }
    _write_json(output_dir / "local_standard_summary.json", standard_payload)
    _write_json(output_dir / "summary.json", standard_payload)
    cache_manifest = {
        "cache_path": str(args.reranker_cache_path),
        "warm_cache_path": str(args.warm_reranker_cache_jsonl),
        "entries_loaded_or_written": len(cache),
        "cache_misses_scored_this_run": cache_misses,
        "reranker_model_path": str(args.reranker_model_path),
        "template_version": RERANK_TEMPLATE_VERSION,
    }
    _write_json(output_dir / "cache_manifest.json", cache_manifest)
    _write_json(graph_output_dir / "reranker_cache_manifest.json", cache_manifest)

    graph_summary = build_local_graph_summary(
        local_records=local_records,
        graph_records=graph_records,
        config=config,
        retrieval_runtimes_s=retrieval_runtimes,
        graph_runtimes_s=graph_runtimes,
        rerank_runtimes_s=rerank_runtimes,
        candidate_union_sizes=candidate_union_sizes,
        peak_gpu_memory_bytes=max_gpu_memory,
    )
    graph_summary.update(
        {
            "graph_artifact": str(args.graph_artifact),
            **_gpu_status_payload(args.physical_gpu_index, gpu_status),
            "cache": cache_manifest,
            "peak_memory_reset_error": peak_reset_error,
        }
    )
    _write_json(graph_output_dir / "summary.json", graph_summary)
    print(graph_output_dir / "summary.json")
    return 0 if not failed_queries else 1


def _stage_dirs(base_standard: Path, base_graph: Path, stage_name: str) -> tuple[Path, Path]:
    if stage_name == "fair810":
        return base_standard, base_graph
    return base_standard / stage_name, base_graph / stage_name


def cmd_run_stage(args: argparse.Namespace) -> int:
    output_dir, graph_output_dir = _stage_dirs(Path(args.output_dir), Path(args.graph_output_dir), args.stage_name)
    return _run_stage(args, output_dir=output_dir, graph_output_dir=graph_output_dir)


def _read_summary(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def write_comparison_to_endpoint_and_paper(
    *,
    standard_summary_path: Path,
    graph_summary_path: Path,
    endpoint_summary_path: Path,
    output_path: Path,
) -> dict[str, Any]:
    standard = _read_summary(standard_summary_path)
    graph = _read_summary(graph_summary_path)
    endpoint = _read_summary(endpoint_summary_path)
    local_standard = standard.get("summary", {})
    local_graph = graph.get("systems", {}).get("local_paper_style_standard_dep_only_graph", {}).get("summary", {})
    payload = {
        "status": "PASSED" if standard.get("status") == "PASSED" and graph.get("status") == "PASSED" else "SKIPPED_INCOMPLETE_LOCAL_RUN",
        "paper_reference_only": {
            "ndcg@1": 0.470,
            "ndcg@5": 0.601,
            "ndcg@10": 0.623,
            "ndcg@50": None,
            "recall@10": 0.780,
            "recall@50": 0.847,
            "recall@100": 0.858,
        },
        "endpoint_seed_systems": endpoint.get("systems", {}),
        "local_paper_style_systems": {
            "L_local_paper_style_standard": _paper_metrics(local_standard),
            "LG_local_paper_style_standard_dep_only_graph": _paper_metrics(local_graph),
        },
        "LG_minus_L": graph.get("deltas", {}).get("LG_minus_L", {}),
        "interpretation": (
            "The main graph claim for this goal is LG - L. Comparisons to the paper reference are labeled "
            "carefully and should not be called an exact reproduction unless the local standard candidate "
            "pool closely matches the paper setup."
        ),
    }
    _write_json(output_path, payload)
    return payload


def cmd_compare(args: argparse.Namespace) -> int:
    payload = write_comparison_to_endpoint_and_paper(
        standard_summary_path=Path(args.standard_summary),
        graph_summary_path=Path(args.graph_summary),
        endpoint_summary_path=Path(args.endpoint_summary),
        output_path=Path(args.output),
    )
    print(args.output)
    return 0 if payload["status"] == "PASSED" else 1


def cmd_bootstrap(args: argparse.Namespace) -> int:
    local_records = _read_jsonl(Path(args.local_standard_jsonl))
    graph_records = _read_jsonl(Path(args.local_graph_jsonl))
    ci = build_bootstrap_ci(
        local_records=local_records,
        graph_records=graph_records,
        resamples=args.resamples,
        random_seed=args.random_seed,
    )
    _write_json(Path(args.output), ci)
    print(args.output)
    return 0


def cmd_run_all(args: argparse.Namespace) -> int:
    base_standard = Path(args.output_dir)
    base_graph = Path(args.graph_output_dir)
    smoke_args = argparse.Namespace(**vars(args))
    smoke_args.output = str(base_standard / "model_smoke.json")
    smoke_code = cmd_model_smoke(smoke_args)
    if smoke_code != 0:
        return smoke_code

    for stage_name, limit in [("stage_5", 5), ("stage_50", 50), ("fair810", None)]:
        stage_args = argparse.Namespace(**vars(args))
        stage_args.stage_name = stage_name
        stage_args.limit = limit
        stage_args.reranker_cache_path = str(base_graph / "reranker_scores_cache.jsonl")
        code = cmd_run_stage(stage_args)
        if code != 0:
            return code
    bootstrap_args = argparse.Namespace(
        local_standard_jsonl=str(base_graph / "local_standard_per_query.jsonl"),
        local_graph_jsonl=str(base_graph / "local_standard_graph_per_query.jsonl"),
        output=str(base_graph / "bootstrap_ci.json"),
        resamples=args.bootstrap_resamples,
        random_seed=args.random_seed,
    )
    cmd_bootstrap(bootstrap_args)
    compare_args = argparse.Namespace(
        standard_summary=str(base_standard / "local_standard_summary.json"),
        graph_summary=str(base_graph / "summary.json"),
        endpoint_summary=str(args.endpoint_summary),
        output=str(base_standard / "comparison_to_endpoint_and_paper.json"),
    )
    return cmd_compare(compare_args)


def _add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--benchmark", default=str(DEFAULT_BENCHMARK))
    parser.add_argument("--shared", default=str(DEFAULT_SHARED))
    parser.add_argument("--cuvs-dir", default=str(DEFAULT_CUVS_DIR))
    parser.add_argument("--official-jsonl", default=str(DEFAULT_JSONL))
    parser.add_argument("--graph-artifact", default=str(DEFAULT_GRAPH))
    parser.add_argument("--embedding-model-path", default=str(DEFAULT_EMBEDDING_MODEL))
    parser.add_argument("--reranker-model-path", default=str(DEFAULT_RERANKER_MODEL))
    parser.add_argument("--output-dir", default=str(DEFAULT_STANDARD_OUTPUT))
    parser.add_argument("--graph-output-dir", default=str(DEFAULT_GRAPH_OUTPUT))
    parser.add_argument("--candidate-top-k-before-rerank", type=int, default=100)
    parser.add_argument("--final-top-k", type=int, default=100)
    parser.add_argument("--graph-expand-m", type=int, default=200)
    parser.add_argument("--embedding-batch-size", type=int, default=8)
    parser.add_argument("--cuvs-query-batch-size", type=int, default=64)
    parser.add_argument("--rerank-batch-size", type=int, default=4)
    parser.add_argument("--max-model-len", type=int, default=2048)
    parser.add_argument("--physical-gpu-index", type=int, default=5)
    parser.add_argument("--max-gpu-used-mib", type=int, default=1024)
    parser.add_argument("--max-gpu-utilization", type=int, default=5)
    parser.add_argument("--reranker-cache-path", default=str(DEFAULT_GRAPH_OUTPUT / "reranker_scores_cache.jsonl"))
    parser.add_argument("--warm-reranker-cache-jsonl", default=str(DEFAULT_WARM_RERANK_CACHE))
    parser.add_argument("--endpoint-summary", default=str(DEFAULT_ENDPOINT_PAPER_SUMMARY))
    parser.add_argument("--random-seed", type=int, default=20260626)
    parser.add_argument("--bootstrap-resamples", type=int, default=10_000)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("model-smoke")
    _add_common_args(p)
    p.add_argument("--output", default=str(DEFAULT_STANDARD_OUTPUT / "model_smoke.json"))
    p.set_defaults(func=cmd_model_smoke)

    p = sub.add_parser("run-stage")
    _add_common_args(p)
    p.add_argument("--stage-name", default="fair810")
    p.add_argument("--limit", type=int, default=None)
    p.set_defaults(func=cmd_run_stage)

    p = sub.add_parser("bootstrap")
    p.add_argument("--local-standard-jsonl", default=str(DEFAULT_GRAPH_OUTPUT / "local_standard_per_query.jsonl"))
    p.add_argument("--local-graph-jsonl", default=str(DEFAULT_GRAPH_OUTPUT / "local_standard_graph_per_query.jsonl"))
    p.add_argument("--output", default=str(DEFAULT_GRAPH_OUTPUT / "bootstrap_ci.json"))
    p.add_argument("--resamples", type=int, default=10_000)
    p.add_argument("--random-seed", type=int, default=20260626)
    p.set_defaults(func=cmd_bootstrap)

    p = sub.add_parser("compare")
    p.add_argument("--standard-summary", default=str(DEFAULT_STANDARD_OUTPUT / "local_standard_summary.json"))
    p.add_argument("--graph-summary", default=str(DEFAULT_GRAPH_OUTPUT / "summary.json"))
    p.add_argument("--endpoint-summary", default=str(DEFAULT_ENDPOINT_PAPER_SUMMARY))
    p.add_argument("--output", default=str(DEFAULT_STANDARD_OUTPUT / "comparison_to_endpoint_and_paper.json"))
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser("run-all")
    _add_common_args(p)
    p.set_defaults(func=cmd_run_all)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
