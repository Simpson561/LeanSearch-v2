"""Live-service attestation for a frozen local MiniF2F evaluation."""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx
import psutil

from .schema import ProtocolConfig
from .fingerprint import retrieval_source_fingerprint


class RuntimeAttestationError(RuntimeError):
    """Raised when live services do not match the declared protocol."""


def _resolved(value: str | Path) -> str:
    return str(Path(value).expanduser().resolve())


def _listener_identity(url: str) -> dict[str, Any]:
    parsed = urlsplit(url)
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    listeners = []
    for connection in psutil.net_connections(kind="inet"):
        if (
            connection.status == psutil.CONN_LISTEN
            and connection.laddr
            and connection.laddr.port == port
            and connection.pid is not None
        ):
            listeners.append(connection.pid)
    if len(set(listeners)) != 1:
        raise RuntimeAttestationError(
            f"expected one listener process for {url}, found {sorted(set(listeners))}"
        )
    process = psutil.Process(listeners[0])
    environment = process.environ()
    return {
        "cmdline": process.cmdline(),
        "executable": process.exe(),
        "cuda_visible_devices": environment.get("CUDA_VISIBLE_DEVICES"),
        "hf_hub_offline": environment.get("HF_HUB_OFFLINE"),
        "transformers_offline": environment.get("TRANSFORMERS_OFFLINE"),
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _files_identity(
    root: str | Path,
    *,
    names: tuple[str, ...],
    hash_content: bool,
) -> dict[str, Any]:
    directory = Path(root).expanduser().resolve()
    rows = []
    for name in names:
        path = directory / name
        if not path.is_file():
            raise RuntimeAttestationError(f"required asset file is missing: {path}")
        stat = path.stat()
        row = {
            "name": name,
            "size_bytes": stat.st_size,
            "mtime_ns": stat.st_mtime_ns,
        }
        if hash_content:
            row["sha256"] = _sha256(path)
        rows.append(row)
    return {"root": str(directory), "files": rows}


def _model_identity(path: str | Path, revision: str | None = None) -> dict[str, Any]:
    root = Path(path).expanduser().resolve()
    metadata_names = tuple(
        name
        for name in (
            "config.json",
            "generation_config.json",
            "tokenizer_config.json",
            "model.safetensors.index.json",
        )
        if (root / name).is_file()
    )
    identity = _files_identity(root, names=metadata_names, hash_content=True)
    shards = []
    for path_item in sorted(root.glob("*.safetensors")):
        stat = path_item.stat()
        shards.append(
            {
                "name": path_item.name,
                "size_bytes": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
            }
        )
    if not shards:
        raise RuntimeAttestationError(f"no safetensors model shards found: {root}")
    identity["safetensors"] = shards
    identity["declared_revision"] = revision
    return identity


def _mathlib_identity(protocol: ProtocolConfig) -> dict[str, Any]:
    root = Path(str(protocol.compiler["project_dir"])).expanduser().resolve()
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=root,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    ).stdout.strip()
    toolchain = root / "lean-toolchain"
    lake = Path(str(protocol.compiler["lake_path"])).expanduser().resolve()
    return {
        "root": str(root),
        "git_commit": commit,
        "lean_toolchain_sha256": _sha256(toolchain),
        "lake_path": str(lake),
        "lake_size_bytes": lake.stat().st_size,
    }


def _flag_value(cmdline: list[str], flag: str) -> str | None:
    try:
        return cmdline[cmdline.index(flag) + 1]
    except (ValueError, IndexError):
        return None


def attest_runtime(protocol: ProtocolConfig) -> dict[str, Any]:
    """Validate and return a stable identity for both local GPU services."""

    model = protocol.model
    retrieval = protocol.retrieval
    model_url = str(model["base_url"]).rstrip("/")
    retrieval_url = str(retrieval["base_url"]).rstrip("/")
    timeout = float(max(model.get("timeout_s", 60), retrieval.get("timeout_s", 60)))
    with httpx.Client(timeout=timeout) as client:
        models_response = client.get(f"{model_url}/v1/models")
        models_response.raise_for_status()
        model_rows = models_response.json().get("data") or []
        if len(model_rows) != 1:
            raise RuntimeAttestationError(
                f"expected one served model, found {len(model_rows)}"
            )
        served = model_rows[0]
        version_response = client.get(f"{model_url}/version")
        version_response.raise_for_status()
        retrieval_response = client.get(f"{retrieval_url}/health")
        retrieval_response.raise_for_status()
        health = retrieval_response.json()

    model_listener = _listener_identity(model_url)
    model_cmdline = model_listener["cmdline"]
    expected_flags = {
        "--tensor-parallel-size": str(model["tensor_parallel_size"]),
        "--dtype": str(model["dtype"]),
        "--max-model-len": str(model["max_model_len"]),
        "--max-num-seqs": str(model["vllm_max_num_seqs"]),
        "--max-num-batched-tokens": str(model["vllm_max_num_batched_tokens"]),
        "--gpu-memory-utilization": str(model["gpu_memory_utilization"]),
    }
    for flag, expected in expected_flags.items():
        actual = _flag_value(model_cmdline, flag)
        if actual != expected:
            raise RuntimeAttestationError(
                f"vLLM launch {flag}={actual!r} != protocol {expected!r}"
            )

    expected_model_gpus = str(model.get("cuda_visible_devices", ""))
    retrieval_listener = _listener_identity(retrieval_url)
    expected_retrieval_gpus = str(retrieval.get("cuda_visible_devices", ""))
    if expected_model_gpus and model_listener["cuda_visible_devices"] != expected_model_gpus:
        raise RuntimeAttestationError("Qwen CUDA_VISIBLE_DEVICES differs from protocol")
    if (
        expected_retrieval_gpus
        and retrieval_listener["cuda_visible_devices"] != expected_retrieval_gpus
    ):
        raise RuntimeAttestationError("retrieval CUDA_VISIBLE_DEVICES differs from protocol")
    model_gpu_set = {part.strip() for part in expected_model_gpus.split(",") if part.strip()}
    retrieval_gpu_set = {
        part.strip() for part in expected_retrieval_gpus.split(",") if part.strip()
    }
    if model_gpu_set & retrieval_gpu_set:
        raise RuntimeAttestationError("model and retrieval GPU sets must be disjoint")

    expected_model_name = str(model["served_model_name"])
    if served.get("id") != expected_model_name:
        raise RuntimeAttestationError(
            f"served model {served.get('id')!r} != {expected_model_name!r}"
        )
    if _resolved(served.get("root", "")) != _resolved(model["local_path"]):
        raise RuntimeAttestationError("served model root differs from protocol.local_path")
    if int(served.get("max_model_len", -1)) != int(model["max_model_len"]):
        raise RuntimeAttestationError("served max_model_len differs from protocol")

    expected_health = {
        "index_backend": "cuvs",
        "embedding_dtype": retrieval["embedding_dtype"],
        "max_rerank_batch_size": int(retrieval["max_rerank_batch_size"]),
        "max_concurrent_requests": int(retrieval["max_concurrent_requests"]),
        "reranker_required": bool(retrieval["reranker_required"]),
        "vectordb_dir": _resolved(retrieval["cuvs_db"]),
        "embedding_model_path": _resolved(retrieval["embedding_model_path"]),
        "reranker_model_path": _resolved(retrieval["reranker_model_path"]),
    }
    for key, expected in expected_health.items():
        actual = health.get(key)
        if key.endswith("_dir") or key.endswith("_path"):
            actual = _resolved(actual or "")
        if actual != expected:
            raise RuntimeAttestationError(
                f"retrieval health {key}={actual!r} != protocol {expected!r}"
            )
    loaded_source = health.get("loaded_retrieval_source_fingerprint")
    current_source = retrieval_source_fingerprint()
    if loaded_source != current_source:
        raise RuntimeAttestationError(
            "retrieval service was started from source that differs from current files"
        )
    graph = health.get("graph") or {}
    graph_artifact = Path(str(retrieval["graph_artifact"]))
    if not graph_artifact.is_absolute():
        graph_artifact = Path.cwd() / graph_artifact
    expected_graph = {
        "artifact_dir": _resolved(graph_artifact),
        "graph_edge_profile": retrieval["graph_edge_profile"],
        "initial_top_n": int(retrieval["candidate_top_k_before_rerank"]),
        "graph_expand_m": int(retrieval["graph_expand_m"]),
        "final_top_k": int(retrieval["graph_final_top_k"]),
        "rank_fusion": retrieval["rank_fusion"],
        "reranker_required": bool(retrieval["reranker_required"]),
    }
    for key, expected in expected_graph.items():
        actual = graph.get(key)
        if key == "artifact_dir":
            actual = _resolved(actual or "")
        if actual != expected:
            raise RuntimeAttestationError(
                f"retrieval graph {key}={actual!r} != protocol {expected!r}"
            )
    edge_stats = graph_artifact / "edge_stats.json"
    if not edge_stats.is_file():
        raise RuntimeAttestationError(f"graph edge stats missing: {edge_stats}")
    expected_edge_stats_sha = _sha256(edge_stats)
    if graph.get("edge_stats_sha256") != expected_edge_stats_sha:
        raise RuntimeAttestationError("live graph edge-stats hash differs from local artifact")
    if retrieval.get("semantic_knn") is False:
        semantic_weight = float((graph.get("edge_weights") or {}).get("semantic_knn", 0))
        if semantic_weight != 0:
            raise RuntimeAttestationError("semantic kNN is enabled in the live graph service")

    stable_health = {
        key: value for key, value in health.items() if key != "startup_memory_log"
    }
    graph_identity = _files_identity(
        graph_artifact,
        names=("edge_stats.json", "graph_adjacency.npz", "nodes.json"),
        hash_content=True,
    )
    cuvs_identity = _files_identity(
        retrieval["cuvs_db"],
        names=("metadata.pkl", "texts.pkl", "cuvs_index.bin"),
        hash_content=True,
    )
    return {
        "schema_version": 1,
        "model": {
            "served": {
                "id": served.get("id"),
                "root": _resolved(served.get("root", "")),
                "max_model_len": served.get("max_model_len"),
            },
            "vllm_version": version_response.json().get("version"),
            "listener": model_listener,
            "assets": _model_identity(model["local_path"], model.get("revision")),
        },
        "retrieval": {
            "health": stable_health,
            "listener": retrieval_listener,
            "embedding_assets": _model_identity(retrieval["embedding_model_path"]),
            "reranker_assets": _model_identity(retrieval["reranker_model_path"]),
            "cuvs_assets": cuvs_identity,
            "graph_assets": graph_identity,
        },
        "lean": _mathlib_identity(protocol),
    }
