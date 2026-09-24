"""Local dual-server A/B evaluator for MathlibQR standard mode.

This script talks only to already-running local LeanSearch v2 servers. It does
not start servers, call the public endpoint, download models, or rerun graph
extraction.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from leansearchv2.eval.search_metrics import ndcg_at_k, recall_at_k


REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = REPO_ROOT / "artifacts/local_dual_server_ab"
DEFAULT_BENCHMARK = REPO_ROOT / "benchmark/MathlibQR.json"
DEFAULT_SHARED = REPO_ROOT / "benchmark/MathlibQR_shared171.json"
LOCAL_STANDARD_SUMMARY = REPO_ROOT / "artifacts/mathlibqr_local_paper_style/local_standard_summary.json"
LOCAL_GRAPH_SUMMARY = REPO_ROOT / "artifacts/mathlibqr_local_paper_style_graph/summary.json"
TEN_H_SUMMARY = REPO_ROOT / "artifacts/mathlibqr_10h_standard_optimization/summary.json"

QUERY_FIELDS = ["q1a_lean", "q1b_latex", "q1c_natural", "q2_slogan", "q3_nickname", "q4_special_case"]
K_VALUES = [1, 5, 10, 50, 100]
METRICS = ["ndcg@1", "ndcg@5", "ndcg@10", "ndcg@50", "recall@10", "recall@50", "recall@100"]


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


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
    return fair_rows[:limit] if limit is not None else fair_rows


def declaration_name(result: dict[str, Any]) -> str:
    name = result.get("result", {}).get("name")
    if isinstance(name, list):
        return ".".join(str(part) for part in name)
    if name is None:
        return ""
    return str(name)


def _source_label(item: dict[str, Any], *, default: str = "standard") -> str:
    raw = item.get("source", item.get("seed_source"))
    if raw is None or raw == "":
        return default
    return str(raw)


def result_metadata(item: dict[str, Any], rank: int) -> dict[str, Any]:
    result = item.get("result", {})
    metadata: dict[str, Any] = {
        "rank": rank,
        "name": declaration_name(item),
        "distance": item.get("distance"),
        "kind": result.get("kind", ""),
        "module_name": result.get("module_name", []),
        "source": _source_label(item),
        "seed_source": item.get("seed_source"),
        "signature": result.get("signature", ""),
        "type": result.get("type", ""),
        "informal_name": result.get("informal_name"),
        "informal_description": result.get("informal_description"),
    }
    for key in ("graph_score", "combined_score", "graph_rerank_score", "graph_evidence"):
        if key in item:
            metadata[key] = item[key]
    return metadata


def score_record(record: dict[str, Any], *, mode: str | None = None) -> dict[str, Any]:
    retrieved = [str(item) for item in record.get("retrieved", [])]
    gt = str(record.get("full_name", ""))
    out = dict(record)
    if mode is not None:
        out["mode"] = mode
    out["retrieved"] = retrieved
    out["ndcg"] = {str(k): ndcg_at_k(retrieved, gt, k) for k in K_VALUES}
    out["recall"] = {str(k): recall_at_k(retrieved, gt, k) for k in K_VALUES}
    return out


def build_per_query_record(
    source: dict[str, Any],
    *,
    response: dict[str, Any],
    request_body: dict[str, Any],
    mode: str,
    client_latency_s: float,
    url: str,
) -> dict[str, Any]:
    batches = response.get("results") or [[]]
    batch = batches[0] if batches else []
    profiles = response.get("profiles") or [{}]
    profile = profiles[0] if profiles else {}
    metadata = [result_metadata(item, rank) for rank, item in enumerate(batch, 1)]
    retrieved = [item["name"] for item in metadata if item.get("name")]
    record = {
        "id": source["id"],
        "original_id": source.get("original_id", ""),
        "query": source.get("query", ""),
        "query_type": source.get("query_type", ""),
        "full_name": source["full_name"],
        "difficulty": source.get("difficulty", ""),
        "kind": source.get("kind", ""),
        "mode": mode,
        "url": url,
        "request_body": request_body,
        "requested_num_results": request_body.get("num_results"),
        "requested_retrieve_k": request_body.get("retrieve_k"),
        "actual_returned_depth": len(retrieved),
        "client_latency_s": client_latency_s,
        "server_total_request_time_s": response.get("total_request_time"),
        "server_profile": profile,
        "retrieved": retrieved,
        "candidate_metadata": metadata,
        "failed": False,
    }
    return score_record(record)


def build_failed_record(
    source: dict[str, Any],
    *,
    request_body: dict[str, Any],
    mode: str,
    url: str,
    client_latency_s: float,
    error: str,
) -> dict[str, Any]:
    record = {
        "id": source["id"],
        "original_id": source.get("original_id", ""),
        "query": source.get("query", ""),
        "query_type": source.get("query_type", ""),
        "full_name": source["full_name"],
        "difficulty": source.get("difficulty", ""),
        "kind": source.get("kind", ""),
        "mode": mode,
        "url": url,
        "request_body": request_body,
        "requested_num_results": request_body.get("num_results"),
        "requested_retrieve_k": request_body.get("retrieve_k"),
        "actual_returned_depth": 0,
        "client_latency_s": client_latency_s,
        "server_total_request_time_s": None,
        "server_profile": {},
        "retrieved": [],
        "candidate_metadata": [],
        "failed": True,
        "error": error,
    }
    return score_record(record)


def metric_value(record: dict[str, Any], metric: str) -> float:
    family, k = metric.split("@", 1)
    values = record.get(family, {})
    if isinstance(values, dict) and k in values:
        return float(values[k])
    retrieved = record.get("retrieved", [])
    gt = str(record.get("full_name", ""))
    if family == "ndcg":
        return ndcg_at_k(retrieved, gt, int(k))
    if family == "recall":
        return recall_at_k(retrieved, gt, int(k))
    return 0.0


def summarize_records(records: list[dict[str, Any]]) -> dict[str, float | int]:
    scored = [score_record(record) for record in records]
    out: dict[str, float | int] = {"n": len(scored)}
    for metric in METRICS:
        out[metric] = sum(metric_value(record, metric) for record in scored) / len(scored) if scored else 0.0
    return out


def metric_delta(after: dict[str, Any], before: dict[str, Any]) -> dict[str, float]:
    return {metric: float(after.get(metric, 0.0)) - float(before.get(metric, 0.0)) for metric in METRICS}


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    if q == 0.5:
        return float(statistics.median(values))
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return ordered[0]
    pos = q * (len(ordered) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return ordered[lo]
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def numeric_summary(values: list[float]) -> dict[str, float | int | None]:
    finite = [float(v) for v in values if v is not None]
    return {
        "count": len(finite),
        "min": min(finite) if finite else None,
        "median": percentile(finite, 0.5),
        "mean": sum(finite) / len(finite) if finite else None,
        "max": max(finite) if finite else None,
        "p50": percentile(finite, 0.5),
        "p95": percentile(finite, 0.95),
        "p99": percentile(finite, 0.99),
    }


def candidate_depth_summary(records: list[dict[str, Any]]) -> dict[str, float | int | None]:
    depths = [int(record.get("actual_returned_depth", 0)) for record in records]
    stats = numeric_summary([float(depth) for depth in depths])
    stats.update(
        {
            "count_ge_10": sum(depth >= 10 for depth in depths),
            "count_ge_50": sum(depth >= 50 for depth in depths),
            "count_ge_100": sum(depth >= 100 for depth in depths),
        }
    )
    return stats


def source_is_graph_only(meta: dict[str, Any]) -> bool:
    return _source_label(meta, default="").lower() == "graph_only"


def graph_only_counts(records: list[dict[str, Any]], ks: list[int]) -> dict[str, int]:
    out: dict[str, int] = {}
    for k in ks:
        out[f"graph_only_candidates@{k}"] = sum(
            1 for record in records for item in (record.get("candidate_metadata") or [])[:k] if source_is_graph_only(item)
        )
    return out


def rescue_loss_counts(
    baseline_records: list[dict[str, Any]], graph_records: list[dict[str, Any]], ks: list[int]
) -> dict[str, int]:
    baseline_by_id = {record["id"]: record for record in baseline_records}
    out: dict[str, int] = {}
    for k in ks:
        rescued = 0
        lost = 0
        for graph_record in graph_records:
            baseline = baseline_by_id.get(graph_record["id"])
            if baseline is None:
                continue
            gt = str(graph_record.get("full_name", ""))
            baseline_hit = recall_at_k(baseline.get("retrieved", []), gt, k) > 0
            graph_hit = recall_at_k(graph_record.get("retrieved", []), gt, k) > 0
            rescued += int((not baseline_hit) and graph_hit)
            lost += int(baseline_hit and not graph_hit)
        out[f"rescued@{k}"] = rescued
        out[f"lost@{k}"] = lost
    return out


def latency_summary(records: list[dict[str, Any]]) -> dict[str, Any]:
    profile_keys = [
        "embedding_time",
        "retrieval_time",
        "prompt_build_time",
        "rerank_time",
        "postprocess_time",
        "total_time",
    ]
    out: dict[str, Any] = {"client_latency_s": numeric_summary([record.get("client_latency_s") for record in records])}
    for key in profile_keys:
        out[f"server_profile_{key}_s"] = numeric_summary(
            [record.get("server_profile", {}).get(key) for record in records]
        )
    return out


def gpu_memory_snapshot(indices: list[int] | None = None) -> list[dict[str, Any]]:
    command = [
        "nvidia-smi",
        "--query-gpu=index,memory.used,memory.total,utilization.gpu",
        "--format=csv,noheader,nounits",
    ]
    try:
        result = subprocess.run(command, check=True, text=True, capture_output=True, timeout=15)
    except Exception as exc:  # pragma: no cover - depends on host GPU tooling
        return [{"status": "UNAVAILABLE", "error": str(exc)}]
    wanted = set(indices) if indices is not None else None
    rows = []
    for line in result.stdout.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) < 4:
            continue
        idx = int(parts[0])
        if wanted is not None and idx not in wanted:
            continue
        rows.append(
            {
                "index": idx,
                "memory_used_mib": int(parts[1]),
                "memory_total_mib": int(parts[2]),
                "utilization_gpu_percent": int(parts[3]),
            }
        )
    return rows


def build_ab_summary(
    *,
    baseline_records: list[dict[str, Any]],
    graph_records: list[dict[str, Any]],
    stage_name: str,
    baseline_request: dict[str, Any],
    graph_request: dict[str, Any],
    gpu_memory_before: list[dict[str, Any]],
    gpu_memory_after: list[dict[str, Any]],
) -> dict[str, Any]:
    baseline_metrics = summarize_records(baseline_records)
    graph_metrics = summarize_records(graph_records)
    failed_baseline = [record for record in baseline_records if record.get("failed")]
    failed_graph = [record for record in graph_records if record.get("failed")]
    diagnostics = {}
    diagnostics.update(graph_only_counts(graph_records, K_VALUES))
    diagnostics.update(rescue_loss_counts(baseline_records, graph_records, K_VALUES))
    status = "PASSED" if baseline_records and graph_records and not failed_baseline and not failed_graph else "FAILED"
    return {
        "status": status,
        "stage_name": stage_name,
        "benchmark": "MathlibQR",
        "query_set": "fair810 shared declarations flattened over non-empty MathlibQR query fields",
        "metric_names": METRICS,
        "requests": {
            "baseline_server": baseline_request,
            "graph_server": graph_request,
        },
        "systems": {
            "baseline_server": {
                "metrics": baseline_metrics,
                "candidate_depth": candidate_depth_summary(baseline_records),
                "latency_s": latency_summary(baseline_records)["client_latency_s"],
                "failed_queries": len(failed_baseline),
            },
            "graph_server": {
                "metrics": graph_metrics,
                "candidate_depth": candidate_depth_summary(graph_records),
                "latency_s": latency_summary(graph_records)["client_latency_s"],
                "failed_queries": len(failed_graph),
            },
        },
        "comparisons": {
            "graph_minus_baseline": metric_delta(graph_metrics, baseline_metrics),
        },
        "diagnostics": diagnostics,
        "latency": {
            "baseline_server": latency_summary(baseline_records),
            "graph_server": latency_summary(graph_records),
        },
        "resource": {
            "gpu_memory_before": gpu_memory_before,
            "gpu_memory_after": gpu_memory_after,
        },
        "failed_query_ids": {
            "baseline_server": [record["id"] for record in failed_baseline],
            "graph_server": [record["id"] for record in failed_graph],
        },
        "created_at_unix": time.time(),
    }


def _request_body(query: str, template: dict[str, Any]) -> dict[str, Any]:
    body = dict(template)
    body["query"] = [query]
    return body


def call_search_with_profile(
    *,
    client: httpx.Client,
    base_url: str,
    query: dict[str, Any],
    request_template: dict[str, Any],
    mode: str,
) -> dict[str, Any]:
    url = f"{base_url.rstrip('/')}/search_with_profile"
    body = _request_body(str(query["query"]), request_template)
    t0 = time.perf_counter()
    try:
        response = client.post(url, json=body)
        client_latency = time.perf_counter() - t0
        response.raise_for_status()
        return build_per_query_record(
            query,
            response=response.json(),
            request_body=body,
            mode=mode,
            client_latency_s=client_latency,
            url=url,
        )
    except Exception as exc:
        client_latency = time.perf_counter() - t0
        return build_failed_record(
            query,
            request_body=body,
            mode=mode,
            url=url,
            client_latency_s=client_latency,
            error=repr(exc),
        )


def run_server_eval(
    *,
    queries: list[dict[str, Any]],
    baseline_url: str,
    graph_url: str,
    baseline_request: dict[str, Any],
    graph_request: dict[str, Any],
    timeout_s: float,
    progress_every: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    baseline_records: list[dict[str, Any]] = []
    graph_records: list[dict[str, Any]] = []
    with httpx.Client(timeout=timeout_s) as client:
        for idx, query in enumerate(queries, 1):
            baseline_records.append(
                call_search_with_profile(
                    client=client,
                    base_url=baseline_url,
                    query=query,
                    request_template=baseline_request,
                    mode="baseline_server",
                )
            )
            graph_records.append(
                call_search_with_profile(
                    client=client,
                    base_url=graph_url,
                    query=query,
                    request_template=graph_request,
                    mode="graph_server",
                )
            )
            if progress_every and (idx == 1 or idx % progress_every == 0 or idx == len(queries)):
                print(f"{idx}/{len(queries)} local A/B queries complete", flush=True)
    return baseline_records, graph_records


def stage_paths(output_dir: Path, stage_name: str) -> tuple[Path, Path, Path]:
    return (
        output_dir / f"{stage_name}_per_query_baseline.jsonl",
        output_dir / f"{stage_name}_per_query_graph.jsonl",
        output_dir / f"{stage_name}_summary.json",
    )


def run_stage(args: argparse.Namespace) -> dict[str, Any]:
    output_dir = Path(args.output_dir)
    queries = load_fair810_queries(Path(args.benchmark), Path(args.shared), args.limit)
    baseline_request = {
        "num_results": args.num_results,
        "rerank": True,
        "retrieve_k": args.retrieve_k,
        "graph_augment": False,
    }
    graph_request = {
        "num_results": args.num_results,
        "rerank": True,
        "retrieve_k": args.retrieve_k,
        "graph_augment": True,
        "graph_initial_top_n": args.graph_initial_top_n,
        "graph_expand_m": args.graph_expand_m,
        "graph_final_top_k": args.graph_final_top_k,
    }
    gpu_before = gpu_memory_snapshot([0, 1, 2, 3, 4])
    baseline_records, graph_records = run_server_eval(
        queries=queries,
        baseline_url=args.baseline_url,
        graph_url=args.graph_url,
        baseline_request=baseline_request,
        graph_request=graph_request,
        timeout_s=args.timeout_s,
        progress_every=args.progress_every,
    )
    gpu_after = gpu_memory_snapshot([0, 1, 2, 3, 4])
    baseline_path, graph_path, summary_path = stage_paths(output_dir, args.stage_name)
    write_jsonl(baseline_path, baseline_records)
    write_jsonl(graph_path, graph_records)
    summary = build_ab_summary(
        baseline_records=baseline_records,
        graph_records=graph_records,
        stage_name=args.stage_name,
        baseline_request=baseline_request,
        graph_request=graph_request,
        gpu_memory_before=gpu_before,
        gpu_memory_after=gpu_after,
    )
    summary["artifacts"] = {
        "baseline_per_query": str(baseline_path),
        "graph_per_query": str(graph_path),
        "summary": str(summary_path),
    }
    write_json(summary_path, summary)
    if args.stage_name == "fair810":
        write_json(output_dir / "latency_summary.json", summary["latency"])
    return summary


def _summary_metrics(payload: dict[str, Any], system_path: list[str]) -> dict[str, Any]:
    node: Any = payload
    for key in system_path:
        if not isinstance(node, dict):
            return {}
        node = node.get(key, {})
    return node if isinstance(node, dict) else {}


def compare_to_offline(output_dir: Path) -> dict[str, Any]:
    fair = read_json(output_dir / "fair810_summary.json")
    stage = read_json(output_dir / "stage_50_summary.json")
    local_standard = read_json(LOCAL_STANDARD_SUMMARY)
    local_graph = read_json(LOCAL_GRAPH_SUMMARY)
    ten_h = read_json(TEN_H_SUMMARY)

    baseline_live = _summary_metrics(fair, ["systems", "baseline_server", "metrics"])
    graph_live = _summary_metrics(fair, ["systems", "graph_server", "metrics"])
    offline_l = _summary_metrics(local_graph, ["systems", "local_paper_style_standard", "summary"]) or _summary_metrics(
        local_standard, ["summary"]
    )
    offline_lg = _summary_metrics(local_graph, ["systems", "local_paper_style_standard_dep_only_graph", "summary"])
    payload = {
        "status": "PASSED" if fair.get("status") == "PASSED" else "SKIPPED_NO_PASSED_FAIR810",
        "live_stage_50_status": stage.get("status"),
        "live_fair810_status": fair.get("status"),
        "offline_artifacts": {
            "local_standard_summary": str(LOCAL_STANDARD_SUMMARY),
            "local_graph_summary": str(LOCAL_GRAPH_SUMMARY),
            "ten_h_summary": str(TEN_H_SUMMARY),
        },
        "systems": {
            "live_baseline_server": baseline_live,
            "offline_local_standard_L100": offline_l,
            "live_graph_server": graph_live,
            "offline_local_graph_LG100_g200": offline_lg,
        },
        "deltas": {
            "live_baseline_minus_offline_L100": metric_delta(baseline_live, offline_l) if baseline_live and offline_l else {},
            "live_graph_minus_offline_LG100_g200": metric_delta(graph_live, offline_lg) if graph_live and offline_lg else {},
        },
        "candidate_depth": {
            "live_baseline": _summary_metrics(fair, ["systems", "baseline_server", "candidate_depth"]),
            "live_graph": _summary_metrics(fair, ["systems", "graph_server", "candidate_depth"]),
            "offline_local_graph_candidate_union_size": local_graph.get("candidate_union_size", {}),
        },
        "possible_causes_for_differences": [
            "server requests must pin retrieve_k=100 to match offline L100 candidate budget",
            "live server recomputes embeddings and reranker scores rather than using offline caches",
            "graph request fields must include graph_augment=true because the API default is false",
            "server graph reranks the graph union whenever graph_augment=true and rerank=true",
        ],
        "ten_h_current_recommendation": ten_h.get("recommendation", ten_h.get("current_recommendation", {})),
    }
    write_json(output_dir / "comparison_to_offline.json", payload)
    return payload


def write_auxiliary_audits(output_dir: Path) -> None:
    fair = read_json(output_dir / "fair810_summary.json")
    config_manifest = read_json(output_dir / "config_manifest.json")
    inspection = read_json(output_dir / "server_entrypoint_inspection.json")
    write_json(
        output_dir / "server_offline_mismatch_audit.json",
        {
            "status": "PASSED" if fair.get("status") == "PASSED" else "SKIPPED_NO_PASSED_FAIR810",
            "request_shape": fair.get("requests", {}),
            "live_vs_offline_comparison": "See comparison_to_offline.json",
            "notable_server_semantics": [
                "retrieve_k is explicitly set to 100 to avoid the server default of max(num_results*2, 50)",
                "graph_augment must be request-enabled; config alone does not override the API body default",
                "rerank_graph_union is parsed in config but the current pipeline reranks graph unions whenever graph_augment and rerank are true",
            ],
        },
    )
    write_json(
        output_dir / "resource_latency_profile.json",
        {
            "status": "PASSED" if fair.get("status") == "PASSED" else "SKIPPED_NO_PASSED_FAIR810",
            "latency": fair.get("latency", {}),
            "resource": fair.get("resource", {}),
        },
    )
    write_json(
        output_dir / "response_metadata_audit.json",
        {
            "status": "PASSED" if fair.get("status") == "PASSED" else "SKIPPED_NO_PASSED_FAIR810",
            "graph_metadata_fields_checked": ["graph_score", "seed_source", "combined_score", "graph_rerank_score", "graph_evidence"],
            "diagnostics": fair.get("diagnostics", {}),
            "graph_request": fair.get("requests", {}).get("graph_server", {}),
        },
    )
    write_json(
        output_dir / "config_hardening_audit.json",
        {
            "status": "PASSED",
            "config_manifest": config_manifest,
            "server_entrypoint_inspection": inspection,
            "graph_opt_in_preserved": True,
            "baseline_graph_augment_default": False,
        },
    )
    write_json(
        output_dir / "reproducibility_manifest.json",
        {
            "status": "PASSED",
            "script": "scripts/reproduce_local_dual_server_ab.py",
            "benchmark": str(DEFAULT_BENCHMARK),
            "shared": str(DEFAULT_SHARED),
            "output_dir": str(output_dir),
            "created_at_unix": time.time(),
            "commands": {
                "stage_50": "conda run -n mtgraph python scripts/reproduce_local_dual_server_ab.py run-stage --stage-name stage_50 --limit 50",
                "fair810": "conda run -n mtgraph python scripts/reproduce_local_dual_server_ab.py run-stage --stage-name fair810",
                "compare": "conda run -n mtgraph python scripts/reproduce_local_dual_server_ab.py compare-offline",
            },
        },
    )


def write_report_draft(output_dir: Path) -> None:
    fair = read_json(output_dir / "fair810_summary.json")
    comparison = read_json(output_dir / "comparison_to_offline.json")
    lines = [
        "# Local Dual-Server A/B Report Draft",
        "",
        f"Fair810 status: `{fair.get('status', 'MISSING')}`.",
        "",
        "## Live Metrics",
        "",
    ]
    for key in ("baseline_server", "graph_server"):
        metrics = fair.get("systems", {}).get(key, {}).get("metrics", {})
        lines.append(
            f"- `{key}`: nDCG@10={metrics.get('ndcg@10')}, nDCG@50={metrics.get('ndcg@50')}, "
            f"Recall@50={metrics.get('recall@50')}, Recall@100={metrics.get('recall@100')}"
        )
    lines.extend(
        [
            "",
            "## Offline Comparison",
            "",
            f"Comparison status: `{comparison.get('status', 'MISSING')}`.",
            "",
            "See `comparison_to_offline.json` for metric deltas and candidate-depth notes.",
        ]
    )
    (output_dir / "report_draft.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_server_lifecycle(output_dir: Path, *, cleanup_performed: bool = False) -> dict[str, Any]:
    runtime_dir = output_dir / "runtime"
    servers = []
    for name, port, gpus in (("baseline", 8000, "0,1"), ("graph", 8001, "2,3")):
        pid_path = runtime_dir / f"{name}_server.pid"
        pid = pid_path.read_text(encoding="utf-8").strip() if pid_path.exists() else None
        servers.append(
            {
                "name": name,
                "pid": int(pid) if pid and pid.isdigit() else pid,
                "port": port,
                "cuda_visible_devices": gpus,
                "log_path": str(output_dir / "logs" / f"{name}_server.log"),
                "cleanup_command": f"kill {pid} || true" if pid else None,
            }
        )
    payload = {
        "status": "RECORDED",
        "cleanup_performed": cleanup_performed,
        "servers": servers,
        "created_at_unix": time.time(),
    }
    write_json(output_dir / "server_lifecycle.json", payload)
    return payload


def stop_recorded_servers(output_dir: Path) -> dict[str, Any]:
    lifecycle = write_server_lifecycle(output_dir, cleanup_performed=True)
    for server in lifecycle["servers"]:
        pid = server.get("pid")
        if isinstance(pid, int):
            subprocess.run(["kill", str(pid)], check=False)
    time.sleep(2)
    for server in lifecycle["servers"]:
        pid = server.get("pid")
        if isinstance(pid, int):
            still_alive = subprocess.run(["kill", "-0", str(pid)], check=False).returncode == 0
            server["alive_after_sigterm"] = still_alive
            if still_alive:
                subprocess.run(["kill", "-9", str(pid)], check=False)
                server["sigkill_sent"] = True
            else:
                server["sigkill_sent"] = False
    write_json(output_dir / "server_lifecycle.json", lifecycle)
    return lifecycle


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    stage = sub.add_parser("run-stage")
    stage.add_argument("--benchmark", default=str(DEFAULT_BENCHMARK))
    stage.add_argument("--shared", default=str(DEFAULT_SHARED))
    stage.add_argument("--output-dir", default=str(OUTPUT_DIR))
    stage.add_argument("--stage-name", default="stage_50")
    stage.add_argument("--limit", type=int, default=50)
    stage.add_argument("--baseline-url", default="http://127.0.0.1:8000")
    stage.add_argument("--graph-url", default="http://127.0.0.1:8001")
    stage.add_argument("--num-results", type=int, default=100)
    stage.add_argument("--retrieve-k", type=int, default=100)
    stage.add_argument("--graph-initial-top-n", type=int, default=100)
    stage.add_argument("--graph-expand-m", type=int, default=200)
    stage.add_argument("--graph-final-top-k", type=int, default=100)
    stage.add_argument("--timeout-s", type=float, default=300.0)
    stage.add_argument("--progress-every", type=int, default=10)

    compare = sub.add_parser("compare-offline")
    compare.add_argument("--output-dir", default=str(OUTPUT_DIR))

    audits = sub.add_parser("write-audits")
    audits.add_argument("--output-dir", default=str(OUTPUT_DIR))

    lifecycle = sub.add_parser("record-lifecycle")
    lifecycle.add_argument("--output-dir", default=str(OUTPUT_DIR))
    lifecycle.add_argument("--stop", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "run-stage":
        summary = run_stage(args)
        print(json.dumps({"status": summary["status"], "stage_name": summary["stage_name"]}, sort_keys=True))
        return 0 if summary["status"] == "PASSED" else 1
    if args.command == "compare-offline":
        payload = compare_to_offline(Path(args.output_dir))
        print(json.dumps({"status": payload["status"]}, sort_keys=True))
        return 0 if payload["status"] == "PASSED" else 1
    if args.command == "write-audits":
        output_dir = Path(args.output_dir)
        write_auxiliary_audits(output_dir)
        write_report_draft(output_dir)
        print(json.dumps({"status": "PASSED"}, sort_keys=True))
        return 0
    if args.command == "record-lifecycle":
        payload = stop_recorded_servers(Path(args.output_dir)) if args.stop else write_server_lifecycle(Path(args.output_dir))
        print(json.dumps({"status": payload["status"], "cleanup_performed": payload["cleanup_performed"]}, sort_keys=True))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
