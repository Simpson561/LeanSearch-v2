#!/usr/bin/env python3
"""Capture a read-only health and throughput snapshot for a running MiniF2F stage."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import tempfile
import urllib.error
import urllib.request
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean
from typing import Any


METRIC_RE = re.compile(
    r"Avg prompt throughput: (?P<prompt>[0-9.]+) tokens/s, "
    r"Avg generation throughput: (?P<generation>[0-9.]+) tokens/s, "
    r"Running: (?P<running>[0-9]+) reqs, "
    r"Waiting: (?P<waiting>[0-9]+) reqs, "
    r"GPU KV cache usage: (?P<kv>[0-9.]+)%, "
    r"Prefix cache hit rate: (?P<prefix>[0-9.]+)%"
)
ERROR_RE = re.compile(r"ERROR|Traceback|CUDA out of memory")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trajectory", type=Path, required=True)
    parser.add_argument("--vllm-log", type=Path, required=True)
    parser.add_argument("--vllm-log-start-line", type=int, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--started-at", required=True)
    parser.add_argument("--rows-before", type=int, required=True)
    parser.add_argument("--baseline-rows-per-hour", type=float, required=True)
    parser.add_argument("--model-health", default="http://127.0.0.1:18001/health")
    parser.add_argument("--retrieval-health", default="http://127.0.0.1:18002/health")
    parser.add_argument("--gpu-indices", default="2,3,6,7")
    return parser.parse_args()


def load_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise RuntimeError(f"invalid JSONL at line {line_number}") from exc
    return rows


def summarize_groups(rows: list[dict[str, Any]]) -> dict[str, Any]:
    groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[(str(row["problem_id"]), str(row["system"]))].append(row)

    def succeeded(group: list[dict[str, Any]]) -> bool:
        return any(bool(row.get("success")) for row in group)

    active = [group for group in groups.values() if not succeeded(group) and len(group) < 128]
    by_system: dict[str, dict[str, int]] = {}
    for system in sorted({key[1] for key in groups}):
        system_groups = [group for key, group in groups.items() if key[1] == system]
        by_system[system] = {
            "groups": len(system_groups),
            "successful": sum(succeeded(group) for group in system_groups),
        }
    return {
        "groups": len(groups),
        "successful": sum(succeeded(group) for group in groups.values()),
        "failed_at_128": sum(
            not succeeded(group) and len(group) >= 128 for group in groups.values()
        ),
        "active": len(active),
        "active_depths": sorted(len(group) for group in active),
        "timed_out_rows": sum(bool(row.get("timed_out")) for row in rows),
        "noncomplete_rows": sum(row.get("status") != "complete" for row in rows),
        "by_system": by_system,
    }


def parse_vllm_metrics(path: Path, start_line: int) -> tuple[list[dict[str, float]], int]:
    samples: list[dict[str, float]] = []
    errors = 0
    with path.open(encoding="utf-8", errors="replace") as handle:
        for line_number, line in enumerate(handle, 1):
            if line_number < start_line:
                continue
            errors += bool(ERROR_RE.search(line))
            match = METRIC_RE.search(line)
            if match:
                samples.append({key: float(value) for key, value in match.groupdict().items()})
    return samples, errors


def health_status(url: str) -> int | None:
    try:
        with urllib.request.urlopen(url, timeout=5) as response:
            return response.status
    except (OSError, urllib.error.URLError):
        return None


def gpu_snapshot(indices: set[int]) -> list[dict[str, int]]:
    result = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=index,memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    snapshots = []
    for line in result.stdout.splitlines():
        index, memory, utilization = (int(part.strip()) for part in line.split(","))
        if index in indices:
            snapshots.append(
                {
                    "index": index,
                    "memory_used_mib": memory,
                    "utilization_percent": utilization,
                }
            )
    return snapshots


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", delete=False
    ) as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
        temporary = Path(handle.name)
    os.replace(temporary, path)


def main() -> None:
    args = parse_args()
    started_at = datetime.fromisoformat(args.started_at)
    captured_at = datetime.now().astimezone()
    duration_seconds = (captured_at - started_at).total_seconds()
    if duration_seconds <= 0:
        raise RuntimeError("capture time must be after window start")

    rows = load_rows(args.trajectory)
    rows_added = len(rows) - args.rows_before
    rows_per_hour = rows_added * 3600 / duration_seconds
    samples, error_count = parse_vllm_metrics(args.vllm_log, args.vllm_log_start_line)
    metric_means = {
        key: round(mean(sample[key] for sample in samples), 2)
        for key in ("prompt", "generation", "running", "waiting", "kv", "prefix")
    } if samples else None
    model_health = health_status(args.model_health)
    retrieval_health = health_status(args.retrieval_health)
    payload = {
        "schema_version": 1,
        "status": "HEALTHY" if model_health == retrieval_health == 200 and error_count == 0 else "CHECK_REQUIRED",
        "window": {
            "started_at": started_at.isoformat(),
            "captured_at": captured_at.isoformat(),
            "duration_seconds": round(duration_seconds, 1),
            "trajectory_rows_before": args.rows_before,
            "trajectory_rows_after": len(rows),
            "trajectory_rows_added": rows_added,
        },
        "trajectory_throughput": {
            "rows_per_hour": round(rows_per_hour, 2),
            "baseline_rows_per_hour": args.baseline_rows_per_hour,
            "speedup": round(rows_per_hour / args.baseline_rows_per_hour, 2),
        },
        "trajectory_state": summarize_groups(rows),
        "vllm": {
            "samples": len(samples),
            "means": metric_means,
            "last": samples[-1] if samples else None,
            "post_restart_error_count": error_count,
        },
        "health": {
            "model_http_status": model_health,
            "retrieval_http_status": retrieval_health,
            "gpus": gpu_snapshot({int(value) for value in args.gpu_indices.split(",")}),
        },
    }
    write_json_atomic(args.report, payload)
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
