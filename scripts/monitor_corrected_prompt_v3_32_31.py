#!/usr/bin/env python3
"""Quiet adaptive monitor for the corrected-prompt-v3 32+31 matrix."""

from __future__ import annotations

import argparse
import json
import os
import socket
import time
from pathlib import Path
from typing import Any


MODES = (
    "none", "standard", "graph", "reasoning_adaptive",
    "graph_reasoning_adaptive",
)


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def _pid(path: Path) -> int | None:
    try:
        return int(path.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return None


def _rows(root: Path, mode: str) -> list[dict[str, Any]]:
    path = root / mode / "per_problem.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _tcp_open(host: str, port: int, *, timeout_s: float = 3.0) -> bool:
    """Cheap liveness check that is not queued behind GPU inference work."""

    try:
        with socket.create_connection((host, port), timeout=timeout_s):
            return True
    except OSError:
        return False


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime", required=True)
    parser.add_argument("--state", required=True)
    parser.add_argument("--log", required=True)
    parser.add_argument("--start-seconds", type=int, default=90)
    parser.add_argument("--max-seconds", type=int, default=1800)
    parser.add_argument("--report-step", type=int, default=10)
    parser.add_argument("--failure-threshold", type=int, default=3)
    args = parser.parse_args()
    if args.failure_threshold < 1:
        raise ValueError("failure-threshold must be positive")

    runtime = Path(args.runtime).resolve()
    expected_by_benchmark = {
        "mathlibmpr_prop": 50,
        "fate_h": 100,
        "lean_imo_basic": 30,
        "lean_imo_advanced": 30,
    }
    specs: dict[str, tuple[Path, int, str]] = {}
    for treatment, stem, pid_prefix in (
        ("no_memory", "no_failure_memory", ""),
        ("memory", "failure_memory", "memory_"),
    ):
        for benchmark, expected in expected_by_benchmark.items():
            label = f"{benchmark}/{treatment}"
            root = Path(
                f"artifacts/corrected_prompt_v3_{benchmark}_gemini31pro_high_"
                f"32_31_{stem}_20260908"
            ).resolve()
            specs[label] = (root, expected, f"{pid_prefix}{benchmark}.pid")

    state_path = Path(args.state).resolve()
    log_path = Path(args.log).resolve()
    state_path.parent.mkdir(parents=True, exist_ok=True)
    previous_buckets: dict[str, int] = {}
    if state_path.exists():
        try:
            saved = json.loads(state_path.read_text(encoding="utf-8"))
            for label, modes in saved.get("cells", {}).items():
                for mode, values in modes.items():
                    previous_buckets[f"{label}/{mode}"] = (
                        int(values.get("completed", 0)) // args.report_step
                    )
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            previous_buckets = {}
    previous_signature: tuple[Any, ...] | None = None
    interval = args.start_seconds
    unhealthy_streak = 0

    while True:
        cells: dict[str, dict[str, dict[str, Any]]] = {}
        for label, (root, _expected, _pid_file) in specs.items():
            cells[label] = {}
            for mode in MODES:
                rows = _rows(root, mode)
                cells[label][mode] = {
                    "completed": len(rows),
                    "solved": sum(bool(row.get("strict_success")) for row in rows),
                    "cost_usd": sum(float(row.get("total_api_cost_usd", 0.0)) for row in rows),
                }

        runner_pids = {
            label: _pid(runtime / pid_file)
            for label, (_root, _expected, pid_file) in specs.items()
        }
        process_alive = {
            label: bool(pid is not None and _alive(pid))
            for label, pid in runner_pids.items()
        }
        replica_pid = _pid(runtime / "retriever_gpu01.pid")
        balancer_pid = _pid(runtime / "retriever_load_balancer.pid")
        services_alive = {
            "gpu01": bool(
                replica_pid is not None
                and _alive(replica_pid)
                and _tcp_open("127.0.0.1", 18004)
            ),
            "gpu23": _tcp_open("127.0.0.1", 18003),
            "balancer": bool(
                balancer_pid is not None
                and _alive(balancer_pid)
                and _tcp_open("127.0.0.1", 18005)
            ),
        }
        complete = all(
            cells[label][mode]["completed"] == expected
            for label, (_root, expected, _pid_file) in specs.items()
            for mode in MODES
        )
        events: list[dict[str, Any]] = []
        buckets: dict[str, int] = {}
        for label, (_root, expected, _pid_file) in specs.items():
            for mode in MODES:
                key = f"{label}/{mode}"
                value = cells[label][mode]["completed"]
                bucket = value // args.report_step
                buckets[key] = bucket
                if bucket > previous_buckets.get(key, 0):
                    events.append({
                        "cell": key,
                        "completed": value,
                        "expected": expected,
                        "solved": cells[label][mode]["solved"],
                        "cost_usd": cells[label][mode]["cost_usd"],
                        "report_boundary": min(bucket * args.report_step, expected),
                    })
        previous_buckets = buckets

        all_expected_runners_accounted = all(
            process_alive[label]
            or all(cells[label][mode]["completed"] == specs[label][1] for mode in MODES)
            for label in specs
        )
        healthy = all(services_alive.values()) and all_expected_runners_accounted
        unhealthy_streak = 0 if healthy else unhealthy_streak + 1
        terminal_unhealthy = unhealthy_streak >= args.failure_threshold
        total = sum(
            mode["completed"] for group in cells.values() for mode in group.values()
        )
        signature = (
            tuple(sorted(buckets.items())),
            tuple(sorted(process_alive.items())),
            tuple(sorted(services_alive.items())),
        )
        interval = (
            min(args.max_seconds, interval * 2)
            if previous_signature is not None and signature == previous_signature
            else args.start_seconds
        )
        previous_signature = signature
        payload = {
            "observed_at_unix_s": time.time(),
            "cells": cells,
            "total_completed": total,
            "expected_total": 2100,
            "runner_pids": runner_pids,
            "runner_alive": process_alive,
            "services_alive": services_alive,
            "healthy": healthy,
            "unhealthy_streak": unhealthy_streak,
            "failure_threshold": args.failure_threshold,
            "terminal_unhealthy": terminal_unhealthy,
            "complete": complete,
            "events": events,
            "next_poll_seconds": interval,
        }
        _atomic_json(state_path, payload)
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
        if events or complete or not healthy:
            print(json.dumps(payload, ensure_ascii=False), flush=True)
        if complete or terminal_unhealthy:
            return
        time.sleep(interval)


if __name__ == "__main__":
    main()
