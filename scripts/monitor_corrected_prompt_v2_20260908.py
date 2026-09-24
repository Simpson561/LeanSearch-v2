#!/usr/bin/env python3
"""Monitor four corrected-prompt benchmark runners with adaptive polling."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any
from urllib.request import urlopen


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


def _count(root: Path, mode: str) -> int:
    path = root / mode / "per_problem.jsonl"
    if not path.exists():
        return 0
    return sum(bool(line.strip()) for line in path.read_text(encoding="utf-8").splitlines())


def _health(url: str) -> bool:
    try:
        with urlopen(url, timeout=20) as response:
            payload = json.load(response)
        return response.status == 200 and payload.get("status") == "ok"
    except Exception:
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
    args = parser.parse_args()

    runtime = Path(args.runtime).resolve()
    specs: dict[str, tuple[Path, int, str]] = {}
    expected_by_benchmark = {
        "mathlibmpr_prop": 50,
        "fate_h": 100,
        "lean_imo_basic": 30,
        "lean_imo_advanced": 30,
    }
    for treatment, stem, pid_prefix in (
        ("no_memory", "no_failure_memory", ""),
        ("memory", "failure_memory", "memory_"),
    ):
        for benchmark, expected in expected_by_benchmark.items():
            label = f"{benchmark}/{treatment}"
            root = Path(
                f"artifacts/corrected_prompt_v2_{benchmark}_gemini31pro_high_"
                f"query32_{stem}_20260908"
            ).resolve()
            specs[label] = (root, expected, f"{pid_prefix}{benchmark}.pid")
    state_path = Path(args.state).resolve()
    log_path = Path(args.log).resolve()
    state_path.parent.mkdir(parents=True, exist_ok=True)
    previous_buckets: dict[str, int] = {}
    previous_signature: tuple[Any, ...] | None = None
    interval = args.start_seconds

    while True:
        counts = {
            label: {mode: _count(root, mode) for mode in MODES}
            for label, (root, _expected, _pid_file) in specs.items()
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
            "gpu01": bool(replica_pid is not None and _alive(replica_pid)),
            "gpu23": _health("http://127.0.0.1:18003/health"),
            "balancer": bool(
                balancer_pid is not None
                and _alive(balancer_pid)
                and _health("http://127.0.0.1:18005/health")
            ),
        }
        complete = all(
            counts[label][mode] == expected
            for label, (_root, expected, _pid_file) in specs.items()
            for mode in MODES
        )
        events: list[dict[str, Any]] = []
        buckets: dict[str, int] = {}
        for label, (_root, expected, _pid_file) in specs.items():
            for mode in MODES:
                key = f"{label}/{mode}"
                value = counts[label][mode]
                bucket = value // args.report_step
                buckets[key] = bucket
                if bucket > previous_buckets.get(key, 0):
                    events.append({
                        "cell": key,
                        "completed": value,
                        "expected": expected,
                        "report_boundary": min(bucket * args.report_step, expected),
                    })
        previous_buckets = buckets

        all_expected_runners_accounted = all(
            process_alive[label]
            or all(counts[label][mode] == specs[label][1] for mode in MODES)
            for label in specs
        )
        healthy = all(services_alive.values()) and all_expected_runners_accounted
        total = sum(value for cell in counts.values() for value in cell.values())
        signature = (
            tuple(sorted(buckets.items())),
            tuple(sorted(process_alive.items())),
            tuple(sorted(services_alive.items())),
        )
        if previous_signature is not None and signature == previous_signature:
            interval = min(args.max_seconds, interval * 2)
        else:
            interval = args.start_seconds
        previous_signature = signature
        payload = {
            "observed_at_unix_s": time.time(),
            "counts": counts,
            "total_completed": total,
            "expected_total": 2100,
            "runner_pids": runner_pids,
            "runner_alive": process_alive,
            "services_alive": services_alive,
            "healthy": healthy,
            "complete": complete,
            "events": events,
            "next_poll_seconds": interval,
        }
        _atomic_json(state_path, payload)
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
        if events or complete or not healthy:
            print(json.dumps(payload, ensure_ascii=False), flush=True)
        if complete or not healthy:
            return
        time.sleep(interval)


if __name__ == "__main__":
    main()
