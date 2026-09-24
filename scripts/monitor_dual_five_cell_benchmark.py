#!/usr/bin/env python3
"""Dynamically poll two sequential five-cell benchmark runs."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time
from typing import Any


MODES = (
    "none", "standard", "graph", "reasoning_adaptive", "graph_reasoning_adaptive",
)


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


def _count(root: Path, mode: str) -> int:
    path = root / mode / "per_problem.jsonl"
    if not path.exists():
        return 0
    return sum(bool(line.strip()) for line in path.read_text(encoding="utf-8").splitlines())


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--first-root", required=True)
    parser.add_argument("--second-root", required=True)
    parser.add_argument("--first-label", default="first")
    parser.add_argument("--second-label", default="second")
    parser.add_argument("--expected-n", type=int, required=True)
    parser.add_argument("--runner-pid", type=int, required=True)
    parser.add_argument("--required-pid", type=int, action="append", default=[])
    parser.add_argument("--state", required=True)
    parser.add_argument("--log", required=True)
    parser.add_argument("--start-seconds", type=int, default=90)
    parser.add_argument("--max-seconds", type=int, default=1800)
    parser.add_argument("--report-step", type=int, default=10)
    args = parser.parse_args()
    if args.expected_n < 1 or args.report_step < 1:
        parser.error("expected-n and report-step must be positive")

    roots = (Path(args.first_root).resolve(), Path(args.second_root).resolve())
    labels = (args.first_label, args.second_label)
    state_path = Path(args.state).resolve()
    log_path = Path(args.log).resolve()
    state_path.parent.mkdir(parents=True, exist_ok=True)
    interval = args.start_seconds
    previous: tuple[Any, ...] | None = None

    while True:
        counts = [
            {mode: _count(root, mode) for mode in MODES}
            for root in roots
        ]
        runner_alive = _alive(args.runner_pid)
        required_alive = {str(pid): _alive(pid) for pid in args.required_pid}
        complete = all(
            value == args.expected_n
            for benchmark in counts
            for value in benchmark.values()
        )
        total_rows = sum(value for benchmark in counts for value in benchmark.values())
        # A single new row is routine progress, not a report-worthy state change.
        # Reset the interval only on each configured reporting boundary.
        signature = (
            total_rows // args.report_step,
            runner_alive,
            tuple(required_alive.items()),
        )
        if previous is not None and signature == previous:
            interval = min(args.max_seconds, interval * 2)
        else:
            interval = args.start_seconds
        previous = signature
        payload = {
            "observed_at_unix_s": time.time(),
            labels[0]: counts[0],
            labels[1]: counts[1],
            "total_completed_rows": total_rows,
            "runner_alive": runner_alive,
            "required_processes_alive": required_alive,
            "healthy": runner_alive and all(required_alive.values()),
            "complete": complete,
            "next_poll_seconds": interval,
        }
        _atomic_json(state_path, payload)
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
        if complete or not payload["healthy"]:
            return
        time.sleep(interval)


if __name__ == "__main__":
    main()
