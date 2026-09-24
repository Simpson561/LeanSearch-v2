#!/usr/bin/env python3
"""Read-only, dynamically backed-off monitor for the FATE-H Table-3 run."""

from __future__ import annotations

import argparse
import json
import os
import signal
import time
from pathlib import Path
from typing import Any


CELL_DIRS = (
    ("no_retrieval", "none"),
    ("leansearch_standard", "standard"),
    ("graph_standard", "graph"),
    ("leansearch_reasoning", "reasoning_adaptive"),
    ("graph_reasoning", "graph_reasoning_adaptive"),
)


def _line_count(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open("rb") as handle:
        return sum(1 for line in handle if line.strip())


def _process_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except (ProcessLookupError, PermissionError):
        return False
    return True


def _atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def _last_event_status(path: Path) -> str | None:
    if not path.exists():
        return None
    last = ""
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                last = line
    if not last:
        return None
    return str(json.loads(last).get("status"))


def _snapshot(root: Path, runner_pid: int, retriever_pid: int) -> dict[str, Any]:
    counts = {
        label: _line_count(root / directory / "per_problem.jsonl")
        for label, directory in CELL_DIRS
    }
    active = next((label for label, _ in CELL_DIRS if counts[label] < 100), None)
    active_n = counts.get(active, 100) if active else 100
    runner_alive = _process_alive(runner_pid)
    retriever_alive = _process_alive(retriever_pid)
    last_status = _last_event_status(root / "api_call_events.jsonl")
    healthy = runner_alive and retriever_alive and last_status in {"ok", "cancelled"}
    return {
        "observed_at_unix_s": time.time(),
        "counts": counts,
        "active_cell": active,
        "active_n": active_n,
        "checkpoint": (active_n // 10) * 10,
        "api_events": _line_count(root / "api_call_events.jsonl"),
        "runner_alive": runner_alive,
        "retriever_alive": retriever_alive,
        "last_event_status": last_status,
        "healthy": healthy,
        "complete": all(value == 100 for value in counts.values()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--state", required=True, type=Path)
    parser.add_argument("--pid-file", required=True, type=Path)
    parser.add_argument("--runner-pid", required=True, type=int)
    parser.add_argument("--retriever-pid", required=True, type=int)
    parser.add_argument("--start-seconds", type=int, default=90)
    parser.add_argument("--max-seconds", type=int, default=1800)
    args = parser.parse_args()

    if args.start_seconds < 1 or args.max_seconds < args.start_seconds:
        raise ValueError("invalid monitor interval bounds")

    args.pid_file.parent.mkdir(parents=True, exist_ok=True)
    args.pid_file.write_text(f"{os.getpid()}\n", encoding="utf-8")
    stopping = False

    def _stop(_signum: int, _frame: Any) -> None:
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)

    interval = args.start_seconds
    previous_cell: str | None = None
    try:
        while not stopping:
            time.sleep(interval)
            snapshot = _snapshot(
                args.root.resolve(), args.runner_pid, args.retriever_pid
            )
            snapshot["poll_interval_seconds"] = interval
            snapshot["mode_transition"] = (
                previous_cell is not None
                and snapshot["active_cell"] != previous_cell
            )
            _atomic_json(args.state.resolve(), snapshot)
            print(json.dumps(snapshot, ensure_ascii=False), flush=True)
            previous_cell = snapshot["active_cell"]
            if snapshot["complete"]:
                break
            if snapshot["healthy"]:
                interval = min(args.max_seconds, interval * 2)
            else:
                interval = args.start_seconds
    finally:
        try:
            args.pid_file.unlink()
        except FileNotFoundError:
            pass


if __name__ == "__main__":
    main()
