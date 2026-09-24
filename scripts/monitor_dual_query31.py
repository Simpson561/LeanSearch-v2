#!/usr/bin/env python3
"""Low-frequency health/progress monitor for the sequential query-31 run."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time
from typing import Any


MODES = ("none", "standard", "graph", "reasoning_adaptive", "graph_reasoning_adaptive")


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
    parser.add_argument("--mpr-root", required=True)
    parser.add_argument("--fate-root", required=True)
    parser.add_argument("--runner-pid", type=int, required=True)
    parser.add_argument("--retriever-pid", type=int, required=True)
    parser.add_argument("--state", required=True)
    parser.add_argument("--log", required=True)
    parser.add_argument("--start-seconds", type=int, default=90)
    parser.add_argument("--max-seconds", type=int, default=1800)
    args = parser.parse_args()

    mpr_root = Path(args.mpr_root).resolve()
    fate_root = Path(args.fate_root).resolve()
    state_path = Path(args.state).resolve()
    log_path = Path(args.log).resolve()
    state_path.parent.mkdir(parents=True, exist_ok=True)
    interval = args.start_seconds
    previous: tuple[Any, ...] | None = None

    while True:
        mpr = {mode: _count(mpr_root, mode) for mode in MODES}
        fate = {mode: _count(fate_root, mode) for mode in MODES}
        runner_alive = _alive(args.runner_pid)
        retriever_alive = _alive(args.retriever_pid)
        complete = all(value == 50 for value in mpr.values()) and all(
            value == 100 for value in fate.values()
        )
        signature = (*mpr.values(), *fate.values(), runner_alive, retriever_alive)
        if previous is not None and signature == previous:
            interval = min(args.max_seconds, interval * 2)
        else:
            interval = args.start_seconds
        previous = signature
        payload = {
            "observed_at_unix_s": time.time(),
            "mathlibmpr_prop": mpr,
            "fate_h": fate,
            "runner_alive": runner_alive,
            "retriever_alive": retriever_alive,
            "healthy": runner_alive and retriever_alive,
            "complete": complete,
            "next_poll_seconds": interval,
        }
        _atomic_json(state_path, payload)
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
        if complete or not runner_alive or not retriever_alive:
            return
        time.sleep(interval)


if __name__ == "__main__":
    main()
