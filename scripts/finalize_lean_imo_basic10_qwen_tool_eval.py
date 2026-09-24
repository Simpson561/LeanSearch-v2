#!/usr/bin/env python3
"""Finalize the frozen first-10 LEAN-IMO stage with the matching cohort."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import reproduce_lean_imo_basic_qwen_tool_eval as evaluator
from leansearchv2.minif2f_eval import runner as common_runner


_load_all_problems = evaluator.load_lean_imo_basic


def _load_basic10(root: str | Path, split: str):
    problems = _load_all_problems(root, split)
    if split == "test":
        return problems[:10]
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument("--frozen-config", type=Path, required=True)
    args = parser.parse_args()

    protocol, frozen = common_runner.load_frozen_test_config(args.frozen_config)
    if frozen.get("test_stage") != {
        "name": "basic10_pass32",
        "split": "test",
        "problem_count": 10,
        "samples_per_problem": 32,
        "requires_frozen_config": True,
    }:
        raise ValueError("frozen test stage is not the first-10 Basic pass@32 stage")
    if protocol.execution_fingerprint != evaluator.current_execution_fingerprint():
        raise ValueError("frozen evaluator fingerprint differs from current source")

    evaluator.load_lean_imo_basic = _load_basic10
    evaluator._install_dataset_adapter()
    return evaluator.cmd_finalize(args)


if __name__ == "__main__":
    raise SystemExit(main())
