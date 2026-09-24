from __future__ import annotations

import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from migrate_lean_imo_none_resume import _normalize_for_target


def test_reused_record_is_retagged_for_target_stage() -> None:
    source = {
        "stage": "basic_pass128",
        "split": "test",
        "config_hash": "source-hash",
        "problem_id": "PBBasic001",
        "system": "compiler_only",
        "sample_index": 0,
        "final_proof": "by omega",
    }

    normalized = _normalize_for_target(source, target_hash="target-hash")

    assert normalized == {
        **source,
        "stage": "basic10_pass32",
        "split": "test",
        "config_hash": "target-hash",
    }
    assert source["stage"] == "basic_pass128"
    assert source["config_hash"] == "source-hash"
