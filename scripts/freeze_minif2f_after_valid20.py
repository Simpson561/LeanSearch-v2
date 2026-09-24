#!/usr/bin/env python3
"""Freeze the MiniF2F test protocol after the authorized valid-20 gate.

This orchestration-only entry point preserves the normal freeze checks while
redirecting the hard-coded ``valid_50_pass32`` predecessor to
``valid_20_pass16``.  It is intended only for runs where the operator has
explicitly decided to skip valid-50, and records that decision in the artifact
root for auditability.
"""

from __future__ import annotations

import argparse
import hashlib
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from reproduce_minif2f_qwen_tool_eval import _load_protocol, _read_mapping

from leansearchv2.minif2f_eval import runner
from leansearchv2.minif2f_eval.artifacts import AtomicArtifactStore
from leansearchv2.minif2f_eval.runtime import attest_runtime


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--artifact-root", required=True)
    parser.add_argument("--protocol", required=True)
    parser.add_argument("--identity-json", required=True)
    args = parser.parse_args()

    artifact_root = Path(args.artifact_root)
    protocol = _load_protocol(args.protocol)
    identity = _read_mapping(args.identity_json)
    live_attestation = attest_runtime(protocol)
    recorded_attestation = identity.get("runtime_attestation")
    if recorded_attestation is not None and recorded_attestation != live_attestation:
        raise ValueError("identity runtime_attestation differs from live services")
    identity["runtime_attestation"] = live_attestation

    store = AtomicArtifactStore(artifact_root)
    store.write_json("runtime_attestation.json", live_attestation)
    original_predecessor_gate = runner.require_completed_predecessor

    def valid20_predecessor_gate(*, predecessor: str, **kwargs: object) -> None:
        replacement = (
            "valid_20_pass16" if predecessor == "valid_50_pass32" else predecessor
        )
        original_predecessor_gate(predecessor=replacement, **kwargs)

    with patch.object(
        runner, "require_completed_predecessor", valid20_predecessor_gate
    ):
        frozen = runner.freeze_test_config(
            dataset_root=args.dataset_root,
            artifact_root=artifact_root,
            protocol=protocol,
            identity=identity,
        )

    valid20_summary = (
        artifact_root
        / "stages"
        / "valid_20_pass16"
        / runner.protocol_hash(protocol)
        / "summary.json"
    )
    if not valid20_summary.is_file():
        raise FileNotFoundError(
            "valid-20 completed its trajectory gate but lacks its canonical summary"
        )
    override = {
        "schema_version": 1,
        "status": "AUTHORIZED_VALID20_FREEZE_OVERRIDE",
        "reason": "operator explicitly requested skipping valid-50",
        "skipped_stage": "valid_50_pass32",
        "replacement_predecessor": "valid_20_pass16",
        "protocol_hash": runner.protocol_hash(protocol),
        "frozen_config_hash": frozen["frozen_config_hash"],
        "valid20_summary": {
            "path": valid20_summary.relative_to(artifact_root).as_posix(),
            "sha256": _sha256(valid20_summary),
        },
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    store.write_json("freeze_gate_override.json", override)
    print(frozen["frozen_config_hash"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
