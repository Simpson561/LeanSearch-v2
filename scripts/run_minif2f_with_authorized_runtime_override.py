#!/usr/bin/env python3
"""Run the frozen MiniF2F driver with one audited serving-only override.

This wrapper leaves the frozen protocol and evaluator fingerprint untouched.  It
independently attests the live services against a copy of the frozen protocol
whose vLLM batch-token value is changed, verifies prefix caching is present,
records the actual live attestation, and then presents the normalized frozen
attestation to the original driver.  No generation, prompt, tool, sampling, or
stage code is replaced.
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from typing import Any

import reproduce_minif2f_qwen_tool_eval as driver
from leansearchv2.minif2f_eval.artifacts import AtomicArtifactStore
from leansearchv2.minif2f_eval.runtime import attest_runtime as attest_live_runtime
from leansearchv2.minif2f_eval.schema import ProtocolConfig


AUTHORIZED_BATCHED_TOKENS = 16_384
AUTHORIZATION_NAME = "runtime_acceleration_authorization.json"
LIVE_ATTESTATION_NAME = "runtime_attestation_authorized_override.json"


def _arg_value(flag: str) -> str:
    try:
        return sys.argv[sys.argv.index(flag) + 1]
    except (ValueError, IndexError) as exc:
        raise SystemExit(f"required argument is missing: {flag}") from exc


def _flag_value(cmdline: list[str], flag: str) -> str | None:
    try:
        return cmdline[cmdline.index(flag) + 1]
    except (ValueError, IndexError):
        return None


def _normalized_for_frozen_comparison(
    live: dict[str, Any], frozen: dict[str, Any]
) -> dict[str, Any]:
    normalized = copy.deepcopy(live)
    cmdline = list(normalized["model"]["listener"]["cmdline"])
    if cmdline.count("--enable-prefix-caching") != 1:
        raise RuntimeError("authorized runtime must enable prefix caching exactly once")
    cmdline.remove("--enable-prefix-caching")
    batch_index = cmdline.index("--max-num-batched-tokens") + 1
    cmdline[batch_index] = _flag_value(
        frozen["model"]["listener"]["cmdline"],
        "--max-num-batched-tokens",
    )
    normalized["model"]["listener"]["cmdline"] = cmdline
    return normalized


def main() -> int:
    frozen_path = Path(_arg_value("--frozen-config")).resolve()
    artifact_root = Path(_arg_value("--artifact-root")).resolve()
    authorization_path = artifact_root / AUTHORIZATION_NAME
    authorization = json.loads(authorization_path.read_text(encoding="utf-8"))
    if authorization.get("status") != "USER_AUTHORIZED_SERVING_ONLY_OVERRIDE":
        raise RuntimeError("runtime acceleration authorization is absent or invalid")
    expected_changes = authorization.get("changes") or {}
    if expected_changes != {
        "enable_prefix_caching": True,
        "vllm_max_num_batched_tokens_before": 8192,
        "vllm_max_num_batched_tokens_after": AUTHORIZED_BATCHED_TOKENS,
    }:
        raise RuntimeError("runtime acceleration authorization has unexpected changes")

    frozen_protocol, frozen_payload = driver.load_frozen_test_config(frozen_path)
    frozen_attestation = frozen_payload["identity"]["runtime_attestation"]
    accelerated_payload = frozen_protocol.to_dict()
    accelerated_payload["model"] = dict(accelerated_payload["model"])
    accelerated_payload["model"][
        "vllm_max_num_batched_tokens"
    ] = AUTHORIZED_BATCHED_TOKENS
    accelerated_protocol = ProtocolConfig.from_dict(accelerated_payload)

    def authorized_attest_runtime(protocol: ProtocolConfig) -> dict[str, Any]:
        if protocol.to_dict() != frozen_protocol.to_dict():
            raise RuntimeError("driver protocol differs from the authorized frozen protocol")
        live = attest_live_runtime(accelerated_protocol)
        cmdline = live["model"]["listener"]["cmdline"]
        if _flag_value(cmdline, "--max-num-batched-tokens") != str(
            AUTHORIZED_BATCHED_TOKENS
        ):
            raise RuntimeError("live batched-token setting differs from authorization")
        normalized = _normalized_for_frozen_comparison(live, frozen_attestation)
        if normalized != frozen_attestation:
            AtomicArtifactStore(artifact_root).write_json(
                "runtime_attestation_authorized_override_rejected.json", live
            )
            raise RuntimeError(
                "live runtime differs from frozen identity beyond authorized serving flags"
            )
        AtomicArtifactStore(artifact_root).write_json(LIVE_ATTESTATION_NAME, live)
        return frozen_attestation

    driver.attest_runtime = authorized_attest_runtime
    return int(driver.main())


if __name__ == "__main__":
    raise SystemExit(main())
