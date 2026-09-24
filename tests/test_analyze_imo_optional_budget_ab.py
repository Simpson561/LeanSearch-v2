from __future__ import annotations

import hashlib
from pathlib import Path

import yaml

from analyze_imo_optional_budget_ab import (
    _first_success_rounds,
    _normalized_stage2_config,
)
from leansearchv2.minif2f_eval.artifacts import canonical_json_hash
from leansearchv2.minif2f_eval.schema import ProtocolConfig


def test_first_success_rounds_reports_total_and_proof_indices() -> None:
    record = {
        "events": [
            {
                "type": "model",
                "model_call_class": "retrieval_only",
                "proof_model_call_index": None,
            },
            {"type": "query", "result": {}},
            {
                "type": "model",
                "model_call_class": "proof_repair",
                "proof_model_call_index": 1,
            },
            {
                "type": "compiler",
                "result": {
                    "success": False,
                    "complete": False,
                    "has_sorry": False,
                    "rejected": False,
                    "failure_kind": "proof",
                },
            },
            {
                "type": "model",
                "model_call_class": "proof_repair",
                "proof_model_call_index": 2,
            },
            {
                "type": "compiler",
                "result": {
                    "success": True,
                    "complete": True,
                    "has_sorry": False,
                    "rejected": False,
                    "failure_kind": "none",
                },
            },
        ]
    }

    assert _first_success_rounds(record) == (3, 2)


def test_stage2_configs_are_frozen_and_differ_only_by_proof_budget() -> None:
    root = Path(__file__).resolve().parents[1]
    paths = [
        root
        / "configs/imo_advanced_gemini31pro_graph_a2_optional_separate40_noweb_20260810.yaml",
        root
        / "configs/imo_advanced_gemini31pro_graph_a2_optional_40_noweb_20260810.yaml",
    ]
    configs = [yaml.safe_load(path.read_text(encoding="utf-8")) for path in paths]
    protocols = [ProtocolConfig.from_dict(config["protocol"]) for config in configs]

    assert _normalized_stage2_config(configs[0]) == _normalized_stage2_config(
        configs[1]
    )
    assert protocols[0].max_model_calls_per_attempt == 40
    assert protocols[1].max_model_calls_per_attempt == 40
    assert protocols[0].max_proof_model_calls_per_attempt == 32
    assert protocols[1].max_proof_model_calls_per_attempt is None
    assert protocols[0].max_compiler_calls_per_attempt == 32
    assert protocols[1].max_compiler_calls_per_attempt == 32
    assert protocols[0].max_query_calls_per_attempt == 8
    assert protocols[1].max_query_calls_per_attempt == 8
    assert protocols[0].model["retrieval_context_policy"] == (
        protocols[1].model["retrieval_context_policy"]
    ) == "indexed_adopted_failed"
    assert hashlib.sha256(paths[0].read_bytes()).hexdigest() == (
        "72ef87fac3884737290d3d889e0a05a808dbc9a10b70e1e3ae75744b64dffa6b"
    )
    assert hashlib.sha256(paths[1].read_bytes()).hexdigest() == (
        "0fc53332f752614d071d366153bec226c2bda9a99be2a4ff9647e24a0ee9e428"
    )
    assert canonical_json_hash(protocols[0].to_dict()) == (
        "60a409252ce7786fc6b12ff968d98e3506e66ee999ad1174e66fbb164d5c37dc"
    )
    assert canonical_json_hash(protocols[1].to_dict()) == (
        "ce8fbf624ac747600b5747ea5a9c0718495456868456f47a777f2fd673e377ac"
    )
