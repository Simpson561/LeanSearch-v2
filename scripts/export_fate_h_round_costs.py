#!/usr/bin/env python3
"""Export selected five-cell API cost by problem and proof round.

The durable event ledger remains the source of truth.  This exporter produces
compact, analysis-friendly CSV and JSON views without counting discarded or
abnormal trajectories.  Reasoning prefetch is kept as a separate stage and is
included in every cumulative proof-round cutoff, matching the frozen eval.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
from typing import Any, Iterable

from leansearchv2.prove.telemetry import USAGE_KEYS


CELL_DIRS = {
    "no_retrieval": "none",
    "leansearch_standard": "standard",
    "graph_standard": "graph",
    "leansearch_reasoning": "reasoning_adaptive",
    "graph_reasoning": "graph_reasoning_adaptive",
}
MAX_PROOF_ROUND = 31


def _benchmark(value: str) -> tuple[str, int]:
    benchmarks = {
        "mathlibmpr_prop": ("MathlibMPR-Prop", 50),
        "fate_h": ("FATE-H", 100),
        "lean_imo_basic": ("Lean-IMO-Bench Basic", 30),
        "lean_imo_advanced": ("Lean-IMO-Bench Advanced", 30),
    }
    return benchmarks[value]


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _blank_usage() -> dict[str, int]:
    return {key: 0 for key in USAGE_KEYS}


def _accumulate(target: dict[str, Any], event: dict[str, Any]) -> None:
    target["api_events"] += 1
    target["cost_usd"] += float(event.get("cost_usd", 0.0))
    usage = event.get("usage_delta") or {}
    for key in USAGE_KEYS:
        target[key] += int(usage.get(key, 0))


def _bucket() -> dict[str, Any]:
    return {"api_events": 0, "cost_usd": 0.0, **_blank_usage()}


def _csv_value(value: Any) -> Any:
    return "" if value is None else value


def _write_csv(path: Path, rows: Iterable[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: _csv_value(row.get(field)) for field in fields})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--benchmark",
        choices=(
            "mathlibmpr_prop",
            "fate_h",
            "lean_imo_basic",
            "lean_imo_advanced",
        ),
        default="fate_h",
    )
    parser.add_argument("--input", required=True)
    parser.add_argument("--output-json", required=True)
    parser.add_argument("--detail-csv", required=True)
    parser.add_argument("--summary-csv", required=True)
    args = parser.parse_args()

    benchmark_label, expected_n = _benchmark(args.benchmark)
    root = Path(args.input).resolve()
    detail: list[dict[str, Any]] = []
    summary: list[dict[str, Any]] = []
    audit_errors: list[str] = []

    for cell, directory in CELL_DIRS.items():
        rows = _jsonl(root / directory / "per_problem.jsonl")
        ids = [str(row.get("id")) for row in rows]
        if len(rows) != expected_n or len(set(ids)) != expected_n:
            audit_errors.append(
                f"{cell}: expected {expected_n} unique rows, found {len(rows)}"
            )

        aggregate: dict[tuple[str, int | None], dict[str, Any]] = defaultdict(_bucket)
        for row in rows:
            problem_id = str(row["id"])
            trajectory_id = str(row.get("usage_trajectory_id") or "")
            events = list(row.get("api_call_events") or [])
            if row.get("run_completed_normally") is not True or row.get("telemetry_valid") is not True:
                audit_errors.append(f"{cell}/{problem_id}: selected trajectory is not valid")
            if any(str(event.get("trajectory_id")) != trajectory_id for event in events):
                audit_errors.append(f"{cell}/{problem_id}: mixed trajectory ids")

            grouped: dict[tuple[str, int | None], dict[str, Any]] = defaultdict(_bucket)
            for event in events:
                phase = str(event.get("phase"))
                if phase == "reasoning_prefetch":
                    proof_round = None
                elif phase == "proof_stage" and event.get("proof_round") is not None:
                    proof_round = int(event["proof_round"])
                    if not 0 <= proof_round <= MAX_PROOF_ROUND:
                        audit_errors.append(
                            f"{cell}/{problem_id}: invalid proof round {proof_round}"
                        )
                else:
                    audit_errors.append(
                        f"{cell}/{problem_id}: unclassified API event {event.get('event_id')}"
                    )
                    continue
                _accumulate(grouped[(phase, proof_round)], event)
                _accumulate(aggregate[(phase, proof_round)], event)

            grouped_cost = sum(float(bucket["cost_usd"]) for bucket in grouped.values())
            row_cost = float(row.get("total_api_cost_usd", 0.0))
            if abs(grouped_cost - row_cost) > 1e-8:
                audit_errors.append(
                    f"{cell}/{problem_id}: grouped cost {grouped_cost} != row cost {row_cost}"
                )
            for (phase, proof_round), bucket in sorted(
                grouped.items(), key=lambda item: (-1 if item[0][1] is None else item[0][1])
            ):
                detail.append({
                    "cell": cell,
                    "mode": directory,
                    "problem_id": problem_id,
                    "trajectory_id": trajectory_id,
                    "phase": phase,
                    "proof_round": proof_round,
                    **bucket,
                })

        prefetch = aggregate[("reasoning_prefetch", None)]
        cumulative = dict(prefetch)
        summary.append({
            "cell": cell,
            "mode": directory,
            "phase": "reasoning_prefetch",
            "proof_round": None,
            **{f"incremental_{key}": value for key, value in prefetch.items()},
            **{f"cumulative_{key}": value for key, value in cumulative.items()},
        })
        for proof_round in range(MAX_PROOF_ROUND + 1):
            incremental = aggregate[("proof_stage", proof_round)]
            for key, value in incremental.items():
                cumulative[key] += value
            summary.append({
                "cell": cell,
                "mode": directory,
                "phase": "proof_stage",
                "proof_round": proof_round,
                **{f"incremental_{key}": value for key, value in incremental.items()},
                **{f"cumulative_{key}": value for key, value in cumulative.items()},
            })

        selected_total = sum(float(row.get("total_api_cost_usd", 0.0)) for row in rows)
        if abs(float(cumulative["cost_usd"]) - selected_total) > 1e-8:
            audit_errors.append(
                f"{cell}: cumulative round-31 cost {cumulative['cost_usd']} "
                f"!= selected total {selected_total}"
            )

    detail_fields = [
        "cell", "mode", "problem_id", "trajectory_id", "phase", "proof_round",
        "api_events", *USAGE_KEYS, "cost_usd",
    ]
    metric_fields = ["api_events", *USAGE_KEYS, "cost_usd"]
    summary_fields = [
        "cell", "mode", "phase", "proof_round",
        *[f"incremental_{key}" for key in metric_fields],
        *[f"cumulative_{key}" for key in metric_fields],
    ]
    detail_path = Path(args.detail_csv).resolve()
    summary_path = Path(args.summary_csv).resolve()
    _write_csv(detail_path, detail, detail_fields)
    _write_csv(summary_path, summary, summary_fields)

    payload = {
        "schema_version": 1,
        "benchmark": benchmark_label,
        "selected_trajectories_only": True,
        "n_per_cell": expected_n,
        "proof_rounds": [0, MAX_PROOF_ROUND],
        "prefetch_definition": (
            "reasoning_prefetch is separate from proof budget and included in every "
            "cumulative proof-round cutoff"
        ),
        "cost_definition": (
            "exact response-reported usage; Gemini 3.1 Pro reference rates; "
            "cancelled events carry zero usage and zero cost"
        ),
        "audit_pass": not audit_errors,
        "audit_errors": audit_errors,
        "detail_csv": str(detail_path),
        "summary_csv": str(summary_path),
        "detail_rows": len(detail),
        "summary_rows": len(summary),
        "summary": summary,
    }
    output = Path(args.output_json).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "audit_pass": payload["audit_pass"],
        "audit_errors": audit_errors,
        "detail_rows": len(detail),
        "summary_rows": len(summary),
        "output_json": str(output),
        "detail_csv": str(detail_path),
        "summary_csv": str(summary_path),
    }, ensure_ascii=False, indent=2))
    if audit_errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
