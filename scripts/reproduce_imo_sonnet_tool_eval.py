#!/usr/bin/env python3
"""Run an approval-gated IMO-LeanProofBench Sonnet native-tool pilot."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import yaml

from leansearchv2.imo_eval.benchmark import load_imo_leanproofbench
from leansearchv2.imo_eval.prompts import (
    free_failure_memory_initial_messages,
    free_failure_memory_graph_expand_initial_messages,
    free_multiroute_initial_messages,
    initial_messages,
    structured_initial_messages,
    tools_for_system,
)
from leansearchv2.minif2f_eval.artifacts import canonical_json_hash
from leansearchv2.minif2f_eval.compiler import SubprocessLeanCompiler
from leansearchv2.minif2f_eval.model import (
    AnthropicVertexToolClient,
    GeminiVertexToolClient,
)
from leansearchv2.minif2f_eval.retrieval import LeanSearchQueryTool, query_mode_for_system
from leansearchv2.minif2f_eval.schema import ProtocolConfig
from leansearchv2.minif2f_eval.trajectory import AttemptRunner


USAGE_KEYS = (
    "input_tokens",
    "output_tokens",
    "cache_creation_input_tokens",
    "cache_read_input_tokens",
    "web_search_queries",
)


def _read_config(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("configuration must be a mapping")
    return payload


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_json(path: Path, payload: Any) -> None:
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _usage(records: list[dict[str, Any]]) -> dict[str, int]:
    total = {key: 0 for key in USAGE_KEYS}
    for record in records:
        usage = record.get("token_usage") or {}
        for key in total:
            total[key] += int(usage.get(key, 0))
    total["requests"] = sum(int(record.get("model_calls", 0)) for record in records)
    return total


def _summary(
    *,
    records: list[dict[str, Any]],
    problems: list[Any],
    config: dict[str, Any],
    protocol: ProtocolConfig,
    dataset_path: Path,
) -> dict[str, Any]:
    usage = _usage(records)
    stage2_summaries = [
        event
        for record in records
        for event in record.get("events") or []
        if event.get("type") == "stage2_budget_context_summary"
    ]
    experiment = config["experiment"]
    input_price = float(experiment["input_cost_per_mtok"])
    output_price = float(experiment["output_cost_per_mtok"])
    web_search_price = float(experiment.get("web_search_cost_per_1000_queries", 0.0))
    if protocol.model.get("provider") == "gemini_vertex":
        # Gemini's promptTokenCount includes implicitly cached tokens, whereas
        # Anthropic reports uncached input separately. Avoid charging Gemini's
        # cached prefix once at the full input rate and again at the 10% rate.
        uncached_input = max(
            usage["input_tokens"] - usage["cache_read_input_tokens"], 0
        )
        token_cost = (
            uncached_input * input_price
            + usage["output_tokens"] * output_price
            + usage["cache_read_input_tokens"] * input_price * 0.1
        ) / 1_000_000
    else:
        token_cost = (
            usage["input_tokens"] * input_price
            + usage["output_tokens"] * output_price
            + usage["cache_creation_input_tokens"] * input_price * 1.25
            + usage["cache_read_input_tokens"] * input_price * 0.1
        ) / 1_000_000
    web_search_cost = usage["web_search_queries"] * web_search_price / 1000
    cost = token_cost + web_search_cost
    solved = sum(bool(record.get("success")) for record in records)
    return {
        "benchmark": "IMO-LeanProofBench",
        "subset": config["dataset"]["subset"],
        "problem_ids": [problem.problem_id for problem in problems],
        "target_n": len(problems),
        "n": len(records),
        "complete": len(records) == len(problems),
        "solved": solved,
        "pass_at_1": solved / max(len(records), 1),
        "infrastructure_errors": sum(
            record.get("status") == "infrastructure_error" for record in records
        ),
        "system": experiment["system"],
        "model": {
            "provider": protocol.model.get("provider"),
            "name": protocol.model.get("served_model_name"),
            "effort": protocol.model.get("effort"),
            "thinking_level": protocol.model.get("thinking_level"),
            "google_search_enabled": bool(protocol.model.get("enable_google_search", False)),
            "max_tokens": protocol.max_tokens,
            "temperature": protocol.temperature,
            "top_p": protocol.top_p,
            "api_timeout_s": protocol.model.get("timeout_s"),
            "no_tool_response_attempts": protocol.model.get(
                "no_tool_response_attempts", 1
            ),
        },
        "budgets": {
            "max_model_calls_per_problem": protocol.max_model_calls_per_attempt,
            "max_proof_model_calls_per_problem": (
                protocol.max_proof_model_calls_per_attempt
            ),
            "max_compiler_calls_per_problem": protocol.max_compiler_calls_per_attempt,
            "max_query_calls_per_problem": protocol.max_query_calls_per_attempt,
            "max_graph_expand_calls_per_problem": protocol.retrieval.get(
                "max_graph_expand_calls_per_attempt", 0
            ),
            "query_top_k": protocol.query_top_k,
            "compiler_timeout_s": protocol.compiler_timeout_s,
            "attempt_timeout_s": protocol.attempt_timeout_s,
        },
        "retrieval": dict(protocol.retrieval),
        "repair_strategy": dict(protocol.repair_strategy),
        "compiler": dict(protocol.compiler),
        "api_usage": usage,
        "api_pricing_usd_per_mtok": {
            "input": input_price,
            "output": output_price,
        },
        "web_search_pricing_usd_per_1000_queries": web_search_price,
        "token_cost_usd": token_cost,
        "web_search_cost_usd": web_search_cost,
        "api_cost_usd": cost,
        "avg_api_cost_per_problem_usd": cost / max(len(records), 1),
        "tool_usage": {
            "proof_model_calls": sum(
                int(event.get("proof_model_calls", 0))
                for event in stage2_summaries
            ),
            "compiler_calls": sum(int(record.get("compiler_calls", 0)) for record in records),
            "query_calls": sum(int(record.get("query_calls", 0)) for record in records),
            "view_search_results_calls": sum(
                int(event.get("view_search_results_calls", 0))
                for event in stage2_summaries
            ),
            "graph_expand_calls": sum(
                sum(event.get("type") == "graph_expand" for event in record.get("events", []))
                for record in records
            ),
        },
        "dataset": {
            "path": str(dataset_path),
            "sha256": _file_sha256(dataset_path),
            "source_repo_commit": config["dataset"].get("source_repo_commit"),
        },
        "protocol_hash": canonical_json_hash(protocol.to_dict()),
    }


async def _run(args: argparse.Namespace) -> None:
    config_path = Path(args.config).resolve()
    config = _read_config(config_path)
    if args.no_tool_response_attempts is not None:
        config.setdefault("protocol", {}).setdefault("model", {})[
            "no_tool_response_attempts"
        ] = int(args.no_tool_response_attempts)
    if args.disable_stagnation_limit:
        config.setdefault("protocol", {})["stagnation_repeat_limit"] = None
    protocol = ProtocolConfig.from_dict(config["protocol"])
    dataset_path = Path(config["dataset"]["path"]).resolve()
    subset = str(config["dataset"].get("subset", "basic"))
    all_problems = load_imo_leanproofbench(dataset_path, subset=subset)
    experiment = config["experiment"]
    offset = int(args.offset if args.offset is not None else experiment.get("offset", 0))
    limit = int(args.limit if args.limit is not None else experiment.get("limit", 5))
    problems = all_problems[offset : offset + limit]
    if not problems:
        raise ValueError("selected IMO-LeanProofBench slice is empty")
    output_dir = Path(args.output or experiment["output_dir"]).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    trajectories_path = output_dir / "per_problem.jsonl"
    checkpoint_path = output_dir / "checkpoint.json"
    summary_path = output_dir / "summary.json"
    snapshot_path = output_dir / "config.snapshot.yaml"
    if not snapshot_path.exists():
        snapshot_path.write_text(
            yaml.safe_dump(config, sort_keys=False, allow_unicode=True),
            encoding="utf-8",
        )

    records: list[dict[str, Any]] = []
    if args.resume and trajectories_path.exists():
        records = [
            json.loads(line)
            for line in trajectories_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    elif trajectories_path.exists() and trajectories_path.stat().st_size:
        raise ValueError(f"output already contains trajectories; use --resume: {output_dir}")
    completed_ids = [str(record.get("problem_id", "")) for record in records]
    if len(completed_ids) != len(set(completed_ids)):
        raise ValueError("resume artifact contains duplicate problem IDs")
    selected_ids = {problem.problem_id for problem in problems}
    if not set(completed_ids).issubset(selected_ids):
        raise ValueError("resume artifact contains problems outside the selected slice")

    model_config = protocol.model
    provider = str(model_config.get("provider", "anthropic_vertex"))
    if provider == "anthropic_vertex":
        model = AnthropicVertexToolClient(
            project_id=str(model_config["project_id"]),
            region=str(model_config.get("region", "global")),
            model=str(model_config["served_model_name"]),
            timeout_s=float(model_config.get("timeout_s", 3600)),
            operation_retries=int(model_config.get("operation_retries", 0)),
            effort=str(model_config.get("effort", "high")),
        )
    elif provider == "gemini_vertex":
        model = GeminiVertexToolClient(
            project_id=str(model_config["project_id"]),
            region=str(model_config.get("region", "global")),
            model=str(model_config["served_model_name"]),
            timeout_s=float(model_config.get("timeout_s", 3600)),
            operation_retries=int(model_config.get("operation_retries", 0)),
            thinking_level=str(model_config.get("thinking_level", "HIGH")),
            enable_google_search=bool(model_config.get("enable_google_search", False)),
            credentials_file=model_config.get("credentials_file"),
        )
    else:
        raise ValueError(f"unsupported tool model provider: {provider}")
    compiler_config = protocol.compiler
    compiler = SubprocessLeanCompiler(
        compiler_config["project_dir"],
        lake_path=compiler_config.get("lake_path", "lake"),
        memory_hard_limit_mb=compiler_config.get("memory_hard_limit_mb"),
        max_output_bytes=int(compiler_config.get("max_output_bytes", 4 * 1024 * 1024)),
        use_os_sandbox=bool(compiler_config.get("use_os_sandbox", False)),
    )
    compiler.preflight()
    retrieval = protocol.retrieval
    system = str(experiment.get("system", "compiler_plus_graph_query"))
    query_tool = None
    if system != "compiler_only":
        query_tool = LeanSearchQueryTool(
            mode=query_mode_for_system(system),
            retriever_url=str(retrieval["base_url"]),
            query_top_k=protocol.query_top_k,
            timeout_s=float(retrieval.get("timeout_s", 600)),
            retrieve_k=int(retrieval.get("candidate_top_k_before_rerank", 50)),
            graph_initial_top_n=int(retrieval.get("candidate_top_k_before_rerank", 50)),
            graph_expand_m=int(retrieval.get("graph_expand_m", 200)),
            graph_final_top_k=int(retrieval.get("graph_final_top_k", 100)),
            rank_fusion=str(retrieval.get("rank_fusion", "qwen_ppr_zscore")),
            response_mode=str(retrieval.get("response_mode", "flat")),
            semantic_anchor_k=int(retrieval.get("semantic_anchor_k", 8)),
            graph_only_k=int(retrieval.get("graph_only_k", 4)),
            operation_retries=int(retrieval.get("operation_retries", 0)),
        )
    semaphore = asyncio.Semaphore(
        int(args.parallelism or experiment.get("parallelism", 4))
    )
    repair_mode = protocol.repair_strategy.get("mode", "free")
    if repair_mode == "structured":
        messages_builder = structured_initial_messages
    elif repair_mode == "free_multiroute":
        messages_builder = free_multiroute_initial_messages
    elif repair_mode == "free_failure_memory":
        messages_builder = (
            free_failure_memory_graph_expand_initial_messages
            if system in {
                "compiler_plus_graph_query_expand_g1",
                "compiler_plus_graph_query_expand_g2",
            }
            else free_failure_memory_initial_messages
        )
    else:
        messages_builder = initial_messages
    async def run_problem(problem: Any) -> dict[str, Any]:
        async with semaphore:
            runner = AttemptRunner(
                model=model,
                compiler=compiler,
                query_tool=query_tool,
                protocol=protocol,
                stage=f"imo_{subset}",
                initial_messages_builder=messages_builder,
                tool_definitions_builder=tools_for_system,
            )
            return (await runner.run(problem, system, int(args.sample_index))).to_dict()

    pending = [problem for problem in problems if problem.problem_id not in set(completed_ids)]
    tasks = [asyncio.create_task(run_problem(problem)) for problem in pending]
    try:
        with trajectories_path.open("a", encoding="utf-8") as handle:
            for future in asyncio.as_completed(tasks):
                record = await future
                records.append(record)
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
                checkpoint = _summary(
                    records=records,
                    problems=problems,
                    config=config,
                    protocol=protocol,
                    dataset_path=dataset_path,
                )
                _atomic_json(checkpoint_path, checkpoint)
                print(
                    f"{record['problem_id']}: success={record['success']} "
                    f"compile={record['compiler_calls']} search={record['query_calls']} "
                    f"expand={sum(event.get('type') == 'graph_expand' for event in record.get('events', []))} "
                    f"completed={len(records)}/{len(problems)}",
                    flush=True,
                )
    finally:
        await model.aclose()
    summary = _summary(
        records=records,
        problems=problems,
        config=config,
        protocol=protocol,
        dataset_path=dataset_path,
    )
    _atomic_json(summary_path, summary)
    _atomic_json(checkpoint_path, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default="configs/imo_basic_sonnet5_tool_graph_first5.yaml",
    )
    parser.add_argument("--output")
    parser.add_argument("--offset", type=int)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--parallelism", type=int)
    parser.add_argument("--sample-index", type=int, default=0)
    parser.add_argument("--no-tool-response-attempts", type=int)
    parser.add_argument("--disable-stagnation-limit", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    asyncio.run(_run(args))


if __name__ == "__main__":
    main()
