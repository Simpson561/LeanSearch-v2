"""Reproduce the LeanSearch v2 rows of Table 3 (Prove task on FATE-H and
MathlibMPR-Prop).

Runs the simple reflection loop against a running standard-mode retriever
endpoint and an in-process Lean 4 REPL (lean-interact). Two retriever
configurations are evaluated by default, matching the LSv2 rows of Table 3:

  - standard  : per-reflection-round query → /search; matches the paper's
                LSv2 (standard mode) row.
  - graph     : standard-mode reflection contract with graph augmentation and
                qwen_ppr_zscore rank fusion enabled for every search query.
  - reasoning : one-shot reasoning prefetch on the theorem statement;
                matches the paper's LSv2 (reasoning mode) row.

Pass `--retriever-modes none` to additionally produce the no-retrieval
baseline row (paper's "no retrieval" row).

Datasets (CLI):
  --benchmark fate_h            -> benchmark/FATE-H.jsonl (100 problems)
  --benchmark mathlibmpr_prop   -> benchmark/MathlibMPR.json filtered to
                                   MathlibMPR_Prop_ids.txt (50 problems)
  --benchmark all               -> both, scored separately

Outputs (default `reports/prove/<benchmark>_<mode>/`):
  - per_problem.jsonl   one record per problem with full attempt history
  - summary.json        {n, solved, success_rate}
  - prints the Table-3-style summary on stdout

Requires:
  - LLM API key (env var named by `llm.api_key_env` in config.yaml)
  - lean-interact + a Lean 4 toolchain reachable on PATH; install with
    `pip install -e '.[lean]'`. Pass `--dry-run` to skip Lean verification
    (useful for exercising the LLM / retriever path without a Lean install).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tqdm.asyncio import tqdm_asyncio

from leansearchv2 import StandardClient
from leansearchv2.config import get
from leansearchv2.prove import LeanInteractVerifier, ProveLLMs, ProveProblem, run_prove


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_FATE_H = REPO_ROOT / "benchmark" / "FATE-H.jsonl"
DEFAULT_MPR = REPO_ROOT / "benchmark" / "MathlibMPR.json"
DEFAULT_MPR_IDS = REPO_ROOT / "benchmark" / "MathlibMPR_Prop_ids.txt"
DEFAULT_OUTPUT = REPO_ROOT / "reports" / "prove"


log = logging.getLogger("reproduce_prove")


def _llm_clients(llms: ProveLLMs) -> list[Any]:
    clients: list[Any] = [llms.prover, llms.query]
    if llms.reasoning is not None:
        clients.extend([llms.reasoning.sketch, llms.reasoning.filter, llms.reasoning.judge])
    unique: dict[int, Any] = {}
    for client in clients:
        unique[id(client)] = client
    return list(unique.values())


def _usage_snapshot(llms: ProveLLMs) -> dict[str, int]:
    total = {
        "requests": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": 0,
    }
    for client in _llm_clients(llms):
        snapshot = client.usage_snapshot()
        for key in total:
            total[key] += int(snapshot.get(key, 0))
    return total


def _usage_delta(after: dict[str, int], before: dict[str, int]) -> dict[str, int]:
    return {key: int(after.get(key, 0)) - int(before.get(key, 0)) for key in after}


def _usage_add(left: dict[str, int], right: dict[str, int]) -> dict[str, int]:
    keys = set(left) | set(right)
    return {key: int(left.get(key, 0)) + int(right.get(key, 0)) for key in keys}


def _api_cost_usd(
    usage: dict[str, int],
    *,
    input_per_mtok: float,
    output_per_mtok: float,
) -> float:
    # This experiment does not enable prompt caching. Keep the cache fields in
    # the artifact and price them defensively at the published 5m-write (1.25x)
    # and cache-hit (0.1x) multipliers should a provider apply caching anyway.
    return (
        usage["input_tokens"] * input_per_mtok
        + usage["output_tokens"] * output_per_mtok
        + usage["cache_creation_input_tokens"] * input_per_mtok * 1.25
        + usage["cache_read_input_tokens"] * input_per_mtok * 0.1
    ) / 1_000_000


def _atomic_write_json(path: Path, payload: Any) -> None:
    """Durably replace a small JSON checkpoint without exposing partial JSON."""
    tmp_path = path.with_name(f".{path.name}.tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    os.replace(tmp_path, path)


def _cell_summary(
    *,
    benchmark_name: str,
    retriever_mode: str,
    search_top_k: int,
    problem_offset: int,
    problems: list[ProveProblem],
    results: list[dict[str, Any]],
    llms: ProveLLMs,
    usage: dict[str, int],
    input_cost_per_mtok: float,
    output_cost_per_mtok: float,
    complete: bool,
    strict_integrity: bool,
) -> dict[str, Any]:
    n_solved = sum(1 for r in results if r["success"])
    n_strict_solved = sum(1 for r in results if r.get("strict_success", False))
    api_cost = _api_cost_usd(
        usage,
        input_per_mtok=input_cost_per_mtok,
        output_per_mtok=output_cost_per_mtok,
    )
    return {
        "benchmark": benchmark_name,
        "retriever_mode": retriever_mode,
        "search_top_k": search_top_k,
        "problem_offset": problem_offset,
        "problem_ids": [p.problem_id for p in problems],
        "target_n": len(problems),
        "complete": complete,
        "validation_mode": "fate_strict" if strict_integrity else "paper_raw",
        "strict_integrity_enforced": strict_integrity,
        "n": len(results),
        "solved": n_solved,
        "success_rate": n_solved / max(len(results), 1),
        "strict_solved": n_strict_solved,
        "strict_success_rate": n_strict_solved / max(len(results), 1),
        "llm": {
            "profile": llms.prover.profile,
            "provider": llms.prover.provider,
            "model": llms.prover.model,
        },
        "api_usage": usage,
        "api_pricing_usd_per_mtok": {
            "input": input_cost_per_mtok,
            "output": output_cost_per_mtok,
        },
        "api_cost_usd": api_cost,
        "avg_api_cost_per_problem_usd": api_cost / max(len(results), 1),
    }


def _load_fate_h(path: Path) -> list[ProveProblem]:
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    out: list[ProveProblem] = []
    for r in rows:
        header = r.get("header", "")
        out.append(ProveProblem(
            problem_id=r.get("name") or r.get("problem_id") or f"row_{len(out)}",
            formal_statement=(header + r["formal_statement"]).strip(),
            informal_statement=r.get("informal_statement", ""),
            header=header,
        ))
    return out


def _load_mathlibmpr_prop(json_path: Path, ids_path: Path) -> list[ProveProblem]:
    by_id = {r["id"]: r for r in json.loads(json_path.read_text())}
    ids: list[str] = []
    for line in ids_path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            ids.append(line)
    out: list[ProveProblem] = []
    for mid in ids:
        r = by_id.get(mid)
        if r is None:
            log.warning(f"missing id {mid} in MathlibMPR.json")
            continue
        out.append(ProveProblem(
            problem_id=mid,
            formal_statement=r["formal_statement"],
            informal_statement=r.get("NL_main_result", ""),
            header="",
        ))
    return out


def _select_problems(
    problems: list[ProveProblem],
    *,
    offset: int,
    limit: int | None,
    smoke: bool,
) -> list[ProveProblem]:
    """Apply a stable zero-based benchmark slice.

    ``offset=5`` is the approval-gated continuation after a five-problem
    pilot: it selects problems 6..N without repeating any paid pilot calls.
    """
    selected = problems[offset:]
    if smoke:
        selected = selected[:3]
    if limit is not None:
        selected = selected[:limit]
    return selected


class _DryRunVerifier:
    """No-op verifier; the first attempt is always reported as failed so
    each problem produces a single trial record without invoking Lean."""

    async def verify(self, code: str, timeout_s: int = 600):
        from leansearchv2.prove.verifier import VerifyResult
        return VerifyResult(complete=False, error_msg="(dry-run: verifier disabled)", has_sorry=False)

    async def close(self) -> None:
        pass


async def _run_problem(
    problem: ProveProblem,
    *,
    llms: ProveLLMs,
    retriever: StandardClient | None,
    verifier,
    retriever_mode: str,
    reflection_rounds: int,
    search_top_k: int,
    sem: asyncio.Semaphore,
    verify_timeout_s: int,
    strict_integrity: bool,
) -> dict[str, Any]:
    async with sem:
        try:
            result = await run_prove(
                problem,
                llms,
                retriever,
                verifier,
                retriever_mode=retriever_mode,
                reflection_rounds=reflection_rounds,
                search_top_k=search_top_k,
                verify_timeout_s=verify_timeout_s,
                strict_integrity=strict_integrity,
            )
            return result.to_dict()
        except Exception as e:
            log.warning(f"FAIL {problem.problem_id}: {type(e).__name__}: {e}")
            return {
                "id": problem.problem_id,
                "success": False,
                "rounds_used": 0,
                "retriever_mode": retriever_mode,
                "final_error": f"{type(e).__name__}: {e}",
                "statement_prefix_valid": False,
                "proof_integrity_valid": False,
                "validation_mode": "fate_strict" if strict_integrity else "paper_raw",
                "strict_success": False,
                "attempts": [],
            }


async def run_one_cell(
    *,
    benchmark_name: str,
    problems: list[ProveProblem],
    retriever_mode: str,
    llms: ProveLLMs,
    retriever: StandardClient | None,
    verifier,
    reflection_rounds: int,
    search_top_k: int,
    parallelism: int,
    verify_timeout_s: int,
    output_dir: Path,
    input_cost_per_mtok: float,
    output_cost_per_mtok: float,
    problem_offset: int,
    strict_integrity: bool,
    resume: bool,
) -> dict[str, Any]:
    cell_dir = output_dir / f"{benchmark_name}_{retriever_mode}"
    cell_dir.mkdir(parents=True, exist_ok=True)
    log.info(f"== {benchmark_name} / retriever_mode={retriever_mode} : {len(problems)} problems ==")
    per_problem_path = cell_dir / "per_problem.jsonl"
    checkpoint_path = cell_dir / "checkpoint.json"
    results: list[dict[str, Any]] = []
    base_usage = {key: 0 for key in _usage_snapshot(llms)}

    if resume and per_problem_path.exists():
        results = [
            json.loads(line)
            for line in per_problem_path.read_text().splitlines()
            if line.strip()
        ]
        expected_ids = {problem.problem_id for problem in problems}
        completed_ids = [str(result.get("id", "")) for result in results]
        if len(completed_ids) != len(set(completed_ids)):
            raise ValueError(f"duplicate problem ids in {per_problem_path}")
        unexpected = sorted(set(completed_ids) - expected_ids)
        if unexpected:
            raise ValueError(
                f"resume artifact contains ids outside the selected benchmark slice: {unexpected}"
            )
        if results:
            if not checkpoint_path.exists():
                raise ValueError(
                    f"cannot resume {per_problem_path}: checkpoint.json is missing"
                )
            checkpoint = json.loads(checkpoint_path.read_text())
            if int(checkpoint.get("n", -1)) != len(results):
                raise ValueError(
                    "cannot safely resume: checkpoint/result counts differ "
                    f"({checkpoint.get('n')} != {len(results)})"
                )
            base_usage = {
                key: int(value)
                for key, value in checkpoint.get("api_usage", {}).items()
            }
            log.info(
                "resuming %s/%s with %d/%d completed problems",
                benchmark_name,
                retriever_mode,
                len(results),
                len(problems),
            )

    completed_id_set = {str(result["id"]) for result in results}
    pending_problems = [p for p in problems if p.problem_id not in completed_id_set]
    usage_before = _usage_snapshot(llms)
    sem = asyncio.Semaphore(parallelism)
    tasks = [
        asyncio.create_task(_run_problem(
            p, llms=llms, retriever=retriever, verifier=verifier,
            retriever_mode=retriever_mode, reflection_rounds=reflection_rounds,
            search_top_k=search_top_k, sem=sem, verify_timeout_s=verify_timeout_s,
            strict_integrity=strict_integrity,
        ))
        for p in pending_problems
    ]
    if not resume:
        per_problem_path.write_text("")
    with per_problem_path.open("a") as result_file:
        for fut in tqdm_asyncio.as_completed(
            tasks, total=len(tasks), desc=f"{benchmark_name}/{retriever_mode}"
        ):
            result = await fut
            results.append(result)
            result_file.write(json.dumps(result, ensure_ascii=False) + "\n")
            result_file.flush()
            os.fsync(result_file.fileno())
            usage = _usage_add(
                base_usage,
                _usage_delta(_usage_snapshot(llms), usage_before),
            )
            checkpoint = _cell_summary(
                benchmark_name=benchmark_name,
                retriever_mode=retriever_mode,
                search_top_k=search_top_k,
                problem_offset=problem_offset,
                problems=problems,
                results=results,
                llms=llms,
                usage=usage,
                input_cost_per_mtok=input_cost_per_mtok,
                output_cost_per_mtok=output_cost_per_mtok,
                complete=False,
                strict_integrity=strict_integrity,
            )
            _atomic_write_json(checkpoint_path, checkpoint)

    usage = _usage_add(
        base_usage,
        _usage_delta(_usage_snapshot(llms), usage_before),
    )
    summary = _cell_summary(
        benchmark_name=benchmark_name,
        retriever_mode=retriever_mode,
        search_top_k=search_top_k,
        problem_offset=problem_offset,
        problems=problems,
        results=results,
        llms=llms,
        usage=usage,
        input_cost_per_mtok=input_cost_per_mtok,
        output_cost_per_mtok=output_cost_per_mtok,
        complete=True,
        strict_integrity=strict_integrity,
    )
    _atomic_write_json(cell_dir / "summary.json", summary)
    _atomic_write_json(checkpoint_path, summary)
    return summary


async def run(args: argparse.Namespace) -> int:
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    url = args.url or get("RETRIEVER_URL", "retriever", "url", default="http://localhost:8000")
    reflection_rounds = args.reflection_rounds if args.reflection_rounds is not None else int(
        get("PROVE_REFLECTION_ROUNDS", "prove", "reflection_rounds", default=8)
    )
    strict_integrity = args.strict_integrity
    if strict_integrity is None:
        configured = get(
            "PROVE_STRICT_INTEGRITY", "prove", "strict_integrity", default=False
        )
        if isinstance(configured, str):
            strict_integrity = configured.strip().lower() in ("1", "true", "yes", "on")
        else:
            strict_integrity = bool(configured)

    modes = args.retriever_modes.split(",")
    llms = ProveLLMs.from_config(with_reasoning="reasoning" in modes)
    retriever = StandardClient(url=url)
    if args.dry_run:
        verifier: Any = _DryRunVerifier()
    else:
        verifier = LeanInteractVerifier(
            project_dir=args.lean_project_dir,
            lean_version=args.lean_version,
        )

    benchmarks: list[tuple[str, list[ProveProblem]]] = []
    if args.benchmark in ("fate_h", "all"):
        problems = _select_problems(
            _load_fate_h(Path(args.fate_h_path)),
            offset=args.offset,
            limit=args.limit,
            smoke=args.smoke,
        )
        benchmarks.append(("fate_h", problems))
    if args.benchmark in ("mathlibmpr_prop", "all"):
        problems = _select_problems(
            _load_mathlibmpr_prop(Path(args.mpr_path), Path(args.mpr_ids_path)),
            offset=args.offset,
            limit=args.limit,
            smoke=args.smoke,
        )
        benchmarks.append(("mathlibmpr_prop", problems))

    summaries: list[dict] = []
    try:
        for bname, problems in benchmarks:
            for mode in modes:
                summaries.append(await run_one_cell(
                    benchmark_name=bname,
                    problems=problems,
                    retriever_mode=mode,
                    llms=llms,
                    retriever=retriever if mode != "none" else None,
                    verifier=verifier,
                    reflection_rounds=reflection_rounds,
                    search_top_k=args.search_top_k,
                    parallelism=args.parallelism,
                    verify_timeout_s=args.verify_timeout_s,
                    output_dir=output_dir,
                    input_cost_per_mtok=args.input_cost_per_mtok,
                    output_cost_per_mtok=args.output_cost_per_mtok,
                    problem_offset=args.offset,
                    strict_integrity=strict_integrity,
                    resume=args.resume,
                ))
    finally:
        try:
            await verifier.close()
        except Exception:
            pass

    (output_dir / "summary.json").write_text(json.dumps(summaries, indent=2))
    print()
    print(f"{'benchmark':<18} {'retriever_mode':<14} {'n':>4}  {'#solved':>8}  {'%':>6}  {'avg API cost':>14}")
    for s in summaries:
        print(
            f"{s['benchmark']:<18} {s['retriever_mode']:<14} {s['n']:>4}  "
            f"{s['solved']:>8}  {s['success_rate']*100:>5.1f}%  "
            f"${s['avg_api_cost_per_problem_usd']:>13.6f}"
        )
    print()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default=None,
                        help="Standard-mode endpoint (default: retriever.url from config)")
    parser.add_argument("--benchmark", choices=["fate_h", "mathlibmpr_prop", "all"], default="all")
    parser.add_argument("--retriever-modes", default="standard,reasoning",
                        help="Comma-separated subset of {none,standard,graph,reasoning}")
    parser.add_argument("--fate-h-path", default=str(DEFAULT_FATE_H))
    parser.add_argument("--mpr-path", default=str(DEFAULT_MPR))
    parser.add_argument("--mpr-ids-path", default=str(DEFAULT_MPR_IDS))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--parallelism", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None,
                        help="Use only the first N problems in each benchmark")
    parser.add_argument("--offset", type=int, default=0,
                        help="Skip the first N problems (use 5 after the five-problem pilot)")
    parser.add_argument("--reflection-rounds", type=int, default=None,
                        help="Override prove.reflection_rounds from config (default 8 per paper)")
    parser.add_argument("--search-top-k", type=int, default=10,
                        help="Number of retrieved results exposed to the prover per search query")
    parser.add_argument("--verify-timeout-s", type=int, default=600)
    parser.add_argument(
        "--strict-integrity",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Use the soundness-hardened prompts and reject modified prefixes, "
            "forbidden keywords, and extra top-level commands before Lean verification"
        ),
    )
    parser.add_argument("--lean-project-dir", default=None,
                        help="Path to a Lake project for lean-interact (default: temp project with Mathlib)")
    parser.add_argument("--lean-version", default=None,
                        help="Lean version when lean-project-dir is not given (default: v4.28.0-rc1)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Skip Lean verification (still calls LLM + retriever)")
    parser.add_argument("--smoke", action="store_true",
                        help="Process only the first 3 problems per benchmark")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume matching completed rows from per_problem.jsonl and checkpoint.json",
    )
    parser.add_argument("--input-cost-per-mtok", type=float, default=3.0,
                        help="LLM input price in USD per million tokens")
    parser.add_argument("--output-cost-per-mtok", type=float, default=15.0,
                        help="LLM output price in USD per million tokens")
    args = parser.parse_args()
    if args.search_top_k <= 0:
        parser.error("--search-top-k must be positive")
    if args.offset < 0:
        parser.error("--offset must be nonnegative")
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    return asyncio.run(run(args))


if __name__ == "__main__":
    sys.exit(main())
