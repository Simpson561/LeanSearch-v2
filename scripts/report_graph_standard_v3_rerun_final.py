"""Validate and report the 2026-09-18 Graph Standard rerun without API calls."""

import hashlib
import json
from pathlib import Path

import reproduce_mathlibmpr_prop_gemini31pro_a2_table3 as runner
import score_corrected_prompt_v3_checkpoint as prior
from score_graph_standard_v3_rerun_checkpoint import rerun_root


def main() -> None:
    runtime = prior.ARTIFACTS / "runtime_graph_standard_v3_rerun_20260918"
    source_paths = {
        "runner": Path(runner.__file__),
        "prove_runner": prior.ROOT / "src/leansearchv2/prove/run.py",
        "prove_verifier": prior.ROOT / "src/leansearchv2/prove/verifier.py",
        "prove_prompts": prior.ROOT / "src/leansearchv2/prove/prompts.py",
        "prove_integrity": prior.ROOT / "src/leansearchv2/prove/integrity.py",
        "reasoning_runner": prior.ROOT / "src/leansearchv2/reasoning/run.py",
    }
    results = []
    selected_total = ledger_total = 0.0
    for benchmark, n in prior.EXPECTED.items():
        if benchmark == "fate_h":
            problems, benchmark_path = runner._load_fate_h(), runner.FATE_H
        elif benchmark == "mathlibmpr_prop":
            problems, benchmark_path = runner._load_mathlibmpr_prop(), runner.MPR
        else:
            problems = runner._load_lean_imo(benchmark.removeprefix("lean_imo_"))
            benchmark_path = runner.LEAN_IMO
        expected_ids = {problem.problem_id for problem in problems}
        assert len(expected_ids) == n
        for memory in (False, True):
            root = rerun_root(benchmark, memory)
            manifest = json.loads((root / "run_manifest.json").read_text())
            assert manifest["modes"] == ["graph"]
            assert set(manifest["problem_ids"]) == expected_ids
            protocol = manifest["protocol"]
            assert protocol["proof_stage"]["max_model_calls"] == 63
            assert protocol["proof_stage"]["max_query_actions"] == 31
            assert protocol["proof_stage"]["max_compiler_calls"] == 32
            assert protocol["validation_mode"] == "integrity_strict"
            assert protocol["prompt_version"] == "strict_v3_1_contextual_body_repair"
            assert protocol["failure_memory"]["enabled"] is memory
            assert hashlib.sha256(benchmark_path.read_bytes()).hexdigest() == manifest["provenance"]["benchmark_sha256"]
            if benchmark == "mathlibmpr_prop":
                assert hashlib.sha256(runner.MPR_IDS.read_bytes()).hexdigest() == manifest["provenance"]["ids_sha256"]
            for key, path in source_paths.items():
                assert hashlib.sha256(path.read_bytes()).hexdigest() == manifest["provenance"][key + "_sha256"]

            rows = prior._jsonl(root / "graph/per_problem.jsonl")
            assert len(rows) == n and {str(row["id"]) for row in rows} == expected_ids
            assert all(row.get("run_completed_normally") and row.get("telemetry_valid") and not row.get("telemetry_errors") for row in rows)
            assert all(row.get("success") == row.get("strict_success") for row in rows)
            assert all(row["budget"]["model_calls"] <= 63 and row["budget"]["query_calls"] <= 31 and row["budget"]["compiler_calls"] <= 32 for row in rows)
            summary = json.loads((root / "summary.json").read_text())[0]
            assert summary["mode"] == "graph" and summary["complete"]
            assert summary["n"] == n and summary["normal_telemetry_rows"] == n
            assert summary["solved"] == summary["strict_solved"]

            ledger = prior._jsonl(root / "api_call_events.jsonl")
            by_event = {event["event_id"]: event for event in ledger}
            assert len(by_event) == len(ledger)
            selected_ids = []
            for row in rows:
                for event in row["api_call_events"]:
                    assert by_event[event["event_id"]] == event
                    selected_ids.append(event["event_id"])
            assert len(selected_ids) == len(set(selected_ids))
            selected = sum(float(by_event[event_id]["cost_usd"]) for event_id in selected_ids)
            score_cost = prior._cost_at_k(rows, 32)
            assert abs(selected - score_cost) < 1e-6
            paid = sum(float(event["cost_usd"]) for event in ledger)
            selected_total += selected
            ledger_total += paid

            old_rows = prior._jsonl(prior._new_root(benchmark, memory) / "graph/per_problem.jsonl")
            assert {str(row["id"]) for row in old_rows} == expected_ids
            new_sets = {k: prior._new_pass(rows, k) for k in prior.KS}
            old_sets = {k: prior._new_pass(old_rows, k) for k in prior.KS}
            results.append({
                "benchmark": benchmark,
                "memory": "on" if memory else "off",
                "n": n,
                "new": {str(k): len(new_sets[k]) for k in prior.KS},
                "prior": {str(k): len(old_sets[k]) for k in prior.KS},
                "paired": {str(k): {
                    "both": len(new_sets[k] & old_sets[k]),
                    "new_only": len(new_sets[k] - old_sets[k]),
                    "prior_only": len(old_sets[k] - new_sets[k]),
                    "neither": n - len(new_sets[k] | old_sets[k]),
                } for k in prior.KS},
                "cost32_usd": score_cost,
                "prior_cost32_usd": prior._cost_at_k(old_rows, 32),
                "recorded_total_usd": paid,
                "unselected_recorded_usd": paid - selected,
            })

    payload = {
        "validation": "passed: coverage, completion, budgets, frozen source and benchmark hashes, ledger coverage",
        "results": results,
        "selected_cost32_usd": selected_total,
        "unselected_recorded_cost_usd": ledger_total - selected_total,
        "recorded_total_api_cost_usd": ledger_total,
    }
    (runtime / "FINAL_RESULTS.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    lines = [
        "# Graph Standard strict-v3.1 全量重测",
        "",
        "当前口径：Gemini 3.1 Pro HIGH，strict v3.1，32 compiler rounds，最多 31 query actions；Memory 开/关均测试。",
        "本轮共 8 个 cell、420 条正常有效轨迹。比较对象为上一轮相同口径、相同题目的 Graph Standard 结果。",
        "",
        "| Benchmark | Memory | 本轮 @8/@16/@32 | 上轮 @8/@16/@32 | @32 新增/丢失 | 本轮 cost@32 | 上轮 cost@32 |",
        "|---|---|---|---|---:|---:|---:|",
    ]
    for row in results:
        vals = lambda key: " · ".join(f'{row[key][str(k)]}/{row["n"]}' for k in prior.KS)
        p32 = row["paired"]["32"]
        lines.append(
            f'| {row["benchmark"]} | {row["memory"]} | {vals("new")} | {vals("prior")} | '
            f'+{p32["new_only"]}/-{p32["prior_only"]} | ${row["cost32_usd"]:.2f} | ${row["prior_cost32_usd"]:.2f} |'
        )
    total_n = sum(row["n"] for row in results)
    total_new = {str(k): sum(row["new"][str(k)] for row in results) for k in prior.KS}
    total_prior = {str(k): sum(row["prior"][str(k)] for row in results) for k in prior.KS}
    total_pair32 = {
        key: sum(row["paired"]["32"][key] for row in results)
        for key in ("both", "new_only", "prior_only", "neither")
    }
    prior_cost_total = sum(row["prior_cost32_usd"] for row in results)
    lines.extend([
        "",
        f'合计：本轮 pass@8/16/32 为 {total_new["8"]}/{total_n} · {total_new["16"]}/{total_n} · {total_new["32"]}/{total_n}；'
        f'上轮为 {total_prior["8"]}/{total_n} · {total_prior["16"]}/{total_n} · {total_prior["32"]}/{total_n}。',
        f'pass@32 同题配对：共同完成 {total_pair32["both"]}，本轮独有 {total_pair32["new_only"]}，上轮独有 {total_pair32["prior_only"]}，两轮均未完成 {total_pair32["neither"]}。',
        "",
        f"本轮有效评分轨迹 cost@32：${selected_total:.2f}。",
        f"上轮对应 8 个 cell 的 cost@32：${prior_cost_total:.2f}。",
        f"本轮未入选的异常、重试或中断轨迹费用：${ledger_total - selected_total:.2f}。",
        f"本轮日志记录的累计 API 成本：${ledger_total:.2f}。",
        "",
        "两轮使用相同系统配置，但模型生成具有随机性；两次结果是独立运行观测，不应将单题变化直接解释为检索变化。",
    ])
    (runtime / "FINAL_REPORT.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({key: value for key, value in payload.items() if key != "results"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
