"""Read-only experiment validation and generated final report (no API calls)."""
import hashlib
import json
from pathlib import Path

import score_corrected_prompt_v3_checkpoint as s
import reproduce_mathlibmpr_prop_gemini31pro_a2_table3 as runner


def main():
    cells = []
    ledger_total = 0.0
    selected_total = 0.0
    overhead = 0.0
    hash_paths = {
        'runner': Path(runner.__file__),
        'prove_runner': s.ROOT / 'src/leansearchv2/prove/run.py',
        'prove_verifier': s.ROOT / 'src/leansearchv2/prove/verifier.py',
        'prove_prompts': s.ROOT / 'src/leansearchv2/prove/prompts.py',
        'prove_integrity': s.ROOT / 'src/leansearchv2/prove/integrity.py',
        'reasoning_runner': s.ROOT / 'src/leansearchv2/reasoning/run.py',
    }
    for benchmark, n in s.EXPECTED.items():
        if benchmark == 'fate_h':
            problems = runner._load_fate_h()
        elif benchmark == 'mathlibmpr_prop':
            problems = runner._load_mathlibmpr_prop()
        else:
            problems = runner._load_lean_imo(benchmark.removeprefix('lean_imo_'))
        expected_ids = {p.problem_id for p in problems}
        assert len(expected_ids) == n
        for memory in (False, True):
            root = s._new_root(benchmark, memory)
            manifest = json.loads((root / 'run_manifest.json').read_text())
            benchmark_path = runner.FATE_H if benchmark == 'fate_h' else runner.MPR if benchmark == 'mathlibmpr_prop' else runner.LEAN_IMO
            assert hashlib.sha256(benchmark_path.read_bytes()).hexdigest() == manifest['provenance']['benchmark_sha256']
            if benchmark == 'mathlibmpr_prop':
                assert hashlib.sha256(runner.MPR_IDS.read_bytes()).hexdigest() == manifest['provenance']['ids_sha256']
            assert set(manifest['problem_ids']) == expected_ids
            protocol = manifest['protocol']
            assert protocol['proof_stage']['max_compiler_calls'] == 32
            assert protocol['proof_stage']['max_query_actions'] == 31
            assert protocol['proof_stage']['max_model_calls'] == 63
            assert protocol['validation_mode'] == 'integrity_strict'
            assert protocol['prompt_version'] == 'strict_v3_1_contextual_body_repair'
            assert protocol['reasoning_separate_from_proof_budget'] is True
            assert protocol['failure_memory']['enabled'] is memory
            for key, path in hash_paths.items():
                assert hashlib.sha256(path.read_bytes()).hexdigest() == manifest['provenance'][key + '_sha256'], key
            summaries = {x['mode']: x for x in json.loads((root / 'summary.json').read_text())}
            ledger = s._jsonl(root / 'api_call_events.jsonl')
            by_event = {e['event_id']: e for e in ledger}
            assert len(by_event) == len(ledger), 'duplicate ledger events'
            selected_events = set()
            group = []
            for mode in s.MODE_LABELS:
                rows = s._jsonl(root / mode / 'per_problem.jsonl')
                assert len(rows) == n and {r['id'] for r in rows} == expected_ids
                summary = summaries[mode]
                assert summary['complete'] and summary['normal_telemetry_rows'] == n
                assert summary['solved'] == summary['strict_solved']
                for row in rows:
                    assert row['run_completed_normally'] and row['telemetry_valid']
                    assert not row['telemetry_errors']
                    assert row['success'] == row['strict_success']
                    for key, maximum in [('model_calls', 63), ('query_calls', 31), ('compiler_calls', 32)]:
                        assert row['budget'][key] <= maximum
                    for event in row['api_call_events']:
                        assert by_event[event['event_id']] == event
                        assert event['event_id'] not in selected_events
                        selected_events.add(event['event_id'])
                old_path = s._old_analysis(benchmark, memory)
                raw, corrected = (s._old_from_analysis(old_path, mode, expected_ids) if old_path else s._old_mathlib_no_memory(mode, expected_ids))
                cell = dict(benchmark=benchmark, memory=memory, mode=mode, n=n,
                            new=[len(s._new_pass(rows, k)) for k in s.KS],
                            old_paper=[len(raw[str(k)]) for k in s.KS],
                            old_corrected=[len(corrected[str(k)]) for k in s.KS],
                            cost32=s._cost_at_k(rows, 32))
                group.append(cell)
            baseline = group[0]['cost32']
            for cell in group:
                cell['normalized_cost32'] = cell['cost32'] / baseline
            cells.extend(group)
            paid = sum(float(e['cost_usd']) for e in ledger)
            selected = sum(float(by_event[e]['cost_usd']) for e in selected_events)
            extra = sum(float(e['cost_usd']) for e in ledger if e['event_id'] not in selected_events)
            assert abs(paid-selected-extra) < 1e-6
            assert abs(selected-sum(c['cost32'] for c in group)) < 1e-6
            ledger_total += paid
            selected_total += selected
            overhead += extra
    out = s.ARTIFACTS / 'runtime_corrected_prompt_v3_32_31_20260908'
    report = dict(validation='passed: coverage, normal completion, budgets, current frozen source hashes, ledger coverage',
                  cells=cells, selected_cost32_usd=selected_total,
                  unselected_recorded_cost_usd=overhead, recorded_total_api_cost_usd=ledger_total)
    (out / 'FINAL_RESULTS.json').write_text(json.dumps(report, ensure_ascii=False, indent=2)+'\n')
    lines = ['# 纠正口径 v3：32+31 全量评测', '',
             '模型：Gemini 3.1 Pro HIGH；40 个 cell，2,100 条有效轨迹。Memory 关闭和开启均测试。',
             '检索与独立 reasoning prefetch 不计入 pass@k；初始证明 round=0，按既有规则截断 reflection turn。',
             '新配置使用 strict v3.1 prompt 与 compiler integrity 反馈。新旧对比衡量 prompt/验证机制和 query 预算共同变化后的系统表现。',
             '验证范围：题目覆盖、正常完成、预算、冻结源码 hash、费用事件对账；没有追加独立 Lean 审计或付费重跑。', '',
             '| Benchmark | Memory | 系统 | 新纠正 @8/16/32 | 旧论文 @8/16/32 | 旧纠正 @8/16/32 | cost@32 USD | 同组 No Retrieval 归一化 |',
             '|---|---|---|---|---|---|---:|---:|']
    for c in cells:
        counts = lambda key: ' / '.join(f'{v}/{c["n"]}' for v in c[key])
        old_corrected = '同论文口径' if c['old_paper'] == c['old_corrected'] else counts('old_corrected')
        lines.append(f'| {c["benchmark"]} | {"ON" if c["memory"] else "OFF"} | {s.MODE_LABELS[c["mode"]]} | {counts("new")} | {counts("old_paper")} | {old_corrected} | ${c["cost32"]:.2f} | {c["normalized_cost32"]:.2f}× |')
    lines.extend(['', f'有效轨迹 cost@32：${selected_total:.2f}。',
                  f'未纳入评分的已记录费用：${overhead:.2f}（包括异常、重试和中断轨迹）。',
                  f'本轮日志可确认累计 API 成本：${ledger_total:.2f}；不含本地 GPU，非云账单核验。',
                  '所有失败题目保留在评分分母；额外费用不计入系统归一化成本。'])
    (out / 'FINAL_REPORT.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k != 'cells'}, ensure_ascii=False))


if __name__ == '__main__':
    main()
