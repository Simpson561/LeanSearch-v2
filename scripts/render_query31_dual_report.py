#!/usr/bin/env python3
"""Render the audited MathlibMPR-Prop and FATE-H Failure-Memory results."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any


KS = (8, 16, 32)
LABELS = {
    "no_retrieval": "No Retrieval",
    "leansearch_standard": "LeanSearch v2 Standard",
    "graph_standard": "Graph Search Standard",
    "leansearch_reasoning": "LeanSearch v2 Reasoning",
    "graph_reasoning": "Graph Search Reasoning",
}


def _json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path}")
    return value


def _score(cell: dict[str, Any], field: str, k: int, n: int) -> str:
    metric = cell[field][str(k)]
    return f"{int(metric['solved'])}/{n} ({100 * float(metric['accuracy']):.1f}%)"


def _money(value: Any) -> str:
    return "--" if value is None else f"${float(value):.4f}"


def _paired(a: dict[str, Any], b: dict[str, Any], field: str, k: int) -> str:
    left = set(a[field][str(k)]["solved_ids"])
    right = set(b[field][str(k)]["solved_ids"])
    return (
        f"{len(left) - len(right):+d}（共同 {len(left & right)}，"
        f"Graph-only {len(left - right)}，LeanSearch-only {len(right - left)}）"
    )


def _validate(analysis: dict[str, Any], audit: dict[str, Any]) -> None:
    if analysis.get("complete") is not True or analysis.get("audit_pass") is not True:
        raise ValueError(f"{analysis.get('benchmark')}: analysis incomplete or failed")
    if audit.get("benchmark") != analysis.get("benchmark") or audit.get("status") != "PASS":
        raise ValueError(f"{analysis.get('benchmark')}: independent Lean audit failed")
    n = int(analysis["expected_n"])
    cells = analysis.get("cells") or {}
    if set(cells) != set(LABELS) or any(int(cell.get("n", -1)) != n for cell in cells.values()):
        raise ValueError(f"{analysis.get('benchmark')}: cells are not exact full benchmark")
    if analysis.get("compiler_integrity_enforced") is True:
        for cell in cells.values():
            if cell["pass_at_k"] != cell["pass_at_k_corrected"]:
                raise ValueError(
                    f"{analysis.get('benchmark')}: strict raw/corrected scores differ"
                )


def _benchmark_section(analysis: dict[str, Any], audit: dict[str, Any]) -> list[str]:
    name = str(analysis["benchmark"])
    n = int(analysis["expected_n"])
    cells = analysis["cells"]
    lines = [
        f"## {name}",
        "",
        "### 论文口径 pass@k",
        "",
        "| 系统 | pass@8 | pass@16 | pass@32 |",
        "|---|---:|---:|---:|",
    ]
    for key, label in LABELS.items():
        lines.append(
            f"| {label} | {_score(cells[key], 'pass_at_k', 8, n)} | "
            f"{_score(cells[key], 'pass_at_k', 16, n)} | "
            f"{_score(cells[key], 'pass_at_k', 32, n)} |"
        )
    lines.extend([
        "",
        "### 纠正口径 pass@k",
        "",
        "| 系统 | pass@8 | pass@16 | pass@32 |",
        "|---|---:|---:|---:|",
    ])
    for key, label in LABELS.items():
        lines.append(
            f"| {label} | {_score(cells[key], 'pass_at_k_corrected', 8, n)} | "
            f"{_score(cells[key], 'pass_at_k_corrected', 16, n)} | "
            f"{_score(cells[key], 'pass_at_k_corrected', 32, n)} |"
        )
    for title, field in (("论文口径", "pass_at_k"), ("纠正口径", "pass_at_k_corrected")):
        lines.extend([
            "",
            f"### Graph − LeanSearch 同题差（{title}）",
            "",
            "| 模式 | pass@8 | pass@16 | pass@32 |",
            "|---|---:|---:|---:|",
            "| Standard | " + " | ".join(
                _paired(cells["graph_standard"], cells["leansearch_standard"], field, k)
                for k in KS
            ) + " |",
            "| Reasoning | " + " | ".join(
                _paired(cells["graph_reasoning"], cells["leansearch_reasoning"], field, k)
                for k in KS
            ) + " |",
        ])
    lines.extend([
        "",
        "### 累计 API cost",
        "",
        "| 系统 | @8 | @16 | @32 |",
        "|---|---:|---:|---:|",
    ])
    for key, label in LABELS.items():
        cost = cells[key]["cost_at_k"]
        lines.append(
            f"| {label} | {_money(cost['8']['total_api_cost_usd'])} | "
            f"{_money(cost['16']['total_api_cost_usd'])} | "
            f"{_money(cost['32']['total_api_cost_usd'])} |"
        )
    lines.extend([
        "",
        "### Failure Memory 机制计数",
        "",
        "| 系统 | failure-state 观测 | 重复状态观测 | dead-end 提示 | 阻止重复候选 | 抑制重复 query |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for key, label in LABELS.items():
        memory = cells[key]["failure_memory_statistics"]
        lines.append(
            f"| {label} | {int(memory['failure_state_observations'])} | "
            f"{int(memory['repeated_state_observations'])} | "
            f"{int(memory['dead_end_prompts'])} | "
            f"{int(memory['prevented_repeated_actions'])} | "
            f"{int(memory['duplicate_queries_suppressed'])} |"
        )
    ledger = analysis["global_cost_ledger"]
    reference_total = (
        float(ledger["selected_normal_cost_usd"])
        + float(ledger["unselected_or_incomplete_cost_usd"])
    )
    lines.extend([
        "",
        f"- 正常选中轨迹成本：{_money(ledger['selected_normal_cost_usd'])}。",
        f"- 异常、重试及未选轨迹重建成本：{_money(ledger['unselected_or_incomplete_cost_usd'])}。",
        f"- 参考总成本：{_money(reference_total)}。",
        f"- 论文口径成功记录复编译：{int(audit['successful_records'])} 条；"
        f"纠正口径有效：{int(audit['corrected_records'])} 条；"
        f"意外复编译失败：{int(audit['unexpected_recheck_failures'])} 条。",
        "",
    ])
    return lines


def _render(
    mpr_analysis: dict[str, Any],
    mpr_audit: dict[str, Any],
    fate_analysis: dict[str, Any],
    fate_audit: dict[str, Any],
) -> str:
    _validate(mpr_analysis, mpr_audit)
    _validate(fate_analysis, fate_audit)
    if mpr_analysis.get("benchmark") != "MathlibMPR-Prop":
        raise ValueError("first analysis must be MathlibMPR-Prop")
    if fate_analysis.get("benchmark") != "FATE-H":
        raise ValueError("second analysis must be FATE-H")
    lines = [
        "# Gemini 3.1 Pro HIGH：Failure Memory 32+8 双基准五系统评测",
        "",
        "## 冻结口径",
        "",
        "- 与此前无 Memory 的 32+8 全量实验保持同一 legacy prompt、compiler tool、模型与检索配置；唯一处理变量是 Failure Memory。",
        "- 每题最多32次实际 compiler attempt；proof-stage 总模型调用上限40，其中 query action 最多8次。",
        "- 每次 query action 生成5条 query，每条检索 top-50；Failure Memory 可按同一形式状态复用重复 query 的结果。",
        "- 精确重复的已知失败候选仍消耗 prover 模型调用，但由 Failure Memory 拦截，不重复消耗 compiler budget。",
        "- query/retrieval 与 reasoning prefetch 不计入 pass@k；reasoning prefetch 成本完整计入。",
        "- compiler tool 沿用此前无 Memory 实验的 paper_raw 行为：候选直接交给 Lean，不向模型反馈 prefix/suffix 或证明逃逸违规。",
        "- 论文口径统计原始 Lean success；纠正口径在事后独立重建不可变证明合约、排除逃逸，并进行新鲜复编译。",
        "- 两种分数允许不同；差值反映论文原始口径计入、但纠正口径排除的逃逸式成功。",
        "- MathlibMPR-Prop 五组全部完成后，才顺序运行 FATE-H 五组；两基准均不复用旧结果。",
        "",
    ]
    lines.extend(_benchmark_section(mpr_analysis, mpr_audit))
    lines.extend(_benchmark_section(fate_analysis, fate_audit))
    lines.extend([
        "## 逐轮 cost 产物",
        "",
        "每个 benchmark 目录均保留 `api_call_events.jsonl`、"
        "`per_problem_round_costs.csv`、`aggregate_round_costs.csv` 和 `round_costs.json`。",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mpr-analysis", required=True)
    parser.add_argument("--mpr-audit", required=True)
    parser.add_argument("--fate-analysis", required=True)
    parser.add_argument("--fate-audit", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    content = _render(
        _json(Path(args.mpr_analysis)), _json(Path(args.mpr_audit)),
        _json(Path(args.fate_analysis)), _json(Path(args.fate_audit)),
    )
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.{os.getpid()}.tmp")
    temporary.write_text(content, encoding="utf-8")
    os.replace(temporary, output)
    print(output)


if __name__ == "__main__":
    main()
