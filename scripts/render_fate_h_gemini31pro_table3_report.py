#!/usr/bin/env python3
"""Render the audited FATE-H five-cell result as a compact Markdown report."""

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


def _score(cell: dict[str, Any], field: str, k: int) -> str:
    metric = cell[field][str(k)]
    return f"{int(metric['solved'])}/100 ({100 * float(metric['accuracy']):.1f}%)"


def _money(value: Any) -> str:
    if value is None:
        return "--"
    return f"${float(value):.4f}"


def _paired(cell_a: dict[str, Any], cell_b: dict[str, Any], field: str, k: int) -> str:
    a = set(cell_a[field][str(k)]["solved_ids"])
    b = set(cell_b[field][str(k)]["solved_ids"])
    delta = len(a) - len(b)
    return (
        f"{delta:+d}（共同 {len(a & b)}，Graph-only {len(a - b)}，"
        f"LeanSearch-only {len(b - a)}）"
    )


def _render(analysis: dict[str, Any], audit: dict[str, Any]) -> str:
    if analysis.get("benchmark") != "FATE-H" or analysis.get("expected_n") != 100:
        raise ValueError("analysis is not the exact 100-problem FATE-H benchmark")
    if analysis.get("complete") is not True or analysis.get("audit_pass") is not True:
        raise ValueError("analysis is incomplete or failed its telemetry/protocol audit")
    if audit.get("benchmark") != "FATE-H" or audit.get("status") != "PASS":
        raise ValueError("independent FATE-H Lean audit did not pass")
    cells = analysis.get("cells") or {}
    if set(cells) != set(LABELS):
        raise ValueError("analysis does not contain the exact five frozen cells")
    if any(int(cell.get("n", -1)) != 100 for cell in cells.values()):
        raise ValueError("one or more cells does not contain exactly 100 rows")

    lines = [
        "# FATE-H：Gemini 3.1 Pro (HIGH) 五系统评测",
        "",
        "## 冻结配置",
        "",
        "- 模型：`gemini-3.1-pro-preview-customtools`，thinking level `HIGH`，max tokens 65,536，不启用 web search，temperature 未显式覆盖。",
        "- 证明预算：40 次模型调用、8 次动态 query action、32 次 Lean compiler call；初始证明为 round 0。",
        "- 每次动态检索：5 条 query，每条 top-50；检索调用不占 pass@k 的 k。",
        "- Reasoning prefetch：2 branches，search/filter 50/50，output top-100，big loop 3；独立于证明预算。",
        "- Graph：dep-only，initial top-50、expand 200、final top-100；Qwen reranker 与 PPR z-score fusion，PPR 权重 0.005。",
        "",
        "## 口径",
        "",
        "- 数据集：FATE-H 全量 100 题。",
        "- pass@k：初始证明为 round 0，保留 reflection rounds 1..k；检索和 reasoning prefetch 不占用 k。",
        "- Raw：论文 compiler-success 口径。",
        "- 纠正：独立 Lean 重编译通过、保持原始 FATE-H statement prefix，且不含证明逃逸项。",
        "- 成本：仅统计最终选中的正常 telemetry-valid 轨迹；reasoning prefetch 固定成本计入，逐轮按实际 API response usage 精确截断。",
        "",
        "## Raw pass@k",
        "",
        "| 系统 | pass@8 | pass@16 | pass@32 |",
        "|---|---:|---:|---:|",
    ]
    for key, label in LABELS.items():
        cell = cells[key]
        lines.append(
            f"| {label} | {_score(cell, 'pass_at_k', 8)} | "
            f"{_score(cell, 'pass_at_k', 16)} | {_score(cell, 'pass_at_k', 32)} |"
        )
    lines.extend(
        [
            "",
            "## Graph 与 LeanSearch 的同题配对差（Raw）",
            "",
            "| 模式 | pass@8 | pass@16 | pass@32 |",
            "|---|---:|---:|---:|",
            "| Standard | "
            + " | ".join(
                _paired(cells["graph_standard"], cells["leansearch_standard"], "pass_at_k", k)
                for k in KS
            )
            + " |",
            "| Reasoning | "
            + " | ".join(
                _paired(cells["graph_reasoning"], cells["leansearch_reasoning"], "pass_at_k", k)
                for k in KS
            )
            + " |",
        ]
    )
    lines.extend(
        [
            "",
            "## 纠正后 pass@k",
            "",
            "| 系统 | pass@8 | pass@16 | pass@32 |",
            "|---|---:|---:|---:|",
        ]
    )
    for key, label in LABELS.items():
        cell = cells[key]
        lines.append(
            f"| {label} | {_score(cell, 'pass_at_k_no_escape', 8)} | "
            f"{_score(cell, 'pass_at_k_no_escape', 16)} | "
            f"{_score(cell, 'pass_at_k_no_escape', 32)} |"
        )
    lines.extend(
        [
            "",
            "## Graph 与 LeanSearch 的同题配对差（纠正后）",
            "",
            "| 模式 | pass@8 | pass@16 | pass@32 |",
            "|---|---:|---:|---:|",
            "| Standard | "
            + " | ".join(
                _paired(
                    cells["graph_standard"], cells["leansearch_standard"],
                    "pass_at_k_no_escape", k,
                )
                for k in KS
            )
            + " |",
            "| Reasoning | "
            + " | ".join(
                _paired(
                    cells["graph_reasoning"], cells["leansearch_reasoning"],
                    "pass_at_k_no_escape", k,
                )
                for k in KS
            )
            + " |",
        ]
    )
    lines.extend(
        [
            "",
            "## 正常轨迹累计 API 成本",
            "",
            "| 系统 | 截断 @8 | 截断 @16 | 截断 @32 |",
            "|---|---:|---:|---:|",
        ]
    )
    for key, label in LABELS.items():
        cost = cells[key]["cost_at_k"]
        lines.append(
            f"| {label} | {_money(cost['8']['total_api_cost_usd'])} | "
            f"{_money(cost['16']['total_api_cost_usd'])} | "
            f"{_money(cost['32']['total_api_cost_usd'])} |"
        )
    lines.extend(
        [
            "",
            "## 每个纠正成功的 API 成本",
            "",
            "| 系统 | @8 | @16 | @32 |",
            "|---|---:|---:|---:|",
        ]
    )
    for key, label in LABELS.items():
        cost = cells[key]["cost_at_k"]
        lines.append(
            f"| {label} | {_money(cost['8']['cost_per_no_escape_success_usd'])} | "
            f"{_money(cost['16']['cost_per_no_escape_success_usd'])} | "
            f"{_money(cost['32']['cost_per_no_escape_success_usd'])} |"
        )
    ledger = analysis["global_cost_ledger"]
    reference_total = (
        float(ledger["selected_normal_cost_usd"])
        + float(ledger["unselected_or_incomplete_cost_usd"])
    )
    lines.extend(
        [
            "",
            "## 审计",
            "",
            f"- 最终正常轨迹成本：{_money(ledger['selected_normal_cost_usd'])}。",
            f"- 异常、重试及未选轨迹的可信重建成本：{_money(ledger['unselected_or_incomplete_cost_usd'])}。",
            f"- 本次实验参考总成本：{_money(reference_total)}。",
            f"- 正常 API 事件：{int(ledger['selected_normal_events'])} 条。",
            f"- 独立重编译的论文口径成功记录：{int(audit['successful_records'])} 条。",
            f"- 通过原命题完整性与独立重编译的纠正口径记录：{int(audit['corrected_records'])} 条。",
            f"- 按纠正口径排除的 raw success：{int(audit['excluded_raw_successes'])} 条。",
            f"- 意外重编译失败：{int(audit['unexpected_recheck_failures'])} 条。",
            f"- 独立协议与 Lean 审计：{audit['status']}。",
            "- 异常、重试及开发期 smoke 费用不计入主表，单独保留在全局账本中。",
            "",
            "## 逐轮成本产物",
            "",
            "- `api_call_events.jsonl`：每个 API response/cancelled call 的原始 usage 与 cost。",
            "- `per_problem_round_costs.csv`：按系统、题目和 proof round 汇总。",
            "- `aggregate_round_costs.csv`：五系统每轮增量与累计成本。",
            "- `round_costs.json`：带口径和完整结构的机器可读版。",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--analysis", required=True)
    parser.add_argument("--audit", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    content = _render(_json(Path(args.analysis)), _json(Path(args.audit)))
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.{os.getpid()}.tmp")
    temporary.write_text(content, encoding="utf-8")
    os.replace(temporary, output)
    print(output)


if __name__ == "__main__":
    main()
