#!/usr/bin/env python3
"""Render the audited 20-cell Lean-IMO-Bench Failure-Memory evaluation."""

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
    return f"{int(metric['solved'])}/30 ({100 * float(metric['accuracy']):.1f}%)"


def _money(value: Any) -> str:
    return "--" if value is None else f"${float(value):.4f}"


def _paired_delta(
    a: dict[str, Any], b: dict[str, Any], field: str, k: int,
    *, a_only: str, b_only: str,
) -> str:
    left = set(a[field][str(k)]["solved_ids"])
    right = set(b[field][str(k)]["solved_ids"])
    return (
        f"{len(left) - len(right):+d}（共同 {len(left & right)}，"
        f"{a_only} {len(left - right)}，{b_only} {len(right - left)}）"
    )


def _validate(
    analysis: dict[str, Any], audit: dict[str, Any],
    *, benchmark: str, memory_enabled: bool,
) -> None:
    if analysis.get("benchmark") != benchmark or int(analysis.get("expected_n", -1)) != 30:
        raise ValueError(f"analysis is not the exact {benchmark} benchmark")
    if analysis.get("complete") is not True or analysis.get("audit_pass") is not True:
        raise ValueError(f"{benchmark}: analysis incomplete or failed")
    if analysis.get("failure_memory_enabled") is not memory_enabled:
        raise ValueError(f"{benchmark}: failure-memory treatment mismatch")
    cells = analysis.get("cells") or {}
    if set(cells) != set(LABELS):
        raise ValueError(f"{benchmark}: expected the exact five cells")
    if any(int(cell.get("n", -1)) != 30 for cell in cells.values()):
        raise ValueError(f"{benchmark}: one or more cells is not complete")
    if audit.get("benchmark") != benchmark or audit.get("status") != "PASS":
        raise ValueError(f"{benchmark}: independent Lean audit failed")
    if int(audit.get("expected_problem_count", -1)) != 30:
        raise ValueError(f"{benchmark}: independent audit used the wrong set size")
    if int(audit.get("unexpected_recheck_failures", -1)) != 0:
        raise ValueError(f"{benchmark}: independent audit has unexpected recheck failures")


def _score_table(
    no_memory: dict[str, Any], memory: dict[str, Any], field: str,
) -> list[str]:
    lines = [
        "| Failure Memory | 系统 | pass@8 | pass@16 | pass@32 |",
        "|---|---|---:|---:|---:|",
    ]
    for memory_label, analysis in (("off", no_memory), ("on", memory)):
        for key, label in LABELS.items():
            cell = analysis["cells"][key]
            lines.append(
                f"| {memory_label} | {label} | {_score(cell, field, 8)} | "
                f"{_score(cell, field, 16)} | {_score(cell, field, 32)} |"
            )
    return lines


def _cost_table(
    no_memory: dict[str, Any], memory: dict[str, Any],
) -> list[str]:
    lines = [
        "| Failure Memory | 系统 | cost@32 | 组内归一化 | 相对 No Retrieval 增量 |",
        "|---|---|---:|---:|---:|",
    ]
    for memory_label, analysis in (("off", no_memory), ("on", memory)):
        baseline = float(
            analysis["cells"]["no_retrieval"]["cost_at_k"]["32"]["total_api_cost_usd"]
        )
        if baseline <= 0:
            raise ValueError(f"Memory {memory_label}: non-positive No Retrieval cost@32")
        for key, label in LABELS.items():
            cost = float(
                analysis["cells"][key]["cost_at_k"]["32"]["total_api_cost_usd"]
            )
            lines.append(
                f"| {memory_label} | {label} | "
                f"{_money(cost)} | {cost / baseline:.2f}× | "
                f"{_money(cost - baseline)} |"
            )
    return lines


def _retriever_pairs(analysis: dict[str, Any], field: str) -> list[str]:
    cells = analysis["cells"]
    return [
        "| 模式 | pass@8 | pass@16 | pass@32 |",
        "|---|---:|---:|---:|",
        "| Standard | " + " | ".join(
            _paired_delta(
                cells["graph_standard"], cells["leansearch_standard"], field, k,
                a_only="Graph-only", b_only="LeanSearch-only",
            )
            for k in KS
        ) + " |",
        "| Reasoning | " + " | ".join(
            _paired_delta(
                cells["graph_reasoning"], cells["leansearch_reasoning"], field, k,
                a_only="Graph-only", b_only="LeanSearch-only",
            )
            for k in KS
        ) + " |",
    ]


def _memory_pairs(
    no_memory: dict[str, Any], memory: dict[str, Any], field: str,
) -> list[str]:
    lines = [
        "| 系统 | pass@8 | pass@16 | pass@32 |",
        "|---|---:|---:|---:|",
    ]
    for key, label in LABELS.items():
        lines.append(
            f"| {label} | " + " | ".join(
                _paired_delta(
                    memory["cells"][key], no_memory["cells"][key], field, k,
                    a_only="Memory-only", b_only="No-memory-only",
                )
                for k in KS
            ) + " |"
        )
    return lines


def _memory_counts(memory: dict[str, Any]) -> list[str]:
    lines = [
        "| 系统 | failure-state | 重复状态 | dead-end 提示 | 阻止重复候选 | 抑制重复 query |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for key, label in LABELS.items():
        stats = memory["cells"][key]["failure_memory_statistics"]
        lines.append(
            f"| {label} | {int(stats['failure_state_observations'])} | "
            f"{int(stats['repeated_state_observations'])} | "
            f"{int(stats['dead_end_prompts'])} | "
            f"{int(stats['prevented_repeated_actions'])} | "
            f"{int(stats['duplicate_queries_suppressed'])} |"
        )
    return lines


def _benchmark_section(
    benchmark: str,
    no_memory: dict[str, Any], no_memory_audit: dict[str, Any],
    memory: dict[str, Any], memory_audit: dict[str, Any],
) -> list[str]:
    lines = [
        f"## {benchmark}",
        "",
        "### 论文口径 pass@k",
        "",
        *_score_table(no_memory, memory, "pass_at_k"),
        "",
        "### 纠正口径 pass@k",
        "",
        *_score_table(no_memory, memory, "pass_at_k_corrected"),
    ]
    for memory_label, analysis in (("off", no_memory), ("on", memory)):
        for title, field in (("论文口径", "pass_at_k"), ("纠正口径", "pass_at_k_corrected")):
            lines.extend([
                "",
                f"### Graph − LeanSearch 同题差（Memory {memory_label}，{title}）",
                "",
                *_retriever_pairs(analysis, field),
            ])
    for title, field in (("论文口径", "pass_at_k"), ("纠正口径", "pass_at_k_corrected")):
        lines.extend([
            "",
            f"### Failure Memory − no Memory 同题差（{title}）",
            "",
            *_memory_pairs(no_memory, memory, field),
        ])
    lines.extend([
        "",
        "### API cost@32（组内以 No Retrieval 归一化）",
        "",
        "归一化分母为同一 Set、同一 Failure Memory 条件下的 No Retrieval cost@32；成本仅报告 pass@32。",
        "",
        *_cost_table(no_memory, memory),
        "",
        "### Failure Memory 机制计数",
        "",
        *_memory_counts(memory),
        "",
    ])
    for memory_label, analysis, audit in (
        ("off", no_memory, no_memory_audit),
        ("on", memory, memory_audit),
    ):
        ledger = analysis["global_cost_ledger"]
        reference_total = (
            float(ledger["selected_normal_cost_usd"])
            + float(ledger["unselected_or_incomplete_cost_usd"])
        )
        lines.extend([
            f"- Memory {memory_label}：正常选中轨迹 {_money(ledger['selected_normal_cost_usd'])}；"
            f"异常/重试/未选轨迹 {_money(ledger['unselected_or_incomplete_cost_usd'])}；"
            f"参考总成本 {_money(reference_total)}。",
            f"- Memory {memory_label}：论文口径成功记录复编译 "
            f"{int(audit['successful_records'])} 条；纠正有效 "
            f"{int(audit['corrected_records'])} 条；意外复编译失败 "
            f"{int(audit['unexpected_recheck_failures'])} 条。",
        ])
    lines.append("")
    return lines


def _render(
    basic_no: dict[str, Any], basic_no_audit: dict[str, Any],
    basic_memory: dict[str, Any], basic_memory_audit: dict[str, Any],
    advanced_no: dict[str, Any], advanced_no_audit: dict[str, Any],
    advanced_memory: dict[str, Any], advanced_memory_audit: dict[str, Any],
) -> str:
    bundles = (
        (basic_no, basic_no_audit, "Lean-IMO-Bench Basic", False),
        (basic_memory, basic_memory_audit, "Lean-IMO-Bench Basic", True),
        (advanced_no, advanced_no_audit, "Lean-IMO-Bench Advanced", False),
        (advanced_memory, advanced_memory_audit, "Lean-IMO-Bench Advanced", True),
    )
    for analysis, audit, benchmark, memory_enabled in bundles:
        _validate(
            analysis, audit, benchmark=benchmark, memory_enabled=memory_enabled,
        )

    lines = [
        "# Lean-IMO-Bench：Gemini 3.1 Pro HIGH 20-cell 完整评测",
        "",
        "## 实验范围与审计结论",
        "",
        "- 主矩阵为 2 个 Set × 2 个 Failure Memory 条件 × 5 个系统，共 20 个完整 cell；每个 cell 均覆盖对应 Set 的 30 题。",
        "- 对此前 Lean-IMO 产物的核验结论：它们在各自冻结协议内有效，但与本轮 32 次 compiler + 最多 8 次独立 query、paper_raw/事后纠正的主协议不完全一致，因此未混入主表；20 个 cell 全部按本轮协议重新运行。",
        "- 模型为 `gemini-3.1-pro-preview-customtools`，thinking level `HIGH`，max tokens 65,536，不启用 web search，temperature 不显式覆盖。",
        "- 证明阶段最多 40 次模型调用、8 次 query action、32 次 compiler candidate；检索调用不占 pass@k。",
        "- 每次 query action 生成 5 条 query，每条 top-50；Reasoning 为 2 branches、search/filter 50/50、output top-100、big loop 3，并使用最多 8 次自适应动态 query。",
        "- Graph 为 dep-only，Qwen reranker + PPR z-score rank fusion，PPR 权重 0.005。",
        "- 论文口径采用实时 Lean compiler success；纠正口径事后恢复不可变题面、排除证明逃逸并重新编译。",
        "- Failure Memory 的处理变量为：重复阈值 2、最多 3 个失败状态摘要、精确失败证明阻断和状态级 query 去重；其余配置保持一致。",
        "",
    ]
    lines.extend(_benchmark_section(
        "Lean-IMO-Bench Basic",
        basic_no, basic_no_audit, basic_memory, basic_memory_audit,
    ))
    lines.extend(_benchmark_section(
        "Lean-IMO-Bench Advanced",
        advanced_no, advanced_no_audit, advanced_memory, advanced_memory_audit,
    ))
    lines.extend([
        "## 可复现产物",
        "",
        "每个 Set/Memory 根目录均保存配置清单、逐题轨迹、API 事件账本、最终分析、独立 Lean 重编译审计，以及逐题/逐轮成本 CSV 和 JSON。",
        "",
    ])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    for subset in ("basic", "advanced"):
        for treatment in ("no-memory", "memory"):
            parser.add_argument(f"--{subset}-{treatment}-analysis", required=True)
            parser.add_argument(f"--{subset}-{treatment}-audit", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    content = _render(
        _json(Path(args.basic_no_memory_analysis)),
        _json(Path(args.basic_no_memory_audit)),
        _json(Path(args.basic_memory_analysis)),
        _json(Path(args.basic_memory_audit)),
        _json(Path(args.advanced_no_memory_analysis)),
        _json(Path(args.advanced_no_memory_audit)),
        _json(Path(args.advanced_memory_analysis)),
        _json(Path(args.advanced_memory_audit)),
    )
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(f".{output.name}.{os.getpid()}.tmp")
    temporary.write_text(content, encoding="utf-8")
    os.replace(temporary, output)
    print(output)


if __name__ == "__main__":
    main()
