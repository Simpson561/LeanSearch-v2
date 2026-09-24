"""Aggregate the MathlibQR 10h standard-optimization artifact set.

This is an offline wrapper around existing local artifacts. It does not start a
server, call the public endpoint, download models, or rerun Jixia extraction.
The goal is to normalize the completed nDCG@50, candidate-budget, graph-sweep,
dependency-refinement, rank-fusion, bootstrap, and conditional-semantic results
under one auditable namespace.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import statistics
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from leansearchv2.eval.search_metrics import ndcg_at_k, recall_at_k


REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = REPO_ROOT / "artifacts/mathlibqr_10h_standard_optimization"

SOURCE_NDCG50 = REPO_ROOT / "artifacts/mathlibqr_ndcg50_budget/ndcg50_summary.json"
SOURCE_CANDIDATE_STAGE = REPO_ROOT / "artifacts/mathlibqr_ndcg50_budget/candidate_budget_summary_stage_50.json"
SOURCE_CANDIDATE_FAIR = REPO_ROOT / "artifacts/mathlibqr_ndcg50_budget/candidate_budget_summary.json"
SOURCE_GRAPH_SWEEP = REPO_ROOT / "artifacts/mathlibqr_ndcg50_budget/graph_budget_sweep.json"
SOURCE_DEP_EDGE_FAIR = REPO_ROOT / "artifacts/dep_edge_refinement/fair810_summary.json"
SOURCE_DEP_EDGE_PROFILES = REPO_ROOT / "artifacts/dep_edge_refinement/graph_profile_summary.json"
SOURCE_DEP_EDGE_RUNS = REPO_ROOT / "artifacts/dep_edge_refinement/runs"
SOURCE_RANK_FUSION = REPO_ROOT / "artifacts/dep_graph_rank_fusion/summary.json"
SOURCE_BOOTSTRAP = REPO_ROOT / "artifacts/dep_optimization_bootstrap/summary.json"
SOURCE_CONDITIONAL = REPO_ROOT / "artifacts/conditional_semantic_followup/summary.json"
SOURCE_GRAPH_RECORDS = (
    REPO_ROOT / "artifacts/mathlibqr_ndcg50_budget/runs/top50_g200/graph/local_standard_graph_per_query.jsonl"
)
BASELINE_DEP_RECORDS = SOURCE_GRAPH_RECORDS
DEP_EDGE_LINK_ROOT = REPO_ROOT / "artifacts/graph_standard_real/dep_edge_refinement"
DEFAULT_GRAPH_ARTIFACT = REPO_ROOT / "artifacts/graph_standard_real/jixia_merged_graph_dep_only"

PER_QUERY_SOURCES = {
    "L50": REPO_ROOT / "artifacts/mathlibqr_ndcg50_budget/runs/top50_g200/standard/local_standard_per_query.jsonl",
    "L100": REPO_ROOT / "artifacts/mathlibqr_ndcg50_budget/runs/top100_g200/standard/local_standard_per_query.jsonl",
    "L200": REPO_ROOT / "artifacts/mathlibqr_ndcg50_budget/runs/top200_g200/standard/local_standard_per_query.jsonl",
    "LG50_g200": REPO_ROOT / "artifacts/mathlibqr_ndcg50_budget/runs/top50_g200/graph/local_standard_graph_per_query.jsonl",
    "LG100_g200": REPO_ROOT / "artifacts/mathlibqr_ndcg50_budget/runs/top100_g200/graph/local_standard_graph_per_query.jsonl",
    "LG100_g500": REPO_ROOT / "artifacts/mathlibqr_ndcg50_budget/runs/top100_g500/graph/local_standard_graph_per_query.jsonl",
}

METRICS = ["ndcg@1", "ndcg@5", "ndcg@10", "ndcg@50", "recall@10", "recall@50", "recall@100"]
K_VALUES = [1, 5, 10, 50, 100]
EPS = 1e-12


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")
            count += 1
    return count


def copy_json_payload(src: Path, dst: Path) -> dict[str, Any]:
    payload = read_json(src)
    write_json(dst, payload)
    return payload


def copy_jsonl(src: Path, dst: Path) -> int:
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)
    return sum(1 for line in dst.read_text(encoding="utf-8").splitlines() if line.strip())


def _metric_value(record: dict[str, Any], metric: str) -> float:
    family, k_text = metric.split("@", 1)
    existing = record.get(family)
    if isinstance(existing, dict) and k_text in existing:
        return float(existing[k_text])
    retrieved = [str(item) for item in record.get("retrieved") or []]
    ground_truth = str(record.get("full_name") or "")
    k = int(k_text)
    if family == "ndcg":
        return ndcg_at_k(retrieved, ground_truth, k)
    if family == "recall":
        return recall_at_k(retrieved, ground_truth, k)
    return 0.0


def summarize_records(records: list[dict[str, Any]]) -> dict[str, float | int]:
    out: dict[str, float | int] = {"n": len(records)}
    for metric in METRICS:
        out[metric] = sum(_metric_value(record, metric) for record in records) / len(records) if records else 0.0
    return out


def delta(after: dict[str, Any], before: dict[str, Any]) -> dict[str, float]:
    return {metric: float(after.get(metric, 0.0) or 0.0) - float(before.get(metric, 0.0) or 0.0) for metric in METRICS}


def rank_discount(rank: int | None) -> float:
    if not isinstance(rank, int) or rank <= 0:
        return 0.0
    return 1.0 / math.log2(rank + 2.0)


def cuvs_rank_from_retriever_score(score: Any) -> int | None:
    if isinstance(score, (int, float)) and float(score) > 0.0:
        return max(1, int(round(1.0 / float(score))))
    return None


def source_flags(raw_source: str) -> dict[str, bool]:
    normalized = raw_source or ""
    seed_sources = {"local_cuvs", "endpoint", "public_endpoint", "standard"}
    both_sources = {"endpoint_and_graph", "seed_and_graph", "local_cuvs_and_graph"}
    is_seed = normalized in seed_sources or normalized in both_sources
    is_graph = normalized == "graph_only" or normalized in both_sources
    return {
        "is_cuvs_seed": is_seed and not (normalized == "graph_only"),
        "is_graph_only": normalized == "graph_only",
        "is_seed_and_graph": is_seed and is_graph and normalized != "graph_only",
    }


def feature_rows_from_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for record in records:
        metadata = [dict(item) for item in record.get("candidate_metadata") or []]
        graph_scored = [
            item for item in metadata if isinstance(item.get("graph_score"), (int, float)) and float(item["graph_score"]) > 0.0
        ]
        graph_scored.sort(key=lambda item: (-float(item.get("graph_score") or 0.0), str(item.get("name") or "")))
        ppr_rank_by_name = {str(item.get("name")): rank for rank, item in enumerate(graph_scored, 1)}
        ppr_scores = [float(item.get("graph_score") or 0.0) for item in metadata]
        mean = statistics.fmean(ppr_scores) if ppr_scores else 0.0
        stdev = statistics.pstdev(ppr_scores) if len(ppr_scores) > 1 else 0.0
        for fallback_rank, item in enumerate(metadata, 1):
            name = item.get("name")
            if name is None:
                continue
            raw_source = str(item.get("source") or item.get("seed_source") or "")
            ppr_score = float(item.get("graph_score") or 0.0)
            ppr_rank = ppr_rank_by_name.get(str(name))
            cuvs_rank = cuvs_rank_from_retriever_score(item.get("retriever_score"))
            flags = source_flags(raw_source)
            row = {
                "id": record.get("id"),
                "query": record.get("query", ""),
                "full_name": record.get("full_name", ""),
                "candidate_name": str(name),
                "qwen_score": float(item.get("reranker_score", item.get("qwen_score", 0.0)) or 0.0),
                "qwen_rank": int(item.get("rank") or fallback_rank),
                "cuvs_rank": cuvs_rank,
                "cuvs_rank_discount": rank_discount(cuvs_rank),
                "ppr_rank": ppr_rank,
                "ppr_rank_discount": rank_discount(ppr_rank),
                "ppr_score": ppr_score,
                "ppr_score_zscore_within_query": (ppr_score - mean) / stdev if stdev > 0.0 else 0.0,
                "source": raw_source,
                "candidate_degree_penalty": item.get("candidate_degree_penalty"),
                **flags,
            }
            rows.append(row)
    return rows


def normalize_graph_budget_sweep(source: dict[str, Any]) -> dict[str, Any]:
    entries = list(source.get("entries") or [])
    default = source.get("recommendation", {}).get("graph_expand_m")
    if default is None and entries:
        default_entry = max(
            entries,
            key=lambda entry: (
                float((entry.get("metrics") or {}).get("ndcg@10", 0.0)),
                float((entry.get("metrics") or {}).get("ndcg@50", 0.0)),
                float((entry.get("metrics") or {}).get("recall@50", 0.0)),
                -float(entry.get("average_union_size") or 0.0),
            ),
        )
        default = default_entry.get("graph_expand_m")
    default_recall50 = 0.0
    for entry in entries:
        if entry.get("graph_expand_m") == default:
            default_recall50 = float((entry.get("metrics") or {}).get("recall@50", 0.0))
            break
    high_recall_pool = [
        entry
        for entry in entries
        if float((entry.get("metrics") or {}).get("recall@50", 0.0)) + EPS >= default_recall50
    ] or entries
    high_recall = None
    if high_recall_pool:
        high_recall = max(
            high_recall_pool,
            key=lambda entry: (
                float((entry.get("metrics") or {}).get("recall@100", 0.0)),
                float((entry.get("metrics") or {}).get("recall@50", 0.0)),
                -float(entry.get("average_union_size") or 0.0),
            ),
        ).get("graph_expand_m")
    out = dict(source)
    out["recommendations"] = {
        "seed_pool": source.get("seed_pool"),
        "default_graph_expand_m": default,
        "high_recall_graph_expand_m": high_recall,
        "interpretation": (
            "Default maximizes the primary nDCG@10/nDCG@50/Recall@50 tuple; high-recall maximizes "
            "Recall@100 among settings that do not lose Recall@50 versus the default."
        ),
    }
    return out


def build_dep_edge_stage50_summary(
    *,
    profile_summary: dict[str, Any],
    runs_root: Path,
    baseline_records_path: Path,
) -> dict[str, Any]:
    baseline_records = read_jsonl(baseline_records_path)[:50]
    baseline_metrics = summarize_records(baseline_records)
    profiles: dict[str, Any] = {}
    missing: list[str] = []
    for name, profile in sorted((profile_summary.get("profiles") or {}).items()):
        records_path = runs_root / name / "graph" / "local_standard_graph_per_query.jsonl"
        records = read_jsonl(records_path)[:50]
        if not records:
            missing.append(name)
            profiles[name] = {
                "status": "MISSING_STAGE_50_RECORDS",
                "graph_artifact": profile.get("artifact_dir"),
                "metrics": {metric: None for metric in METRICS},
                "delta_vs_current_dep_only_default_stage50": {metric: None for metric in METRICS},
            }
            continue
        metrics = summarize_records(records)
        profiles[name] = {
            "status": "PASSED",
            "graph_artifact": profile.get("artifact_dir"),
            "source_per_query_jsonl": str(records_path),
            "derived_from_first_50_fair810_rows": True,
            "metrics": metrics,
            "delta_vs_current_dep_only_default_stage50": delta(metrics, baseline_metrics),
        }
    passed = [name for name, entry in profiles.items() if entry.get("status") == "PASSED"]
    best = None
    if passed:
        best = max(
            passed,
            key=lambda name: (
                float(profiles[name]["metrics"].get("ndcg@10") or 0.0),
                float(profiles[name]["metrics"].get("ndcg@50") or 0.0),
                float(profiles[name]["metrics"].get("recall@50") or 0.0),
            ),
        )
    return {
        "status": "PASSED" if not missing and passed else "INCOMPLETE_STAGE_50_ARTIFACTS",
        "benchmark": "MathlibQR",
        "mode": "standard",
        "metric_names": METRICS,
        "current_dep_only_default_stage50": {
            "source_per_query_jsonl": str(baseline_records_path),
            "metrics": baseline_metrics,
        },
        "profiles": profiles,
        "missing_profiles": missing,
        "best_profile_by_primary_tuple": best,
        "note": "This cache-only stage_50 summary is computed from the first 50 fair810 rows of each completed profile run.",
    }


def link_dep_edge_artifacts(profile_summary: dict[str, Any], link_root: Path) -> dict[str, str]:
    link_root.mkdir(parents=True, exist_ok=True)
    links: dict[str, str] = {}
    for name, profile in sorted((profile_summary.get("profiles") or {}).items()):
        artifact_dir = profile.get("artifact_dir")
        if not artifact_dir:
            continue
        target = Path(str(artifact_dir))
        link = link_root / name
        if link.exists() or link.is_symlink():
            links[name] = str(link)
            continue
        try:
            link.symlink_to(target, target_is_directory=True)
            links[name] = str(link)
        except OSError:
            if target.exists():
                shutil.copytree(target, link)
                links[name] = str(link)
    return links


def build_top_level_summary(
    *,
    ndcg50: dict[str, Any],
    candidate_stage: dict[str, Any],
    candidate_fair: dict[str, Any],
    graph_sweep: dict[str, Any],
    dep_edge: dict[str, Any],
    rank_fusion: dict[str, Any],
    bootstrap: dict[str, Any],
    conditional: dict[str, Any],
    artifacts: dict[str, Any],
    gpu_policy: dict[str, Any],
) -> dict[str, Any]:
    phase_statuses = {
        "ndcg50": ndcg50.get("status") == "PASSED",
        "candidate_budget_stage_50": candidate_stage.get("status") == "PASSED",
        "candidate_budget_fair810": candidate_fair.get("status") == "PASSED",
        "graph_budget_sweep": graph_sweep.get("status") == "PASSED",
        "dep_edge_refinement": dep_edge.get("status") == "PASSED",
        "dep_rank_fusion": rank_fusion.get("status") == "PASSED",
        "bootstrap_best_variant": bootstrap.get("status") == "PASSED",
        "conditional_semantic_followup": conditional.get("status") == "PASSED",
    }
    selected = rank_fusion.get("selected") or {}
    rank_variant = selected.get("name") if selected.get("recommended_by_rule") else "QwenOnly_current_default"
    recommendations = graph_sweep.get("recommendations") or {}
    summary = {
        "status": "PASSED" if all(phase_statuses.values()) else "INCOMPLETE",
        "benchmark": "MathlibQR",
        "mode": "standard",
        "scope": "offline_existing_artifact_aggregation",
        "metric_names": METRICS,
        "phase_statuses": phase_statuses,
        "gpu_policy": gpu_policy,
        "hard_constraints_satisfied": {
            "local_server_started": False,
            "scripts_serve_sh_run": False,
            "public_endpoint_called": False,
            "models_downloaded": False,
            "jixia_extraction_rerun": False,
            "semantic_knn_default": False,
        },
        "candidate_budget_decision": candidate_fair.get("decision", {}),
        "graph_budget_recommendations": recommendations,
        "dep_edge_refinement_recommendation": dep_edge.get("recommendation", {}),
        "dep_rank_fusion_selected": selected,
        "recommended_default_config": {
            "candidate_top_k_before_rerank": 50,
            "graph_expand_m": recommendations.get("default_graph_expand_m"),
            "high_recall_graph_expand_m": recommendations.get("high_recall_graph_expand_m"),
            "graph_artifact": str(DEFAULT_GRAPH_ARTIFACT),
            "rank_fusion_variant": rank_variant,
            "semantic_knn": "disabled_by_default",
        },
        "bootstrap_best_variant": bootstrap,
        "artifacts": artifacts,
    }
    return summary


def _default_gpu_policy() -> dict[str, Any]:
    return {
        "approved_physical_gpus": [0, 1, 2, 3, 4],
        "new_gpu_jobs_run_by_this_wrapper": False,
        "reason": (
            "The active goal explicitly approved physical GPUs 0-4. This wrapper reused completed local "
            "artifacts and generated only CPU/cache-derived summaries, so no new GPU process was launched."
        ),
    }


def write_existing_artifacts(
    *,
    output_dir: Path,
    ndcg50_summary_path: Path,
    candidate_stage_path: Path,
    candidate_fair_path: Path,
    graph_sweep_path: Path,
    dep_edge_fair_path: Path,
    dep_edge_profile_path: Path,
    rank_fusion_path: Path,
    bootstrap_path: Path,
    conditional_path: Path,
    graph_records_path: Path,
    per_query_sources: dict[str, Path],
    gpu_policy: dict[str, Any],
    dep_edge_runs_root: Path = SOURCE_DEP_EDGE_RUNS,
    dep_edge_link_root: Path = DEP_EDGE_LINK_ROOT,
    baseline_dep_records_path: Path = BASELINE_DEP_RECORDS,
) -> dict[str, str]:
    artifacts: dict[str, str] = {}

    ndcg50 = copy_json_payload(ndcg50_summary_path, output_dir / "ndcg50_summary.json")
    artifacts["ndcg50_summary"] = str(output_dir / "ndcg50_summary.json")

    candidate_stage = copy_json_payload(candidate_stage_path, output_dir / "candidate_budget/stage_50_summary.json")
    artifacts["candidate_budget_stage_50"] = str(output_dir / "candidate_budget/stage_50_summary.json")
    candidate_fair = copy_json_payload(candidate_fair_path, output_dir / "candidate_budget/fair810_summary.json")
    artifacts["candidate_budget_fair810"] = str(output_dir / "candidate_budget/fair810_summary.json")

    per_query_counts: dict[str, int] = {}
    for name, source in sorted(per_query_sources.items()):
        if source.exists():
            dst = output_dir / "candidate_budget/per_query" / f"{name}.jsonl"
            per_query_counts[name] = copy_jsonl(source, dst)
    write_json(
        output_dir / "candidate_budget/per_query_manifest.json",
        {
            "status": "PASSED" if per_query_counts else "SKIPPED_NO_PER_QUERY_SOURCES",
            "counts": per_query_counts,
            "sources": {name: str(path) for name, path in sorted(per_query_sources.items()) if path.exists()},
        },
    )
    artifacts["candidate_budget_per_query_manifest"] = str(output_dir / "candidate_budget/per_query_manifest.json")

    graph_sweep = normalize_graph_budget_sweep(read_json(graph_sweep_path))
    write_json(output_dir / "graph_budget_sweep/summary.json", graph_sweep)
    artifacts["graph_budget_sweep"] = str(output_dir / "graph_budget_sweep/summary.json")

    dep_profile = copy_json_payload(dep_edge_profile_path, output_dir / "dep_edge_refinement/graph_profile_summary.json")
    artifacts["dep_edge_profile_summary"] = str(output_dir / "dep_edge_refinement/graph_profile_summary.json")
    dep_fair = copy_json_payload(dep_edge_fair_path, output_dir / "dep_edge_refinement/fair810_summary.json")
    artifacts["dep_edge_fair810"] = str(output_dir / "dep_edge_refinement/fair810_summary.json")
    dep_stage = build_dep_edge_stage50_summary(
        profile_summary=dep_profile,
        runs_root=dep_edge_runs_root,
        baseline_records_path=baseline_dep_records_path,
    )
    write_json(output_dir / "dep_edge_refinement/stage_50_summary.json", dep_stage)
    artifacts["dep_edge_stage_50"] = str(output_dir / "dep_edge_refinement/stage_50_summary.json")
    links = link_dep_edge_artifacts(dep_profile, dep_edge_link_root)
    write_json(
        output_dir / "dep_edge_refinement/graph_artifact_links.json",
        {
            "status": "PASSED" if links else "SKIPPED_NO_LINKS",
            "link_root": str(dep_edge_link_root),
            "links": links,
            "note": "Symlinks/copies expose existing refined graph artifacts under the 10h goal's requested path.",
        },
    )
    artifacts["dep_edge_graph_artifact_links"] = str(output_dir / "dep_edge_refinement/graph_artifact_links.json")

    rank_fusion = copy_json_payload(rank_fusion_path, output_dir / "dep_rank_fusion/fusion_summary.json")
    artifacts["dep_rank_fusion_summary"] = str(output_dir / "dep_rank_fusion/fusion_summary.json")
    feature_rows = feature_rows_from_records(read_jsonl(graph_records_path))
    feature_count = write_jsonl(output_dir / "dep_rank_fusion/features_fair810.jsonl", feature_rows)
    write_json(
        output_dir / "dep_rank_fusion/features_manifest.json",
        {
            "status": "PASSED" if feature_count else "SKIPPED_NO_FEATURE_ROWS",
            "source_graph_records": str(graph_records_path),
            "rows": feature_count,
            "features": [
                "qwen_score",
                "qwen_rank",
                "cuvs_rank",
                "cuvs_rank_discount",
                "ppr_rank",
                "ppr_rank_discount",
                "ppr_score",
                "ppr_score_zscore_within_query",
                "is_cuvs_seed",
                "is_graph_only",
                "is_seed_and_graph",
                "candidate_degree_penalty",
            ],
        },
    )
    artifacts["dep_rank_fusion_features"] = str(output_dir / "dep_rank_fusion/features_fair810.jsonl")
    artifacts["dep_rank_fusion_features_manifest"] = str(output_dir / "dep_rank_fusion/features_manifest.json")

    bootstrap = copy_json_payload(bootstrap_path, output_dir / "bootstrap_best_variant.json")
    artifacts["bootstrap_best_variant"] = str(output_dir / "bootstrap_best_variant.json")
    conditional = copy_json_payload(conditional_path, output_dir / "conditional_semantic_followup/summary.json")
    artifacts["conditional_semantic_followup"] = str(output_dir / "conditional_semantic_followup/summary.json")

    top = build_top_level_summary(
        ndcg50=ndcg50,
        candidate_stage=candidate_stage,
        candidate_fair=candidate_fair,
        graph_sweep=graph_sweep,
        dep_edge=dep_fair,
        rank_fusion=rank_fusion,
        bootstrap=bootstrap,
        conditional=conditional,
        artifacts=artifacts,
        gpu_policy=gpu_policy,
    )
    write_json(output_dir / "summary.json", top)
    artifacts["summary"] = str(output_dir / "summary.json")
    return artifacts


def cmd_run_existing(args: argparse.Namespace) -> int:
    per_query_sources = {name: Path(path) for name, path in PER_QUERY_SOURCES.items()}
    artifacts = write_existing_artifacts(
        output_dir=Path(args.output_dir),
        ndcg50_summary_path=Path(args.ndcg50_summary),
        candidate_stage_path=Path(args.candidate_stage),
        candidate_fair_path=Path(args.candidate_fair),
        graph_sweep_path=Path(args.graph_sweep),
        dep_edge_fair_path=Path(args.dep_edge_fair),
        dep_edge_profile_path=Path(args.dep_edge_profile),
        rank_fusion_path=Path(args.rank_fusion),
        bootstrap_path=Path(args.bootstrap),
        conditional_path=Path(args.conditional),
        graph_records_path=Path(args.graph_records),
        per_query_sources=per_query_sources,
        gpu_policy=_default_gpu_policy(),
        dep_edge_runs_root=Path(args.dep_edge_runs_root),
        dep_edge_link_root=Path(args.dep_edge_link_root),
        baseline_dep_records_path=Path(args.baseline_dep_records),
    )
    print(artifacts["summary"])
    return 0 if read_json(Path(artifacts["summary"])).get("status") == "PASSED" else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("run-existing")
    p.add_argument("--output-dir", default=str(OUTPUT_DIR))
    p.add_argument("--ndcg50-summary", default=str(SOURCE_NDCG50))
    p.add_argument("--candidate-stage", default=str(SOURCE_CANDIDATE_STAGE))
    p.add_argument("--candidate-fair", default=str(SOURCE_CANDIDATE_FAIR))
    p.add_argument("--graph-sweep", default=str(SOURCE_GRAPH_SWEEP))
    p.add_argument("--dep-edge-fair", default=str(SOURCE_DEP_EDGE_FAIR))
    p.add_argument("--dep-edge-profile", default=str(SOURCE_DEP_EDGE_PROFILES))
    p.add_argument("--dep-edge-runs-root", default=str(SOURCE_DEP_EDGE_RUNS))
    p.add_argument("--dep-edge-link-root", default=str(DEP_EDGE_LINK_ROOT))
    p.add_argument("--rank-fusion", default=str(SOURCE_RANK_FUSION))
    p.add_argument("--bootstrap", default=str(SOURCE_BOOTSTRAP))
    p.add_argument("--conditional", default=str(SOURCE_CONDITIONAL))
    p.add_argument("--graph-records", default=str(SOURCE_GRAPH_RECORDS))
    p.add_argument("--baseline-dep-records", default=str(BASELINE_DEP_RECORDS))
    p.set_defaults(func=cmd_run_existing)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
