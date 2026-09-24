"""Pure metrics for deterministic-prefix MiniF2F evaluation records."""

from __future__ import annotations

import math
import random
import re
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from .schema import (
    TrajectoryRecord,
    TrajectoryValidationError,
    validate_trajectory_payload,
)


PASS_K_VALUES = (1, 8, 16, 32, 64, 128)
RecordLike = TrajectoryRecord | Mapping[str, Any]
ProblemKey = tuple[str, str]
Cohort = dict[str, str]


def _field(record: RecordLike, name: str, default: Any = None) -> Any:
    if isinstance(record, Mapping):
        return record.get(name, default)
    return getattr(record, name, default)


def _problem_key(record: RecordLike) -> ProblemKey:
    return str(_field(record, "split")), str(_field(record, "problem_id"))


def _group_records(records: Sequence[RecordLike]) -> dict[ProblemKey, list[RecordLike]]:
    grouped: dict[ProblemKey, list[RecordLike]] = {}
    for record in records:
        grouped.setdefault(_problem_key(record), []).append(record)
    return grouped


def _validated_homogeneous_records(
    records: Sequence[RecordLike],
) -> tuple[list[dict[str, Any]], Cohort]:
    if not records:
        raise ValueError("cannot compute metrics from empty records")
    validated: list[dict[str, Any]] = []
    for index, record in enumerate(records):
        try:
            validated.append(validate_trajectory_payload(record))
        except TrajectoryValidationError as error:
            raise ValueError(
                f"invalid trajectory record at position {index}: {error}"
            ) from error
    cohort: Cohort = {}
    for field_name in ("stage", "system", "config_hash", "split"):
        values = sorted({str(record[field_name]) for record in validated})
        if len(values) != 1:
            raise ValueError(
                f"metric input must be homogeneous for {field_name}; found {values}"
            )
        cohort[field_name] = values[0]
    return validated, cohort


def _validate_k(k: int) -> None:
    if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
        raise ValueError(f"k must be a positive integer, got {k!r}")


def _prefix_outcomes(records: Sequence[RecordLike], k: int) -> dict[ProblemKey, bool]:
    _validate_k(k)
    if not records:
        raise ValueError("cannot compute pass@k from empty records")

    validated, _cohort = _validated_homogeneous_records(records)
    return _prefix_outcomes_validated(validated, k)


def _prefix_outcomes_validated(
    records: Sequence[RecordLike], k: int
) -> dict[ProblemKey, bool]:
    outcomes: dict[ProblemKey, bool] = {}
    for key, problem_records in _group_records(records).items():
        prefix: dict[int, RecordLike] = {}
        for record in problem_records:
            sample_index = int(_field(record, "sample_index", -1))
            if sample_index < 0:
                raise ValueError(f"negative sample index {sample_index} for {key}")
            if sample_index >= k:
                continue
            if sample_index in prefix:
                raise ValueError(f"duplicate sample index {sample_index} for {key}")
            prefix[sample_index] = record

        incomplete = [
            index
            for index, record in prefix.items()
            if str(_field(record, "status")) != "complete"
        ]
        if incomplete:
            raise ValueError(f"incomplete sample indices {sorted(incomplete)} for {key}")

        indices = sorted(prefix)
        expected_contiguous = list(range(len(indices)))
        if indices != expected_contiguous:
            missing = sorted(set(range(indices[-1] + 1)) - set(indices)) if indices else [0]
            raise ValueError(f"missing sample indices {missing} for {key} at pass@{k}")

        solved = any(bool(_field(record, "success")) for record in prefix.values())
        if not solved and len(indices) < k:
            missing = list(range(len(indices), k))
            raise ValueError(f"missing sample indices {missing} for {key} at pass@{k}")
        outcomes[key] = solved
    return outcomes


def pass_at_k(records: Sequence[RecordLike], k: int) -> dict[str, Any]:
    """Compute deterministic prefix pass@k after validating every prefix."""

    outcomes = _prefix_outcomes(records, k)
    solved_keys = sorted(key for key, solved in outcomes.items() if solved)
    solved_ids = [problem_id for _split, problem_id in solved_keys]
    return {
        "k": k,
        "n": len(outcomes),
        "solved": len(solved_keys),
        "rate": len(solved_keys) / len(outcomes),
        "solved_problem_ids": solved_ids,
        "solved_problem_keys": [list(key) for key in solved_keys],
    }


def _identifier_from_name(value: Any) -> str | None:
    if isinstance(value, str):
        return value.strip() or None
    if isinstance(value, (list, tuple)) and value and all(
        isinstance(component, str) for component in value
    ):
        return ".".join(value)
    return None


def _retrieved_identifiers(values: Iterable[Any]) -> list[str]:
    identifiers: list[str] = []

    def visit(value: Any) -> None:
        if isinstance(value, str):
            identifier = _identifier_from_name(value)
            if identifier is not None:
                identifiers.append(identifier)
            return
        if isinstance(value, Mapping):
            if "name" in value:
                name = _identifier_from_name(value["name"])
                if name is not None:
                    identifiers.append(name)
            if "results" in value and isinstance(value["results"], (list, tuple)):
                visit(value["results"])
            if "result" in value:
                visit(value["result"])
            return
        if isinstance(value, (list, tuple)):
            for item in value:
                visit(item)

    visit(list(values))
    return list(dict.fromkeys(identifiers))


def textual_retrieved_usage(proof: str, retrieved: Iterable[Any]) -> dict[str, Any]:
    """Report exact textual Lean-name usage with identifier-safe boundaries."""

    identifiers = _retrieved_identifiers(retrieved)
    matched: list[str] = []
    for identifier in identifiers:
        pattern = rf"(?<![\w'.]){re.escape(identifier)}(?![\w'.])"
        if proof and re.search(pattern, proof, flags=re.UNICODE):
            matched.append(identifier)
    return {
        "heuristic": "textual_identifier_match",
        "matched_identifiers": matched,
        "matched_count": len(matched),
        "used": bool(matched),
    }


def _validate_complete_contiguous(problem_records: Sequence[RecordLike], key: ProblemKey) -> list[RecordLike]:
    by_index: dict[int, RecordLike] = {}
    for record in problem_records:
        sample_index = int(_field(record, "sample_index", -1))
        if sample_index < 0:
            raise ValueError(f"negative sample index {sample_index} for {key}")
        if sample_index in by_index:
            raise ValueError(f"duplicate sample index {sample_index} for {key}")
        if str(_field(record, "status")) != "complete":
            raise ValueError(f"incomplete sample index {sample_index} for {key}")
        by_index[sample_index] = record
    missing = sorted(set(range(max(by_index) + 1)) - set(by_index)) if by_index else []
    if missing:
        raise ValueError(f"missing sample indices {missing} for {key}")
    return [by_index[index] for index in sorted(by_index)]


def aggregate_per_problem(records: Sequence[RecordLike]) -> dict[str, dict[str, Any]]:
    """Aggregate complete, contiguous attempts into per-problem summaries."""

    if not records:
        return {}
    validated, _cohort = _validated_homogeneous_records(records)
    output: dict[str, dict[str, Any]] = {}
    for (split, problem_id), raw_problem_records in sorted(_group_records(validated).items()):
        if problem_id in output:
            raise ValueError(
                f"problem_id {problem_id!r} appears in multiple splits; aggregate one split at a time"
            )
        problem_records = _validate_complete_contiguous(
            raw_problem_records, (split, problem_id)
        )
        successful = [record for record in problem_records if bool(_field(record, "success"))]
        usage = [
            textual_retrieved_usage(
                str(_field(record, "final_proof", "")),
                _field(record, "retrieved_results", []) or [],
            )
            for record in successful
        ]
        completed_samples = len(problem_records)
        first_success = (
            min(int(_field(record, "sample_index")) for record in successful)
            if successful
            else None
        )
        success_by_k = {
            str(k): first_success is not None and first_success < k
            for k in PASS_K_VALUES
            if k <= completed_samples or first_success is not None
        }
        timed_out_attempts = sum(bool(_field(record, "timed_out")) for record in problem_records)
        output[problem_id] = {
            "problem_id": problem_id,
            "problem_key": [split, problem_id],
            "split": split,
            "solved": bool(successful),
            "first_success_sample_index": first_success,
            "sample_count": completed_samples,
            "success_by_k": success_by_k,
            "compiler_calls": sum(int(_field(record, "compiler_calls", 0)) for record in problem_records),
            "query_calls": sum(int(_field(record, "query_calls", 0)) for record in problem_records),
            "model_calls": sum(int(_field(record, "model_calls", 0)) for record in problem_records),
            "timed_out_attempts": timed_out_attempts,
            "timeout_rate": timed_out_attempts / completed_samples,
            "usage_heuristic": "textual_identifier_match",
            "usage_attempts": sum(item["used"] for item in usage),
            "usage_matches": sum(item["matched_count"] for item in usage),
        }
    return output


def _paired_outcomes(
    reference_records: Sequence[RecordLike],
    candidate_records: Sequence[RecordLike],
    k: int,
) -> tuple[dict[ProblemKey, bool], dict[ProblemKey, bool]]:
    _validate_k(k)
    reference_validated, reference_cohort = _validated_homogeneous_records(
        reference_records
    )
    candidate_validated, candidate_cohort = _validated_homogeneous_records(
        candidate_records
    )
    for field_name in ("stage", "config_hash", "split"):
        if reference_cohort[field_name] != candidate_cohort[field_name]:
            raise ValueError(
                f"paired {field_name} mismatch: {reference_cohort[field_name]!r} != "
                f"{candidate_cohort[field_name]!r}"
            )
    reference = _prefix_outcomes_validated(reference_validated, k)
    candidate = _prefix_outcomes_validated(candidate_validated, k)
    if set(reference) != set(candidate):
        missing_candidate = sorted(set(reference) - set(candidate))
        missing_reference = sorted(set(candidate) - set(reference))
        raise ValueError(
            "paired problem sets differ: "
            f"missing_candidate={missing_candidate}, missing_reference={missing_reference}"
        )
    reference_seeds = _sample_seeds(reference_validated, k=k)
    candidate_seeds = _sample_seeds(candidate_validated, k=k)
    # Exact early stopping legitimately gives paired systems different tail
    # lengths.  The deterministic seed contract therefore applies to every
    # sample both systems actually ran; each side's prefix validity above
    # proves that any absent tail cannot change its pass@k outcome.
    for sample_key in sorted(set(reference_seeds) & set(candidate_seeds)):
        if reference_seeds[sample_key] != candidate_seeds[sample_key]:
            raise ValueError(
                f"paired seed mismatch for {sample_key}: "
                f"{reference_seeds[sample_key]} != {candidate_seeds[sample_key]}"
            )
    return reference, candidate


def _sample_seeds(
    records: Sequence[RecordLike],
    *,
    k: int | None = None,
) -> dict[tuple[str, str, int], int]:
    seeds: dict[tuple[str, str, int], int] = {}
    for record in records:
        sample_index = int(_field(record, "sample_index", -1))
        if k is not None and sample_index >= k:
            continue
        seed = _field(record, "seed")
        if seed is None:
            raise ValueError(f"missing seed for {_problem_key(record)} sample {sample_index}")
        split, problem_id = _problem_key(record)
        sample_key = (split, problem_id, sample_index)
        if sample_key in seeds:
            raise ValueError(f"duplicate paired sample key {sample_key}")
        seeds[sample_key] = int(seed)
    return seeds


def paired_rescue_loss(
    reference_records: Sequence[RecordLike],
    candidate_records: Sequence[RecordLike],
    *,
    k: int,
) -> dict[str, Any]:
    """Classify theorem-level candidate rescues and losses versus a reference."""

    reference, candidate = _paired_outcomes(reference_records, candidate_records, k)
    keys = sorted(reference)
    rescued_keys = [key for key in keys if not reference[key] and candidate[key]]
    lost_keys = [key for key in keys if reference[key] and not candidate[key]]
    both_solved = sum(reference[key] and candidate[key] for key in keys)
    neither_solved = sum(not reference[key] and not candidate[key] for key in keys)
    return {
        "k": k,
        "n": len(keys),
        "rescued": len(rescued_keys),
        "lost": len(lost_keys),
        "net": len(rescued_keys) - len(lost_keys),
        "both_solved": both_solved,
        "neither_solved": neither_solved,
        "rescued_problem_ids": [problem_id for _split, problem_id in rescued_keys],
        "lost_problem_ids": [problem_id for _split, problem_id in lost_keys],
        "rescued_problem_keys": [list(key) for key in rescued_keys],
        "lost_problem_keys": [list(key) for key in lost_keys],
    }


def _percentile(sorted_values: Sequence[float], probability: float) -> float:
    if not sorted_values:
        raise ValueError("cannot take a percentile of no values")
    position = probability * (len(sorted_values) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return float(sorted_values[lower])
    fraction = position - lower
    return float(sorted_values[lower] * (1.0 - fraction) + sorted_values[upper] * fraction)


def paired_bootstrap_ci(
    reference_records: Sequence[RecordLike],
    candidate_records: Sequence[RecordLike],
    *,
    k: int,
    n_resamples: int = 10_000,
    seed: int = 0,
    confidence: float = 0.95,
) -> dict[str, Any]:
    """Bootstrap the paired candidate-minus-reference pass@k delta by theorem."""

    if isinstance(n_resamples, bool) or not isinstance(n_resamples, int) or n_resamples <= 0:
        raise ValueError("n_resamples must be a positive integer")
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between zero and one")
    reference, candidate = _paired_outcomes(reference_records, candidate_records, k)
    keys = sorted(reference)
    deltas = [float(candidate[key]) - float(reference[key]) for key in keys]
    rng = random.Random(seed)
    bootstrap = sorted(
        sum(deltas[rng.randrange(len(deltas))] for _ in deltas) / len(deltas)
        for _ in range(n_resamples)
    )
    tail = (1.0 - confidence) / 2.0
    ci_low = _percentile(bootstrap, tail)
    ci_high = _percentile(bootstrap, 1.0 - tail)
    observed_delta = sum(deltas) / len(deltas)
    return {
        "k": k,
        "n": len(deltas),
        "n_resamples": n_resamples,
        "seed": seed,
        "confidence": confidence,
        "observed_delta": observed_delta,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "ci": [ci_low, ci_high],
    }
