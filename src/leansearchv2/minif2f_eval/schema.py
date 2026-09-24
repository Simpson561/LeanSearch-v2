"""Typed, JSON-serializable records shared by MiniF2F evaluation stages."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, fields
from typing import Any, Mapping, TypeVar


_T = TypeVar("_T", bound="JsonRecord")


class JsonRecord:
    """Small dataclass mixin with canonical plain-dict conversion."""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls: type[_T], payload: Mapping[str, Any]) -> _T:
        return cls(**dict(payload))


@dataclass(frozen=True)
class ProtocolConfig(JsonRecord):
    """Frozen protocol inputs whose serialized form is content-addressed."""

    model: dict[str, Any] = field(default_factory=dict)
    retrieval: dict[str, Any] = field(default_factory=dict)
    compiler: dict[str, Any] = field(default_factory=dict)
    execution_fingerprint: dict[str, Any] = field(default_factory=dict)
    prompt_template: str = ""
    # ``None`` means that the tool has no per-attempt call-count limit.  The
    # enclosing ``attempt_timeout_s`` still provides a hard wall-clock bound.
    max_query_calls_per_attempt: int | None = 3
    max_compiler_calls_per_attempt: int | None = 8
    # Counts every provider completion, including retries after a response with
    # no tool call. This is the model-side budget used for fair repair A/Bs.
    max_model_calls_per_attempt: int | None = None
    # Optional Stage-2 budget for completions that are not valid retrieval-only
    # actions.  A completion containing compile_lean, an unavailable/malformed
    # tool call, or no tool call consumes this budget.  Valid search/result-view
    # completions still consume max_model_calls_per_attempt.
    max_proof_model_calls_per_attempt: int | None = None
    # Stop an attempt after this many consecutive identical deterministic
    # proof/compiler failures. ``None`` preserves the historical behavior.
    stagnation_repeat_limit: int | None = None
    # Optional host-side policy for turning existing compile_lean results into
    # structured repair feedback. Empty or mode=free preserves prior behavior.
    repair_strategy: dict[str, Any] = field(default_factory=dict)
    query_top_k: int = 10
    compiler_timeout_s: float = 60.0
    attempt_timeout_s: float = 600.0
    temperature: float = 0.6
    top_p: float = 0.95
    # ``None`` omits the OpenAI-compatible request field, allowing the serving
    # backend to use the remaining model context as its generation ceiling.
    max_tokens: int | None = 8192
    sampling_top_k: int | None = None
    base_seed: int = 0
    infrastructure_retries: int = 2
    bootstrap_resamples: int = 10_000
    bootstrap_seed: int = 0
    systems: tuple[str, ...] = (
        "compiler_only",
        "compiler_plus_standard_query",
        "compiler_plus_graph_query",
    )

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        # Preserve the canonical hashes of every protocol created before the
        # Stage-2 proof-call budget existed.  The field becomes hash material
        # only when an experiment explicitly enables it.
        if self.max_proof_model_calls_per_attempt is None:
            data.pop("max_proof_model_calls_per_attempt")
        return data

    def __post_init__(self) -> None:
        optional_nonnegative_ints = {
            "max_query_calls_per_attempt": self.max_query_calls_per_attempt,
            "max_compiler_calls_per_attempt": self.max_compiler_calls_per_attempt,
            "max_model_calls_per_attempt": self.max_model_calls_per_attempt,
            "max_proof_model_calls_per_attempt": self.max_proof_model_calls_per_attempt,
        }
        for name, value in optional_nonnegative_ints.items():
            if value is not None and (type(value) is not int or value < 0):
                raise ValueError(f"{name} must be null or a non-negative integer")
        if self.stagnation_repeat_limit is not None and (
            type(self.stagnation_repeat_limit) is not int
            or self.stagnation_repeat_limit < 2
        ):
            raise ValueError(
                "stagnation_repeat_limit must be null or an integer >= 2"
            )
        nonnegative_ints = {"infrastructure_retries": self.infrastructure_retries}
        for name, value in nonnegative_ints.items():
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        positive_ints = {
            "query_top_k": self.query_top_k,
            "bootstrap_resamples": self.bootstrap_resamples,
        }
        for name, value in positive_ints.items():
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.max_tokens is not None and (
            type(self.max_tokens) is not int or self.max_tokens < 1
        ):
            raise ValueError("max_tokens must be null or a positive integer")
        if not isinstance(self.repair_strategy, dict):
            raise ValueError("repair_strategy must be a mapping")
        allowed_repair_keys = {
            "mode",
            "same_error_repeat_limit",
            "max_compiler_calls_per_route",
            "max_routes",
            "reset_context_on_route_switch",
            "initial_routes",
            "no_progress_demote_after",
            "route_similarity_threshold",
            "restore_best_after_no_progress",
            "deduplicate_queries_by_state",
            "failure_memory_repeat_threshold",
            "failure_memory_summary_max_states",
            "block_exact_failed_proofs",
        }
        unknown_repair_keys = set(self.repair_strategy) - allowed_repair_keys
        if unknown_repair_keys:
            raise ValueError(
                "unknown repair_strategy keys: "
                + ", ".join(sorted(unknown_repair_keys))
            )
        repair_mode = str(self.repair_strategy.get("mode", "free"))
        if repair_mode not in {
            "free",
            "structured",
            "free_multiroute",
            "free_failure_memory",
        }:
            raise ValueError(
                "repair_strategy.mode must be free, structured, free_multiroute, "
                "or free_failure_memory"
            )
        if repair_mode == "structured":
            for name, default, minimum in (
                ("same_error_repeat_limit", 2, 2),
                ("max_compiler_calls_per_route", 8, 1),
                ("max_routes", 4, 1),
            ):
                value = self.repair_strategy.get(name, default)
                if type(value) is not int or value < minimum:
                    raise ValueError(
                        f"repair_strategy.{name} must be an integer >= {minimum}"
                    )
            reset_context = self.repair_strategy.get(
                "reset_context_on_route_switch", True
            )
            if type(reset_context) is not bool:
                raise ValueError(
                    "repair_strategy.reset_context_on_route_switch must be a bool"
                )
        if repair_mode == "free_multiroute":
            for name, default, minimum in (
                ("initial_routes", 4, 2),
                ("no_progress_demote_after", 2, 1),
            ):
                value = self.repair_strategy.get(name, default)
                if type(value) is not int or value < minimum:
                    raise ValueError(
                        f"repair_strategy.{name} must be an integer >= {minimum}"
                    )
            similarity = self.repair_strategy.get(
                "route_similarity_threshold", 0.70
            )
            if (
                isinstance(similarity, bool)
                or not isinstance(similarity, (int, float))
                or not 0.0 < float(similarity) < 1.0
            ):
                raise ValueError(
                    "repair_strategy.route_similarity_threshold must be in (0, 1)"
                )
            for name, default in (
                ("restore_best_after_no_progress", True),
                ("deduplicate_queries_by_state", True),
            ):
                value = self.repair_strategy.get(name, default)
                if type(value) is not bool:
                    raise ValueError(f"repair_strategy.{name} must be a bool")
        if repair_mode == "free_failure_memory":
            for name, default, minimum in (
                ("failure_memory_repeat_threshold", 2, 2),
                ("failure_memory_summary_max_states", 3, 1),
            ):
                value = self.repair_strategy.get(name, default)
                if type(value) is not int or value < minimum:
                    raise ValueError(
                        f"repair_strategy.{name} must be an integer >= {minimum}"
                    )
            for name, default in (
                ("deduplicate_queries_by_state", True),
                ("block_exact_failed_proofs", True),
            ):
                value = self.repair_strategy.get(name, default)
                if type(value) is not bool:
                    raise ValueError(f"repair_strategy.{name} must be a bool")
        for section_name, section in (
            ("model", self.model),
            ("retrieval", self.retrieval),
            ("compiler", self.compiler),
        ):
            if "operation_retries" not in section:
                continue
            retries = section["operation_retries"]
            if type(retries) is not int or retries < 0:
                raise ValueError(
                    f"{section_name}.operation_retries must be a non-negative integer"
                )
        initial_search_policy = self.model.get("initial_search_policy", "legacy")
        if initial_search_policy not in {
            "legacy",
            "forced_first_query",
            "optional_gap_only",
        }:
            raise ValueError(
                "model.initial_search_policy must be legacy, forced_first_query, "
                "or optional_gap_only"
            )
        retrieval_context_policy = self.model.get(
            "retrieval_context_policy", "legacy"
        )
        if retrieval_context_policy not in {
            "legacy",
            "indexed_adopted_failed",
        }:
            raise ValueError(
                "model.retrieval_context_policy must be legacy or "
                "indexed_adopted_failed"
            )

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ProtocolConfig":
        data = dict(payload)
        if "systems" in data and not isinstance(data["systems"], tuple):
            data["systems"] = tuple(data["systems"])
        return cls(**data)


@dataclass(frozen=True)
class MiniF2FProblem(JsonRecord):
    problem_id: str
    split: str
    formal_statement: str
    header: str
    informal_statement: str
    source_index: int
    category: str | None = None


COMPILER_FAILURE_KINDS = {
    "none",
    "proof",
    "rejected",
    "timeout",
    "resource",
    "configuration",
    "infrastructure",
}


@dataclass(frozen=True)
class CompilerResult(JsonRecord):
    success: bool
    complete: bool
    has_sorry: bool
    timed_out: bool
    rejected: bool
    error: str
    stdout: str
    stderr: str
    exit_code: int | None
    elapsed_s: float
    source_hash: str | None = None
    failure_kind: str = "none"

    def __post_init__(self) -> None:
        if self.failure_kind not in COMPILER_FAILURE_KINDS:
            allowed = ", ".join(sorted(COMPILER_FAILURE_KINDS))
            raise ValueError(f"failure_kind must be one of: {allowed}")
        if self.success and self.failure_kind != "none":
            raise ValueError("a successful compiler result must have failure_kind='none'")
        if not self.success and self.failure_kind == "none":
            raise ValueError("an unsuccessful compiler result must have a non-none failure_kind")
        if self.timed_out != (self.failure_kind == "timeout"):
            raise ValueError("timed_out must be true exactly when failure_kind='timeout'")
        if self.rejected != (self.failure_kind == "rejected"):
            raise ValueError("rejected must be true exactly when failure_kind='rejected'")


@dataclass(frozen=True)
class QueryToolResult(JsonRecord):
    tool_name: str
    query: str
    results: list[dict[str, Any]]
    elapsed_s: float
    error: str | None = None
    operation_retries: int = 0
    failure_kind: str = "none"

    def __post_init__(self) -> None:
        if self.failure_kind not in {"none", "validation", "infrastructure"}:
            raise ValueError(
                "query failure_kind must be none, validation, or infrastructure"
            )
        if type(self.operation_retries) is not int or self.operation_retries < 0:
            raise ValueError("query operation_retries must be a non-negative integer")
        if self.error is None and self.failure_kind != "none":
            raise ValueError("successful query result must have failure_kind='none'")
        if self.error is not None and self.failure_kind == "none":
            raise ValueError("failed query result must classify failure_kind")


@dataclass(frozen=True)
class TrajectoryRecord(JsonRecord):
    stage: str
    split: str
    problem_id: str
    system: str
    sample_index: int
    config_hash: str
    seed: int
    status: str
    success: bool
    final_proof: str
    final_error: str
    compiler_calls: int
    query_calls: int
    timed_out: bool
    retrieved_results: list[dict[str, Any]]
    events: list[dict[str, Any]]
    model_calls: int = 0
    token_usage: dict[str, int] = field(default_factory=dict)
    elapsed_s: float = 0.0

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "TrajectoryRecord":
        return cls(**validate_trajectory_payload(payload))


class TrajectoryValidationError(ValueError):
    """Raised when a trajectory payload does not match its durable schema."""


TRAJECTORY_STATUSES = frozenset({"complete", "infrastructure_error"})
_TRAJECTORY_STRING_FIELDS = (
    "stage",
    "split",
    "problem_id",
    "system",
    "config_hash",
    "status",
    "final_proof",
    "final_error",
)
_TRAJECTORY_NONEMPTY_STRING_FIELDS = (
    "stage",
    "split",
    "problem_id",
    "system",
    "config_hash",
)
_TRAJECTORY_BOOL_FIELDS = ("success", "timed_out")
_TRAJECTORY_INT_FIELDS = (
    "sample_index",
    "seed",
    "compiler_calls",
    "query_calls",
    "model_calls",
)


def validate_trajectory_payload(
    record: TrajectoryRecord | Mapping[str, Any],
) -> dict[str, Any]:
    """Validate and return a plain durable ``TrajectoryRecord`` payload.

    Type checks deliberately reject Python's ``bool``-as-``int`` behavior and
    truthy strings so corrupted JSON cannot change pass/fail metrics.
    """

    if isinstance(record, TrajectoryRecord):
        payload = record.to_dict()
    elif isinstance(record, Mapping):
        payload = dict(record)
    else:
        raise TrajectoryValidationError(
            f"trajectory payload must be a mapping, got {type(record).__name__}"
        )

    field_names = {item.name for item in fields(TrajectoryRecord)}
    missing = sorted(field_names - set(payload))
    if missing:
        if len(missing) == 1:
            raise TrajectoryValidationError(
                f"trajectory field {missing[0]!r} is required"
            )
        raise TrajectoryValidationError(
            f"trajectory fields are required: {', '.join(missing)}"
        )
    unexpected = sorted(set(payload) - field_names)
    if unexpected:
        raise TrajectoryValidationError(
            f"unexpected trajectory fields: {', '.join(unexpected)}"
        )

    for name in _TRAJECTORY_STRING_FIELDS:
        if type(payload[name]) is not str:
            raise TrajectoryValidationError(
                f"trajectory field {name!r} must be a string, got {type(payload[name]).__name__}"
            )
    for name in _TRAJECTORY_NONEMPTY_STRING_FIELDS:
        if not payload[name]:
            raise TrajectoryValidationError(
                f"trajectory field {name!r} must not be empty"
            )
    if payload["status"] not in TRAJECTORY_STATUSES:
        allowed = ", ".join(sorted(TRAJECTORY_STATUSES))
        raise TrajectoryValidationError(
            f"trajectory field 'status' must be one of: {allowed}"
        )

    for name in _TRAJECTORY_BOOL_FIELDS:
        if type(payload[name]) is not bool:
            raise TrajectoryValidationError(
                f"trajectory field {name!r} must be a bool, got {type(payload[name]).__name__}"
            )
    for name in _TRAJECTORY_INT_FIELDS:
        if type(payload[name]) is not int:
            raise TrajectoryValidationError(
                f"trajectory field {name!r} must be an int, got {type(payload[name]).__name__}"
            )
        if payload[name] < 0:
            raise TrajectoryValidationError(
                f"trajectory field {name!r} must be non-negative"
            )

    for name in ("retrieved_results", "events"):
        value = payload[name]
        if type(value) is not list:
            raise TrajectoryValidationError(
                f"trajectory field {name!r} must be a list, got {type(value).__name__}"
            )
        for index, item in enumerate(value):
            if type(item) is not dict:
                raise TrajectoryValidationError(
                    f"trajectory field {name!r} item {index} must be an object"
                )

    token_usage = payload["token_usage"]
    if type(token_usage) is not dict:
        raise TrajectoryValidationError(
            f"trajectory field 'token_usage' must be a dict, got {type(token_usage).__name__}"
        )
    for name, value in token_usage.items():
        if type(name) is not str:
            raise TrajectoryValidationError(
                "trajectory field 'token_usage' keys must be strings"
            )
        if type(value) is not int:
            raise TrajectoryValidationError(
                f"trajectory field 'token_usage' value for {name!r} must be an int"
            )
        if value < 0:
            raise TrajectoryValidationError(
                f"trajectory field 'token_usage' value for {name!r} must be non-negative"
            )

    elapsed_s = payload["elapsed_s"]
    if type(elapsed_s) not in (int, float) or not math.isfinite(float(elapsed_s)):
        raise TrajectoryValidationError(
            "trajectory field 'elapsed_s' must be a finite number"
        )
    if elapsed_s < 0:
        raise TrajectoryValidationError(
            "trajectory field 'elapsed_s' must be non-negative"
        )
    if payload["status"] == "infrastructure_error" and payload["success"]:
        raise TrajectoryValidationError(
            "an infrastructure_error trajectory cannot have success=true"
        )
    return payload


TrajectoryKey = tuple[str, str, str, str, int, str]


def record_key(record: TrajectoryRecord | Mapping[str, Any]) -> TrajectoryKey:
    """Return the durable, split-qualified identity of one trajectory."""

    def value(name: str) -> Any:
        if isinstance(record, Mapping):
            return record[name]
        return getattr(record, name)

    return (
        str(value("stage")),
        str(value("split")),
        str(value("problem_id")),
        str(value("system")),
        int(value("sample_index")),
        str(value("config_hash")),
    )
