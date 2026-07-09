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
    prompt_template: str = ""
    max_query_calls_per_attempt: int = 3
    max_compiler_calls_per_attempt: int = 8
    query_top_k: int = 10
    compiler_timeout_s: float = 60.0
    attempt_timeout_s: float = 600.0
    temperature: float = 0.6
    top_p: float = 0.95
    max_tokens: int = 8192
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
