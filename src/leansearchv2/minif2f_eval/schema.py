"""Typed, JSON-serializable records shared by MiniF2F evaluation stages."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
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
