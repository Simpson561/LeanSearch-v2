"""Native-tool trajectory state machine for one MiniF2F proof attempt."""

from __future__ import annotations

import asyncio
import copy
import hashlib
import itertools
import json
import re
import time
from collections.abc import Callable
from typing import Any

from leansearchv2.imo_eval.compile_repair import (
    classify_proof_edit,
    diagnostic_progress,
    feedback_as_user_message,
    structured_feedback,
)
from leansearchv2.imo_eval.free_multiroute import (
    compare_formal_progress,
    dynamic_budget_share,
    formal_score,
    formal_snapshot,
    is_materially_distinct,
    normalized_query,
    proof_state_fingerprint,
)
from leansearchv2.imo_eval.failure_memory import ProblemFailureMemory

from .artifacts import canonical_json_hash
from .model import NativeToolCall, QwenCompletion
from .prompts import initial_messages, tools_for_system
from .retrieval import (
    QUERY_TOOL_NAME,
    VIEW_SEARCH_RESULTS_TOOL_NAME,
    format_retrieval_context,
    view_search_results_tool_definition,
)
from .schema import MiniF2FProblem, ProtocolConfig, TrajectoryRecord


MAX_MODEL_VISIBLE_COMPILER_ERROR_CHARS = 4000
DEFAULT_FULL_RETRIEVAL_HISTORY_MESSAGES = 1
_RETRIEVAL_COMPACTION_KEYS = ("name", "module_name", "kind")
INDEXED_RETRIEVAL_CONTEXT_POLICY = "indexed_adopted_failed"
_DECLARATION_IDENTIFIER_CHARS = r"A-Za-z0-9_'."


INDEXED_RETRIEVAL_CONTEXT_SUFFIX = """

Search results use a result_id and declaration numbers. The newest
search_mathlib response is shown in full. Older responses are reduced to the
original query plus declarations actually used in a submitted proof and
declarations implicated in a failed proof. Their complete cards remain stored
by the host. Call view_search_results with the exact result_id and selected
numbers whenever an older signature or description is needed again; this does
not issue a new search."""


def _budget_exhausted(count: int, limit: int | None) -> bool:
    """Return whether a finite tool-call budget has been consumed."""

    return limit is not None and count >= limit


def sample_seed(base_seed: int, problem_id: str, sample_index: int) -> int:
    payload = f"{base_seed}\0{problem_id}\0{sample_index}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") & 0x7FFFFFFF


def model_turn_seed(attempt_seed: int, turn: int) -> int:
    payload = f"{attempt_seed}\0turn\0{turn}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") & 0x7FFFFFFF


def model_no_tool_retry_seed(attempt_seed: int, turn: int, retry: int) -> int:
    payload = (
        f"{attempt_seed}\0turn\0{turn}\0no_tool_retry\0{retry}".encode("utf-8")
    )
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") & 0x7FFFFFFF


def _tool_arguments(call: NativeToolCall) -> dict[str, Any]:
    value = json.loads(call.arguments)
    if type(value) is not dict:
        raise ValueError("tool arguments must be a JSON object")
    return value


def _valid_view_search_arguments(
    arguments: dict[str, Any],
    *,
    indexed_results: dict[str, dict[str, Any]] | None = None,
) -> bool:
    result_id = arguments.get("result_id")
    numbers = arguments.get("numbers")
    if (
        type(result_id) is not str
        or not result_id
        or type(numbers) is not list
        or not numbers
        or len(numbers) > 50
        or any(type(number) is not int or not 1 <= number <= 50 for number in numbers)
        or len(set(numbers)) != len(numbers)
    ):
        return False
    if indexed_results is None:
        return True
    stored = indexed_results.get(result_id)
    return stored is not None and all(
        number <= len(stored.get("results") or []) for number in numbers
    )


def _valid_retrieval_only_completion(
    completion: QwenCompletion,
    *,
    indexed_results: dict[str, dict[str, Any]],
) -> bool:
    """Classify calls that consume total-model but not proof-model budget."""

    if not completion.tool_calls:
        return False
    for call in completion.tool_calls:
        try:
            arguments = _tool_arguments(call)
        except (TypeError, ValueError):
            return False
        if call.name == QUERY_TOOL_NAME:
            query = arguments.get("query")
            if type(query) is not str or not query.strip():
                return False
        elif call.name == VIEW_SEARCH_RESULTS_TOOL_NAME:
            if not _valid_view_search_arguments(
                arguments,
                indexed_results=indexed_results,
            ):
                return False
        else:
            return False
    return True


def _indexed_retrieval_payload(
    result: Any,
    *,
    result_id: str,
    response_mode: str,
) -> dict[str, Any]:
    payload = json.loads(
        format_retrieval_context(result, response_mode=response_mode)
    )
    payload["result_id"] = result_id
    payload["results"] = [
        {"number": number, **row}
        for number, row in enumerate(payload.get("results") or [], 1)
        if isinstance(row, dict)
    ]
    payload["result_count"] = len(payload["results"])
    return payload


def _append_indexed_retrieval_context(
    state: dict[str, Any],
    *,
    call_id: str,
    result: Any,
    response_mode: str,
) -> None:
    result_id = f"R{state['next_indexed_search_result_id']}"
    state["next_indexed_search_result_id"] += 1
    payload = _indexed_retrieval_payload(
        result,
        result_id=result_id,
        response_mode=response_mode,
    )
    state["indexed_search_results"][result_id] = payload
    state["indexed_search_result_order"].append(result_id)
    state["messages"].append(
        {
            "role": "tool",
            "tool_call_id": call_id,
            "content": json.dumps(payload, ensure_ascii=False, sort_keys=True),
        }
    )
    state["events"].append(
        {
            "type": "indexed_search_result_stored",
            "result_id": result_id,
            "query": payload.get("query"),
            "result_count": len(payload["results"]),
            "payload": payload,
        }
    )


def _declaration_occurs(name: str, material: str) -> bool:
    if not name or not material:
        return False
    return re.search(
        rf"(?<![{_DECLARATION_IDENTIFIER_CHARS}]){re.escape(name)}"
        rf"(?![{_DECLARATION_IDENTIFIER_CHARS}])",
        material,
    ) is not None


def _record_indexed_declaration_usage(
    state: dict[str, Any],
    *,
    proof: str,
    result_payload: dict[str, Any],
) -> None:
    failed = not bool(result_payload.get("success"))
    failure_material = proof + "\n" + str(result_payload.get("error") or "")
    names = {
        str(row.get("name"))
        for payload in state["indexed_search_results"].values()
        for row in payload.get("results") or []
        if isinstance(row, dict) and row.get("name")
    }
    for name in names:
        used = _declaration_occurs(name, proof)
        implicated = failed and _declaration_occurs(name, failure_material)
        if not used and not implicated:
            continue
        usage = state["indexed_declaration_usage"].setdefault(
            name,
            {"adopted": False, "failed": False},
        )
        usage["adopted"] = bool(usage["adopted"] or used)
        usage["failed"] = bool(usage["failed"] or implicated)


def _refresh_indexed_retrieval_contexts(state: dict[str, Any]) -> list[dict[str, Any]]:
    order = state["indexed_search_result_order"]
    latest = order[-1] if order else None
    usage = state["indexed_declaration_usage"]
    events: list[dict[str, Any]] = []
    for message in state["messages"]:
        if message.get("role") != "tool" or not isinstance(message.get("content"), str):
            continue
        try:
            visible = json.loads(message["content"])
        except (TypeError, json.JSONDecodeError):
            continue
        if not isinstance(visible, dict) or visible.get("tool_name") != QUERY_TOOL_NAME:
            continue
        result_id = visible.get("result_id")
        stored = state["indexed_search_results"].get(result_id)
        if stored is None:
            continue
        if result_id == latest:
            refreshed = stored
            representation = "full_current"
        else:
            names = [
                str(row.get("name"))
                for row in stored.get("results") or []
                if isinstance(row, dict) and row.get("name")
            ]
            refreshed = {
                "tool_name": QUERY_TOOL_NAME,
                "result_id": result_id,
                "query": stored.get("query"),
                "adopted_declarations": sorted(
                    name for name in names if usage.get(name, {}).get("adopted")
                ),
                "failed_declarations": sorted(
                    name for name in names if usage.get(name, {}).get("failed")
                ),
                "context_compacted": True,
                "compaction_note": (
                    "The complete numbered cards remain stored. Use "
                    "view_search_results with this result_id and selected numbers."
                ),
            }
            representation = "indexed_summary"
        rendered = json.dumps(refreshed, ensure_ascii=False, sort_keys=True)
        if rendered == message["content"]:
            continue
        previous = message["content"]
        message["content"] = rendered
        events.append(
            {
                "type": "indexed_retrieval_context_update",
                "result_id": result_id,
                "representation": representation,
                "payload": refreshed,
                "original_chars": len(previous),
                "updated_chars": len(rendered),
                "updated_sha256": hashlib.sha256(rendered.encode("utf-8")).hexdigest(),
            }
        )
    return events


def _view_indexed_search_results(
    state: dict[str, Any],
    arguments: dict[str, Any],
) -> dict[str, Any]:
    if not _valid_view_search_arguments(
        arguments,
        indexed_results=state["indexed_search_results"],
    ):
        return {
            "tool_name": VIEW_SEARCH_RESULTS_TOOL_NAME,
            "success": False,
            "error": "invalid or unavailable result_id/numbers",
        }
    result_id = str(arguments["result_id"])
    numbers = list(arguments["numbers"])
    stored = state["indexed_search_results"][result_id]
    selected = [stored["results"][number - 1] for number in numbers]
    return {
        "tool_name": VIEW_SEARCH_RESULTS_TOOL_NAME,
        "success": True,
        "result_id": result_id,
        "query": stored.get("query"),
        "results": selected,
    }


def _assistant_message(completion: QwenCompletion) -> dict[str, Any]:
    message: dict[str, Any] = {
        "role": "assistant",
        "content": completion.content or None,
    }
    if completion.tool_calls:
        tool_calls: list[dict[str, Any]] = []
        for call in completion.tool_calls:
            rendered = call.as_openai_dict()
            try:
                _tool_arguments(call)
            except (TypeError, ValueError):
                # vLLM parses every assistant tool-call argument when replaying
                # chat history. A generation cut off at max_tokens can leave a
                # truncated JSON string which is useful audit evidence, but is
                # not valid history for the next recovery turn. Keep the raw
                # value in the model event and sanitize only this conversation
                # copy; the matching tool response explains the parse failure.
                rendered["function"]["arguments"] = "{}"
            tool_calls.append(rendered)
        message["tool_calls"] = tool_calls
    return message


def _bounded_diagnostic(value: str, limit: int) -> tuple[str, bool]:
    """Keep the beginning and repair-relevant tail of a long Lean diagnostic."""

    if len(value) <= limit:
        return value, False
    marker = "\n... compiler diagnostic truncated for model context ...\n"
    head = max(0, limit // 4)
    tail = max(0, limit - head - len(marker))
    return value[:head] + marker + value[-tail:], True


def _compiler_model_context(result_payload: dict[str, Any]) -> str:
    """Render a compact compiler response while retaining full artifact evidence."""

    error, truncated = _bounded_diagnostic(
        str(result_payload.get("error") or ""),
        MAX_MODEL_VISIBLE_COMPILER_ERROR_CHARS,
    )
    visible = {
        key: result_payload[key]
        for key in (
            "success",
            "complete",
            "has_sorry",
            "rejected",
            "failure_kind",
            "cached",
            "operation_retries",
            "guidance",
            "structured_feedback",
            "failure_memory",
        )
        if key in result_payload
    }
    visible["error"] = error
    visible["diagnostic_truncated"] = truncated
    return json.dumps(visible, ensure_ascii=False, sort_keys=True)


def _compact_old_retrieval_contexts(
    messages: list[dict[str, Any]], *, keep_full: int
) -> list[dict[str, Any]]:
    """Compact old search payloads without changing trajectory evidence.

    Each query event and ``retrieved_results`` entry retains the complete
    backend response. Only the replayed model conversation is compacted, and
    the most recent ``keep_full`` search responses remain byte-for-byte full.
    """

    if type(keep_full) is not int or keep_full < 0:
        raise ValueError("retrieval_history_full_results must be a non-negative integer")
    candidates: list[tuple[int, dict[str, Any]]] = []
    for index, message in enumerate(messages):
        if message.get("role") != "tool" or not isinstance(message.get("content"), str):
            continue
        try:
            payload = json.loads(message["content"])
        except (TypeError, json.JSONDecodeError):
            continue
        if (
            not isinstance(payload, dict)
            or payload.get("tool_name") != "search_mathlib"
            or not isinstance(payload.get("results"), list)
            or payload.get("context_compacted") is True
        ):
            continue
        candidates.append((index, payload))
    compact_count = max(0, len(candidates) - keep_full)
    events: list[dict[str, Any]] = []
    for index, payload in candidates[:compact_count]:
        original = messages[index]["content"]
        compact_results = [
            {key: row.get(key) for key in _RETRIEVAL_COMPACTION_KEYS}
            for row in payload["results"]
            if isinstance(row, dict)
        ]
        compact = {
            "tool_name": "search_mathlib",
            "query": payload.get("query"),
            "results": compact_results,
            "error": payload.get("error"),
            "context_compacted": True,
            "compaction_note": (
                "Older search details were removed from replay context; declaration "
                "names remain available and the complete result is preserved in the trajectory."
            ),
        }
        rendered = json.dumps(compact, ensure_ascii=False, sort_keys=True)
        messages[index]["content"] = rendered
        events.append(
            {
                "type": "context_compaction",
                "tool_name": "search_mathlib",
                "tool_call_id": messages[index].get("tool_call_id"),
                "policy": "retain_latest_full_search_results",
                "retained_full_search_messages": keep_full,
                "original_chars": len(original),
                "compacted_chars": len(rendered),
                "original_sha256": hashlib.sha256(original.encode("utf-8")).hexdigest(),
                "compacted_sha256": hashlib.sha256(rendered.encode("utf-8")).hexdigest(),
            }
        )
    return events


def _compact_old_graph_expand_contexts(
    messages: list[dict[str, Any]], *, keep_full: int
) -> list[dict[str, Any]]:
    """Retain full graph-expand evidence in events but bound replay context."""

    if type(keep_full) is not int or keep_full < 0:
        raise ValueError("graph_expand_history_full_results must be non-negative")
    candidates: list[tuple[int, dict[str, Any]]] = []
    for index, message in enumerate(messages):
        if message.get("role") != "tool" or not isinstance(message.get("content"), str):
            continue
        try:
            payload = json.loads(message["content"])
        except (TypeError, json.JSONDecodeError):
            continue
        if (
            isinstance(payload, dict)
            and payload.get("tool_name") == "graph_expand"
            and isinstance(payload.get("results"), list)
            and payload.get("context_compacted") is not True
        ):
            candidates.append((index, payload))
    events: list[dict[str, Any]] = []
    for index, payload in candidates[: max(0, len(candidates) - keep_full)]:
        original = messages[index]["content"]
        compact = {
            key: payload.get(key)
            for key in ("tool_name", "seeds", "intent", "max_hops", "top_k", "error")
        }
        compact["results"] = [
            {
                key: row.get(key)
                for key in ("declaration", "kind", "graph_rank", "seed", "hops", "relation_type")
            }
            for row in payload["results"]
            if isinstance(row, dict)
        ]
        compact["context_compacted"] = True
        compact["compaction_note"] = (
            "Older Lean types were removed from replay context; declaration names "
            "remain and the complete graph result is preserved in the trajectory."
        )
        rendered = json.dumps(compact, ensure_ascii=False, sort_keys=True)
        messages[index]["content"] = rendered
        events.append(
            {
                "type": "context_compaction",
                "tool_name": "graph_expand",
                "tool_call_id": messages[index].get("tool_call_id"),
                "original_chars": len(original),
                "compacted_chars": len(rendered),
            }
        )
    return events


def _stagnation_signature(
    proof: str, result_payload: dict[str, Any]
) -> str | None:
    """Hash a deterministic failed proof outcome, excluding runtime metadata."""

    if result_payload.get("success") or result_payload.get("failure_kind") not in {
        "proof",
        "rejected",
    }:
        return None
    material = {
        "proof": proof,
        "complete": result_payload.get("complete"),
        "has_sorry": result_payload.get("has_sorry"),
        "timed_out": result_payload.get("timed_out"),
        "rejected": result_payload.get("rejected"),
        "failure_kind": result_payload.get("failure_kind"),
        "error": result_payload.get("error"),
        "stdout": result_payload.get("stdout"),
        "stderr": result_payload.get("stderr"),
        "exit_code": result_payload.get("exit_code"),
    }
    return canonical_json_hash(material)


class AttemptRunner:
    def __init__(
        self,
        *,
        model: Any,
        compiler: Any,
        protocol: ProtocolConfig,
        query_tool: Any | None = None,
        stage: str,
        initial_messages_builder: Callable[[MiniF2FProblem], list[dict[str, Any]]] = initial_messages,
        tool_definitions_builder: Callable[[str], list[dict[str, Any]]] = tools_for_system,
    ) -> None:
        self.model = model
        self.compiler = compiler
        self.protocol = protocol
        self.query_tool = query_tool
        self.stage = stage
        self.initial_messages_builder = initial_messages_builder
        self.tool_definitions_builder = tool_definitions_builder

    async def run(
        self,
        problem: MiniF2FProblem,
        system: str,
        sample_index: int,
        seed: int | None = None,
    ) -> TrajectoryRecord:
        resolved_seed = (
            sample_seed(self.protocol.base_seed, problem.problem_id, sample_index)
            if seed is None
            else seed
        )
        repair_config = dict(self.protocol.repair_strategy)
        failure_memory: ProblemFailureMemory | None = None
        if repair_config.get("mode", "free") == "free_failure_memory":
            failure_memory = ProblemFailureMemory(
                problem,
                repeat_threshold=int(
                    repair_config.get("failure_memory_repeat_threshold", 2)
                ),
                summary_max_states=int(
                    repair_config.get("failure_memory_summary_max_states", 3)
                ),
            )
        initial_search_policy = str(
            self.protocol.model.get("initial_search_policy", "legacy")
        )
        messages = self.initial_messages_builder(problem)
        if initial_search_policy == "forced_first_query":
            messages[0]["content"] = str(messages[0]["content"]) + (
                "\n\nOn the first model turn, you must call search_mathlib before "
                "submitting any proof. This requirement applies only to the first "
                "turn; afterwards follow the ordinary free failure-memory policy."
            )
        elif initial_search_policy == "optional_gap_only":
            messages[0]["content"] = str(messages[0]["content"]) + (
                "\n\nThe first action is not required to be a search. Prefer to "
                "submit and compile a substantive proof immediately when you know a "
                "plausible route. Call search_mathlib only after identifying a "
                "specific missing declaration, definition, or bridge lemma; do not "
                "search merely to postpone constructing the proof."
            )
        retrieval_context_policy = str(
            self.protocol.model.get("retrieval_context_policy", "legacy")
        )
        if retrieval_context_policy == INDEXED_RETRIEVAL_CONTEXT_POLICY:
            messages[0]["content"] = (
                str(messages[0]["content"]) + INDEXED_RETRIEVAL_CONTEXT_SUFFIX
            )
        state: dict[str, Any] = {
            "messages": messages,
            "events": [],
            "retrieved_results": [],
            "compiler_calls": 0,
            "query_calls": 0,
            "graph_expand_calls": 0,
            "model_calls": 0,
            "proof_model_calls": 0,
            "token_usage": {},
            "compiler_cache": {},
            "success": False,
            "final_proof": "",
            "final_error": "",
            "status": "complete",
            "failure_memory": failure_memory,
            "failure_memory_query_cache": {},
            "indexed_search_results": {},
            "indexed_search_result_order": [],
            "indexed_declaration_usage": {},
            "next_indexed_search_result_id": 1,
            "view_search_results_calls": 0,
        }
        if initial_search_policy != "legacy":
            state["events"].append(
                {
                    "type": "initial_search_policy",
                    "policy": initial_search_policy,
                }
            )
        started = time.perf_counter()
        deadline = started + self.protocol.attempt_timeout_s

        def mark_timed_out() -> None:
            # Some HTTP transports can suppress task cancellation while a
            # response is arriving.  ``asyncio.wait_for`` then returns the
            # late result instead of raising TimeoutError.  Enforce the
            # scientific wall-clock budget again after the await so a late
            # proof can never be counted as a success.
            state["status"] = "complete"
            state["success"] = False
            state["final_proof"] = ""
            state["final_error"] = (
                f"attempt timed out after {self.protocol.attempt_timeout_s:g}s"
            )
            state["events"].append(
                {"type": "attempt_timeout", "error": state["final_error"]}
            )

        try:
            await asyncio.wait_for(
                self._run_inner(
                    problem,
                    system,
                    resolved_seed,
                    state,
                    deadline=deadline,
                ),
                timeout=self.protocol.attempt_timeout_s,
            )
            timed_out = (
                time.perf_counter() - started
                >= self.protocol.attempt_timeout_s
            )
            if timed_out:
                mark_timed_out()
        except asyncio.TimeoutError:
            timed_out = True
            # The enclosing wall-clock limit is part of the scientific
            # attempt budget, not a broken service. Count it as one completed,
            # unsolved sample so pass@k can continue with the next seed.
            mark_timed_out()
        except Exception as exc:
            # ``asyncio.wait_for`` cannot enforce its timeout immediately if
            # an awaited transport suppresses cancellation.  Such a transport
            # may eventually raise its own exception (for example ReadTimeout)
            # after the scientific attempt deadline.  Classify by the total
            # wall clock first so a late transport exception cannot turn one
            # attempt into multiple full timeout budgets via resume retries.
            if time.perf_counter() >= deadline:
                timed_out = True
                mark_timed_out()
            else:
                timed_out = False
                state["status"] = "infrastructure_error"
                state["final_error"] = f"{type(exc).__name__}: {exc}"
                state["events"].append(
                    {"type": "infrastructure_error", "error": state["final_error"]}
                )
        if failure_memory is not None:
            state["events"].append(failure_memory.summary())
        if (
            self.protocol.max_proof_model_calls_per_attempt is not None
            or retrieval_context_policy == INDEXED_RETRIEVAL_CONTEXT_POLICY
        ):
            state["events"].append(
                {
                    "type": "stage2_budget_context_summary",
                    "model_calls": int(state["model_calls"]),
                    "proof_model_calls": int(state["proof_model_calls"]),
                    "proof_model_call_limit": (
                        self.protocol.max_proof_model_calls_per_attempt
                    ),
                    "query_calls": int(state["query_calls"]),
                    "view_search_results_calls": int(
                        state["view_search_results_calls"]
                    ),
                    "retrieval_context_policy": retrieval_context_policy,
                    "stored_search_result_sets": len(
                        state["indexed_search_results"]
                    ),
                }
            )
        return TrajectoryRecord(
            stage=self.stage,
            split=problem.split,
            problem_id=problem.problem_id,
            system=system,
            sample_index=sample_index,
            config_hash=canonical_json_hash(self.protocol.to_dict()),
            seed=resolved_seed,
            status=state["status"],
            success=bool(state["success"]),
            final_proof=str(state["final_proof"]),
            final_error=str(state["final_error"]),
            compiler_calls=int(state["compiler_calls"]),
            query_calls=int(state["query_calls"]),
            timed_out=timed_out,
            retrieved_results=list(state["retrieved_results"]),
            events=list(state["events"]),
            model_calls=int(state["model_calls"]),
            token_usage=dict(state["token_usage"]),
            elapsed_s=time.perf_counter() - started,
        )

    async def _run_inner(
        self,
        problem: MiniF2FProblem,
        system: str,
        seed: int,
        state: dict[str, Any],
        *,
        deadline: float,
    ) -> None:
        if self.protocol.repair_strategy.get("mode", "free") == "free_multiroute":
            await self._run_free_multiroute(
                problem,
                system,
                seed,
                state,
                deadline=deadline,
            )
            return

        def enforce_deadline() -> None:
            # A transport may convert cancellation into a retry and return a
            # completion after the enclosing wait_for deadline.  Do not begin
            # any further model/tool work once that scientific budget has
            # expired.  Raising TimeoutError routes through run()'s canonical
            # terminal-timeout handling.
            if time.perf_counter() >= deadline:
                raise asyncio.TimeoutError

        tools = self.tool_definitions_builder(system)
        query_enabled = system != "compiler_only"
        if query_enabled and self.query_tool is None:
            raise RuntimeError("query-enabled system requires a query tool")
        retrieval_context_policy = str(
            self.protocol.model.get("retrieval_context_policy", "legacy")
        )
        indexed_retrieval_context = (
            retrieval_context_policy == INDEXED_RETRIEVAL_CONTEXT_POLICY
        )
        if indexed_retrieval_context:
            if not query_enabled:
                raise ValueError(
                    "indexed retrieval context requires a query-enabled system"
                )
            tools.append(view_search_results_tool_definition())
        sampling = {
            "temperature": self.protocol.temperature,
            "top_p": self.protocol.top_p,
            "max_tokens": self.protocol.max_tokens,
            "top_k": self.protocol.sampling_top_k,
            "chat_template_kwargs": self.protocol.model.get(
                "chat_template_kwargs", {"enable_thinking": True}
            ),
            "tool_choice": self.protocol.model.get("tool_choice", "auto"),
            "effort": self.protocol.model.get("effort"),
            "thinking_level": self.protocol.model.get("thinking_level"),
        }
        compiler_limit = self.protocol.max_compiler_calls_per_attempt
        query_limit = self.protocol.max_query_calls_per_attempt
        graph_expand_limit = self.protocol.retrieval.get(
            "max_graph_expand_calls_per_attempt", 0
        )
        if type(graph_expand_limit) is not int or graph_expand_limit < 0:
            raise ValueError(
                "retrieval.max_graph_expand_calls_per_attempt must be a non-negative integer"
            )
        model_limit = self.protocol.max_model_calls_per_attempt
        proof_model_limit = self.protocol.max_proof_model_calls_per_attempt
        stage2_model_accounting = (
            proof_model_limit is not None or indexed_retrieval_context
        )
        stagnation_limit = self.protocol.stagnation_repeat_limit
        repair_config = dict(self.protocol.repair_strategy)
        structured_mode = repair_config.get("mode", "free") == "structured"
        failure_memory_mode = (
            repair_config.get("mode", "free") == "free_failure_memory"
        )
        failure_memory = state.get("failure_memory")
        if failure_memory_mode and not isinstance(
            failure_memory, ProblemFailureMemory
        ):
            raise RuntimeError("free_failure_memory mode requires initialized memory")
        deduplicate_memory_queries = bool(
            repair_config.get("deduplicate_queries_by_state", True)
        )
        block_exact_failed_proofs = bool(
            repair_config.get("block_exact_failed_proofs", True)
        )
        same_error_repeat_limit = int(
            repair_config.get("same_error_repeat_limit", 2)
        )
        max_compiler_calls_per_route = int(
            repair_config.get("max_compiler_calls_per_route", 8)
        )
        max_routes = int(repair_config.get("max_routes", 4))
        reset_context_on_route_switch = bool(
            repair_config.get("reset_context_on_route_switch", True)
        )
        route_id = 1
        route_compiler_calls = 0
        previous_route_error: str | None = None
        previous_route_proof: str | None = None
        same_error_repeat_count = 0
        route_archive: list[dict[str, Any]] = []
        no_tool_response_attempts = int(
            self.protocol.model.get("no_tool_response_attempts", 1)
        )
        if no_tool_response_attempts < 1:
            raise ValueError("model.no_tool_response_attempts must be at least 1")
        previous_stagnation_signature: str | None = None
        stagnation_repeat_count = 0
        if model_limit is not None:
            turns = range(model_limit + 4)
        elif compiler_limit is None or query_limit is None:
            # Unlimited means unlimited by call count. AttemptRunner.run still
            # wraps this coroutine in the protocol's hard wall-clock timeout.
            turns = itertools.count()
        else:
            turns = range(compiler_limit + query_limit + 4)
        for turn in turns:
            enforce_deadline()
            if _budget_exhausted(state["model_calls"], model_limit):
                state["final_error"] = "model call budget exhausted"
                state["events"].append(
                    {
                        "type": "budget_exhausted",
                        "name": "model",
                        "limit": model_limit,
                    }
                )
                return
            if _budget_exhausted(
                state["proof_model_calls"], proof_model_limit
            ):
                state["final_error"] = "proof/repair model call budget exhausted"
                state["events"].append(
                    {
                        "type": "budget_exhausted",
                        "name": "proof_model",
                        "limit": proof_model_limit,
                    }
                )
                return
            if _budget_exhausted(state["compiler_calls"], compiler_limit):
                state["final_error"] = "compile_lean call budget exhausted"
                state["events"].append(
                    {
                        "type": "budget_exhausted",
                        "name": "compile_lean",
                        "limit": compiler_limit,
                    }
                )
                return
            available_tools = [
                tool
                for tool in tools
                if not (
                    tool["function"]["name"] == "search_mathlib"
                    and _budget_exhausted(state["query_calls"], query_limit)
                )
                and not (
                    tool["function"]["name"] == "graph_expand"
                    and _budget_exhausted(
                        state["graph_expand_calls"], graph_expand_limit
                    )
                )
            ]
            turn_sampling = dict(sampling)
            initial_search_policy = str(
                self.protocol.model.get("initial_search_policy", "legacy")
            )
            if turn == 0 and initial_search_policy == "forced_first_query":
                if not query_enabled:
                    raise ValueError(
                        "forced_first_query requires a query-enabled system"
                    )
                available_tools = [
                    tool
                    for tool in available_tools
                    if tool["function"]["name"] == "search_mathlib"
                ]
                if not available_tools:
                    raise ValueError(
                        "forced_first_query requires a positive search budget"
                    )
                turn_sampling["tool_choice"] = {
                    "type": "function",
                    "function": {"name": "search_mathlib"},
                }
            if (
                len(available_tools) == 1
                and available_tools[0]["function"]["name"] == "compile_lean"
            ):
                turn_sampling["tool_choice"] = {
                    "type": "function",
                    "function": {"name": "compile_lean"},
                }
            completion: QwenCompletion | None = None
            for no_tool_attempt in range(no_tool_response_attempts):
                if _budget_exhausted(state["model_calls"], model_limit):
                    state["final_error"] = "model call budget exhausted"
                    state["events"].append(
                        {
                            "type": "budget_exhausted",
                            "name": "model",
                            "limit": model_limit,
                        }
                    )
                    return
                if _budget_exhausted(
                    state["proof_model_calls"], proof_model_limit
                ):
                    state["final_error"] = (
                        "proof/repair model call budget exhausted"
                    )
                    state["events"].append(
                        {
                            "type": "budget_exhausted",
                            "name": "proof_model",
                            "limit": proof_model_limit,
                        }
                    )
                    return
                if indexed_retrieval_context:
                    state["events"].extend(
                        _refresh_indexed_retrieval_contexts(state)
                    )
                turn_seed = (
                    model_turn_seed(seed, turn)
                    if no_tool_attempt == 0
                    else model_no_tool_retry_seed(seed, turn, no_tool_attempt)
                )
                completion = await self.model.complete(
                    state["messages"],
                    available_tools,
                    turn_sampling,
                    turn_seed,
                    deadline=deadline,
                )
                enforce_deadline()
                state["model_calls"] += 1
                model_call_class_fields: dict[str, Any] = {}
                if stage2_model_accounting:
                    retrieval_only = _valid_retrieval_only_completion(
                        completion,
                        indexed_results=state["indexed_search_results"],
                    )
                    if retrieval_only:
                        model_call_class_fields = {
                            "model_call_class": "retrieval_only",
                            "proof_model_call_index": None,
                        }
                    else:
                        state["proof_model_calls"] += 1
                        model_call_class_fields = {
                            "model_call_class": "proof_repair",
                            "proof_model_call_index": state[
                                "proof_model_calls"
                            ],
                        }
                for name, value in completion.usage.items():
                    state["token_usage"][name] = (
                        state["token_usage"].get(name, 0) + value
                    )
                state["events"].append(
                    {
                        "type": "model",
                        "turn": turn,
                        "no_tool_attempt": no_tool_attempt + 1,
                        "content": completion.content,
                        "reasoning_content": completion.reasoning_content,
                        "finish_reason": completion.finish_reason,
                        "tool_calls": [
                            call.as_openai_dict() for call in completion.tool_calls
                        ],
                        "usage": completion.usage,
                        "provider_metadata": completion.provider_metadata,
                        "elapsed_s": completion.elapsed_s,
                        "operation_retries": completion.operation_retries,
                        "sampling": turn_sampling,
                        "seed": turn_seed,
                        **model_call_class_fields,
                        **({"route_id": route_id} if structured_mode else {}),
                    }
                )
                if completion.tool_calls:
                    break
                state["events"].append(
                    {
                        "type": "no_tool_response",
                        "turn": turn,
                        "attempt": no_tool_attempt + 1,
                        "limit": no_tool_response_attempts,
                    }
                )
            assert completion is not None
            if not completion.tool_calls:
                state["final_error"] = (
                    "model stopped without a successful compile_lean tool result "
                    f"for {no_tool_response_attempts} consecutive responses"
                )
                return
            state["messages"].append(_assistant_message(completion))
            search_budget_exhausted = False
            pending_route_switch: dict[str, Any] | None = None
            structured_routes_exhausted: dict[str, Any] | None = None
            for call in completion.tool_calls:
                try:
                    arguments = _tool_arguments(call)
                except (TypeError, ValueError) as exc:
                    content = json.dumps(
                        {"error": f"invalid tool arguments: {exc}"},
                        ensure_ascii=False,
                    )
                    state["messages"].append(
                        {"role": "tool", "tool_call_id": call.call_id, "content": content}
                    )
                    state["events"].append(
                        {"type": "tool_error", "name": call.name, "error": content}
                    )
                    if call.name == "compile_lean":
                        # A malformed compile tool call still represents the
                        # sample's generated proof candidate. Count it so
                        # pass@k never hides extra model resampling behind JSON
                        # repair turns.
                        state["compiler_calls"] += 1
                        state["final_error"] = f"invalid compile_lean arguments: {exc}"
                        if (
                            _budget_exhausted(state["compiler_calls"], compiler_limit)
                        ):
                            return
                    elif call.name == "graph_expand":
                        state["graph_expand_calls"] += 1
                    continue

                if call.name == "compile_lean":
                    if _budget_exhausted(state["compiler_calls"], compiler_limit):
                        state["final_error"] = "compile_lean call budget exhausted"
                        state["events"].append(
                            {
                                "type": "budget_exhausted",
                                "name": "compile_lean",
                                "limit": compiler_limit,
                            }
                        )
                        return
                    proof = arguments.get("proof")
                    if (
                        failure_memory_mode
                        and block_exact_failed_proofs
                        and type(proof) is str
                        and failure_memory.known_failed_proof(proof) is not None
                    ):
                        blocked = failure_memory.block_exact_failure(proof)
                        result_payload = {
                            "success": False,
                            "complete": False,
                            "has_sorry": False,
                            "rejected": False,
                            "failure_kind": "proof",
                            "cached": True,
                            "operation_retries": 0,
                            "error": blocked["directive"],
                            "failure_memory": {
                                "prevented_repeated_action": True,
                                **blocked,
                            },
                        }
                        state["final_proof"] = proof
                        state["final_error"] = blocked["directive"]
                        state["events"].append(
                            {
                                "type": "failure_memory_action_blocked",
                                **blocked,
                            }
                        )
                        if indexed_retrieval_context:
                            _record_indexed_declaration_usage(
                                state,
                                proof=proof,
                                result_payload=result_payload,
                            )
                        state["messages"].append(
                            {
                                "role": "tool",
                                "tool_call_id": call.call_id,
                                "content": _compiler_model_context(result_payload),
                            }
                        )
                        continue
                    state["compiler_calls"] += 1
                    if type(proof) is not str:
                        result_payload = {"error": "proof must be a string", "success": False}
                    else:
                        cached = proof in state["compiler_cache"]
                        if cached:
                            result = state["compiler_cache"][proof]
                            compiler_operation_retries = 0
                        else:
                            compiler_operation_retries = 0
                            retry_limit = int(
                                self.protocol.compiler.get("operation_retries", 0)
                            )
                            for retry in range(retry_limit + 1):
                                result = await self.compiler.compile(
                                    problem,
                                    proof,
                                    timeout_s=self.protocol.compiler_timeout_s,
                                )
                                enforce_deadline()
                                if result.failure_kind != "infrastructure":
                                    break
                                if retry >= retry_limit:
                                    break
                                compiler_operation_retries += 1
                            # Only memoize stable outcomes. A transient timeout
                            # or resource failure must be allowed to recover on
                            # the next submission of the same proof.
                            if result.success or result.failure_kind in {
                                "proof",
                                "rejected",
                            }:
                                state["compiler_cache"][proof] = result
                        result_payload = result.to_dict()
                        result_payload["cached"] = cached
                        result_payload["operation_retries"] = compiler_operation_retries
                        if cached and not result.success:
                            result_payload["guidance"] = (
                                "This exact proof already failed; submit a materially "
                                "different proof on the next call."
                            )
                        state["final_proof"] = proof
                        state["final_error"] = result.error
                        if result.success:
                            state["success"] = True
                    if indexed_retrieval_context and type(proof) is str:
                        _record_indexed_declaration_usage(
                            state,
                            proof=proof,
                            result_payload=result_payload,
                        )
                    if failure_memory_mode and type(proof) is str:
                        if (
                            not result_payload.get("success")
                            and result_payload.get("failure_kind")
                            in {"proof", "rejected"}
                        ):
                            observation = failure_memory.record_failure(
                                proof,
                                result_payload,
                            )
                            result_payload["failure_memory"] = observation[
                                "dead_end_summary"
                            ]
                            state["events"].append(
                                {
                                    "type": "failure_memory_observation",
                                    "state": observation["state"],
                                    "modification": observation["modification"],
                                    "occurrence": observation["occurrence"],
                                    "repeated": observation["repeated"],
                                }
                            )
                            if observation["repeated"]:
                                state["events"].append(
                                    {
                                        "type": "failure_memory_dead_end_prompt",
                                        "state_fingerprint": observation["state"][
                                            "state_fingerprint"
                                        ],
                                        "occurrence": observation["occurrence"],
                                        "summary": observation["dead_end_summary"],
                                    }
                                )
                        elif result_payload.get("success"):
                            success_memory = failure_memory.note_success(proof)
                            result_payload["failure_memory"] = success_memory
                            state["events"].append(
                                {
                                    "type": "failure_memory_success",
                                    **success_memory,
                                }
                            )
                    if (
                        structured_mode
                        and type(proof) is str
                        and not result_payload.get("success")
                        and result_payload.get("failure_kind") in {"proof", "rejected"}
                    ):
                        route_compiler_calls += 1
                        progress = diagnostic_progress(
                            previous_route_error,
                            str(result_payload.get("error") or ""),
                        )
                        if progress["same_error"]:
                            same_error_repeat_count += 1
                        else:
                            same_error_repeat_count = 1
                        switch_reason: str | None = None
                        if (
                            same_error_repeat_count >= same_error_repeat_limit
                            and not progress["made_progress"]
                        ):
                            switch_reason = "repeated_error_without_progress"
                        elif route_compiler_calls >= max_compiler_calls_per_route:
                            switch_reason = "route_compiler_budget_exhausted"
                        can_switch = switch_reason is not None and route_id < max_routes
                        feedback = structured_feedback(
                            proof=proof,
                            result_payload=result_payload,
                            previous_error=previous_route_error,
                            previous_proof=previous_route_proof,
                            route_id=route_id,
                            repeat_count=same_error_repeat_count,
                            route_switch=can_switch,
                        )
                        feedback["route_compiler_calls"] = route_compiler_calls
                        feedback["max_compiler_calls_per_route"] = (
                            max_compiler_calls_per_route
                        )
                        feedback["switch_reason"] = switch_reason
                        if can_switch:
                            feedback["next_route_id"] = route_id + 1
                            if pending_route_switch is None:
                                pending_route_switch = feedback
                        elif switch_reason is not None:
                            feedback["action"] = "stop_routes_exhausted"
                            feedback["repair_instruction"] = (
                                "All preregistered proof routes are exhausted. Stop this "
                                "attempt without repeating the current error."
                            )
                            structured_routes_exhausted = feedback
                        result_payload["structured_feedback"] = feedback
                        state["events"].append(
                            {
                                "type": "structured_repair_feedback",
                                "route_id": route_id,
                                "route_compiler_call": route_compiler_calls,
                                "feedback": feedback,
                            }
                        )
                        previous_route_error = str(result_payload.get("error") or "")
                        previous_route_proof = proof
                    compiler_event: dict[str, Any] = {
                        "type": "compiler",
                        "result": result_payload,
                    }
                    if structured_mode:
                        compiler_event["route_id"] = route_id
                        compiler_event["route_compiler_call"] = route_compiler_calls
                    state["events"].append(compiler_event)
                    state["messages"].append(
                        {
                            "role": "tool",
                            "tool_call_id": call.call_id,
                            "content": _compiler_model_context(result_payload),
                        }
                    )
                    signature = (
                        _stagnation_signature(proof, result_payload)
                        if type(proof) is str
                        else None
                    )
                    if signature is None:
                        previous_stagnation_signature = None
                        stagnation_repeat_count = 0
                    elif signature == previous_stagnation_signature:
                        stagnation_repeat_count += 1
                    else:
                        previous_stagnation_signature = signature
                        stagnation_repeat_count = 1
                    if (
                        stagnation_limit is not None
                        and stagnation_repeat_count >= stagnation_limit
                    ):
                        state["final_error"] = (
                            "attempt stagnated after "
                            f"{stagnation_repeat_count} consecutive identical "
                            "proof/compiler failures"
                        )
                        state["events"].append(
                            {
                                "type": "stagnation_termination",
                                "repeat_count": stagnation_repeat_count,
                                "limit": stagnation_limit,
                                "signature_sha256": signature,
                                "proof_sha256": hashlib.sha256(
                                    proof.encode("utf-8")
                                ).hexdigest(),
                                "compiler_failure_kind": result_payload.get(
                                    "failure_kind"
                                ),
                                "compiler_error_sha256": hashlib.sha256(
                                    str(result_payload.get("error") or "").encode(
                                        "utf-8"
                                    )
                                ).hexdigest(),
                                "error": state["final_error"],
                            }
                        )
                        return
                    if result_payload.get("failure_kind") in {
                        "configuration",
                        "infrastructure",
                    }:
                        state["status"] = "infrastructure_error"
                        return
                    if state["success"]:
                        return
                elif call.name == "search_mathlib" and query_enabled:
                    if failure_memory_mode:
                        query = arguments.get("query")
                        if type(query) is not str:
                            if _budget_exhausted(state["query_calls"], query_limit):
                                state["final_error"] = (
                                    "search_mathlib call budget exhausted"
                                )
                                search_budget_exhausted = True
                            else:
                                state["query_calls"] += 1
                                state["final_error"] = "query must be a string"
                            content = json.dumps(
                                {
                                    "error": state["final_error"],
                                    "success": False,
                                },
                                ensure_ascii=False,
                                sort_keys=True,
                            )
                            state["messages"].append(
                                {
                                    "role": "tool",
                                    "tool_call_id": call.call_id,
                                    "content": content,
                                }
                            )
                            state["events"].append(
                                {
                                    "type": "tool_error",
                                    "name": "search_mathlib",
                                    "error": content,
                                }
                            )
                            continue
                        state_fingerprint = proof_state_fingerprint(
                            failure_memory.current_proof,
                            failure_memory.current_snapshot,
                        )
                        cache_key = (
                            state_fingerprint,
                            normalized_query(query),
                        )
                        query_cache = state["failure_memory_query_cache"]
                        duplicate = (
                            deduplicate_memory_queries
                            and cache_key in query_cache
                        )
                        if duplicate:
                            result = query_cache[cache_key]
                            failure_memory.duplicate_queries_suppressed += 1
                            state["events"].append(
                                {
                                    "type": "duplicate_query_suppressed",
                                    "mode": "free_failure_memory",
                                    "query": query,
                                    "normalized_query": cache_key[1],
                                    "proof_state_fingerprint": state_fingerprint,
                                }
                            )
                        else:
                            if _budget_exhausted(
                                state["query_calls"], query_limit
                            ):
                                state["final_error"] = (
                                    "search_mathlib call budget exhausted"
                                )
                                content = json.dumps(
                                    {
                                        "error": state["final_error"],
                                        "success": False,
                                    },
                                    ensure_ascii=False,
                                    sort_keys=True,
                                )
                                state["messages"].append(
                                    {
                                        "role": "tool",
                                        "tool_call_id": call.call_id,
                                        "content": content,
                                    }
                                )
                                state["events"].append(
                                    {
                                        "type": "budget_exhausted",
                                        "name": "search_mathlib",
                                        "limit": query_limit,
                                    }
                                )
                                search_budget_exhausted = True
                                continue
                            state["query_calls"] += 1
                            result = await self.query_tool.search(query)
                            enforce_deadline()
                            query_cache[cache_key] = result
                            state["retrieved_results"].extend(result.results)
                            state["events"].append(
                                {
                                    "type": "query",
                                    "mode": "free_failure_memory",
                                    "proof_state_fingerprint": state_fingerprint,
                                    "result": result.to_dict(),
                                }
                            )
                        response_mode = getattr(
                            self.query_tool, "response_mode", "flat"
                        )
                        if indexed_retrieval_context:
                            _append_indexed_retrieval_context(
                                state,
                                call_id=call.call_id,
                                result=result,
                                response_mode=response_mode,
                            )
                        else:
                            state["messages"].append(
                                {
                                    "role": "tool",
                                    "tool_call_id": call.call_id,
                                    "content": format_retrieval_context(
                                        result,
                                        response_mode=response_mode,
                                    ),
                                }
                            )
                            state["events"].extend(
                                _compact_old_retrieval_contexts(
                                    state["messages"],
                                    keep_full=int(
                                        self.protocol.model.get(
                                            "retrieval_history_full_results",
                                            DEFAULT_FULL_RETRIEVAL_HISTORY_MESSAGES,
                                        )
                                    ),
                                )
                            )
                        if result.failure_kind == "infrastructure":
                            state["status"] = "infrastructure_error"
                            state["final_error"] = (
                                "search_mathlib infrastructure failure: "
                                f"{result.error}"
                            )
                            return
                        if (
                            not duplicate
                            and _budget_exhausted(
                                state["query_calls"], query_limit
                            )
                        ):
                            search_budget_exhausted = True
                        continue
                    if _budget_exhausted(state["query_calls"], query_limit):
                        state["final_error"] = "search_mathlib call budget exhausted"
                        state["events"].append(
                            {
                                "type": "budget_exhausted",
                                "name": "search_mathlib",
                                "limit": query_limit,
                            }
                        )
                        state["messages"].append(
                            {
                                "role": "tool",
                                "tool_call_id": call.call_id,
                                "content": json.dumps(
                                    {
                                        "error": state["final_error"],
                                        "success": False,
                                    },
                                    ensure_ascii=False,
                                    sort_keys=True,
                                ),
                            }
                        )
                        search_budget_exhausted = True
                        continue
                    state["query_calls"] += 1
                    query = arguments.get("query")
                    if type(query) is not str:
                        content = json.dumps(
                            {"error": "query must be a string", "success": False},
                            ensure_ascii=False,
                            sort_keys=True,
                        )
                        state["messages"].append(
                            {
                                "role": "tool",
                                "tool_call_id": call.call_id,
                                "content": content,
                            }
                        )
                        state["events"].append(
                            {
                                "type": "tool_error",
                                "name": "search_mathlib",
                                "error": content,
                            }
                        )
                        if _budget_exhausted(state["query_calls"], query_limit):
                            search_budget_exhausted = True
                        continue
                    result = await self.query_tool.search(query)
                    enforce_deadline()
                    state["retrieved_results"].extend(result.results)
                    state["events"].append(
                        {"type": "query", "result": result.to_dict()}
                    )
                    response_mode = getattr(
                        self.query_tool, "response_mode", "flat"
                    )
                    if indexed_retrieval_context:
                        _append_indexed_retrieval_context(
                            state,
                            call_id=call.call_id,
                            result=result,
                            response_mode=response_mode,
                        )
                    else:
                        state["messages"].append(
                            {
                                "role": "tool",
                                "tool_call_id": call.call_id,
                                "content": format_retrieval_context(
                                    result,
                                    response_mode=response_mode,
                                ),
                            }
                        )
                        state["events"].extend(
                            _compact_old_retrieval_contexts(
                                state["messages"],
                                keep_full=int(
                                    self.protocol.model.get(
                                        "retrieval_history_full_results",
                                        DEFAULT_FULL_RETRIEVAL_HISTORY_MESSAGES,
                                    )
                                ),
                            )
                        )
                    if result.failure_kind == "infrastructure":
                        state["status"] = "infrastructure_error"
                        state["final_error"] = (
                            f"search_mathlib infrastructure failure: {result.error}"
                        )
                        return
                    if _budget_exhausted(state["query_calls"], query_limit):
                        search_budget_exhausted = True
                elif (
                    call.name == VIEW_SEARCH_RESULTS_TOOL_NAME
                    and indexed_retrieval_context
                ):
                    state["view_search_results_calls"] += 1
                    result_payload = _view_indexed_search_results(state, arguments)
                    state["events"].append(
                        {
                            "type": "view_search_results",
                            "arguments": arguments,
                            "result": result_payload,
                        }
                    )
                    state["messages"].append(
                        {
                            "role": "tool",
                            "tool_call_id": call.call_id,
                            "content": json.dumps(
                                result_payload,
                                ensure_ascii=False,
                                sort_keys=True,
                            ),
                        }
                    )
                elif call.name == "graph_expand" and query_enabled:
                    if _budget_exhausted(
                        state["graph_expand_calls"], graph_expand_limit
                    ):
                        content = json.dumps(
                            {
                                "error": "graph_expand call budget exhausted",
                                "success": False,
                            },
                            ensure_ascii=False,
                            sort_keys=True,
                        )
                        state["messages"].append(
                            {"role": "tool", "tool_call_id": call.call_id, "content": content}
                        )
                        state["events"].append(
                            {
                                "type": "budget_exhausted",
                                "name": "graph_expand",
                                "limit": graph_expand_limit,
                            }
                        )
                        continue
                    state["graph_expand_calls"] += 1
                    result_payload = await self.query_tool.graph_expand(
                        seeds=arguments.get("seeds"),
                        intent=arguments.get("intent"),
                        max_hops=arguments.get("max_hops"),
                        top_k=arguments.get("top_k"),
                    )
                    enforce_deadline()
                    event_payload = {
                        "type": "graph_expand",
                        "arguments": arguments,
                        "result": result_payload,
                    }
                    state["events"].append(event_payload)
                    content = json.dumps(result_payload, ensure_ascii=False, sort_keys=True)
                    state["messages"].append(
                        {"role": "tool", "tool_call_id": call.call_id, "content": content}
                    )
                    state["events"].extend(
                        _compact_old_graph_expand_contexts(
                            state["messages"],
                            keep_full=int(
                                self.protocol.model.get(
                                    "graph_expand_history_full_results", 1
                                )
                            ),
                        )
                    )
                    if result_payload.get("failure_kind") == "infrastructure":
                        state["status"] = "infrastructure_error"
                        state["final_error"] = (
                            "graph_expand infrastructure failure: "
                            + str(result_payload.get("error") or "")
                        )
                        return
                else:
                    content = json.dumps(
                        {"error": f"tool {call.name!r} is not available"},
                        ensure_ascii=False,
                    )
                    state["messages"].append(
                        {"role": "tool", "tool_call_id": call.call_id, "content": content}
                    )
                    state["events"].append(
                        {"type": "tool_error", "name": call.name, "error": content}
                    )
            if state["success"]:
                return
            if structured_routes_exhausted is not None:
                state["final_error"] = (
                    "structured repair routes exhausted after "
                    f"{route_id} routes"
                )
                state["events"].append(
                    {
                        "type": "structured_routes_exhausted",
                        "route_id": route_id,
                        "max_routes": max_routes,
                        "feedback": structured_routes_exhausted,
                        "error": state["final_error"],
                    }
                )
                return
            if pending_route_switch is not None:
                archived = {
                    "route_id": route_id,
                    "compiler_calls": route_compiler_calls,
                    "last_error_fingerprint": pending_route_switch[
                        "error_fingerprint"
                    ],
                    "last_error_category": pending_route_switch[
                        "primary_error_category"
                    ],
                    "switch_reason": pending_route_switch["switch_reason"],
                }
                route_archive.append(archived)
                previous_route_id = route_id
                route_id += 1
                route_compiler_calls = 0
                previous_route_error = None
                previous_route_proof = None
                same_error_repeat_count = 0
                switch_message = feedback_as_user_message(
                    {
                        **pending_route_switch,
                        "route_archive": route_archive,
                        "active_route_id": route_id,
                    }
                )
                if reset_context_on_route_switch:
                    state["messages"] = self.initial_messages_builder(problem)
                state["messages"].append(
                    {"role": "user", "content": switch_message}
                )
                state["events"].append(
                    {
                        "type": "structured_route_switch",
                        "from_route_id": previous_route_id,
                        "to_route_id": route_id,
                        "reset_context": reset_context_on_route_switch,
                        "route_archive": list(route_archive),
                    }
                )
            if search_budget_exhausted:
                state["messages"].append(
                    {
                        "role": "user",
                        "content": (
                            "The search budget is exhausted. Do not search again; "
                            "now submit a complete proof with compile_lean."
                        ),
                    }
                )
        state["final_error"] = "model turn budget exhausted"

    async def _run_free_multiroute(
        self,
        problem: MiniF2FProblem,
        system: str,
        seed: int,
        state: dict[str, Any],
        *,
        deadline: float,
    ) -> None:
        """Run A1: independent free routes scheduled by formal Lean progress."""

        def enforce_deadline() -> None:
            if time.perf_counter() >= deadline:
                raise asyncio.TimeoutError

        tools = self.tool_definitions_builder(system)
        query_enabled = system != "compiler_only"
        if query_enabled and self.query_tool is None:
            raise RuntimeError("query-enabled system requires a query tool")
        sampling = {
            "temperature": self.protocol.temperature,
            "top_p": self.protocol.top_p,
            "max_tokens": self.protocol.max_tokens,
            "top_k": self.protocol.sampling_top_k,
            "chat_template_kwargs": self.protocol.model.get(
                "chat_template_kwargs", {"enable_thinking": True}
            ),
            "tool_choice": self.protocol.model.get("tool_choice", "auto"),
            "effort": self.protocol.model.get("effort"),
            "thinking_level": self.protocol.model.get("thinking_level"),
        }
        compiler_limit = self.protocol.max_compiler_calls_per_attempt
        query_limit = self.protocol.max_query_calls_per_attempt
        model_limit = self.protocol.max_model_calls_per_attempt
        config = dict(self.protocol.repair_strategy)
        initial_route_count = int(config.get("initial_routes", 4))
        demote_after = int(config.get("no_progress_demote_after", 2))
        similarity_threshold = float(
            config.get("route_similarity_threshold", 0.70)
        )
        restore_best = bool(config.get("restore_best_after_no_progress", True))
        deduplicate_queries = bool(
            config.get("deduplicate_queries_by_state", True)
        )
        no_tool_response_attempts = int(
            self.protocol.model.get("no_tool_response_attempts", 1)
        )
        if no_tool_response_attempts < 1:
            raise ValueError("model.no_tool_response_attempts must be at least 1")

        base_messages = self.initial_messages_builder(problem)
        routes: list[dict[str, Any]] = []
        route_by_id: dict[int, dict[str, Any]] = {}
        query_cache: dict[tuple[str, str], Any] = {}
        next_route_id = 1
        scheduler_step = 0
        last_post_initial_route_id: int | None = None
        post_initial_switches = 0
        winning_route_id: int | None = None
        winning_proof: str | None = None
        success_after_scheduler_switch = False

        def remaining(limit: int | None, used: int) -> int | None:
            return None if limit is None else max(limit - used, 0)

        def route_is_demoted(route: dict[str, Any]) -> bool:
            return bool(
                int(route["no_progress_streak"]) >= demote_after
                or int(route["same_error_repeat_count"]) >= 2
            )

        def route_budget_snapshot(route: dict[str, Any]) -> dict[str, Any]:
            active = sum(not route_is_demoted(item) for item in routes)
            if active == 0:
                active = len(routes)
            model_remaining = remaining(model_limit, int(state["model_calls"]))
            compiler_remaining = remaining(
                compiler_limit, int(state["compiler_calls"])
            )
            query_remaining = remaining(query_limit, int(state["query_calls"]))
            snapshot = {
                "global_model_calls_remaining": model_remaining,
                "global_compiler_calls_remaining": compiler_remaining,
                "global_query_calls_remaining": query_remaining,
                "soft_model_call_share": dynamic_budget_share(
                    model_remaining, active
                ),
                "soft_compiler_call_share": dynamic_budget_share(
                    compiler_remaining, active
                ),
                "soft_query_call_share": dynamic_budget_share(
                    query_remaining, active
                ),
            }
            route["remaining_budget"] = snapshot
            return snapshot

        def route_archive_text(
            *,
            exclude_id: int | None = None,
            include_proof_excerpt: bool = False,
        ) -> str:
            rows: list[str] = []
            for item in routes:
                if item["route_id"] == exclude_id:
                    continue
                proof = str(item.get("best_proof") or item.get("current_proof") or "")
                snapshot = item.get("best_snapshot") or item.get("current_snapshot") or {}
                summary = (
                    "route {route}: proof_sha256={digest}, score={score}, "
                    "category={category}, goals={goals}, stagnant={stagnant}".format(
                        route=item["route_id"],
                        digest=hashlib.sha256(proof.encode("utf-8")).hexdigest()[:16]
                        if proof
                        else "none",
                        score=item.get("best_score"),
                        category=snapshot.get("primary_error_category"),
                        goals=snapshot.get("unresolved_goal_count"),
                        stagnant=route_is_demoted(item),
                    )
                )
                if include_proof_excerpt and proof:
                    if len(proof) > 1800:
                        excerpt = proof[:1200] + "\n...\n" + proof[-500:]
                    else:
                        excerpt = proof
                    summary += "\n```lean\n" + excerpt + "\n```"
                rows.append(summary)
            return "\n".join(rows) if rows else "none yet"

        def new_route(
            *,
            reason: str,
            parent_route_id: int | None = None,
            messages: list[dict[str, Any]] | None = None,
            initialization_index: int | None = None,
        ) -> dict[str, Any]:
            nonlocal next_route_id
            route_id = next_route_id
            next_route_id += 1
            route_messages = (
                copy.deepcopy(base_messages)
                if messages is None
                else copy.deepcopy(messages)
            )
            if messages is None:
                if initialization_index is not None:
                    instruction = (
                        f"FREE_ROUTE_INITIALIZATION {initialization_index}/"
                        f"{initial_route_count}\n"
                        "Create an independent, materially different proof route. "
                        "Your first action on this route must submit a complete Lean "
                        "candidate to compile_lean. Do not merely describe a plan. "
                        "After this initialization you remain free to patch, rewrite, "
                        "search, or abandon the mechanism.\n\n"
                        "Previously initialized route summaries:\n"
                        + route_archive_text(include_proof_excerpt=True)
                    )
                else:
                    instruction = (
                        "FREE_ROUTE_EXPANSION\nAll existing routes are formally "
                        "stagnant. Create a new, materially different proof mechanism. "
                        "Submit a complete Lean candidate to compile_lean first; later "
                        "turns remain fully free.\n\nExisting route summaries:\n"
                        + route_archive_text(include_proof_excerpt=True)
                    )
                route_messages.append({"role": "user", "content": instruction})
            route = {
                "route_id": route_id,
                "origin": reason,
                "parent_route_id": parent_route_id,
                "messages": route_messages,
                "best_messages": None,
                "current_proof": None,
                "best_proof": None,
                "initial_proof": None,
                "current_error": None,
                "best_error": None,
                "current_snapshot": None,
                "best_snapshot": None,
                "best_score": [-1, 0, 0, 0, 0, 0],
                "no_progress_streak": 0,
                "same_error_repeat_count": 0,
                "model_calls": 0,
                "compiler_calls": 0,
                "query_calls": 0,
                "query_history": [],
                "last_selected_step": -1,
                "remaining_budget": {},
                "success": False,
            }
            routes.append(route)
            route_by_id[route_id] = route
            state["events"].append(
                {
                    "type": "free_route_created",
                    "route_id": route_id,
                    "origin": reason,
                    "parent_route_id": parent_route_id,
                    "initialization_index": initialization_index,
                }
            )
            return route

        def scheduler_message(route: dict[str, Any]) -> str:
            budget = route_budget_snapshot(route)
            current = route.get("current_snapshot") or {}
            best = route.get("best_snapshot") or {}
            return (
                "FREE_ROUTE_RESUME\n"
                f"active_route_id={route['route_id']}\n"
                f"formal_current={json.dumps(current, ensure_ascii=False, sort_keys=True)}\n"
                f"formal_best={json.dumps(best, ensure_ascii=False, sort_keys=True)}\n"
                f"remaining_budget={json.dumps(budget, ensure_ascii=False, sort_keys=True)}\n"
                "The best candidate and its compiler response remain earlier in this "
                "route's private context. You are free to make a local modification, "
                "a substantial revision, a complete rewrite, call search_mathlib, or "
                "abandon this mechanism. The host will preserve the old best candidate.\n"
                "Other route summaries:\n"
                + route_archive_text(exclude_id=int(route["route_id"]))
            )

        async def compile_candidate(
            proof: str,
        ) -> tuple[dict[str, Any], bool]:
            cached = proof in state["compiler_cache"]
            if cached:
                result = state["compiler_cache"][proof]
                operation_retries = 0
            else:
                operation_retries = 0
                retry_limit = int(
                    self.protocol.compiler.get("operation_retries", 0)
                )
                for retry in range(retry_limit + 1):
                    result = await self.compiler.compile(
                        problem,
                        proof,
                        timeout_s=self.protocol.compiler_timeout_s,
                    )
                    enforce_deadline()
                    if result.failure_kind != "infrastructure":
                        break
                    if retry >= retry_limit:
                        break
                    operation_retries += 1
                if result.success or result.failure_kind in {"proof", "rejected"}:
                    state["compiler_cache"][proof] = result
            payload = result.to_dict()
            payload["cached"] = cached
            payload["operation_retries"] = operation_retries
            if cached and not result.success:
                payload["guidance"] = (
                    "This exact proof already failed. You remain free to revise or "
                    "replace it, but resubmitting it cannot create formal progress."
                )
            return payload, bool(result.success)

        def update_route_from_compile(
            route: dict[str, Any],
            proof: str,
            result_payload: dict[str, Any],
        ) -> dict[str, Any]:
            previous_snapshot = route.get("current_snapshot")
            previous_proof = route.get("current_proof")
            snapshot = formal_snapshot(proof, result_payload)
            progress = compare_formal_progress(previous_snapshot, snapshot)
            edit = classify_proof_edit(previous_proof, proof)
            if progress["same_normalized_error"] and not progress["made_progress"]:
                route["same_error_repeat_count"] = (
                    int(route["same_error_repeat_count"]) + 1
                )
            else:
                route["same_error_repeat_count"] = 1
            if progress["made_progress"]:
                route["no_progress_streak"] = 0
            else:
                route["no_progress_streak"] = int(route["no_progress_streak"]) + 1
            route["current_proof"] = proof
            route["current_error"] = str(result_payload.get("error") or "")
            route["current_snapshot"] = snapshot
            if route["initial_proof"] is None:
                route["initial_proof"] = proof
            candidate_score = formal_score(snapshot)
            best_updated = route["best_proof"] is None or candidate_score > list(
                route["best_score"]
            )
            if best_updated:
                route["best_proof"] = proof
                route["best_error"] = str(result_payload.get("error") or "")
                route["best_snapshot"] = snapshot
                route["best_score"] = candidate_score
            feedback = {
                "schema_version": 1,
                "route_id": route["route_id"],
                "formal_snapshot": snapshot,
                "formal_progress": progress,
                "proof_edit_from_route_candidate": edit,
                "best_candidate_updated": best_updated,
                "best_candidate_preserved": True,
                "no_progress_streak": route["no_progress_streak"],
                "same_error_repeat_count": route["same_error_repeat_count"],
                "route_demoted": route_is_demoted(route),
                "freedom": [
                    "local_modify",
                    "substantial_revision",
                    "complete_rewrite",
                    "search_mathlib",
                    "abandon_route",
                ],
            }
            result_payload["free_multiroute_feedback"] = feedback
            return feedback

        async def run_route_turn(
            route: dict[str, Any],
            *,
            phase: str,
            force_compile: bool,
            selected_after_switch: bool,
        ) -> dict[str, Any]:
            nonlocal scheduler_step, winning_route_id, winning_proof
            nonlocal success_after_scheduler_switch
            enforce_deadline()
            if _budget_exhausted(state["model_calls"], model_limit):
                return {"terminal": True, "success": False}
            if _budget_exhausted(state["compiler_calls"], compiler_limit):
                return {"terminal": True, "success": False}
            if phase == "scheduled":
                route["messages"].append(
                    {"role": "user", "content": scheduler_message(route)}
                )
            else:
                route_budget_snapshot(route)
            messages_before_turn = copy.deepcopy(route["messages"])
            available_tools = [
                tool
                for tool in tools
                if not (
                    tool["function"]["name"] == "search_mathlib"
                    and _budget_exhausted(state["query_calls"], query_limit)
                )
            ]
            if force_compile:
                available_tools = [
                    tool
                    for tool in available_tools
                    if tool["function"]["name"] == "compile_lean"
                ]
            turn_sampling = dict(sampling)
            if force_compile or (
                len(available_tools) == 1
                and available_tools[0]["function"]["name"] == "compile_lean"
            ):
                turn_sampling["tool_choice"] = {
                    "type": "function",
                    "function": {"name": "compile_lean"},
                }
            completion: QwenCompletion | None = None
            for no_tool_attempt in range(no_tool_response_attempts):
                if _budget_exhausted(state["model_calls"], model_limit):
                    return {"terminal": True, "success": False}
                turn_seed = (
                    model_turn_seed(seed, scheduler_step)
                    if no_tool_attempt == 0
                    else model_no_tool_retry_seed(
                        seed, scheduler_step, no_tool_attempt
                    )
                )
                completion = await self.model.complete(
                    route["messages"],
                    available_tools,
                    turn_sampling,
                    turn_seed,
                    deadline=deadline,
                )
                enforce_deadline()
                state["model_calls"] += 1
                route["model_calls"] += 1
                for name, value in completion.usage.items():
                    state["token_usage"][name] = (
                        state["token_usage"].get(name, 0) + value
                    )
                state["events"].append(
                    {
                        "type": "model",
                        "turn": scheduler_step,
                        "no_tool_attempt": no_tool_attempt + 1,
                        "content": completion.content,
                        "reasoning_content": completion.reasoning_content,
                        "finish_reason": completion.finish_reason,
                        "tool_calls": [
                            call.as_openai_dict() for call in completion.tool_calls
                        ],
                        "usage": completion.usage,
                        "provider_metadata": completion.provider_metadata,
                        "elapsed_s": completion.elapsed_s,
                        "operation_retries": completion.operation_retries,
                        "sampling": turn_sampling,
                        "seed": turn_seed,
                        "route_id": route["route_id"],
                        "phase": phase,
                        "route_budget": dict(route["remaining_budget"]),
                    }
                )
                if completion.tool_calls:
                    break
                state["events"].append(
                    {
                        "type": "no_tool_response",
                        "turn": scheduler_step,
                        "attempt": no_tool_attempt + 1,
                        "limit": no_tool_response_attempts,
                        "route_id": route["route_id"],
                    }
                )
            scheduler_step += 1
            route["last_selected_step"] = scheduler_step
            assert completion is not None
            if not completion.tool_calls:
                route["no_progress_streak"] += 1
                route_budget_snapshot(route)
                return {"terminal": False, "success": False}

            route["messages"].append(_assistant_message(completion))
            message_route = route
            restore_route_to_best = False
            for call in completion.tool_calls:
                try:
                    arguments = _tool_arguments(call)
                except (TypeError, ValueError) as exc:
                    content = json.dumps(
                        {"error": f"invalid tool arguments: {exc}"},
                        ensure_ascii=False,
                    )
                    message_route["messages"].append(
                        {
                            "role": "tool",
                            "tool_call_id": call.call_id,
                            "content": content,
                        }
                    )
                    state["events"].append(
                        {
                            "type": "tool_error",
                            "name": call.name,
                            "error": content,
                            "route_id": message_route["route_id"],
                        }
                    )
                    if call.name == "compile_lean":
                        state["compiler_calls"] += 1
                        message_route["compiler_calls"] += 1
                        state["final_error"] = (
                            f"invalid compile_lean arguments: {exc}"
                        )
                    continue

                if call.name == "compile_lean":
                    if _budget_exhausted(state["compiler_calls"], compiler_limit):
                        state["final_error"] = "compile_lean call budget exhausted"
                        state["events"].append(
                            {
                                "type": "budget_exhausted",
                                "name": "compile_lean",
                                "limit": compiler_limit,
                            }
                        )
                        return {"terminal": True, "success": False}
                    state["compiler_calls"] += 1
                    message_route["compiler_calls"] += 1
                    proof = arguments.get("proof")
                    if type(proof) is not str:
                        result_payload = {
                            "error": "proof must be a string",
                            "success": False,
                            "complete": False,
                            "failure_kind": "proof",
                        }
                        compile_success = False
                    else:
                        result_payload, compile_success = await compile_candidate(proof)

                    target_route = message_route
                    if (
                        phase == "scheduled"
                        and type(proof) is str
                        and target_route.get("current_proof")
                    ):
                        edit = classify_proof_edit(
                            str(target_route["current_proof"]), proof
                        )
                        distinct, max_similarity = is_materially_distinct(
                            proof,
                            [str(target_route["current_proof"])],
                            similarity_threshold=similarity_threshold,
                        )
                        if edit["kind"] == "full_rewrite" and distinct:
                            child = new_route(
                                reason="model_complete_rewrite",
                                parent_route_id=int(target_route["route_id"]),
                                messages=target_route["messages"],
                            )
                            target_route["messages"] = messages_before_turn
                            message_route = child
                            target_route = child
                            target_route["compiler_calls"] += 1
                            route["compiler_calls"] -= 1
                            state["events"].append(
                                {
                                    "type": "free_route_fork",
                                    "from_route_id": route["route_id"],
                                    "to_route_id": child["route_id"],
                                    "reason": "model_complete_rewrite",
                                    "proof_edit": edit,
                                    "maximum_similarity_to_parent": max_similarity,
                                }
                            )

                    if type(proof) is str:
                        feedback = update_route_from_compile(
                            target_route, proof, result_payload
                        )
                    else:
                        feedback = {
                            "route_id": target_route["route_id"],
                            "formal_progress": {"made_progress": False},
                        }
                        target_route["no_progress_streak"] += 1
                    compiler_event = {
                        "type": "compiler",
                        "route_id": target_route["route_id"],
                        "result": result_payload,
                        "formal_progress": feedback.get("formal_progress"),
                    }
                    state["events"].append(compiler_event)
                    target_route["messages"].append(
                        {
                            "role": "tool",
                            "tool_call_id": call.call_id,
                            "content": _compiler_model_context(result_payload),
                        }
                    )
                    if feedback.get("best_candidate_updated"):
                        target_route["best_messages"] = copy.deepcopy(
                            target_route["messages"]
                        )
                    state["final_proof"] = str(proof or "")
                    state["final_error"] = str(result_payload.get("error") or "")
                    if compile_success:
                        target_route["success"] = True
                        state["success"] = True
                        if winning_route_id is None:
                            winning_route_id = int(target_route["route_id"])
                            winning_proof = str(proof)
                            success_after_scheduler_switch = bool(
                                phase == "scheduled"
                                and (
                                    selected_after_switch
                                    or target_route["route_id"] != route["route_id"]
                                )
                            )
                        # The A1 protocol explicitly requires four initial
                        # routes. Preserve an early verified proof, but finish
                        # initializing the remaining independent routes before
                        # terminating the attempt.
                        return {
                            "terminal": phase != "initialization",
                            "success": True,
                        }
                    if result_payload.get("failure_kind") in {
                        "configuration",
                        "infrastructure",
                    }:
                        state["status"] = "infrastructure_error"
                        state["success"] = False
                        return {"terminal": True, "success": False}
                    restore_route_to_best = bool(
                        restore_best
                        and target_route.get("best_messages")
                        and int(target_route["no_progress_streak"]) >= demote_after
                    )
                elif call.name == "search_mathlib" and query_enabled:
                    query = arguments.get("query")
                    if type(query) is not str:
                        content = json.dumps(
                            {"error": "query must be a string", "success": False},
                            ensure_ascii=False,
                            sort_keys=True,
                        )
                        message_route["messages"].append(
                            {
                                "role": "tool",
                                "tool_call_id": call.call_id,
                                "content": content,
                            }
                        )
                        state["events"].append(
                            {
                                "type": "tool_error",
                                "name": "search_mathlib",
                                "error": content,
                                "route_id": message_route["route_id"],
                            }
                        )
                        continue
                    state_fingerprint = proof_state_fingerprint(
                        message_route.get("current_proof"),
                        message_route.get("current_snapshot"),
                    )
                    cache_key = (state_fingerprint, normalized_query(query))
                    duplicate = deduplicate_queries and cache_key in query_cache
                    if duplicate:
                        result = query_cache[cache_key]
                        state["events"].append(
                            {
                                "type": "duplicate_query_suppressed",
                                "route_id": message_route["route_id"],
                                "query": query,
                                "proof_state_fingerprint": state_fingerprint,
                            }
                        )
                    else:
                        if _budget_exhausted(state["query_calls"], query_limit):
                            content = json.dumps(
                                {
                                    "error": "search_mathlib call budget exhausted",
                                    "success": False,
                                },
                                ensure_ascii=False,
                                sort_keys=True,
                            )
                            message_route["messages"].append(
                                {
                                    "role": "tool",
                                    "tool_call_id": call.call_id,
                                    "content": content,
                                }
                            )
                            continue
                        state["query_calls"] += 1
                        message_route["query_calls"] += 1
                        result = await self.query_tool.search(query)
                        enforce_deadline()
                        query_cache[cache_key] = result
                        state["retrieved_results"].extend(result.results)
                        state["events"].append(
                            {
                                "type": "query",
                                "route_id": message_route["route_id"],
                                "proof_state_fingerprint": state_fingerprint,
                                "result": result.to_dict(),
                            }
                        )
                    message_route["query_history"].append(
                        {
                            "query": query,
                            "normalized_query": cache_key[1],
                            "proof_state_fingerprint": state_fingerprint,
                            "duplicate_suppressed": duplicate,
                        }
                    )
                    message_route["messages"].append(
                        {
                            "role": "tool",
                            "tool_call_id": call.call_id,
                            "content": format_retrieval_context(
                                result,
                                response_mode=getattr(
                                    self.query_tool, "response_mode", "flat"
                                ),
                            ),
                        }
                    )
                    compactions = _compact_old_retrieval_contexts(
                        message_route["messages"],
                        keep_full=int(
                            self.protocol.model.get(
                                "retrieval_history_full_results",
                                DEFAULT_FULL_RETRIEVAL_HISTORY_MESSAGES,
                            )
                        ),
                    )
                    for event in compactions:
                        event["route_id"] = message_route["route_id"]
                    state["events"].extend(compactions)
                    if result.failure_kind == "infrastructure":
                        state["status"] = "infrastructure_error"
                        state["success"] = False
                        state["final_error"] = (
                            f"search_mathlib infrastructure failure: {result.error}"
                        )
                        return {"terminal": True, "success": False}
                else:
                    content = json.dumps(
                        {"error": f"tool {call.name!r} is not available"},
                        ensure_ascii=False,
                    )
                    message_route["messages"].append(
                        {
                            "role": "tool",
                            "tool_call_id": call.call_id,
                            "content": content,
                        }
                    )
                    state["events"].append(
                        {
                            "type": "tool_error",
                            "name": call.name,
                            "error": content,
                            "route_id": message_route["route_id"],
                        }
                    )

            if restore_route_to_best and message_route.get("best_messages"):
                discarded_snapshot = message_route.get("current_snapshot")
                message_route["messages"] = copy.deepcopy(
                    message_route["best_messages"]
                )
                message_route["messages"].append(
                    {
                        "role": "user",
                        "content": (
                            "FREE_ROUTE_BEST_RESTORED\nThe host preserved and restored "
                            "this route's strongest formally observed candidate after "
                            "two non-progressing submissions. You remain free to patch, "
                            "rewrite, search, or abandon it."
                        ),
                    }
                )
                message_route["current_proof"] = message_route["best_proof"]
                message_route["current_error"] = message_route["best_error"]
                message_route["current_snapshot"] = message_route["best_snapshot"]
                state["events"].append(
                    {
                        "type": "free_route_best_restored",
                        "route_id": message_route["route_id"],
                        "discarded_snapshot": discarded_snapshot,
                        "best_snapshot": message_route["best_snapshot"],
                    }
                )
            route_budget_snapshot(message_route)
            return {"terminal": False, "success": False}

        def select_route() -> dict[str, Any]:
            non_demoted = [route for route in routes if not route_is_demoted(route)]
            pool = non_demoted or routes
            return max(
                pool,
                key=lambda route: (
                    tuple(route.get("best_score") or [-1, 0, 0, 0, 0, 0]),
                    scheduler_step - int(route["last_selected_step"]),
                    -int(route["model_calls"]),
                    -int(route["route_id"]),
                ),
            )

        def finalize_route_audit() -> None:
            if state["success"] and winning_proof is not None:
                state["final_proof"] = winning_proof
                state["final_error"] = ""
            elif not state["success"]:
                candidates = [route for route in routes if route.get("best_proof")]
                if candidates:
                    best = max(
                        candidates,
                        key=lambda route: tuple(route["best_score"]),
                    )
                    state["final_proof"] = str(best["best_proof"])
                    state["final_error"] = str(best.get("best_error") or state["final_error"])
            prior_distinct: list[str] = []
            distinct_route_ids: list[int] = []
            route_summaries: list[dict[str, Any]] = []
            for route in routes:
                representative = str(
                    route.get("initial_proof") or route.get("best_proof") or ""
                )
                distinct, maximum_similarity = is_materially_distinct(
                    representative,
                    prior_distinct,
                    similarity_threshold=similarity_threshold,
                ) if representative else (False, 1.0)
                if distinct:
                    prior_distinct.append(representative)
                    distinct_route_ids.append(int(route["route_id"]))
                route_summaries.append(
                    {
                        "route_id": route["route_id"],
                        "origin": route["origin"],
                        "parent_route_id": route["parent_route_id"],
                        "model_calls": route["model_calls"],
                        "compiler_calls": route["compiler_calls"],
                        "query_calls": route["query_calls"],
                        "query_history_count": len(route["query_history"]),
                        "query_history": list(route["query_history"]),
                        "no_progress_streak": route["no_progress_streak"],
                        "same_error_repeat_count": route["same_error_repeat_count"],
                        "demoted_at_end": route_is_demoted(route),
                        "best_score": route["best_score"],
                        "current_snapshot": route["current_snapshot"],
                        "best_snapshot": route["best_snapshot"],
                        "current_proof_sha256": hashlib.sha256(
                            str(route.get("current_proof") or "").encode("utf-8")
                        ).hexdigest()
                        if route.get("current_proof")
                        else None,
                        "representative_proof_sha256": hashlib.sha256(
                            representative.encode("utf-8")
                        ).hexdigest()
                        if representative
                        else None,
                        "materially_distinct_from_prior": distinct,
                        "maximum_similarity_to_prior": maximum_similarity,
                        "success": route["success"],
                        "remaining_budget": route["remaining_budget"],
                    }
                )
            state["events"].append(
                {
                    "type": "free_multiroute_summary",
                    "schema_version": 1,
                    "initial_routes_requested": initial_route_count,
                    "initial_routes_completed": sum(
                        route["origin"] == "initial_diverse_route"
                        and route["initial_proof"] is not None
                        for route in routes
                    ),
                    "routes_explored": len(routes),
                    "materially_distinct_routes": len(distinct_route_ids),
                    "materially_distinct_route_ids": distinct_route_ids,
                    "post_initial_route_switches": post_initial_switches,
                    "winning_route_id": winning_route_id,
                    "success_after_scheduler_switch": success_after_scheduler_switch,
                    "duplicate_queries_suppressed": sum(
                        event.get("type") == "duplicate_query_suppressed"
                        for event in state["events"]
                    ),
                    "routes": route_summaries,
                }
            )

        try:
            for initialization_index in range(1, initial_route_count + 1):
                if _budget_exhausted(state["model_calls"], model_limit) or _budget_exhausted(
                    state["compiler_calls"], compiler_limit
                ):
                    break
                route = new_route(
                    reason="initial_diverse_route",
                    initialization_index=initialization_index,
                )
                while route["initial_proof"] is None:
                    outcome = await run_route_turn(
                        route,
                        phase="initialization",
                        force_compile=True,
                        selected_after_switch=False,
                    )
                    if outcome["terminal"]:
                        return
                    if _budget_exhausted(
                        state["model_calls"], model_limit
                    ) or _budget_exhausted(state["compiler_calls"], compiler_limit):
                        return

            if state["success"]:
                return

            while True:
                enforce_deadline()
                if _budget_exhausted(state["model_calls"], model_limit):
                    state["final_error"] = "model call budget exhausted"
                    state["events"].append(
                        {"type": "budget_exhausted", "name": "model", "limit": model_limit}
                    )
                    return
                if _budget_exhausted(state["compiler_calls"], compiler_limit):
                    state["final_error"] = "compile_lean call budget exhausted"
                    state["events"].append(
                        {
                            "type": "budget_exhausted",
                            "name": "compile_lean",
                            "limit": compiler_limit,
                        }
                    )
                    return
                all_stagnant = bool(routes) and all(route_is_demoted(route) for route in routes)
                if all_stagnant:
                    selected = new_route(reason="all_routes_stagnant_expansion")
                    force_compile = True
                    state["events"].append(
                        {
                            "type": "free_all_routes_stagnant",
                            "new_route_id": selected["route_id"],
                            "stagnant_route_ids": [
                                route["route_id"] for route in routes[:-1]
                            ],
                        }
                    )
                else:
                    selected = select_route()
                    force_compile = selected.get("current_proof") is None
                switched = (
                    last_post_initial_route_id is not None
                    and last_post_initial_route_id != selected["route_id"]
                )
                if switched:
                    post_initial_switches += 1
                    state["events"].append(
                        {
                            "type": "free_route_switch",
                            "from_route_id": last_post_initial_route_id,
                            "to_route_id": selected["route_id"],
                            "reason": "formal_progress_scheduler",
                            "to_route_best_score": selected["best_score"],
                        }
                    )
                last_post_initial_route_id = int(selected["route_id"])
                outcome = await run_route_turn(
                    selected,
                    phase="scheduled",
                    force_compile=force_compile,
                    selected_after_switch=switched,
                )
                if outcome["terminal"]:
                    return
        finally:
            finalize_route_audit()
