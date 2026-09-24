"""Safe MiniF2F proof source construction and Lean compiler backends."""

from __future__ import annotations

import asyncio
import hashlib
import importlib.metadata as importlib_metadata
import inspect
import json
import math
import os
import re
import signal
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .sandbox import (
    SANDBOX_CONFIGURATION_PREFIX,
    SANDBOX_INFRASTRUCTURE_PREFIX,
    SandboxConfigurationError,
    build_sandbox_policy,
    resolve_project_environment,
    resolve_installed_toolchain,
    sandbox_command,
    write_sandbox_policy,
)
from .schema import CompilerResult, MiniF2FProblem


EXPECTED_LEAN_VERSION = "v4.28.0-rc1"
EXPECTED_LEAN_TOOLCHAIN = f"leanprover/lean4:{EXPECTED_LEAN_VERSION}"
EXPECTED_REPL_REV = "v1.3.17"
EXPECTED_REPL_TAG = f"{EXPECTED_REPL_REV}_lean-toolchain-{EXPECTED_LEAN_VERSION}"
EXPECTED_REPL_COMMIT = "cf7282896e683d50a9a446ec3854265e2e886894"
MINIMUM_LEAN_INTERACT_VERSION = (0, 11, 4)
PERSISTENT_WORKER_CPU_LIMIT_S = 24 * 60 * 60
DEFAULT_MAX_OUTPUT_BYTES = 4 * 1024 * 1024
ALLOWED_PROOF_AXIOMS = frozenset({"Classical.choice", "Quot.sound", "propext"})

# The pinned brando MiniF2F snapshot predates two Mathlib import moves.  Keep
# the dataset bytes immutable for benchmark identity, and translate only the
# exact import commands at compilation time for the pinned Mathlib v4.28 tree.
MINIF2F_IMPORT_COMPATIBILITY = {
    "Mathlib.Algebra.BigOperators.Basic": "Mathlib.Algebra.BigOperators.Fin",
    "Mathlib.Data.Nat.Digits": "Mathlib.Data.Nat.Digits.Defs",
}

_FORBIDDEN_BYPASSES = frozenset({"sorry", "admit", "axiom", "unsafe"})
_UNSUPPORTED_COMMAND_TOKENS = frozenset(
    {
        "abbrev",
        "attribute",
        "builtin_initialize",
        "class",
        "def",
        "elab",
        "end",
        "example",
        "export",
        "import",
        "inductive",
        "initialize",
        "instance",
        "lemma",
        "macro",
        "namespace",
        "opaque",
        "open",
        "run_cmd",
        "section",
        "set_option",
        "structure",
        "syntax",
        "theorem",
    }
)
_TERMINAL_SORRY_RE = re.compile(r":= sorry(?P<trailing>[ \t\r\n]*)\Z")
_DIAGNOSTIC_RE = re.compile(
    r"^.*?:(?P<line>\d+):(?P<column>\d+):\s*"
    r"(?P<severity>error|warning|info|trace)(?:\([^)]*\))?:\s*(?P<message>.*)$"
)
_DECLARATION_RE = re.compile(
    r"(?:^|\n)[ \t]*(?:theorem|lemma)[ \t]+(?P<name>[^\s:({\[]+)"
)
_AXIOM_LIST_RE = re.compile(
    r"depends on axioms:\s*\[(?P<axioms>[^\]]*)\]",
    re.IGNORECASE,
)


class LeanCompilerConfigurationError(RuntimeError):
    """Raised internally for deterministic, non-mathematical setup failures."""


class LeanResponseProtocolError(RuntimeError):
    """Raised when lean-interact returns an unknown response shape."""


class LeanOutputLimitError(RuntimeError):
    """Raised when candidate-controlled compiler output exceeds its byte budget."""


@dataclass(frozen=True)
class _DirectLeanLaunch:
    """One cached, exact-Lean launch configuration for a pinned Lake project."""

    executable: Path
    environment: dict[str, str]


def normalize_minif2f_header(header: str) -> str:
    """Translate only pinned, obsolete MiniF2F import commands for v4.28."""

    if type(header) is not str:
        raise ValueError("MiniF2F header must be a string")
    normalized: list[str] = []
    for line in header.splitlines(keepends=True):
        stripped = line.rstrip("\r\n")
        newline = line[len(stripped) :]
        prefix = "import "
        if stripped.startswith(prefix):
            module = stripped[len(prefix) :].strip()
            replacement = MINIF2F_IMPORT_COMPATIBILITY.get(module)
            if replacement is not None:
                indentation = stripped[: len(stripped) - len(stripped.lstrip())]
                line = f"{indentation}{prefix}{replacement}{newline}"
        normalized.append(line)
    return "".join(normalized)


def _declaration_name(statement: str) -> str:
    match = _DECLARATION_RE.search(statement)
    if match is None:
        raise ValueError("formal statement must declare a theorem or lemma")
    return match.group("name")


def _append_axiom_audit(source: str, statement: str) -> tuple[str, str]:
    declaration = _declaration_name(statement)
    return f"{source.rstrip()}\n\n#print axioms {declaration}\n", declaration


def _audited_axioms(stdout: str, stderr: str, declaration: str) -> set[str]:
    output = "\n".join((stdout, stderr))
    relevant = [line for line in output.splitlines() if declaration in line]
    for line in reversed(relevant):
        if "does not depend on any axioms" in line.lower():
            return set()
        match = _AXIOM_LIST_RE.search(line)
        if match is not None:
            return {
                item.strip()
                for item in match.group("axioms").split(",")
                if item.strip()
            }
    raise LeanCompilerConfigurationError(
        f"semantic axiom audit output is missing for declaration {declaration!r}"
    )


def _validate_memory_hard_limit(memory_hard_limit_mb: int | None) -> None:
    if memory_hard_limit_mb is not None and (
        type(memory_hard_limit_mb) is not int or memory_hard_limit_mb < 1
    ):
        raise ValueError("memory_hard_limit_mb must be a positive integer or None")


def _read_capped_repl_frame(stream: Any, *, max_bytes: int) -> str:
    """Read one binary ``\n\n``-terminated REPL frame without over-allocating."""

    if type(max_bytes) is not int or max_bytes < 1:
        raise ValueError("max_bytes must be a positive integer")
    output = bytearray()
    read = getattr(stream, "read1", None) or stream.read
    while not output.endswith(b"\n\n"):
        remaining = max_bytes - len(output)
        chunk = read(min(64 * 1024, remaining + 1))
        if not chunk:
            break
        if isinstance(chunk, str):
            chunk = chunk.encode("utf-8")
        if len(chunk) > remaining:
            output.extend(chunk[:remaining])
            raise LeanOutputLimitError(
                f"Lean REPL output limit exceeded ({max_bytes} bytes)"
            )
        output.extend(chunk)
    if not output:
        raise BrokenPipeError("The Lean server returned no output.")
    return output.decode("utf-8", errors="replace")


def _numeric_version_prefix(version: str) -> tuple[int, ...]:
    match = re.match(r"^(\d+(?:\.\d+)*)", version)
    if match is None:
        return ()
    return tuple(int(part) for part in match.group(1).split("."))


def validate_lean_interact_runtime() -> str:
    """Validate the pinned lean-interact API without constructing a project."""

    try:
        version = importlib_metadata.version("lean-interact")
    except importlib_metadata.PackageNotFoundError as exc:
        raise LeanCompilerConfigurationError(
            "LeanInteractCompiler configuration error: lean-interact>=0.11.4 is not installed"
        ) from exc
    if _numeric_version_prefix(version) < MINIMUM_LEAN_INTERACT_VERSION:
        raise LeanCompilerConfigurationError(
            "LeanInteractCompiler configuration error: lean-interact>=0.11.4 is required; "
            f"found {version}"
        )
    try:
        import lean_interact
    except ImportError as exc:
        raise LeanCompilerConfigurationError(
            "LeanInteractCompiler configuration error: lean-interact could not be imported"
        ) from exc

    required_exports = ("LeanREPLConfig", "LeanServer", "LocalProject", "Command")
    missing = [name for name in required_exports if not hasattr(lean_interact, name)]
    config_parameters = inspect.signature(lean_interact.LeanREPLConfig).parameters
    project_parameters = inspect.signature(lean_interact.LocalProject).parameters
    if missing or not {"local_repl_path", "build_repl"}.issubset(config_parameters):
        details = ", ".join(missing) if missing else "LeanREPLConfig parameters"
        raise LeanCompilerConfigurationError(
            f"LeanInteractCompiler configuration error: incompatible lean-interact API: {details}"
        )
    if "auto_build" not in project_parameters:
        raise LeanCompilerConfigurationError(
            "LeanInteractCompiler configuration error: incompatible LocalProject API"
        )
    for method in ("run", "async_run", "kill"):
        if not callable(getattr(lean_interact.LeanServer, method, None)):
            raise LeanCompilerConfigurationError(
                f"LeanInteractCompiler configuration error: LeanServer.{method} is unavailable"
            )
    return version


def _start_sandboxed_lean_server(
    server_type: type[Any],
    config: Any,
    repl_binary: Path,
    policy_path: Path,
    max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
) -> Any:
    """Start LeanServer without lean-interact's Linux ``preexec_fn`` hook.

    Resource limits are applied by the trusted child wrapper immediately
    before ``execve``. Keeping ``preexec_fn`` out of a multi-threaded Python
    process avoids the deadlock-prone fork-between-threads window.
    """

    class SandboxedLeanServer(server_type):
        def start(self) -> None:
            self._sandbox_max_output_bytes = max_output_bytes
            self._sandbox_stderr = bytearray()
            self._sandbox_stderr_error = None
            self._proc = subprocess.Popen(
                sandbox_command(policy_path, repl_binary, []),
                cwd=self.config.working_dir,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=False,
                bufsize=0,
                start_new_session=True,
                preexec_fn=None,
            )
            self._sandbox_pgid = self._proc.pid
            self._sandbox_stderr_thread = threading.Thread(
                target=self._drain_sandbox_stderr,
                daemon=True,
            )
            self._sandbox_stderr_thread.start()
            if not self.is_alive():
                stdout, stderr = self.get_stdout_stderr()
                raise ChildProcessError(
                    "The sandboxed Lean server could not be started:\n"
                    f"stdout: {stdout}\nstderr: {stderr}"
                )

        def _drain_sandbox_stderr(self) -> None:
            process = self._proc
            stream = getattr(process, "stderr", None)
            if process is None or stream is None:
                return
            read = getattr(stream, "read1", None) or stream.read
            try:
                while True:
                    remaining = max_output_bytes - len(self._sandbox_stderr)
                    chunk = read(min(64 * 1024, remaining + 1))
                    if not chunk:
                        return
                    if len(chunk) > remaining:
                        self._sandbox_stderr.extend(chunk[:remaining])
                        self._sandbox_stderr_error = LeanOutputLimitError(
                            f"Lean REPL stderr output limit exceeded ({max_output_bytes} bytes)"
                        )
                        try:
                            os.killpg(self._sandbox_pgid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                        return
                    self._sandbox_stderr.extend(chunk)
            except BaseException as exc:
                self._sandbox_stderr_error = exc

        def _execute_cmd_in_repl(
            self,
            json_query: str,
            verbose: bool,
            timeout: float | None,
        ) -> str:
            process = self._proc
            assert process is not None and process.stdin is not None and process.stdout is not None
            with self._lock:
                if self._sandbox_stderr_error is not None:
                    raise self._sandbox_stderr_error
                process.stdin.write(json_query.encode("utf-8") + b"\n\n")
                process.stdin.flush()
                result: list[str] = []
                failure: list[BaseException] = []

                def reader() -> None:
                    try:
                        result.append(
                            _read_capped_repl_frame(
                                process.stdout,
                                max_bytes=max_output_bytes,
                            )
                        )
                    except BaseException as exc:
                        failure.append(exc)

                thread = threading.Thread(target=reader, daemon=True)
                thread.start()
                thread.join(timeout)
                if thread.is_alive():
                    self.kill()
                    raise TimeoutError(
                        f"The Lean server did not respond in time (timeout={timeout}) and is now killed."
                    )
                if failure:
                    self.kill()
                    raise failure[0]
                if self._sandbox_stderr_error is not None:
                    self.kill()
                    raise self._sandbox_stderr_error
                return result[0]

        def get_stdout_stderr(self) -> tuple[str, str]:
            stdout = ""
            process = self._proc
            if process is not None and process.stdout is not None:
                value = process.stdout.read(max_output_bytes + 1)
                if len(value) > max_output_bytes:
                    raise LeanOutputLimitError(
                        f"Lean REPL startup output limit exceeded ({max_output_bytes} bytes)"
                    )
                stdout = value.decode("utf-8", errors="replace")
            return stdout, bytes(self._sandbox_stderr).decode("utf-8", errors="replace")

    return SandboxedLeanServer(config)


def replace_terminal_sorry(statement: str, proof: str) -> str:
    """Replace only an exact terminal ``:= sorry`` with a ``by`` proof."""

    if type(statement) is not str:
        raise ValueError("formal statement must be a string")
    if (
        type(proof) is not str
        or not proof.startswith("by")
        or (len(proof) > 2 and _is_identifier_continue(proof[2]))
    ):
        raise ValueError("candidate proof must start with `by`")
    match = _TERMINAL_SORRY_RE.search(statement)
    if match is None:
        raise ValueError("formal statement must end with the exact terminal placeholder `:= sorry`")
    return statement[: match.start()] + ":= " + proof + match.group("trailing")


def _is_identifier_start(character: str) -> bool:
    return character == "_" or character.isalpha()


def _is_identifier_continue(character: str) -> bool:
    return character == "_" or character == "'" or character.isalnum()


def find_forbidden_bypass(text: str) -> str | None:
    """Return the first forbidden Lean token outside comments and strings.

    Lean block comments nest, so stripping them with a regular expression is
    unsafe. This small lexer tracks nested ``/- -/`` comments, line comments,
    and escaped string contents before inspecting identifier tokens.
    """

    if type(text) is not str:
        raise ValueError("candidate proof must be a string")
    index = 0
    block_depth = 0
    in_line_comment = False
    while index < len(text):
        if in_line_comment:
            if text[index] in "\r\n":
                in_line_comment = False
            index += 1
            continue

        if block_depth:
            if text.startswith("/-", index):
                block_depth += 1
                index += 2
            elif text.startswith("-/", index):
                block_depth -= 1
                index += 2
            else:
                index += 1
            continue

        if text.startswith("--", index):
            in_line_comment = True
            index += 2
            continue
        if text.startswith("/-", index):
            block_depth = 1
            index += 2
            continue
        if any(text.startswith(prefix, index) for prefix in ('s!"', 'm!"', 'f!"')):
            return "interpolated_string"
        if text[index] == "r":
            delimiter_end = index + 1
            while delimiter_end < len(text) and text[delimiter_end] == "#":
                delimiter_end += 1
            if delimiter_end < len(text) and text[delimiter_end] == '"':
                hashes = text[index + 1 : delimiter_end]
                closing = '"' + hashes
                content_start = delimiter_end + 1
                closing_index = text.find(closing, content_start)
                if closing_index < 0:
                    return "unterminated_raw_string"
                index = closing_index + len(closing)
                continue
        if text[index] == '"':
            index += 1
            while index < len(text):
                if text[index] == "\\":
                    index += 2
                elif text[index] == '"':
                    index += 1
                    break
                else:
                    index += 1
            else:
                return "unterminated_string"
            continue
        if text[index] == "#":
            return "command:#"
        if _is_identifier_start(text[index]):
            end = index + 1
            while end < len(text) and _is_identifier_continue(text[end]):
                end += 1
            token = text[index:end]
            if token in _FORBIDDEN_BYPASSES:
                return token
            if token in _UNSUPPORTED_COMMAND_TOKENS:
                return f"command:{token}"
            index = end
            continue
        index += 1
    if block_depth:
        return "unterminated_comment"
    return None


def parse_lean_diagnostics(stdout: str = "", stderr: str = "") -> str:
    """Normalize Lean CLI diagnostics while removing temporary file paths."""

    normalized_streams = [
        stream.replace("\r\n", "\n").replace("\r", "\n")
        for stream in (stdout or "", stderr or "")
    ]
    lines: list[str] = []
    for stream in normalized_streams:
        lines.extend(stream.splitlines())

    diagnostics: list[str] = []
    fallback: list[str] = []
    have_diagnostic = False
    for line in lines:
        match = _DIAGNOSTIC_RE.match(line)
        if match is not None:
            diagnostics.append(
                f"line {match.group('line')}, column {match.group('column')}: "
                f"{match.group('severity')}: {match.group('message')}".rstrip()
            )
            have_diagnostic = True
        elif line.strip():
            if have_diagnostic:
                diagnostics.append(line.rstrip())
            else:
                fallback.append(line.rstrip())
    if diagnostics:
        return "\n".join(diagnostics).strip()
    return "\n".join(fallback).strip()


def _source_hash(source: str) -> str:
    return hashlib.sha256(source.encode("utf-8")).hexdigest()


def _elapsed(started_at: float) -> float:
    return max(0.0, time.perf_counter() - started_at)


def _rejected_result(started_at: float, message: str, token: str | None = None) -> CompilerResult:
    return CompilerResult(
        success=False,
        complete=False,
        has_sorry=token == "sorry",
        timed_out=False,
        rejected=True,
        error=message,
        stdout="",
        stderr="",
        exit_code=None,
        elapsed_s=_elapsed(started_at),
        source_hash=None,
        failure_kind="rejected",
    )


def _failure_result(
    started_at: float,
    *,
    error: str,
    source_hash: str | None,
    stdout: str = "",
    stderr: str = "",
    exit_code: int | None = None,
    timed_out: bool = False,
    failure_kind: str,
) -> CompilerResult:
    return CompilerResult(
        success=False,
        complete=False,
        has_sorry=False,
        timed_out=timed_out,
        rejected=False,
        error=error,
        stdout=stdout,
        stderr=stderr,
        exit_code=exit_code,
        elapsed_s=_elapsed(started_at),
        source_hash=source_hash,
        failure_kind=failure_kind,
    )


def _prepare_source(
    problem: MiniF2FProblem,
    proof: str,
    started_at: float,
) -> tuple[str | None, CompilerResult | None]:
    try:
        statement = replace_terminal_sorry(problem.formal_statement, proof)
    except ValueError as exc:
        return None, _rejected_result(
            started_at,
            f"candidate proof rejected: {exc}",
        )
    token = find_forbidden_bypass(proof)
    if token is not None:
        return None, _rejected_result(
            started_at,
            f"candidate proof rejected: forbidden Lean bypass token {token!r}",
            token,
        )
    try:
        header = normalize_minif2f_header(problem.header)
    except ValueError as exc:
        return None, _rejected_result(started_at, f"candidate proof rejected: {exc}")
    # The released MiniF2F parquet stores its shared header without a trailing
    # newline (it ends in ``open Topology``). Concatenating it verbatim creates
    # the invalid token ``Topologytheorem`` and makes every proof fail before
    # its theorem is declared. Normalize only the boundary, while preserving
    # the statement itself for the immutable benchmark audit.
    if header:
        statement_body = statement.lstrip("\r\n")
        source = f"{header.rstrip()}\n\n{statement_body}"
    else:
        source = statement.lstrip("\r\n")
    return source, None


def _validate_timeout(timeout_s: float) -> None:
    if type(timeout_s) not in (int, float) or not math.isfinite(float(timeout_s)) or timeout_s <= 0:
        raise LeanCompilerConfigurationError("compiler timeout_s must be a positive finite number")


def _toolchain_version(toolchain: str) -> str:
    value = toolchain.strip()
    prefix = "leanprover/lean4:"
    return value[len(prefix) :] if value.startswith(prefix) else value


def _validate_project(project_dir: Path, owner: str) -> None:
    if not project_dir.is_dir():
        raise LeanCompilerConfigurationError(
            f"{owner} configuration error: Mathlib project does not exist: {project_dir}"
        )
    toolchain_path = project_dir / "lean-toolchain"
    if not toolchain_path.is_file():
        raise LeanCompilerConfigurationError(
            f"{owner} configuration error: Mathlib project is missing lean-toolchain: {project_dir}"
        )
    actual = toolchain_path.read_text(encoding="utf-8").strip()
    if actual != EXPECTED_LEAN_TOOLCHAIN:
        raise LeanCompilerConfigurationError(
            f"{owner} configuration error: Mathlib project uses Lean "
            f"{_toolchain_version(actual)!r}; expected {EXPECTED_LEAN_VERSION!r}"
        )


def _decode_output(value: bytes | str | None) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def _contains_error_diagnostic(stdout: str, stderr: str) -> bool:
    return any(
        match is not None and match.group("severity") == "error"
        for line in (stdout + "\n" + stderr).splitlines()
        for match in [_DIAGNOSTIC_RE.match(line)]
    )


def _contains_sorry_diagnostic(stdout: str, stderr: str) -> bool:
    combined = (stdout + "\n" + stderr).lower()
    return "declaration uses 'sorry'" in combined or "declaration uses `sorry`" in combined


@dataclass
class _OutputBudget:
    limit: int
    used: int = 0

    def append(self, target: bytearray, chunk: bytes) -> None:
        remaining = self.limit - self.used
        if len(chunk) > remaining:
            if remaining > 0:
                target.extend(chunk[:remaining])
                self.used += remaining
            raise LeanOutputLimitError(
                f"Lean compiler output limit exceeded ({self.limit} bytes)"
            )
        target.extend(chunk)
        self.used += len(chunk)


async def _read_capped_stream(
    stream: Any,
    target: bytearray,
    budget: _OutputBudget,
) -> None:
    if stream is None or not callable(getattr(stream, "read", None)):
        raise RuntimeError("sandbox process is missing a readable output pipe")
    while True:
        remaining = max(0, budget.limit - budget.used)
        chunk = await stream.read(min(64 * 1024, remaining + 1))
        if not chunk:
            return
        if isinstance(chunk, str):
            chunk = chunk.encode("utf-8")
        budget.append(target, chunk)


@dataclass
class _ProcessCapture:
    process: Any
    limit: int
    stdout: bytearray = field(default_factory=bytearray)
    stderr: bytearray = field(default_factory=bytearray)
    tasks: tuple[asyncio.Task[Any], ...] = field(init=False)
    task: asyncio.Task[tuple[bytes, bytes]] = field(init=False)

    def __post_init__(self) -> None:
        budget = _OutputBudget(self.limit)
        stdout_task = asyncio.create_task(
            _read_capped_stream(self.process.stdout, self.stdout, budget)
        )
        stderr_task = asyncio.create_task(
            _read_capped_stream(self.process.stderr, self.stderr, budget)
        )
        wait_task = asyncio.create_task(self.process.wait())
        self.tasks = (stdout_task, stderr_task, wait_task)
        self.task = asyncio.create_task(self._join())

    async def _join(self) -> tuple[bytes, bytes]:
        await asyncio.gather(*self.tasks)
        return bytes(self.stdout), bytes(self.stderr)

    async def finish(self, timeout_s: float) -> None:
        done, pending = await asyncio.wait(self.tasks, timeout=timeout_s)
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        if not self.task.done():
            self.task.cancel()
        await asyncio.gather(self.task, return_exceptions=True)


async def _bounded_communication_result(
    communication: "asyncio.Task[tuple[Any, Any]]",
    timeout_s: float,
) -> tuple[Any, Any] | None:
    try:
        return await asyncio.wait_for(asyncio.shield(communication), timeout=timeout_s)
    except asyncio.TimeoutError:
        return None


def _process_group_id(process: Any) -> int:
    pid = getattr(process, "pid", None)
    if type(pid) is not int or pid <= 0:
        raise RuntimeError("sandbox process has no valid process-group leader pid")
    return pid


def _signal_process_group(process_group: int, sig: int) -> bool:
    try:
        os.killpg(process_group, sig)
    except ProcessLookupError:
        return False
    return True


async def _cleanup_process_group(process_group: int, grace_s: float) -> None:
    had_members = _signal_process_group(process_group, signal.SIGTERM)
    if had_members and grace_s > 0:
        await asyncio.sleep(grace_s)
    _signal_process_group(process_group, signal.SIGKILL)


async def terminate_process_group(
    process: Any,
    communication: "asyncio.Task[tuple[Any, Any]]",
    *,
    grace_s: float,
) -> tuple[Any, Any]:
    """TERM then KILL one new-session process group and bound pipe draining."""

    process_group = _process_group_id(process)
    await _cleanup_process_group(process_group, grace_s)
    result = await _bounded_communication_result(communication, max(grace_s, 1.0))
    if result is not None:
        return result
    communication.cancel()
    await asyncio.gather(communication, return_exceptions=True)
    return b"", b""


class SubprocessLeanCompiler:
    """Compile each proof with the exact Lean toolchain for the pinned project."""

    def __init__(
        self,
        project_dir: str | Path,
        *,
        lake_path: str | Path = "lake",
        process_factory: Callable[..., Any] | None = None,
        terminate_grace_s: float = 1.0,
        memory_hard_limit_mb: int | None = None,
        max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
        use_os_sandbox: bool = True,
    ) -> None:
        if type(max_output_bytes) is not int or max_output_bytes < 1:
            raise ValueError("max_output_bytes must be a positive integer")
        _validate_memory_hard_limit(memory_hard_limit_mb)
        if type(use_os_sandbox) is not bool:
            raise ValueError("use_os_sandbox must be a bool")
        self.project_dir = Path(project_dir).resolve()
        self.lake_path = str(lake_path)
        self._process_factory = process_factory
        self.terminate_grace_s = terminate_grace_s
        self.memory_hard_limit_mb = memory_hard_limit_mb
        self.max_output_bytes = max_output_bytes
        self.use_os_sandbox = use_os_sandbox
        self._direct_launch: _DirectLeanLaunch | None = None
        self._direct_launch_lock = threading.Lock()

    def preflight(self) -> None:
        """Resolve and cache the exact direct Lean launch before parallel work."""

        _validate_project(self.project_dir, "SubprocessLeanCompiler")
        if self._process_factory is None and not self.use_os_sandbox:
            self._resolve_direct_launch()

    def _resolve_direct_launch(self) -> _DirectLeanLaunch:
        """Derive and cache Lake's static project paths without running Lake.

        The MiniF2F project is pinned and all dependencies are materialized in
        ``.lake``.  Running ``lake env lean`` for every candidate nevertheless
        makes Lake inspect every dependency checkout each time.  Reconstructing
        the four environment variables consumed by Lean from the pinned
        manifest avoids that work while retaining the exact installed compiler.
        """

        cached = self._direct_launch
        if cached is not None:
            return cached
        with self._direct_launch_lock:
            cached = self._direct_launch
            if cached is not None:
                return cached
            toolchain = resolve_installed_toolchain(
                self.project_dir,
                self.lake_path,
            )
            manifest_path = self.project_dir / "lake-manifest.json"
            if not manifest_path.is_file():
                raise SandboxConfigurationError(
                    f"pinned Lake manifest is missing: {manifest_path}"
                )
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, UnicodeError, json.JSONDecodeError) as exc:
                raise SandboxConfigurationError(
                    f"pinned Lake manifest is unreadable: {manifest_path}: {exc}"
                ) from exc
            packages = manifest.get("packages") if isinstance(manifest, dict) else None
            packages_dir_raw = (
                manifest.get("packagesDir") if isinstance(manifest, dict) else None
            )
            if not isinstance(packages, list) or not isinstance(packages_dir_raw, str):
                raise SandboxConfigurationError(
                    f"pinned Lake manifest has invalid packages/packagesDir: {manifest_path}"
                )
            packages_dir = (self.project_dir / packages_dir_raw).resolve()
            if not packages_dir.is_relative_to(self.project_dir):
                raise SandboxConfigurationError(
                    f"Lake packagesDir escapes the pinned project: {packages_dir}"
                )
            if not packages_dir.is_dir():
                raise SandboxConfigurationError(
                    f"Lake packages directory is missing: {packages_dir}"
                )

            dependency_roots: list[Path] = []
            dependency_builds: list[Path] = []
            for record in reversed(packages):
                if not isinstance(record, dict):
                    raise SandboxConfigurationError(
                        f"pinned Lake manifest contains a non-object package: {manifest_path}"
                    )
                # Inherited packages (notably Cli) are supplied by the exact
                # Lean toolchain and intentionally have no local Lake build.
                if record.get("inherited") is True:
                    continue
                name = record.get("name")
                sub_dir = record.get("subDir")
                invalid_subdirectory = sub_dir not in (None, "") and not isinstance(
                    sub_dir, str
                )
                if not isinstance(name, str) or not name or invalid_subdirectory:
                    raise SandboxConfigurationError(
                        f"pinned Lake manifest has an invalid package entry: {record!r}"
                    )
                package_root = (packages_dir / name).resolve()
                if sub_dir:
                    package_root = (package_root / sub_dir).resolve()
                if not package_root.is_relative_to(packages_dir):
                    raise SandboxConfigurationError(
                        f"Lake package {name!r} escapes packagesDir: {package_root}"
                    )
                build = package_root / ".lake" / "build" / "lib" / "lean"
                if not package_root.is_dir():
                    raise SandboxConfigurationError(
                        f"Lake package checkout is missing for {name!r}: {package_root}"
                    )
                if not build.is_dir():
                    raise SandboxConfigurationError(
                        f"Lake package build directory is missing for {name!r}: {build}"
                    )
                dependency_roots.append(package_root)
                dependency_builds.append(build.resolve())

            project_build = self.project_dir / ".lake" / "build" / "lib" / "lean"
            toolchain_lib = toolchain.root / "lib" / "lean"
            toolchain_src = toolchain.root / "src" / "lean"
            required_directories = (project_build, toolchain_lib, toolchain_src)
            missing = [str(path) for path in required_directories if not path.is_dir()]
            if missing:
                raise SandboxConfigurationError(
                    "direct Lean launch requires existing project/toolchain paths: "
                    + ", ".join(missing)
                )
            executable = toolchain.lean.resolve()
            if not executable.is_file() or not os.access(executable, os.X_OK):
                raise SandboxConfigurationError(
                    f"exact Lean executable is unavailable or not executable: {executable}"
                )

            lean_path = [
                *dependency_builds,
                project_build.resolve(),
                toolchain_lib.resolve(),
            ]
            lean_src_path = [
                *dependency_roots,
                self.project_dir,
                toolchain_src.resolve(),
            ]
            # Native plugins, if present, are emitted beside package Lean
            # libraries.  Including those roots is harmless for pure olean
            # packages and matches Lake's runtime lookup semantics.
            library_path = [
                *dependency_builds,
                project_build.resolve(),
                toolchain_lib.resolve(),
            ]
            environment = dict(os.environ)
            environment.update(
                {
                    "PATH": os.pathsep.join(
                        (
                            str(toolchain.root / "bin"),
                            environment.get("PATH", "/usr/bin:/bin"),
                        )
                    ),
                    "LEAN_PATH": os.pathsep.join(map(str, lean_path)),
                    "LEAN_SRC_PATH": os.pathsep.join(map(str, lean_src_path)),
                    "LEAN_SYSROOT": str(toolchain.root.resolve()),
                    "LD_LIBRARY_PATH": os.pathsep.join(map(str, library_path)),
                    "ELAN_TOOLCHAIN": EXPECTED_LEAN_TOOLCHAIN,
                    "ELAN_NO_UPDATE_CHECK": "1",
                }
            )
            cached = _DirectLeanLaunch(
                executable=executable,
                environment=environment,
            )
            self._direct_launch = cached
            return cached

    async def _start_process(
        self,
        command: list[str],
        environment: Mapping[str, str] | None = None,
    ) -> Any:
        factory = self._process_factory or asyncio.create_subprocess_exec
        kwargs: dict[str, Any] = {
            "cwd": str(self.project_dir),
            "stdout": asyncio.subprocess.PIPE,
            "stderr": asyncio.subprocess.PIPE,
            "start_new_session": True,
        }
        # Test/process adapters intentionally retain the historic call shape;
        # only the real child receives the derived host environment.
        if self._process_factory is None and environment is not None:
            kwargs["env"] = dict(environment)
        process = factory(*command, **kwargs)
        if inspect.isawaitable(process):
            return await process
        return process

    async def compile(
        self,
        problem: MiniF2FProblem,
        proof: str,
        timeout_s: float,
    ) -> CompilerResult:
        started_at = time.perf_counter()
        source, rejection = _prepare_source(problem, proof, started_at)
        if rejection is not None:
            return rejection
        assert source is not None
        audit_declaration: str | None = None
        if self._process_factory is None:
            try:
                source, audit_declaration = _append_axiom_audit(
                    source,
                    problem.formal_statement,
                )
            except ValueError as exc:
                return _rejected_result(
                    started_at,
                    f"candidate proof rejected: {exc}",
                )
        source_digest = _source_hash(source)
        try:
            _validate_timeout(timeout_s)
            _validate_project(self.project_dir, "SubprocessLeanCompiler")
        except LeanCompilerConfigurationError as exc:
            return _failure_result(
                started_at,
                error=str(exc),
                source_hash=source_digest,
                failure_kind="configuration",
            )

        try:
            with tempfile.TemporaryDirectory(prefix="leansearchv2-minif2f-") as scratch_name:
                scratch = Path(scratch_name).resolve()
                source_path = scratch / "Main.lean"
                source_path.write_text(source, encoding="utf-8")
                process_environment: Mapping[str, str] | None = None
                if self._process_factory is not None:
                    command = [
                        self.lake_path,
                        "env",
                        "lean",
                        "-j1",
                        str(source_path),
                    ]
                elif not self.use_os_sandbox:
                    launch = self._resolve_direct_launch()
                    command = [
                        str(launch.executable),
                        "-j1",
                        str(source_path),
                    ]
                    process_environment = launch.environment
                else:
                    toolchain = resolve_installed_toolchain(
                        self.project_dir,
                        self.lake_path,
                    )
                    policy = build_sandbox_policy(
                        scratch_dir=scratch,
                        project_dir=self.project_dir,
                        toolchain=toolchain,
                        timeout_s=float(timeout_s),
                        memory_limit_mb=self.memory_hard_limit_mb,
                        executable=toolchain.lean,
                        allow_regular_file_writes=False,
                    )
                    policy_path = scratch / "sandbox-policy.json"
                    write_sandbox_policy(policy_path, policy)
                    command = sandbox_command(
                        policy_path,
                        toolchain.lean,
                        ["-j1", str(source_path)],
                    )
                process = await self._start_process(command, process_environment)
                process_group = _process_group_id(process)
                capture = _ProcessCapture(process, self.max_output_bytes)
                try:
                    done, _ = await asyncio.wait(
                        {capture.task},
                        timeout=float(timeout_s),
                    )
                except asyncio.CancelledError:
                    cleanup = asyncio.create_task(
                        _cleanup_process_group(process_group, self.terminate_grace_s)
                    )
                    await asyncio.shield(cleanup)
                    await capture.finish(max(self.terminate_grace_s, 1.0))
                    raise
                if not done:
                    cleanup = asyncio.create_task(
                        _cleanup_process_group(process_group, self.terminate_grace_s)
                    )
                    await asyncio.shield(cleanup)
                    await capture.finish(max(self.terminate_grace_s, 1.0))
                    return _failure_result(
                        started_at,
                        error=f"Lean compilation timed out after {float(timeout_s):g}s",
                        source_hash=source_digest,
                        stdout=_decode_output(bytes(capture.stdout)),
                        stderr=_decode_output(bytes(capture.stderr)),
                        exit_code=getattr(process, "returncode", None),
                        timed_out=True,
                        failure_kind="timeout",
                    )
                try:
                    stdout_value, stderr_value = capture.task.result()
                except LeanOutputLimitError as exc:
                    cleanup = asyncio.create_task(
                        _cleanup_process_group(process_group, self.terminate_grace_s)
                    )
                    await asyncio.shield(cleanup)
                    await capture.finish(max(self.terminate_grace_s, 1.0))
                    return _failure_result(
                        started_at,
                        error=str(exc),
                        source_hash=source_digest,
                        stdout=_decode_output(bytes(capture.stdout)),
                        stderr=_decode_output(bytes(capture.stderr)),
                        exit_code=getattr(process, "returncode", None),
                        failure_kind="resource",
                    )
                except Exception:
                    cleanup = asyncio.create_task(
                        _cleanup_process_group(process_group, self.terminate_grace_s)
                    )
                    await asyncio.shield(cleanup)
                    await capture.finish(max(self.terminate_grace_s, 1.0))
                    raise

                stdout = _decode_output(stdout_value)
                stderr = _decode_output(stderr_value)
                returncode = getattr(process, "returncode", None)
                diagnostics = parse_lean_diagnostics(stdout, stderr)
                has_sorry = _contains_sorry_diagnostic(stdout, stderr)
                complete = returncode == 0 and not _contains_error_diagnostic(stdout, stderr)
                unexpected_axioms: set[str] = set()
                axiom_audit_error = ""
                if complete and not has_sorry and audit_declaration is not None:
                    try:
                        unexpected_axioms = _audited_axioms(
                            stdout,
                            stderr,
                            audit_declaration,
                        ) - ALLOWED_PROOF_AXIOMS
                    except LeanCompilerConfigurationError as exc:
                        axiom_audit_error = str(exc)
                success = (
                    complete
                    and not has_sorry
                    and not unexpected_axioms
                    and not axiom_audit_error
                )
                if success:
                    error = ""
                    failure_kind = "none"
                elif unexpected_axioms:
                    error = "semantic axiom audit rejected dependencies: " + ", ".join(
                        sorted(unexpected_axioms)
                    )
                    failure_kind = "proof"
                elif axiom_audit_error:
                    error = axiom_audit_error
                    failure_kind = "configuration"
                elif SANDBOX_CONFIGURATION_PREFIX in stderr:
                    error = diagnostics or stderr.strip()
                    failure_kind = "configuration"
                elif SANDBOX_INFRASTRUCTURE_PREFIX in stderr:
                    error = diagnostics or stderr.strip()
                    failure_kind = "infrastructure"
                elif returncode is not None and returncode < 0:
                    signal_number = -returncode
                    error = f"Lean terminated by signal {signal_number}"
                    if signal_number in {
                        signal.SIGKILL,
                        signal.SIGXCPU,
                        signal.SIGXFSZ,
                    }:
                        failure_kind = "resource"
                    else:
                        failure_kind = "infrastructure"
                elif has_sorry and complete:
                    error = diagnostics or "Lean reported an incomplete proof containing sorry"
                    failure_kind = "proof"
                elif _contains_error_diagnostic(stdout, stderr):
                    error = diagnostics
                    failure_kind = "proof"
                else:
                    error = f"Lean exited with code {returncode} without diagnostics"
                    failure_kind = "infrastructure"
                return CompilerResult(
                    success=success,
                    complete=complete,
                    has_sorry=has_sorry,
                    timed_out=False,
                    rejected=False,
                    error=error,
                    stdout=stdout,
                    stderr=stderr,
                    exit_code=returncode,
                    elapsed_s=_elapsed(started_at),
                    source_hash=source_digest,
                    failure_kind=failure_kind,
                )
        except SandboxConfigurationError as exc:
            return _failure_result(
                started_at,
                error=f"SubprocessLeanCompiler configuration error: {exc}",
                source_hash=source_digest,
                failure_kind="configuration",
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            return _failure_result(
                started_at,
                error=f"Lean compiler infrastructure error: {type(exc).__name__}: {exc}",
                source_hash=source_digest,
                failure_kind="infrastructure",
            )


def _field(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, Mapping):
        return value.get(name, default)
    return getattr(value, name, default)


def _has_field(value: Any, name: str) -> bool:
    if isinstance(value, Mapping):
        return name in value
    return hasattr(value, name)


def _malformed_response(message: str) -> LeanResponseProtocolError:
    return LeanResponseProtocolError(f"malformed LeanInteract response: {message}")


def _validated_response_messages(response: Any) -> tuple[list[Any], list[Any], str]:
    """Validate known lean-interact response variants before interpreting them."""

    has_command_fields = all(
        _has_field(response, name) for name in ("messages", "sorries", "env")
    )
    has_error_message = _has_field(response, "message")
    if has_error_message and has_command_fields:
        raise _malformed_response("response matches multiple variants")
    if has_error_message and not has_command_fields:
        message = _field(response, "message")
        if type(message) is not str or not message.strip():
            raise _malformed_response("LeanError.message must be a non-empty string")
        return [], [], message.strip()
    if not has_command_fields:
        raise _malformed_response("unknown response variant")

    messages = _field(response, "messages")
    sorries = _field(response, "sorries")
    environment = _field(response, "env")
    if type(messages) is not list:
        raise _malformed_response("CommandResponse.messages must be a list")
    if type(sorries) is not list:
        raise _malformed_response("CommandResponse.sorries must be a list")
    if type(environment) is not int:
        raise _malformed_response("CommandResponse.env must be an integer")
    for message in messages:
        if not all(_has_field(message, name) for name in ("severity", "data")):
            raise _malformed_response("message entry is missing severity or data")
        severity = _field(message, "severity")
        data = _field(message, "data")
        if severity not in {"error", "warning", "info", "trace"}:
            raise _malformed_response("message severity is unknown")
        if type(data) is not str:
            raise _malformed_response("message data must be a string")
    for sorry in sorries:
        if not _has_field(sorry, "goal") or type(_field(sorry, "goal")) is not str:
            raise _malformed_response("sorry entry must contain a string goal")
        proof_state = _field(sorry, "proof_state", None)
        if proof_state is not None and type(proof_state) is not int:
            raise _malformed_response("sorry proof_state must be an integer or null")
    return messages, sorries, ""


def _message_position(message: Any) -> tuple[int | None, int | None]:
    position = _field(message, "start_pos", None) or _field(message, "pos", None)
    if position is None:
        return None, None
    return _field(position, "line", None), _field(position, "column", None)


def _format_repl_message(message: Any) -> str:
    severity = str(_field(message, "severity", "error"))
    data = str(_field(message, "data", "")).strip()
    line, column = _message_position(message)
    if line is not None and column is not None:
        return f"line {line}, column {column}: {severity}: {data}".rstrip()
    return f"{severity}: {data}".rstrip()


def _response_stdout(response: Any) -> str:
    dump = getattr(response, "model_dump", None)
    if callable(dump):
        payload = dump()
    elif isinstance(response, Mapping):
        payload = dict(response)
    else:
        payload = repr(response)
    if isinstance(payload, str):
        return payload
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)


class LeanInteractCompiler:
    """Lazy persistent Lean REPL compiler with an explicit offline setup.

    Real use requires either ``local_repl_path`` or ``repl_cache_dir``. Both
    must already contain a built REPL for Lean 4.28.0-rc1; this class never
    downloads or builds one. Tests may inject ``server_factory`` and
    ``command_factory`` to exercise lifecycle and normalization without Lean.
    """

    def __init__(
        self,
        project_dir: str | Path,
        *,
        local_repl_path: str | Path | None = None,
        repl_cache_dir: str | Path | None = None,
        repl_rev: str = EXPECTED_REPL_REV,
        lake_path: str | Path = "lake",
        memory_hard_limit_mb: int | None = None,
        max_output_bytes: int = DEFAULT_MAX_OUTPUT_BYTES,
        terminate_grace_s: float = 1.0,
        server_factory: Callable[[], Any] | None = None,
        command_factory: Callable[[str], Any] | None = None,
    ) -> None:
        if type(max_output_bytes) is not int or max_output_bytes < 1:
            raise ValueError("max_output_bytes must be a positive integer")
        _validate_memory_hard_limit(memory_hard_limit_mb)
        self.project_dir = Path(project_dir).resolve()
        self.local_repl_path = (
            Path(local_repl_path).resolve() if local_repl_path is not None else None
        )
        self.repl_cache_dir = (
            Path(repl_cache_dir).resolve() if repl_cache_dir is not None else None
        )
        self.repl_rev = repl_rev
        self.lake_path = str(lake_path)
        self.memory_hard_limit_mb = memory_hard_limit_mb
        self.max_output_bytes = max_output_bytes
        self.terminate_grace_s = terminate_grace_s
        self._server_factory = server_factory
        self._command_factory = command_factory
        self._server: Any = None
        self._sandbox_tempdir: Any = None
        self._creation_task: asyncio.Task[tuple[Any, Any]] | None = None
        self._creation_reapers: dict[
            asyncio.Task[tuple[Any, Any]], asyncio.Task[None]
        ] = {}
        self._lock = asyncio.Lock()
        self._closed = False

    def _configuration_error(self, message: str) -> LeanCompilerConfigurationError:
        return LeanCompilerConfigurationError(
            f"LeanInteractCompiler configuration error: {message}"
        )

    def _validate_repl_path(self, path: Path, *, versioned_cache: bool) -> Path:
        if not path.is_dir():
            raise self._configuration_error(f"prebuilt REPL directory does not exist: {path}")
        toolchain_path = path / "lean-toolchain"
        if not toolchain_path.is_file():
            raise self._configuration_error(f"prebuilt REPL is missing lean-toolchain: {path}")
        actual = _toolchain_version(toolchain_path.read_text(encoding="utf-8"))
        if actual != EXPECTED_LEAN_VERSION:
            raise self._configuration_error(
                f"prebuilt REPL uses Lean {actual!r}, which is incompatible with "
                f"required Lean {EXPECTED_LEAN_VERSION!r}; do not reuse the Lean 4.27 Kimina REPL"
            )
        binary = path / ".lake" / "build" / "bin" / "repl"
        if not binary.is_file():
            raise self._configuration_error(
                f"prebuilt REPL binary is missing: {binary}; automatic builds are disabled"
            )
        if not os.access(binary, os.X_OK):
            raise self._configuration_error(
                f"prebuilt REPL binary is not executable: {binary}"
            )
        if versioned_cache:
            marker = path / ".last_synced_commit"
            if not marker.is_file():
                raise self._configuration_error(
                    f"versioned REPL cache is missing commit marker: {marker}"
                )
            actual_commit = marker.read_text(encoding="utf-8").strip()
            if actual_commit != EXPECTED_REPL_COMMIT:
                raise self._configuration_error(
                    f"versioned REPL cache commit {actual_commit!r} does not match "
                    f"pinned {EXPECTED_REPL_COMMIT!r}"
                )
        return path

    def _resolve_repl_path(self) -> Path:
        if self.repl_rev != EXPECTED_REPL_REV:
            raise self._configuration_error(
                f"repl_rev must be pinned to {EXPECTED_REPL_REV!r}, got {self.repl_rev!r}"
            )
        if self.local_repl_path is not None:
            return self._validate_repl_path(self.local_repl_path, versioned_cache=False)
        if self.repl_cache_dir is None:
            raise self._configuration_error(
                "configure local_repl_path or repl_cache_dir with a prebuilt "
                f"Lean {EXPECTED_LEAN_VERSION} REPL; automatic REPL downloads are disabled"
            )

        leaf_name = f"repl_{EXPECTED_REPL_TAG}"
        candidates = (
            self.repl_cache_dir,
            self.repl_cache_dir / leaf_name,
            self.repl_cache_dir / "augustepoiroux" / "repl" / leaf_name,
        )
        for candidate in candidates:
            if (candidate / "lean-toolchain").is_file():
                return self._validate_repl_path(candidate, versioned_cache=True)
        expected = candidates[-1]
        raise self._configuration_error(
            f"compatible versioned REPL cache not found at {expected}; "
            "automatic REPL downloads are disabled"
        )

    def _create_real_server(self) -> tuple[Any, Any]:
        _validate_project(self.project_dir, "LeanInteractCompiler")
        repl_path = self._resolve_repl_path()
        validate_lean_interact_runtime()
        try:
            from lean_interact import LeanREPLConfig, LeanServer, LocalProject
        except ImportError as exc:  # pragma: no cover - dependency dependent
            raise self._configuration_error(
                "lean-interact is not installed; install the project `lean` extra"
            ) from exc

        try:
            toolchain = resolve_installed_toolchain(self.project_dir, self.lake_path)
            project_environment = resolve_project_environment(
                self.project_dir, toolchain
            )
        except SandboxConfigurationError as exc:
            raise self._configuration_error(str(exc)) from exc

        scratch_owner = tempfile.TemporaryDirectory(
            prefix="leansearchv2-minif2f-repl-"
        )
        scratch = Path(scratch_owner.name).resolve()
        try:
            # The REPL is persistent, so use a finite process-lifetime ceiling
            # rather than a per-command CPU limit. Each command is separately
            # bounded by compile().
            policy = build_sandbox_policy(
                scratch_dir=scratch,
                project_dir=self.project_dir,
                toolchain=toolchain,
                timeout_s=PERSISTENT_WORKER_CPU_LIMIT_S,
                memory_limit_mb=self.memory_hard_limit_mb,
                executable=repl_path / ".lake" / "build" / "bin" / "repl",
                project_environment=project_environment,
            )
            policy_path = scratch / "sandbox-policy.json"
            write_sandbox_policy(policy_path, policy)
            project = LocalProject(
                directory=str(self.project_dir),
                lake_path=str(toolchain.lake),
                auto_build=False,
            )
            kwargs: dict[str, Any] = {
                "project": project,
                "local_repl_path": str(repl_path),
                "repl_rev": self.repl_rev,
                "build_repl": False,
                "lake_path": str(toolchain.lake),
            }
            if self.memory_hard_limit_mb is not None:
                kwargs["memory_hard_limit_mb"] = self.memory_hard_limit_mb
            config = LeanREPLConfig(**kwargs)
            repl_binary = repl_path / ".lake" / "build" / "bin" / "repl"
            return (
                _start_sandboxed_lean_server(
                    LeanServer,
                    config,
                    repl_binary,
                    policy_path,
                    self.max_output_bytes,
                ),
                scratch_owner,
            )
        except SandboxConfigurationError as exc:
            scratch_owner.cleanup()
            raise self._configuration_error(str(exc)) from exc
        except BaseException:
            scratch_owner.cleanup()
            raise

    async def _create_server_resource(self) -> tuple[Any, Any]:
        if self._server_factory is not None:
            server = self._server_factory()
            if inspect.isawaitable(server):
                server = await server
            return server, None
        return await asyncio.to_thread(self._create_real_server)

    async def _destroy_server_resource(self, server: Any, scratch_owner: Any) -> None:
        process_group = getattr(server, "_sandbox_pgid", None)
        if type(process_group) is not int or process_group <= 0:
            process_group = None
        try:
            if process_group is not None:
                await _cleanup_process_group(
                    process_group,
                    self.terminate_grace_s,
                )
            if server is not None:
                kill = getattr(server, "kill", None)
                if callable(kill):
                    if inspect.iscoroutinefunction(kill):
                        await kill()
                    else:
                        result = await asyncio.to_thread(kill)
                        if inspect.isawaitable(result):
                            await result
        finally:
            if scratch_owner is not None:
                await asyncio.to_thread(scratch_owner.cleanup)

    def _schedule_creation_reaper(
        self,
        creation: asyncio.Task[tuple[Any, Any]],
    ) -> None:
        if creation in self._creation_reapers:
            return

        async def reap() -> None:
            try:
                server, scratch_owner = await creation
            except BaseException:
                pass
            else:
                try:
                    await self._destroy_server_resource(server, scratch_owner)
                except BaseException:
                    # A reaper owns no user-visible request. Its sole job is
                    # to finish cleanup without an unobserved exception.
                    pass
            finally:
                if self._creation_task is creation:
                    self._creation_task = None

        reaper = asyncio.create_task(reap())
        self._creation_reapers[creation] = reaper

        def finished(_: asyncio.Task[None]) -> None:
            self._creation_reapers.pop(creation, None)

        reaper.add_done_callback(finished)

    async def _ensure_server_locked(self) -> Any:
        if self._closed:
            raise self._configuration_error("compiler is closed")
        if self._server is not None:
            return self._server
        if (
            self._creation_task is not None
            and self._creation_task in self._creation_reapers
        ):
            await asyncio.shield(self._creation_reapers[self._creation_task])
            if self._closed:
                raise self._configuration_error("compiler is closed")
        if self._creation_task is None:
            self._creation_task = asyncio.create_task(self._create_server_resource())
        creation = self._creation_task
        try:
            server, scratch_owner = await asyncio.shield(creation)
        except asyncio.CancelledError:
            self._schedule_creation_reaper(creation)
            raise
        except BaseException:
            if self._creation_task is creation:
                self._creation_task = None
            raise
        if self._creation_task is creation:
            self._creation_task = None
        if self._closed:
            await self._destroy_server_resource(server, scratch_owner)
            raise self._configuration_error("compiler is closed")
        self._server = server
        self._sandbox_tempdir = scratch_owner
        return server

    async def _kill_server_locked(self) -> None:
        server = self._server
        scratch_owner = self._sandbox_tempdir
        self._server = None
        self._sandbox_tempdir = None
        if server is None:
            if scratch_owner is not None:
                await asyncio.to_thread(scratch_owner.cleanup)
            return
        await self._destroy_server_resource(server, scratch_owner)

    async def _run_locked(self, source: str, timeout_s: float) -> Any:
        server = await self._ensure_server_locked()
        if self._command_factory is not None:
            command = self._command_factory(source)
        elif self._server_factory is not None:
            command = source
        else:
            from lean_interact import Command

            command = Command(cmd=source)

        async_run = getattr(server, "async_run", None)
        if callable(async_run):
            operation = async_run(command, timeout=float(timeout_s))
        else:
            operation = asyncio.to_thread(
                server.run,
                command,
                timeout=float(timeout_s),
            )
        if inspect.isawaitable(operation):
            return await operation
        return operation

    def _response_result(
        self,
        response: Any,
        *,
        started_at: float,
        source_digest: str,
    ) -> CompilerResult:
        messages, sorries, response_message = _validated_response_messages(response)
        errors = [message for message in messages if _field(message, "severity", "") == "error"]
        has_sorry = bool(sorries) or any(
            "declaration uses 'sorry'" in str(_field(message, "data", "")).lower()
            or "declaration uses `sorry`" in str(_field(message, "data", "")).lower()
            for message in messages
        )
        error_lines = [_format_repl_message(message) for message in errors]
        if response_message:
            error_lines.append(response_message)
        complete = not error_lines
        success = complete and not has_sorry
        if error_lines:
            error = "\n".join(error_lines)
        elif has_sorry:
            error = "Lean reported an incomplete proof containing sorry"
        else:
            error = ""
        return CompilerResult(
            success=success,
            complete=complete,
            has_sorry=has_sorry,
            timed_out=False,
            rejected=False,
            error=error,
            stdout=_response_stdout(response),
            stderr="",
            exit_code=None,
            elapsed_s=_elapsed(started_at),
            source_hash=source_digest,
            failure_kind="none" if success else "proof",
        )

    async def compile(
        self,
        problem: MiniF2FProblem,
        proof: str,
        timeout_s: float,
    ) -> CompilerResult:
        started_at = time.perf_counter()
        source, rejection = _prepare_source(problem, proof, started_at)
        if rejection is not None:
            return rejection
        assert source is not None
        source_digest = _source_hash(source)
        try:
            _validate_timeout(timeout_s)
        except LeanCompilerConfigurationError as exc:
            return _failure_result(
                started_at,
                error=str(exc),
                source_hash=source_digest,
                failure_kind="configuration",
            )

        entered_lock = False

        async def operation() -> CompilerResult:
            nonlocal entered_lock
            async with self._lock:
                entered_lock = True
                response = await self._run_locked(source, timeout_s)
                try:
                    return self._response_result(
                        response,
                        started_at=started_at,
                        source_digest=source_digest,
                    )
                except LeanResponseProtocolError:
                    await self._kill_server_locked()
                    raise

        async def cleanup_active_server() -> None:
            async with self._lock:
                await self._kill_server_locked()

        async def cleanup_if_owned() -> None:
            if not entered_lock:
                return
            cleanup = asyncio.create_task(cleanup_active_server())
            try:
                await asyncio.shield(cleanup)
            except asyncio.CancelledError:
                # Preserve cleanup under repeated caller cancellation. The
                # task remains independently scheduled if cancellation wins.
                await asyncio.shield(cleanup)
                raise

        try:
            return await asyncio.wait_for(operation(), timeout=float(timeout_s))
        except (asyncio.TimeoutError, TimeoutError) as exc:
            await cleanup_if_owned()
            detail = str(exc).strip()
            suffix = f": {detail}" if detail else ""
            return _failure_result(
                started_at,
                error=f"LeanInteract compilation timed out after {float(timeout_s):g}s{suffix}",
                source_hash=source_digest,
                timed_out=True,
                failure_kind="timeout",
            )
        except asyncio.CancelledError:
            await cleanup_if_owned()
            raise
        except LeanOutputLimitError as exc:
            await cleanup_if_owned()
            return _failure_result(
                started_at=started_at,
                error=str(exc),
                source_hash=source_digest,
                failure_kind="resource",
            )
        except LeanCompilerConfigurationError as exc:
            await cleanup_if_owned()
            return _failure_result(
                started_at=started_at,
                error=str(exc),
                source_hash=source_digest,
                failure_kind="configuration",
            )
        except Exception as exc:
            await cleanup_if_owned()
            return _failure_result(
                started_at,
                error=f"{type(exc).__name__}: {exc}",
                source_hash=source_digest,
                failure_kind="infrastructure",
            )

    async def close(self) -> None:
        async with self._lock:
            self._closed = True
            creation = self._creation_task
            if creation is not None:
                self._schedule_creation_reaper(creation)
            await self._kill_server_locked()
        while self._creation_reapers:
            reapers = tuple(self._creation_reapers.values())
            await asyncio.shield(asyncio.gather(*reapers, return_exceptions=True))

    async def __aenter__(self) -> "LeanInteractCompiler":
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        await self.close()
