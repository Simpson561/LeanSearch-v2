"""Safe MiniF2F proof source construction and Lean compiler backends."""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import math
import os
import re
import tempfile
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from .schema import CompilerResult, MiniF2FProblem


EXPECTED_LEAN_VERSION = "v4.28.0-rc1"
EXPECTED_LEAN_TOOLCHAIN = f"leanprover/lean4:{EXPECTED_LEAN_VERSION}"
EXPECTED_REPL_REV = "v1.3.17"
EXPECTED_REPL_TAG = f"{EXPECTED_REPL_REV}_lean-toolchain-{EXPECTED_LEAN_VERSION}"
EXPECTED_REPL_COMMIT = "cf7282896e683d50a9a446ec3854265e2e886894"

_FORBIDDEN_BYPASSES = frozenset({"sorry", "admit", "axiom", "unsafe"})
_TERMINAL_SORRY_RE = re.compile(r":= sorry(?P<trailing>[ \t\r\n]*)\Z")
_DIAGNOSTIC_RE = re.compile(
    r"^.*?:(?P<line>\d+):(?P<column>\d+):\s*"
    r"(?P<severity>error|warning|info|trace):\s*(?P<message>.*)$"
)


class LeanCompilerConfigurationError(RuntimeError):
    """Raised internally for deterministic, non-mathematical setup failures."""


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
    in_string = False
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

        if in_string:
            if text[index] == "\\":
                index += 2
            elif text[index] == '"':
                in_string = False
                index += 1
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
        if text[index] == '"':
            in_string = True
            index += 1
            continue
        if _is_identifier_start(text[index]):
            end = index + 1
            while end < len(text) and _is_identifier_continue(text[end]):
                end += 1
            token = text[index:end]
            if token in _FORBIDDEN_BYPASSES:
                return token
            index = end
            continue
        index += 1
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
    return problem.header + statement, None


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


class SubprocessLeanCompiler:
    """Compile each proof with ``lake env lean`` in the pinned Mathlib project."""

    def __init__(
        self,
        project_dir: str | Path,
        *,
        lake_path: str | Path = "lake",
        process_factory: Callable[..., Any] | None = None,
        terminate_grace_s: float = 1.0,
    ) -> None:
        self.project_dir = Path(project_dir).resolve()
        self.lake_path = str(lake_path)
        self._process_factory = process_factory or asyncio.create_subprocess_exec
        self.terminate_grace_s = terminate_grace_s

    async def _start_process(self, source_path: Path) -> Any:
        process = self._process_factory(
            self.lake_path,
            "env",
            "lean",
            str(source_path),
            cwd=str(self.project_dir),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        if inspect.isawaitable(process):
            return await process
        return process

    async def _stop_timed_out_process(self, process: Any) -> None:
        try:
            process.terminate()
        except (ProcessLookupError, AttributeError):
            pass
        try:
            await asyncio.wait_for(
                process.communicate(),
                timeout=self.terminate_grace_s,
            )
            return
        except (asyncio.TimeoutError, ProcessLookupError):
            pass
        try:
            process.kill()
        except (ProcessLookupError, AttributeError):
            pass
        try:
            await process.communicate()
        except (ProcessLookupError, AttributeError):
            try:
                await process.wait()
            except (ProcessLookupError, AttributeError):
                pass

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
            _validate_project(self.project_dir, "SubprocessLeanCompiler")
        except LeanCompilerConfigurationError as exc:
            return _failure_result(
                started_at,
                error=str(exc),
                source_hash=source_digest,
            )

        source_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                suffix=".lean",
                prefix="leansearchv2-minif2f-",
                delete=False,
            ) as handle:
                handle.write(source)
                source_path = Path(handle.name)
            process = await self._start_process(source_path)
            try:
                stdout_value, stderr_value = await asyncio.wait_for(
                    process.communicate(),
                    timeout=float(timeout_s),
                )
            except asyncio.TimeoutError:
                await self._stop_timed_out_process(process)
                return _failure_result(
                    started_at,
                    error=f"Lean compilation timed out after {float(timeout_s):g}s",
                    source_hash=source_digest,
                    exit_code=getattr(process, "returncode", None),
                    timed_out=True,
                )

            stdout = _decode_output(stdout_value)
            stderr = _decode_output(stderr_value)
            returncode = getattr(process, "returncode", None)
            diagnostics = parse_lean_diagnostics(stdout, stderr)
            has_sorry = _contains_sorry_diagnostic(stdout, stderr)
            complete = returncode == 0 and not _contains_error_diagnostic(stdout, stderr)
            success = complete and not has_sorry
            if success:
                error = ""
            elif has_sorry and complete:
                error = diagnostics or "Lean reported an incomplete proof containing sorry"
            elif diagnostics:
                error = diagnostics
            else:
                error = f"Lean exited with code {returncode} without diagnostics"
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
            )
        except Exception as exc:
            return _failure_result(
                started_at,
                error=f"Lean compiler infrastructure error: {type(exc).__name__}: {exc}",
                source_hash=source_digest,
            )
        finally:
            if source_path is not None:
                source_path.unlink(missing_ok=True)


def _field(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, Mapping):
        return value.get(name, default)
    return getattr(value, name, default)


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
        server_factory: Callable[[], Any] | None = None,
        command_factory: Callable[[str], Any] | None = None,
    ) -> None:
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
        self._server_factory = server_factory
        self._command_factory = command_factory
        self._server: Any = None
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

    def _create_real_server(self) -> Any:
        _validate_project(self.project_dir, "LeanInteractCompiler")
        repl_path = self._resolve_repl_path()
        try:
            from lean_interact import LeanREPLConfig, LeanServer, LocalProject
        except ImportError as exc:  # pragma: no cover - dependency dependent
            raise self._configuration_error(
                "lean-interact is not installed; install the project `lean` extra"
            ) from exc

        project = LocalProject(
            directory=str(self.project_dir),
            lake_path=self.lake_path,
            auto_build=False,
        )
        kwargs: dict[str, Any] = {
            "project": project,
            "local_repl_path": str(repl_path),
            "repl_rev": self.repl_rev,
            "build_repl": False,
            "lake_path": self.lake_path,
        }
        if self.memory_hard_limit_mb is not None:
            kwargs["memory_hard_limit_mb"] = self.memory_hard_limit_mb
        config = LeanREPLConfig(**kwargs)
        return LeanServer(config)

    async def _ensure_server_locked(self) -> Any:
        if self._closed:
            raise self._configuration_error("compiler is closed")
        if self._server is not None:
            return self._server
        if self._server_factory is not None:
            server = self._server_factory()
            if inspect.isawaitable(server):
                server = await server
        else:
            server = await asyncio.to_thread(self._create_real_server)
        self._server = server
        return server

    async def _kill_server_locked(self) -> None:
        server = self._server
        self._server = None
        if server is None:
            return
        kill = getattr(server, "kill", None)
        if callable(kill):
            result = kill()
            if inspect.isawaitable(result):
                await result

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
        return await asyncio.wait_for(operation, timeout=float(timeout_s) + 0.25)

    def _response_result(
        self,
        response: Any,
        *,
        started_at: float,
        source_digest: str,
    ) -> CompilerResult:
        messages = list(_field(response, "messages", []) or [])
        sorries = list(_field(response, "sorries", []) or [])
        errors = [message for message in messages if _field(message, "severity", "") == "error"]
        response_message = str(_field(response, "message", "") or "").strip()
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
            )

        async with self._lock:
            try:
                response = await self._run_locked(source, timeout_s)
            except (asyncio.TimeoutError, TimeoutError) as exc:
                await self._kill_server_locked()
                detail = str(exc).strip()
                suffix = f": {detail}" if detail else ""
                return _failure_result(
                    started_at,
                    error=f"LeanInteract compilation timed out after {float(timeout_s):g}s{suffix}",
                    source_hash=source_digest,
                    timed_out=True,
                )
            except LeanCompilerConfigurationError as exc:
                await self._kill_server_locked()
                return _failure_result(
                    started_at,
                    error=str(exc),
                    source_hash=source_digest,
                )
            except Exception as exc:
                await self._kill_server_locked()
                return _failure_result(
                    started_at,
                    error=f"{type(exc).__name__}: {exc}",
                    source_hash=source_digest,
                )
            return self._response_result(
                response,
                started_at=started_at,
                source_digest=source_digest,
            )

    async def close(self) -> None:
        async with self._lock:
            if self._closed:
                return
            self._closed = True
            await self._kill_server_locked()

    async def __aenter__(self) -> "LeanInteractCompiler":
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        await self.close()
