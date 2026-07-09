from __future__ import annotations

import asyncio
import os
import signal
import shutil
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

from leansearchv2.minif2f_eval.compiler import (
    EXPECTED_LEAN_TOOLCHAIN,
    LeanInteractCompiler,
    SubprocessLeanCompiler,
    find_forbidden_bypass,
    parse_lean_diagnostics,
    replace_terminal_sorry,
    validate_lean_interact_runtime,
)
from leansearchv2.minif2f_eval.schema import CompilerResult, MiniF2FProblem


REPO_ROOT = Path(__file__).resolve().parents[1]
MATHLIB_ROOT = REPO_ROOT / "external" / "Mathlib4"


def _problem(
    statement: str = "theorem demo : True := sorry",
    header: str = "import Mathlib\n\n",
) -> MiniF2FProblem:
    return MiniF2FProblem(
        problem_id="demo",
        split="valid",
        formal_statement=statement,
        header=header,
        informal_statement="Prove True.",
        source_index=0,
    )


def _project(root: Path, toolchain: str = EXPECTED_LEAN_TOOLCHAIN) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "lean-toolchain").write_text(toolchain + "\n", encoding="utf-8")
    return root


class FakeProcess:
    def __init__(
        self,
        *,
        stdout: bytes = b"",
        stderr: bytes = b"",
        returncode: int = 0,
    ) -> None:
        self._stdout = stdout
        self._stderr = stderr
        self.returncode: int | None = returncode
        self.pid = 42_424
        self.terminated = False
        self.killed = False

    async def communicate(self) -> tuple[bytes, bytes]:
        return self._stdout, self._stderr

    def terminate(self) -> None:
        self.terminated = True

    def kill(self) -> None:
        self.killed = True
        self.returncode = -9

    async def wait(self) -> int:
        return int(self.returncode or 0)


class HangingProcess(FakeProcess):
    def __init__(self) -> None:
        super().__init__(returncode=0)
        self.returncode = None
        self._killed = asyncio.Event()
        self.started = asyncio.Event()
        self.communicate_calls = 0

    async def communicate(self) -> tuple[bytes, bytes]:
        self.communicate_calls += 1
        self.started.set()
        await self._killed.wait()
        return b"partial stdout\n", b"partial stderr\n"

    async def wait(self) -> int:
        await self._killed.wait()
        return int(self.returncode or 0)

    def terminate(self) -> None:
        self.terminated = True

    def kill(self) -> None:
        self.killed = True
        self.returncode = -9
        self._killed.set()


class SafeSourceTests(unittest.TestCase):
    def test_replaces_only_exact_terminal_placeholder_and_preserves_trailing_text(self) -> None:
        statement = 'theorem demo : ("sorry" = "sorry") := sorry\n\n'
        original = statement[:]

        replaced = replace_terminal_sorry(statement, "by\n  rfl")

        self.assertEqual(
            replaced,
            'theorem demo : ("sorry" = "sorry") := by\n  rfl\n\n',
        )
        self.assertEqual(statement, original)

    def test_requires_a_by_proof_and_exact_terminal_placeholder(self) -> None:
        for proof in ("exact True.intro", "byExact True.intro", "```lean\nby trivial\n```"):
            with self.subTest(proof=proof):
                with self.assertRaisesRegex(ValueError, "start.*by"):
                    replace_terminal_sorry("theorem demo : True := sorry", proof)

        for statement in (
            "theorem demo : True := by sorry",
            "theorem demo : True :=  sorry",
            "theorem demo : True := sorry -- trailing comment",
        ):
            with self.subTest(statement=statement):
                with self.assertRaisesRegex(ValueError, "terminal.*:= sorry"):
                    replace_terminal_sorry(statement, "by trivial")

        self.assertEqual(
            replace_terminal_sorry(
                "theorem demo : True := sorry",
                "by/- an adjacent Lean comment -/\n  trivial",
            ),
            "theorem demo : True := by/- an adjacent Lean comment -/\n  trivial",
        )

    def test_forbidden_scanner_ignores_nested_comments_line_comments_and_strings(self) -> None:
        safe = r'''by
  /- sorry /- admit -/ axiom unsafe -/
  have text := "sorry admit axiom unsafe \"still a string\""
  -- sorry admit axiom unsafe
  trivial'''
        self.assertIsNone(find_forbidden_bypass(safe))

        cases = {
            "by sorry": "sorry",
            "by\n  admit": "admit",
            "by\n  axiom escape : False": "axiom",
            "by\n  unsafe def escape := True": "unsafe",
            "by\n  /- sorry -/ exact (by admit)": "admit",
        }
        for candidate, expected in cases.items():
            with self.subTest(candidate=candidate):
                self.assertEqual(find_forbidden_bypass(candidate), expected)

        self.assertIsNone(find_forbidden_bypass("by exact sorryful"))
        self.assertIsNone(find_forbidden_bypass("by exact admissible"))

    def test_raw_strings_are_parsed_with_matching_hash_delimiters(self) -> None:
        self.assertIsNone(
            find_forbidden_bypass(
                'by\n  have text := r#"an embedded " sorry admit axiom unsafe"#\n  trivial'
            )
        )
        self.assertIsNone(
            find_forbidden_bypass(
                'by\n  have text := r###"#eval theorem "## sorry"###\n  trivial'
            )
        )
        self.assertEqual(
            find_forbidden_bypass('by\n  have text := r#"unterminated\n  trivial'),
            "unterminated_raw_string",
        )

    def test_interpolation_and_command_injection_are_rejected_conservatively(self) -> None:
        cases = {
            'by\n  have text := s!"{(sorry : Nat)}"\n  trivial': "interpolated_string",
            "by trivial\n#eval IO.println \"escaped\"": "command:#",
            "by trivial\ntheorem injected : True := by trivial": "command:theorem",
            "by trivial\nrun_cmd IO.println \"escaped\"": "command:run_cmd",
            "by\n  /- unterminated": "unterminated_comment",
            'by\n  have text := "unterminated': "unterminated_string",
        }
        for candidate, expected in cases.items():
            with self.subTest(candidate=candidate):
                self.assertEqual(find_forbidden_bypass(candidate), expected)

        self.assertIsNone(find_forbidden_bypass('by\n  exact "#eval theorem sorry"\n'))
        self.assertIsNone(find_forbidden_bypass("by\n  run_tac pure ()\n  trivial"))


class DiagnosticTests(unittest.TestCase):
    def test_standard_lean_locations_are_path_independent_and_continuations_survive(self) -> None:
        parsed = parse_lean_diagnostics(
            "/tmp/random-123/Test.lean:7:11: error: unknown tactic\n"
            "unsolved goals\n",
            "/tmp/random-123/Test.lean:9:2: warning: declaration uses 'sorry'\n",
        )
        self.assertEqual(
            parsed,
            "line 7, column 11: error: unknown tactic\n"
            "unsolved goals\n"
            "line 9, column 2: warning: declaration uses 'sorry'",
        )
        self.assertNotIn("random-123", parsed)

    def test_nonstandard_output_is_normalized_as_a_fallback(self) -> None:
        self.assertEqual(
            parse_lean_diagnostics("", "fatal: worker exited unexpectedly\r\n"),
            "fatal: worker exited unexpectedly",
        )


class CompilerResultClassificationTests(unittest.TestCase):
    def _result(self, **overrides: Any) -> CompilerResult:
        values: dict[str, Any] = {
            "success": True,
            "complete": True,
            "has_sorry": False,
            "timed_out": False,
            "rejected": False,
            "error": "",
            "stdout": "",
            "stderr": "",
            "exit_code": 0,
            "elapsed_s": 0.1,
            "source_hash": "abc",
            "failure_kind": "none",
        }
        values.update(overrides)
        return CompilerResult(**values)

    def test_failure_kind_is_serialized_and_semantically_validated(self) -> None:
        self.assertEqual(self._result().to_dict()["failure_kind"], "none")
        rejected = self._result(
            success=False,
            complete=False,
            rejected=True,
            exit_code=None,
            error="rejected",
            failure_kind="rejected",
        )
        self.assertEqual(CompilerResult.from_dict(rejected.to_dict()), rejected)

        invalid_cases = (
            {"failure_kind": "unknown"},
            {"success": False, "failure_kind": "none"},
            {"failure_kind": "proof"},
            {
                "success": False,
                "complete": False,
                "timed_out": True,
                "error": "timeout",
                "failure_kind": "infrastructure",
            },
            {
                "success": False,
                "complete": False,
                "rejected": True,
                "error": "rejected",
                "failure_kind": "proof",
            },
        )
        for overrides in invalid_cases:
            with self.subTest(overrides=overrides):
                with self.assertRaisesRegex(ValueError, "failure_kind|timed_out|rejected"):
                    self._result(**overrides)

    def test_backend_results_classify_proof_rejection_timeout_config_and_infrastructure(self) -> None:
        # Individual backend tests below exercise these paths; this assertion
        # freezes the vocabulary consumed by the future retry runner.
        expected = {
            "none",
            "proof",
            "rejected",
            "timeout",
            "configuration",
            "infrastructure",
        }
        from leansearchv2.minif2f_eval.schema import COMPILER_FAILURE_KINDS

        self.assertEqual(COMPILER_FAILURE_KINDS, expected)


class LeanInteractRuntimeTests(unittest.TestCase):
    def test_installed_runtime_meets_the_declared_api_floor(self) -> None:
        self.assertEqual(validate_lean_interact_runtime(), "0.11.4")

    def test_outdated_runtime_is_a_configuration_error_before_server_setup(self) -> None:
        with patch(
            "leansearchv2.minif2f_eval.compiler.importlib_metadata.version",
            return_value="0.11.3",
        ):
            with self.assertRaisesRegex(RuntimeError, "0.11.4.*0.11.3"):
                validate_lean_interact_runtime()

    def test_dependency_files_declare_the_validated_minimum(self) -> None:
        pyproject = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        requirements = (REPO_ROOT / "requirements.txt").read_text(encoding="utf-8")
        self.assertIn('"lean-interact>=0.11.4"', pyproject)
        self.assertIn("lean-interact>=0.11.4", requirements)


class SubprocessCompilerTests(unittest.IsolatedAsyncioTestCase):
    async def test_success_builds_exact_source_and_returns_structured_result(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            project = _project(Path(tmp) / "Mathlib4")
            captured: dict[str, Any] = {}

            async def process_factory(*args: str, **kwargs: Any) -> FakeProcess:
                captured["args"] = args
                captured["kwargs"] = kwargs
                captured["source_path"] = Path(args[-1])
                captured["source"] = captured["source_path"].read_text(encoding="utf-8")
                return FakeProcess(stdout=b"compiler stdout\n", returncode=0)

            compiler = SubprocessLeanCompiler(
                project,
                lake_path="configured-lake",
                process_factory=process_factory,
            )
            problem = _problem()
            original = problem.formal_statement

            result = await compiler.compile(problem, "by\n  trivial", timeout_s=2.0)

            self.assertEqual(problem.formal_statement, original)
            self.assertEqual(captured["source"], "import Mathlib\n\ntheorem demo : True := by\n  trivial")
            self.assertEqual(captured["args"][:3], ("configured-lake", "env", "lean"))
            self.assertEqual(captured["kwargs"]["cwd"], str(project.resolve()))
            self.assertTrue(captured["kwargs"]["start_new_session"])
            self.assertFalse(captured["source_path"].exists())
            self.assertFalse(captured["source_path"].parent.exists())
            self.assertTrue(result.success)
            self.assertTrue(result.complete)
            self.assertFalse(result.has_sorry)
            self.assertFalse(result.timed_out)
            self.assertFalse(result.rejected)
            self.assertEqual(result.error, "")
            self.assertEqual(result.stdout, "compiler stdout\n")
            self.assertEqual(result.stderr, "")
            self.assertEqual(result.exit_code, 0)
            self.assertRegex(result.source_hash or "", r"^[0-9a-f]{64}$")
            self.assertGreaterEqual(result.elapsed_s, 0.0)

    async def test_rejected_proofs_never_launch_lean(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            project = _project(Path(tmp) / "Mathlib4")
            launches = 0

            async def process_factory(*args: str, **kwargs: Any) -> FakeProcess:
                nonlocal launches
                launches += 1
                return FakeProcess()

            compiler = SubprocessLeanCompiler(project, process_factory=process_factory)
            for proof, token in (
                ("by sorry", "sorry"),
                ("by admit", "admit"),
                ("exact trivial", None),
                ("by trivial\n#eval IO.println \"escaped\"", "command:#"),
                ('by\n  have x := s!"{(sorry : Nat)}"\n  trivial', "interpolated_string"),
            ):
                with self.subTest(proof=proof):
                    result = await compiler.compile(_problem(), proof, timeout_s=1.0)
                    self.assertFalse(result.success)
                    self.assertTrue(result.rejected)
                    self.assertIsNone(result.exit_code)
                    if token is not None:
                        self.assertIn(token, result.error)
                        self.assertEqual(result.has_sorry, token == "sorry")
            self.assertEqual(launches, 0)

    async def test_nonzero_exit_uses_standard_diagnostics_or_explicit_empty_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            project = _project(Path(tmp) / "Mathlib4")
            processes = [
                FakeProcess(
                    stdout=b"/tmp/random.lean:3:4: error: unknown identifier 'x'\n",
                    stderr=b"trace output\n",
                    returncode=1,
                ),
                FakeProcess(returncode=17),
            ]

            async def process_factory(*args: str, **kwargs: Any) -> FakeProcess:
                return processes.pop(0)

            compiler = SubprocessLeanCompiler(project, process_factory=process_factory)
            standard = await compiler.compile(_problem(), "by trivial", timeout_s=1.0)
            empty = await compiler.compile(_problem(), "by trivial", timeout_s=1.0)

        self.assertFalse(standard.complete)
        self.assertEqual(standard.exit_code, 1)
        self.assertEqual(
            standard.error,
            "line 3, column 4: error: unknown identifier 'x'\ntrace output",
        )
        self.assertEqual(empty.exit_code, 17)
        self.assertEqual(empty.error, "Lean exited with code 17 without diagnostics")

    async def test_timeout_terminates_then_kills_and_is_structured(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            project = _project(Path(tmp) / "Mathlib4")
            process = HangingProcess()

            async def process_factory(*args: str, **kwargs: Any) -> HangingProcess:
                return process

            compiler = SubprocessLeanCompiler(
                project,
                process_factory=process_factory,
                terminate_grace_s=0.01,
            )
            def kill_group(process_group: int, sig: int) -> None:
                self.assertEqual(process_group, process.pid)
                if sig == signal.SIGKILL:
                    process.killed = True
                    process.returncode = -signal.SIGKILL
                    process._killed.set()

            with patch(
                "leansearchv2.minif2f_eval.compiler.os.killpg",
                side_effect=kill_group,
            ) as killpg:
                result = await compiler.compile(_problem(), "by trivial", timeout_s=0.01)

        self.assertEqual(
            [call.args[1] for call in killpg.call_args_list],
            [signal.SIGTERM, signal.SIGKILL],
        )
        self.assertTrue(process.killed)
        self.assertEqual(process.communicate_calls, 1)
        self.assertFalse(result.success)
        self.assertFalse(result.complete)
        self.assertTrue(result.timed_out)
        self.assertFalse(result.rejected)
        self.assertEqual(result.exit_code, -9)
        self.assertIn("timed out", result.error)
        self.assertEqual(result.stdout, "partial stdout\n")
        self.assertEqual(result.stderr, "partial stderr\n")
        self.assertEqual(result.failure_kind, "timeout")

    async def test_external_cancellation_cleans_the_entire_process_group(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            project = _project(Path(tmp) / "Mathlib4")
            process = HangingProcess()

            async def process_factory(*args: str, **kwargs: Any) -> HangingProcess:
                return process

            compiler = SubprocessLeanCompiler(
                project,
                process_factory=process_factory,
                terminate_grace_s=0.01,
            )

            def kill_group(process_group: int, sig: int) -> None:
                self.assertEqual(process_group, process.pid)
                if sig == signal.SIGKILL:
                    process.killed = True
                    process.returncode = -signal.SIGKILL
                    process._killed.set()

            with patch(
                "leansearchv2.minif2f_eval.compiler.os.killpg",
                side_effect=kill_group,
            ) as killpg:
                task = asyncio.create_task(
                    compiler.compile(_problem(), "by trivial", timeout_s=30.0)
                )
                await process.started.wait()
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task

        self.assertEqual(
            [call.args[1] for call in killpg.call_args_list],
            [signal.SIGTERM, signal.SIGKILL],
        )
        self.assertTrue(process.killed)


class FakeLeanServer:
    def __init__(self, responses: list[Any], delay_s: float = 0.0) -> None:
        self.responses = responses
        self.delay_s = delay_s
        self.commands: list[Any] = []
        self.timeouts: list[float] = []
        self.kill_calls = 0
        self.active = 0
        self.max_active = 0
        self._counter_lock = threading.Lock()

    def run(self, command: Any, *, timeout: float) -> Any:
        with self._counter_lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
        try:
            self.commands.append(command)
            self.timeouts.append(timeout)
            if self.delay_s:
                time.sleep(self.delay_s)
            response = self.responses.pop(0)
            if isinstance(response, BaseException):
                raise response
            return response
        finally:
            with self._counter_lock:
                self.active -= 1

    def kill(self) -> None:
        self.kill_calls += 1


def _response(*, messages: list[Any] | None = None, sorries: list[Any] | None = None) -> Any:
    payload = {"messages": messages or [], "sorries": sorries or [], "env": 1}
    return SimpleNamespace(
        **payload,
        model_dump=lambda: payload,
    )


class AsyncGateServer:
    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.kill_calls = 0

    async def async_run(self, command: Any, *, timeout: float) -> Any:
        self.started.set()
        await self.release.wait()
        return _response()

    def kill(self) -> None:
        self.kill_calls += 1
        self.release.set()


class LeanInteractCompilerTests(unittest.IsolatedAsyncioTestCase):
    async def test_task2_compiler_interfaces_are_exported_from_the_package(self) -> None:
        from leansearchv2 import minif2f_eval

        self.assertIs(minif2f_eval.SubprocessLeanCompiler, SubprocessLeanCompiler)
        self.assertIs(minif2f_eval.LeanInteractCompiler, LeanInteractCompiler)
        self.assertIs(minif2f_eval.find_forbidden_bypass, find_forbidden_bypass)

    async def test_server_is_lazy_reused_serialized_and_closed_once(self) -> None:
        server = FakeLeanServer([_response(), _response()], delay_s=0.02)
        factory_calls = 0

        def server_factory() -> FakeLeanServer:
            nonlocal factory_calls
            factory_calls += 1
            return server

        compiler = LeanInteractCompiler(
            project_dir="unused-with-fake",
            server_factory=server_factory,
            command_factory=lambda source: source,
        )
        self.assertEqual(factory_calls, 0)

        first, second = await asyncio.gather(
            compiler.compile(_problem(), "by trivial", timeout_s=2.0),
            compiler.compile(_problem(), "by exact True.intro", timeout_s=3.0),
        )

        self.assertEqual(factory_calls, 1)
        self.assertEqual(server.max_active, 1)
        self.assertEqual(server.timeouts, [2.0, 3.0])
        self.assertEqual(
            server.commands,
            [
                "import Mathlib\n\ntheorem demo : True := by trivial",
                "import Mathlib\n\ntheorem demo : True := by exact True.intro",
            ],
        )
        self.assertTrue(first.success)
        self.assertTrue(second.success)
        self.assertIsNone(first.exit_code)

        await compiler.close()
        await compiler.close()
        self.assertEqual(server.kill_calls, 1)

    async def test_messages_sorries_timeouts_and_exceptions_are_normalized(self) -> None:
        error_message = SimpleNamespace(
            severity="error",
            data="unknown tactic",
            pos=SimpleNamespace(line=4, column=3),
        )
        server = FakeLeanServer(
            [
                _response(messages=[error_message]),
                _response(sorries=[SimpleNamespace(goal="True")]),
                TimeoutError("fake REPL timeout"),
            ]
        )
        compiler = LeanInteractCompiler(
            project_dir="unused-with-fake",
            server_factory=lambda: server,
            command_factory=lambda source: source,
        )

        error = await compiler.compile(_problem(), "by trivial", timeout_s=1.0)
        sorry = await compiler.compile(_problem(), "by trivial", timeout_s=1.0)
        timed_out = await compiler.compile(_problem(), "by trivial", timeout_s=1.0)

        self.assertFalse(error.complete)
        self.assertEqual(error.error, "line 4, column 3: error: unknown tactic")
        self.assertTrue(sorry.complete)
        self.assertTrue(sorry.has_sorry)
        self.assertFalse(sorry.success)
        self.assertIn("sorry", sorry.error)
        self.assertTrue(timed_out.timed_out)
        self.assertIn("timed out", timed_out.error)
        self.assertEqual(server.kill_calls, 1)

    async def test_known_lean_error_and_malformed_responses_fail_closed(self) -> None:
        server = FakeLeanServer(
            [
                {"message": "known Lean parser error"},
                None,
                {},
                {"messages": "not-a-list", "sorries": [], "env": 1},
                SimpleNamespace(unrelated=True),
                {"message": "ambiguous", "messages": [], "sorries": [], "env": 1},
                {"messages": [], "sorries": ["not-a-sorry"], "env": 1},
            ]
        )
        compiler = LeanInteractCompiler(
            project_dir="unused-with-fake",
            server_factory=lambda: server,
            command_factory=lambda source: source,
        )

        known = await compiler.compile(_problem(), "by trivial", timeout_s=1.0)
        self.assertEqual(known.failure_kind, "proof")
        self.assertIn("known Lean parser error", known.error)

        for _ in range(6):
            malformed = await compiler.compile(_problem(), "by trivial", timeout_s=1.0)
            self.assertFalse(malformed.success)
            self.assertFalse(malformed.complete)
            self.assertEqual(malformed.failure_kind, "infrastructure")
            self.assertIn("malformed LeanInteract response", malformed.error)

    async def test_total_deadline_includes_waiting_for_the_compile_lock(self) -> None:
        server = AsyncGateServer()
        compiler = LeanInteractCompiler(
            project_dir="unused-with-fake",
            server_factory=lambda: server,
            command_factory=lambda source: source,
        )
        first = asyncio.create_task(
            compiler.compile(_problem(), "by trivial", timeout_s=1.0)
        )
        await server.started.wait()
        started = time.perf_counter()
        second = await compiler.compile(_problem(), "by trivial", timeout_s=0.02)
        elapsed = time.perf_counter() - started
        server.release.set()
        await first

        self.assertTrue(second.timed_out)
        self.assertEqual(second.failure_kind, "timeout")
        self.assertLess(elapsed, 0.15)

    async def test_timed_out_lazy_creation_is_eventually_killed_and_close_reclaims_it(self) -> None:
        creation_started = asyncio.Event()
        release_creation = asyncio.Event()
        late_server = FakeLeanServer([_response()])

        async def server_factory() -> FakeLeanServer:
            creation_started.set()
            await release_creation.wait()
            return late_server

        compiler = LeanInteractCompiler(
            project_dir="unused-with-fake",
            server_factory=server_factory,
            command_factory=lambda source: source,
        )
        compile_task = asyncio.create_task(
            compiler.compile(_problem(), "by trivial", timeout_s=0.02)
        )
        await creation_started.wait()
        await asyncio.sleep(0.05)
        try:
            self.assertTrue(compile_task.done(), "server creation exceeded the compile deadline")
        finally:
            release_creation.set()
        result = await compile_task
        self.assertTrue(result.timed_out)

        close_task = asyncio.create_task(compiler.close())
        await close_task
        self.assertEqual(late_server.kill_calls, 1)

    async def test_cancellation_during_lazy_creation_cannot_orphan_server(self) -> None:
        creation_started = asyncio.Event()
        release_creation = asyncio.Event()
        late_server = FakeLeanServer([_response()])

        async def server_factory() -> FakeLeanServer:
            creation_started.set()
            await release_creation.wait()
            return late_server

        compiler = LeanInteractCompiler(
            project_dir="unused-with-fake",
            server_factory=server_factory,
            command_factory=lambda source: source,
        )
        task = asyncio.create_task(
            compiler.compile(_problem(), "by trivial", timeout_s=10.0)
        )
        await creation_started.wait()
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        release_creation.set()
        await compiler.close()
        self.assertEqual(late_server.kill_calls, 1)

    async def test_missing_or_incompatible_repl_fails_without_download_or_build(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            project = _project(root / "Mathlib4")
            missing = LeanInteractCompiler(project_dir=project)
            missing_result = await missing.compile(_problem(), "by trivial", timeout_s=1.0)

            repl = _project(root / "kimina-repl", "leanprover/lean4:v4.27.0")
            binary = repl / ".lake" / "build" / "bin" / "repl"
            binary.parent.mkdir(parents=True)
            binary.touch()
            incompatible = LeanInteractCompiler(project_dir=project, local_repl_path=repl)
            incompatible_result = await incompatible.compile(
                _problem(), "by trivial", timeout_s=1.0
            )

        self.assertEqual(
            missing_result.error,
            "LeanInteractCompiler configuration error: configure local_repl_path or "
            "repl_cache_dir with a prebuilt Lean v4.28.0-rc1 REPL; automatic REPL "
            "downloads are disabled",
        )
        self.assertFalse(missing_result.rejected)
        self.assertIn("v4.27.0", incompatible_result.error)
        self.assertIn("v4.28.0-rc1", incompatible_result.error)
        self.assertIn("incompatible", incompatible_result.error.lower())

    async def test_versioned_cache_requires_an_executable_pinned_repl(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            project = _project(root / "Mathlib4")
            cache_root = root / "cache"
            repl = cache_root / "augustepoiroux" / "repl" / (
                "repl_v1.3.17_lean-toolchain-v4.28.0-rc1"
            )
            _project(repl)
            (repl / ".last_synced_commit").write_text(
                "cf7282896e683d50a9a446ec3854265e2e886894\n",
                encoding="utf-8",
            )
            binary = repl / ".lake" / "build" / "bin" / "repl"
            binary.parent.mkdir(parents=True)
            binary.touch(mode=0o600)
            compiler = LeanInteractCompiler(project_dir=project, repl_cache_dir=cache_root)

            with self.assertRaisesRegex(RuntimeError, "not executable"):
                compiler._resolve_repl_path()

            binary.chmod(0o700)
            self.assertEqual(compiler._resolve_repl_path(), repl)


@unittest.skipUnless(
    shutil.which("lake")
    and (MATHLIB_ROOT / "lean-toolchain").is_file()
    and (MATHLIB_ROOT / "lakefile.lean").is_file(),
    "lake or the pinned Mathlib project is unavailable",
)
class RealLeanSmokeTests(unittest.IsolatedAsyncioTestCase):
    async def test_true_compiles_and_sorry_is_rejected(self) -> None:
        compiler = SubprocessLeanCompiler(MATHLIB_ROOT)

        success = await compiler.compile(
            _problem(statement="theorem smoke : True := sorry", header=""),
            "by trivial",
            timeout_s=30.0,
        )
        rejected = await compiler.compile(
            _problem(statement="theorem smoke : True := sorry", header=""),
            "by sorry",
            timeout_s=30.0,
        )

        self.assertTrue(success.success, success.error)
        self.assertEqual(success.exit_code, 0)
        self.assertTrue(rejected.rejected)
        self.assertTrue(rejected.has_sorry)
        self.assertIsNone(rejected.exit_code)


if __name__ == "__main__":
    unittest.main()
