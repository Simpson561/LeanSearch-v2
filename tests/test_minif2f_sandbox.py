from __future__ import annotations

import asyncio
import hashlib
import importlib.util
import io
import json
import os
import signal
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from leansearchv2.minif2f_eval import _sandbox_exec as sandbox_exec_module
from leansearchv2.minif2f_eval import sandbox as sandbox_module
from leansearchv2.minif2f_eval.compiler import (
    PERSISTENT_WORKER_CPU_LIMIT_S,
    LeanInteractCompiler,
    SubprocessLeanCompiler,
    _start_sandboxed_lean_server,
    terminate_process_group,
)
from leansearchv2.minif2f_eval.sandbox import (
    SANDBOX_PROCESS_HEADROOM,
    SANDBOX_PROCESS_LIMIT_CAP,
    build_sandbox_policy,
    landlock_abi,
    resolve_installed_toolchain,
    sandbox_exec_path,
)
from leansearchv2.minif2f_eval.schema import MiniF2FProblem


REPO_ROOT = Path(__file__).resolve().parents[1]
MATHLIB_ROOT = REPO_ROOT / "external" / "Mathlib4"
PINNED_MINIF2F_HEADER = """import Mathlib.Algebra.BigOperators.Basic
import Mathlib.Data.Real.Basic
import Mathlib.Data.Complex.Basic
import Mathlib.Data.Nat.Log
import Mathlib.Data.Complex.Exponential
import Mathlib.NumberTheory.Divisors
import Mathlib.Data.ZMod.Defs
import Mathlib.Data.ZMod.Basic
import Mathlib.Topology.Basic
import Mathlib.Data.Nat.Digits

open BigOperators
open Real
open Nat
open Topology
"""
PINNED_MINIF2F_MODULES = (
    "Mathlib.Algebra.BigOperators.Fin",
    "Mathlib.Data.Real.Basic",
    "Mathlib.Data.Complex.Basic",
    "Mathlib.Data.Nat.Log",
    "Mathlib.Data.Complex.Exponential",
    "Mathlib.NumberTheory.Divisors",
    "Mathlib.Data.ZMod.Defs",
    "Mathlib.Data.ZMod.Basic",
    "Mathlib.Topology.Basic",
    "Mathlib.Data.Nat.Digits.Defs",
)
PINNED_REPL_ROOT = Path(
    os.environ.get(
        "MINIF2F_REPL_ROOT",
        str(
            REPO_ROOT.parents[1]
            / "cache"
            / "lean-repl"
            / "repl_v1.3.17_lean-toolchain-v4.28.0-rc1"
        ),
    )
).resolve()


def _problem(problem_id: str, header: str = "import Lean\n") -> MiniF2FProblem:
    return MiniF2FProblem(
        problem_id=problem_id,
        split="valid",
        formal_statement=f"theorem {problem_id} : True := sorry",
        header=header,
        informal_statement="",
        source_index=0,
    )


def _missing_pinned_minif2f_oleans() -> list[str]:
    lean_lib = MATHLIB_ROOT / ".lake" / "build" / "lib" / "lean"
    return [
        module
        for module in PINNED_MINIF2F_MODULES
        if not (lean_lib / Path(*module.split("."))).with_suffix(".olean").is_file()
    ]


def _strict_host_sandbox_available() -> bool:
    if sys.platform != "linux":
        return False
    try:
        return landlock_abi() >= 3
    except Exception:
        return False


@unittest.skipUnless(
    _strict_host_sandbox_available(),
    "strict Landlock ABI >=3 sandbox unavailable on this host",
)
class SandboxHostTests(unittest.TestCase):
    def test_host_support_and_toolchain_resolution_are_exact_and_offline(self) -> None:
        self.assertGreaterEqual(landlock_abi(), 4)
        self.assertTrue(sandbox_exec_path().is_file())

        toolchain = resolve_installed_toolchain(MATHLIB_ROOT, "lake")

        self.assertEqual(toolchain.version, "v4.28.0-rc1")
        self.assertEqual(toolchain.root.name, "leanprover--lean4---v4.28.0-rc1")
        self.assertEqual(toolchain.lake, toolchain.root / "bin" / "lake")
        self.assertEqual(toolchain.lean, toolchain.root / "bin" / "lean")
        self.assertNotEqual(toolchain.lake, Path.home() / ".elan" / "bin" / "lake")

    def test_process_limit_tracks_ambient_tasks_with_bounded_headroom(self) -> None:
        toolchain = resolve_installed_toolchain(MATHLIB_ROOT, "lake")
        with tempfile.TemporaryDirectory() as tmp:
            scratch = Path(tmp)
            with patch(
                "leansearchv2.minif2f_eval.sandbox._same_uid_task_count",
                return_value=1_200,
            ):
                policy = build_sandbox_policy(
                    scratch_dir=scratch,
                    project_dir=MATHLIB_ROOT,
                    toolchain=toolchain,
                    timeout_s=5.0,
                )

        self.assertEqual(
            policy["rlimits"]["processes"],
            1_200 + SANDBOX_PROCESS_HEADROOM,
        )
        self.assertLess(policy["rlimits"]["processes"], SANDBOX_PROCESS_LIMIT_CAP)

    def test_policy_executes_only_direct_lean_without_broad_system_trust(self) -> None:
        toolchain = resolve_installed_toolchain(MATHLIB_ROOT, "lake")
        with tempfile.TemporaryDirectory() as tmp:
            with patch(
                "leansearchv2.minif2f_eval.sandbox._same_uid_task_count",
                return_value=1_200,
            ):
                policy = build_sandbox_policy(
                    scratch_dir=Path(tmp),
                    project_dir=MATHLIB_ROOT,
                    toolchain=toolchain,
                    timeout_s=5.0,
                )

        self.assertEqual(policy["allowed_executable"], str(toolchain.lean))
        self.assertEqual(Path(policy["execute_paths"][0]), toolchain.lean)
        self.assertEqual(len(policy["execute_paths"]), 2)
        self.assertTrue(Path(policy["execute_paths"][1]).name.startswith("ld-linux-"))
        for broad_path in ("/usr", "/lib", "/lib64"):
            self.assertNotIn(broad_path, policy["read_paths"])
        for key in ("LEAN_PATH", "LEAN_SRC_PATH", "LEAN_SYSROOT", "LD_LIBRARY_PATH"):
            self.assertIn(key, policy["environment"])

    def test_project_environment_is_canonical_and_confined_to_trusted_roots(self) -> None:
        toolchain = resolve_installed_toolchain(MATHLIB_ROOT, "lake")
        resolved = sandbox_module.resolve_project_environment(MATHLIB_ROOT, toolchain)

        self.assertEqual(
            set(resolved.values),
            {"LEAN_PATH", "LEAN_SRC_PATH", "LEAN_SYSROOT", "LD_LIBRARY_PATH"},
        )
        trusted_roots = (MATHLIB_ROOT.resolve(), toolchain.root.resolve())
        for value in resolved.values.values():
            for raw_path in value.split(os.pathsep):
                path = Path(raw_path)
                self.assertTrue(path.is_absolute())
                self.assertTrue(path.exists())
                self.assertTrue(
                    any(path.is_relative_to(root) for root in trusted_roots),
                    path,
                )

    def test_seccomp_contract_is_default_deny_with_thread_only_clone(self) -> None:
        contract = sandbox_exec_module.seccomp_contract()
        host_impacting = {
            "fork",
            "vfork",
            "clone3",
            "setsid",
            "setpgid",
            "kill",
            "tkill",
            "tgkill",
            "pidfd_open",
            "pidfd_send_signal",
            "pidfd_getfd",
            "keyctl",
            "add_key",
            "request_key",
            "io_uring_setup",
            "io_uring_enter",
            "io_uring_register",
            "unshare",
            "setns",
            "mount",
            "ptrace",
            "process_vm_readv",
            "process_vm_writev",
        }

        self.assertEqual(contract["default_action"], "errno")
        self.assertTrue(contract["clone_thread_only"])
        self.assertTrue(contract["execve_path_pointer_only"])
        self.assertTrue(host_impacting.isdisjoint(contract["allowed_syscalls"]))
        self.assertEqual(contract["errno_overrides"]["clone3"], "ENOSYS")
        self.assertEqual(contract["errno_overrides"]["io_uring_setup"], "ENOSYS")

    def test_persistent_server_start_has_no_preexec_hook(self) -> None:
        class BaseServer:
            def __init__(self, config: object) -> None:
                self.config = config
                self._proc = None
                self.start()

            def is_alive(self) -> bool:
                return True

        config = SimpleNamespace(
            lake_path=Path("/trusted/lake-shim"),
            working_dir="/trusted/project",
        )
        with patch(
            "leansearchv2.minif2f_eval.compiler.subprocess.Popen",
            return_value=SimpleNamespace(pid=42_424, stderr=io.BytesIO()),
        ) as popen:
            _start_sandboxed_lean_server(
                BaseServer,
                config,
                Path("/trusted/repl"),
                Path("/trusted/policy.json"),
            )

        self.assertIsNone(popen.call_args.kwargs["preexec_fn"])
        self.assertTrue(popen.call_args.kwargs["start_new_session"])

    def test_persistent_backend_routes_direct_repl_through_sandbox(self) -> None:
        import lean_interact

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            project = root / "Mathlib4"
            project.mkdir()
            (project / "lean-toolchain").write_text(
                "leanprover/lean4:v4.28.0-rc1\n",
                encoding="utf-8",
            )
            repl = root / "repl"
            repl_binary = repl / ".lake" / "build" / "bin" / "repl"
            repl_binary.parent.mkdir(parents=True)
            repl_binary.write_text("", encoding="utf-8")
            repl_binary.chmod(0o700)
            (repl / "lean-toolchain").write_text(
                "leanprover/lean4:v4.28.0-rc1\n",
                encoding="utf-8",
            )
            captured: dict[str, object] = {}

            class FakeProject:
                def __init__(self, **kwargs: object) -> None:
                    captured["project"] = kwargs

            class FakeConfig:
                def __init__(self, **kwargs: object) -> None:
                    captured["config"] = kwargs

            class FakeServer:
                def __init__(self, config: object) -> None:
                    captured["server_config"] = config

                def kill(self) -> None:
                    pass

            compiler = __import__(
                "leansearchv2.minif2f_eval.compiler",
                fromlist=["LeanInteractCompiler"],
            )
            backend = compiler.LeanInteractCompiler(
                project_dir=project,
                local_repl_path=repl,
            )
            toolchain = resolve_installed_toolchain(project, "lake")
            resolved_environment = sandbox_module.resolve_project_environment(
                MATHLIB_ROOT,
                resolve_installed_toolchain(MATHLIB_ROOT, "lake"),
            )
            with (
                patch.object(compiler, "validate_lean_interact_runtime", return_value="0.11.4"),
                patch.object(
                    compiler,
                    "resolve_project_environment",
                    return_value=resolved_environment,
                ),
                patch(
                    "leansearchv2.minif2f_eval.sandbox._resolve_linked_libraries",
                    return_value=[
                        Path("/lib/x86_64-linux-gnu/libc.so.6"),
                        Path("/lib64/ld-linux-x86-64.so.2").resolve(),
                    ],
                ),
                patch.object(lean_interact, "LocalProject", FakeProject),
                patch.object(lean_interact, "LeanREPLConfig", FakeConfig),
                patch.object(lean_interact, "LeanServer", FakeServer),
            ):
                created = backend._create_real_server()

            self.assertIsInstance(created, tuple)
            _, scratch_owner = created
            try:
                config = captured["config"]
                self.assertIsInstance(config, dict)
                self.assertEqual(Path(config["lake_path"]), toolchain.lake)
                scratch = Path(scratch_owner.name)
                self.assertFalse((scratch / "lake-sandbox").exists())
                policy_path = scratch / "sandbox-policy.json"
                policy = json.loads(policy_path.read_text(encoding="utf-8"))
                self.assertIn(str(repl_binary.resolve()), policy["read_paths"])
                self.assertEqual(Path(policy["execute_paths"][0]), repl_binary.resolve())
                self.assertEqual(len(policy["execute_paths"]), 2)
                self.assertTrue(
                    Path(policy["execute_paths"][1]).name.startswith("ld-linux-")
                )
                self.assertEqual(policy["allowed_executable"], str(repl_binary.resolve()))
                self.assertNotIn("/proc", policy["read_paths"])
                self.assertNotIn("/sys", policy["read_paths"])
                self.assertEqual(
                    policy["write_paths"],
                    [str((scratch / "work").resolve())],
                )
                writable = Path(policy["write_paths"][0])
                self.assertNotEqual(policy_path, writable)
                self.assertNotIn(writable, policy_path.parents)
            finally:
                scratch_owner.cleanup()


@unittest.skipUnless(
    _strict_host_sandbox_available()
    and (MATHLIB_ROOT / "lean-toolchain").is_file(),
    "strict host sandbox or pinned Mathlib project unavailable",
)
class RealSandboxSecurityTests(unittest.IsolatedAsyncioTestCase):
    async def test_candidate_cannot_spawn_a_child_process(self) -> None:
        toolchain = resolve_installed_toolchain(MATHLIB_ROOT, "lake")
        proof = (
            "by\n  run_tac\n    let _ ← IO.Process.run { cmd := "
            + json.dumps(str(toolchain.lean))
            + " }\n  trivial"
        )
        result = await SubprocessLeanCompiler(MATHLIB_ROOT).compile(
            _problem("sandbox_process_spawn"),
            proof,
            timeout_s=30.0,
        )

        self.assertFalse(result.success)
        self.assertEqual(result.failure_kind, "proof")

    async def test_candidate_output_is_capped_in_real_one_shot_compiler(self) -> None:
        message = "x" * 8_192
        proof = "by\n  run_tac Lean.logInfo " + json.dumps(message) + "\n  trivial"
        result = await SubprocessLeanCompiler(
            MATHLIB_ROOT,
            max_output_bytes=1_024,
            terminate_grace_s=0.05,
        ).compile(
            _problem("sandbox_output_cap"),
            proof,
            timeout_s=30.0,
        )

        self.assertEqual(result.failure_kind, "resource")
        self.assertLessEqual(
            len(result.stdout.encode("utf-8")) + len(result.stderr.encode("utf-8")),
            1_024,
        )

    async def test_candidate_cannot_write_outside_isolated_scratch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            outside = Path(tmp) / "escaped.txt"
            proof = (
                "by\n  run_tac\n    IO.FS.writeFile "
                + json.dumps(str(outside))
                + " \"owned\"\n  trivial"
            )
            result = await SubprocessLeanCompiler(MATHLIB_ROOT).compile(
                _problem("sandbox_write"), proof, timeout_s=30.0
            )

            self.assertFalse(result.success)
            self.assertEqual(result.failure_kind, "proof")
            self.assertFalse(outside.exists())

    async def test_candidate_cannot_read_a_secret_outside_isolated_scratch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            secret = "sandbox-secret-value-8d8b0c"
            outside = Path(tmp) / "secret.txt"
            outside.write_text(secret, encoding="utf-8")
            proof = (
                "by\n  run_tac\n    let value ← IO.FS.readFile "
                + json.dumps(str(outside))
                + "\n    Lean.logInfo value\n  trivial"
            )
            result = await SubprocessLeanCompiler(MATHLIB_ROOT).compile(
                _problem("sandbox_read"), proof, timeout_s=30.0
            )

        self.assertFalse(result.success)
        self.assertEqual(result.failure_kind, "proof")
        self.assertNotIn(secret, result.stdout + result.stderr + result.error)


    async def test_candidate_cannot_create_or_connect_a_network_socket(self) -> None:
        proof = """by
  run_tac
    let socket ← Std.Internal.IO.Async.UDP.Socket.mk
    let address : Std.Net.SocketAddress :=
      .v4 { addr := Std.Net.IPv4Addr.ofParts 127 0 0 1, port := 9 }
    socket.connect address
  trivial"""
        result = await SubprocessLeanCompiler(MATHLIB_ROOT).compile(
            _problem("sandbox_network", "import Lean\nimport Std.Internal.Async.UDP\n"),
            proof,
            timeout_s=30.0,
        )

        self.assertFalse(result.success)
        self.assertEqual(result.failure_kind, "proof")

    async def test_candidate_environment_is_scrubbed_of_parent_secrets(self) -> None:
        secret = "parent-secret-value-cdd91a"
        proof = """by
  run_tac
    match ← IO.getEnv "MINIF2F_SANDBOX_SECRET" with
    | some value => Lean.logInfo value
    | none => pure ()
  trivial"""
        with patch.dict(os.environ, {"MINIF2F_SANDBOX_SECRET": secret}):
            result = await SubprocessLeanCompiler(MATHLIB_ROOT).compile(
                _problem("sandbox_environment"), proof, timeout_s=30.0
            )

        self.assertTrue(result.success, result.error)
        self.assertNotIn(secret, result.stdout + result.stderr + result.error)

    async def test_candidate_cannot_read_peer_process_metadata(self) -> None:
        secret = "peer-process-secret-277b6d"
        peer_environment = {
            "PATH": os.environ.get("PATH", ""),
            "PEER_ONLY_SECRET": secret,
        }
        peer = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(30)"],
            env=peer_environment,
        )
        try:
            peer_environment_path = f"/proc/{peer.pid}/environ"
            proof = (
                "by\n  run_tac\n    let value ← IO.FS.readFile "
                + json.dumps(peer_environment_path)
                + "\n    Lean.logInfo value\n  trivial"
            )
            result = await SubprocessLeanCompiler(MATHLIB_ROOT).compile(
                _problem("sandbox_peer_metadata"), proof, timeout_s=30.0
            )
        finally:
            peer.terminate()
            try:
                peer.wait(timeout=2)
            except subprocess.TimeoutExpired:
                peer.kill()
                peer.wait(timeout=2)

        self.assertFalse(result.success)
        self.assertEqual(result.failure_kind, "proof")
        self.assertNotIn(secret, result.stdout + result.stderr + result.error)


@unittest.skipUnless(
    _strict_host_sandbox_available()
    and (MATHLIB_ROOT / "lean-toolchain").is_file()
    and (PINNED_REPL_ROOT / ".last_synced_commit").is_file()
    and importlib.util.find_spec("lean_interact") is not None,
    "pinned local REPL or lean-interact unavailable",
)
class RealPersistentSandboxTests(unittest.IsolatedAsyncioTestCase):
    async def test_candidate_response_is_capped_in_real_persistent_worker(self) -> None:
        compiler = LeanInteractCompiler(
            MATHLIB_ROOT,
            repl_cache_dir=PINNED_REPL_ROOT,
            max_output_bytes=1_024,
            terminate_grace_s=0.05,
        )
        message = "x" * 8_192
        proof = "by\n  run_tac Lean.logInfo " + json.dumps(message) + "\n  trivial"
        try:
            result = await compiler.compile(
                _problem("persistent_output_cap"),
                proof,
                timeout_s=30.0,
            )
        finally:
            await compiler.close()

        self.assertEqual(result.failure_kind, "resource")

    async def test_reused_worker_cannot_modify_control_files(self) -> None:
        compiler = LeanInteractCompiler(
            MATHLIB_ROOT,
            repl_cache_dir=PINNED_REPL_ROOT,
        )
        try:
            first = await compiler.compile(
                _problem("persistent_first"),
                "by trivial",
                timeout_s=30.0,
            )
            self.assertTrue(first.success, first.error)
            server_pid = compiler._server._proc.pid
            scratch = Path(compiler._sandbox_tempdir.name)
            policy_path = scratch / "sandbox-policy.json"
            repl_binary = PINNED_REPL_ROOT / ".lake" / "build" / "bin" / "repl"
            policy = json.loads(policy_path.read_text(encoding="utf-8"))
            self.assertFalse((scratch / "lake-sandbox").exists())
            self.assertEqual(policy["allowed_executable"], str(repl_binary.resolve()))
            self.assertGreaterEqual(
                policy["rlimits"]["cpu_seconds"],
                PERSISTENT_WORKER_CPU_LIMIT_S,
            )

            original_hashes = {
                path: hashlib.sha256(path.read_bytes()).hexdigest()
                for path in (policy_path, repl_binary)
            }
            for index, path in enumerate((policy_path, repl_binary)):
                proof = (
                    "by\n  run_tac\n    IO.FS.writeFile "
                    + json.dumps(str(path))
                    + " \"changed\"\n  trivial"
                )
                blocked = await compiler.compile(
                    _problem(f"persistent_control_{index}"),
                    proof,
                    timeout_s=30.0,
                )
                self.assertFalse(blocked.success)
                self.assertEqual(blocked.failure_kind, "proof")
                self.assertEqual(
                    hashlib.sha256(path.read_bytes()).hexdigest(),
                    original_hashes[path],
                )

            reused = await compiler.compile(
                _problem("persistent_reused"),
                "by simp",
                timeout_s=30.0,
            )
            self.assertTrue(reused.success, reused.error)
            self.assertEqual(compiler._server._proc.pid, server_pid)
        finally:
            scratch_name = getattr(
                getattr(compiler, "_sandbox_tempdir", None),
                "name",
                None,
            )
            await compiler.close()
        if scratch_name is not None:
            self.assertFalse(Path(scratch_name).exists())

    async def test_reused_worker_compiles_actual_pinned_minif2f_header(self) -> None:
        missing = _missing_pinned_minif2f_oleans()
        if missing:
            self.skipTest(
                "pinned MiniF2F module objects are unavailable: " + ", ".join(missing)
            )
        compiler = LeanInteractCompiler(
            MATHLIB_ROOT,
            repl_cache_dir=PINNED_REPL_ROOT,
        )
        try:
            warmed = await compiler.compile(
                _problem("persistent_pinned_warmup"),
                "by trivial",
                timeout_s=30.0,
            )
            self.assertTrue(warmed.success, warmed.error)
            server_pid = compiler._server._proc.pid

            result = await compiler.compile(
                _problem("persistent_pinned_header", PINNED_MINIF2F_HEADER),
                "by simp",
                timeout_s=120.0,
            )
            self.assertTrue(
                result.success,
                f"{result.error}\nstdout={result.stdout!r}\nstderr={result.stderr!r}",
            )
            self.assertEqual(compiler._server._proc.pid, server_pid)
        finally:
            await compiler.close()


@unittest.skipUnless(sys.platform == "linux", "POSIX process-group test")
class RealProcessGroupTests(unittest.IsolatedAsyncioTestCase):
    async def test_dead_leader_normal_completion_cleans_residual_group(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            child_pid_path = root / "child.pid"
            script = root / "dead_leader.py"
            script.write_text(
                "import pathlib, subprocess, sys\n"
                "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'], "
                "stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)\n"
                "pathlib.Path(sys.argv[1]).write_text(str(child.pid))\n",
                encoding="utf-8",
            )
            process = await asyncio.create_subprocess_exec(
                sys.executable,
                str(script),
                str(child_pid_path),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                start_new_session=True,
            )
            communication = asyncio.create_task(process.communicate())
            await communication
            self.assertIsNotNone(process.returncode)
            self.assertTrue(child_pid_path.is_file())
            child_pid = int(child_pid_path.read_text(encoding="utf-8"))

            await terminate_process_group(process, communication, grace_s=0.05)

            stat_path = Path(f"/proc/{child_pid}/stat")
            if stat_path.is_file():
                state = stat_path.read_text(encoding="utf-8").split()[2]
                self.assertEqual(state, "Z")

    async def test_lake_like_wrapper_child_does_not_survive_group_cleanup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            child_pid_path = root / "child.pid"
            script = root / "wrapper.py"
            script.write_text(
                "import pathlib, subprocess, sys, time\n"
                "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
                "pathlib.Path(sys.argv[1]).write_text(str(child.pid))\n"
                "time.sleep(60)\n",
                encoding="utf-8",
            )
            process = await asyncio.create_subprocess_exec(
                sys.executable,
                str(script),
                str(child_pid_path),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                start_new_session=True,
            )
            communication = asyncio.create_task(process.communicate())
            for _ in range(200):
                if child_pid_path.is_file():
                    break
                await asyncio.sleep(0.01)
            self.assertTrue(child_pid_path.is_file())
            child_pid = int(child_pid_path.read_text(encoding="utf-8"))

            await terminate_process_group(process, communication, grace_s=0.05)

            self.assertIsNotNone(process.returncode)
            stat_path = Path(f"/proc/{child_pid}/stat")
            if stat_path.is_file():
                state = stat_path.read_text(encoding="utf-8").split()[2]
                self.assertEqual(state, "Z")


if __name__ == "__main__":
    unittest.main()
