from __future__ import annotations

import asyncio
import hashlib
import importlib.util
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
PINNED_REPL_ROOT = Path(
    "/data2/yihan/cache/lean-repl/repl_v1.3.17_lean-toolchain-v4.28.0-rc1"
)


def _problem(problem_id: str, header: str = "import Lean\n") -> MiniF2FProblem:
    return MiniF2FProblem(
        problem_id=problem_id,
        split="valid",
        formal_statement=f"theorem {problem_id} : True := sorry",
        header=header,
        informal_statement="",
        source_index=0,
    )


@unittest.skipUnless(sys.platform == "linux", "Linux sandbox test")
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
            return_value=SimpleNamespace(),
        ) as popen:
            _start_sandboxed_lean_server(
                BaseServer,
                config,
                Path("/trusted/repl"),
            )

        self.assertIsNone(popen.call_args.kwargs["preexec_fn"])
        self.assertTrue(popen.call_args.kwargs["start_new_session"])

    def test_persistent_backend_routes_repl_startup_through_sandbox_shim(self) -> None:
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
            with (
                patch.object(compiler, "validate_lean_interact_runtime", return_value="0.11.4"),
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
                shim = Path(config["lake_path"])
                self.assertNotEqual(shim, Path("lake"))
                self.assertTrue(shim.is_file())
                policy_path = shim.parent / "sandbox-policy.json"
                policy = json.loads(policy_path.read_text(encoding="utf-8"))
                self.assertIn(str(repl.resolve()), policy["read_paths"])
                self.assertIn(str(repl.resolve()), policy["execute_paths"])
                self.assertNotIn("/proc", policy["read_paths"])
                self.assertNotIn("/sys", policy["read_paths"])
                self.assertEqual(
                    policy["write_paths"],
                    [str((shim.parent / "work").resolve())],
                )
                writable = Path(policy["write_paths"][0])
                self.assertNotEqual(shim, writable)
                self.assertNotEqual(policy_path, writable)
                self.assertNotIn(writable, shim.parents)
                self.assertNotIn(writable, policy_path.parents)
            finally:
                scratch_owner.cleanup()


@unittest.skipUnless(
    sys.platform == "linux"
    and (MATHLIB_ROOT / "lean-toolchain").is_file(),
    "Linux or pinned Mathlib project unavailable",
)
class RealSandboxSecurityTests(unittest.IsolatedAsyncioTestCase):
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
    sys.platform == "linux"
    and (MATHLIB_ROOT / "lean-toolchain").is_file()
    and (PINNED_REPL_ROOT / ".last_synced_commit").is_file()
    and importlib.util.find_spec("lean_interact") is not None,
    "pinned local REPL or lean-interact unavailable",
)
class RealPersistentSandboxTests(unittest.IsolatedAsyncioTestCase):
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
            shim_path = scratch / "lake-sandbox"
            policy = json.loads(policy_path.read_text(encoding="utf-8"))
            self.assertGreaterEqual(
                policy["rlimits"]["cpu_seconds"],
                PERSISTENT_WORKER_CPU_LIMIT_S,
            )

            original_hashes = {
                path: hashlib.sha256(path.read_bytes()).hexdigest()
                for path in (policy_path, shim_path)
            }
            for index, path in enumerate((policy_path, shim_path)):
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
                "by exact True.intro",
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


@unittest.skipUnless(sys.platform == "linux", "POSIX process-group test")
class RealProcessGroupTests(unittest.IsolatedAsyncioTestCase):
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
