"""Host-side policy construction for untrusted Lean compiler processes."""

from __future__ import annotations

import ctypes
import json
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


EXPECTED_LEAN_VERSION = "v4.28.0-rc1"
EXPECTED_LEAN_TOOLCHAIN = f"leanprover/lean4:{EXPECTED_LEAN_VERSION}"
_ELAN_TOOLCHAIN_DIR = "leanprover--lean4---v4.28.0-rc1"
SANDBOX_CONFIGURATION_PREFIX = "LEANSEARCH_SANDBOX_CONFIGURATION_ERROR:"
SANDBOX_INFRASTRUCTURE_PREFIX = "LEANSEARCH_SANDBOX_INFRASTRUCTURE_ERROR:"
SANDBOX_PROCESS_HEADROOM = 128
SANDBOX_PROCESS_LIMIT_CAP = 3072


class SandboxConfigurationError(RuntimeError):
    """Raised when mandatory OS sandbox enforcement cannot be configured."""


@dataclass(frozen=True)
class InstalledLeanToolchain:
    version: str
    root: Path
    lake: Path
    lean: Path


def landlock_abi() -> int:
    """Return the kernel Landlock ABI, failing closed when unavailable."""

    if sys.platform != "linux" or os.uname().machine not in {"x86_64", "aarch64"}:
        raise SandboxConfigurationError("Landlock sandboxing requires Linux x86_64/aarch64")
    libc = ctypes.CDLL(None, use_errno=True)
    result = libc.syscall(
        444,
        ctypes.c_void_p(),
        ctypes.c_size_t(0),
        ctypes.c_uint(1),
    )
    if result < 1:
        error_number = ctypes.get_errno()
        raise SandboxConfigurationError(
            f"Landlock ABI query failed with errno {error_number}"
        )
    return int(result)


def sandbox_exec_path() -> Path:
    path = Path(__file__).with_name("_sandbox_exec.py").resolve()
    if not path.is_file():
        raise SandboxConfigurationError(f"sandbox child wrapper is missing: {path}")
    return path


def _toolchain_root_from_lake(path: Path) -> Path | None:
    resolved = path.resolve()
    if resolved.name != "lake" or resolved.parent.name != "bin":
        return None
    return resolved.parent.parent


def _expected_elan_roots() -> list[Path]:
    roots: list[Path] = []
    elan_home = os.environ.get("ELAN_HOME")
    if elan_home:
        roots.append(Path(elan_home).expanduser())
    roots.append(Path.home() / ".elan")
    return list(dict.fromkeys(root.resolve() for root in roots))


def resolve_installed_toolchain(
    project_dir: str | Path,
    lake_path: str | Path = "lake",
) -> InstalledLeanToolchain:
    """Resolve the exact installed toolchain without invoking an Elan proxy."""

    project = Path(project_dir).resolve()
    toolchain_file = project / "lean-toolchain"
    if not toolchain_file.is_file():
        raise SandboxConfigurationError(
            f"Mathlib project is missing lean-toolchain: {project}"
        )
    declared = toolchain_file.read_text(encoding="utf-8").strip()
    if declared != EXPECTED_LEAN_TOOLCHAIN:
        raise SandboxConfigurationError(
            f"Mathlib project declares {declared!r}; expected {EXPECTED_LEAN_TOOLCHAIN!r}"
        )

    candidates: list[Path] = []
    configured = Path(lake_path).expanduser()
    configured_path = configured if configured.is_absolute() else None
    if configured_path is None and str(lake_path) != "lake":
        found = shutil.which(str(lake_path))
        configured_path = Path(found) if found else None
    if configured_path is not None:
        root = _toolchain_root_from_lake(configured_path)
        if root is not None:
            candidates.append(root)
    for elan_root in _expected_elan_roots():
        candidates.append(elan_root / "toolchains" / _ELAN_TOOLCHAIN_DIR)

    for root in dict.fromkeys(path.resolve() for path in candidates):
        lake = root / "bin" / "lake"
        lean = root / "bin" / "lean"
        if not (lake.is_file() and os.access(lake, os.X_OK)):
            continue
        if not (lean.is_file() and os.access(lean, os.X_OK)):
            continue
        try:
            completed = subprocess.run(
                [str(lean), "--version"],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=10,
                env={
                    "HOME": str(project),
                    "PATH": str(root / "bin"),
                    "LANG": "C.UTF-8",
                    "LC_ALL": "C.UTF-8",
                    "ELAN_NO_UPDATE_CHECK": "1",
                },
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            continue
        match = re.search(r"Lean \(version ([^,]+),", completed.stdout)
        reported_version = f"v{match.group(1)}" if match else ""
        if completed.returncode == 0 and reported_version == EXPECTED_LEAN_VERSION:
            return InstalledLeanToolchain(
                version=EXPECTED_LEAN_VERSION,
                root=root,
                lake=lake,
                lean=lean,
            )
    raise SandboxConfigurationError(
        f"exact Lean {EXPECTED_LEAN_VERSION} toolchain is not installed; "
        "automatic Elan downloads are disabled"
    )


def _existing_real_paths(paths: Iterable[Path]) -> list[str]:
    result: list[str] = []
    for path in paths:
        if path.exists():
            normalized = str(path.resolve())
            if normalized not in result:
                result.append(normalized)
    return result


def _same_uid_task_count() -> int:
    """Count ambient processes and threads subject to Linux RLIMIT_NPROC."""

    uid = os.getuid()
    count = 0
    try:
        processes = Path("/proc").iterdir()
    except OSError as exc:
        raise SandboxConfigurationError(
            f"cannot enumerate same-UID tasks for RLIMIT_NPROC: {exc}"
        ) from exc
    for process in processes:
        if not process.name.isdigit():
            continue
        try:
            if process.stat().st_uid != uid:
                continue
            count += sum(1 for task in (process / "task").iterdir() if task.name.isdigit())
        except (FileNotFoundError, ProcessLookupError):
            continue
        except (OSError, PermissionError) as exc:
            raise SandboxConfigurationError(
                f"cannot enumerate same-UID tasks for RLIMIT_NPROC: {exc}"
            ) from exc
    if count < 1:
        raise SandboxConfigurationError("same-UID task count is unexpectedly empty")
    return count


def _sandbox_process_limit() -> int:
    ambient = _same_uid_task_count()
    requested = ambient + SANDBOX_PROCESS_HEADROOM
    if requested > SANDBOX_PROCESS_LIMIT_CAP:
        raise SandboxConfigurationError(
            f"same-UID task count {ambient} leaves no safe process headroom below "
            f"the sandbox cap {SANDBOX_PROCESS_LIMIT_CAP}"
        )
    return requested


def clean_sandbox_environment(
    writable_dir: Path,
    toolchain: InstalledLeanToolchain,
) -> dict[str, str]:
    """Build a small environment from scratch; never copy the parent env."""

    home = writable_dir / "home"
    cache = writable_dir / "cache"
    config = writable_dir / "config"
    tmp = writable_dir / "tmp"
    for directory in (home, cache, config, tmp):
        directory.mkdir(parents=True, exist_ok=True)
    git_config = config / "gitconfig"
    git_config.write_text("", encoding="utf-8")
    return {
        # Lake queries existing dependency Git metadata even for `lake env`.
        # Landlock grants execute only to the exact git binary, so adding the
        # system bin directory to PATH does not make other programs runnable.
        "PATH": os.pathsep.join((str(toolchain.root / "bin"), "/usr/bin", "/bin")),
        "HOME": str(home),
        "TMPDIR": str(tmp),
        "XDG_CACHE_HOME": str(cache),
        "XDG_CONFIG_HOME": str(config),
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "TZ": "UTC",
        "ELAN_TOOLCHAIN": EXPECTED_LEAN_TOOLCHAIN,
        "ELAN_HOME": str(writable_dir / "elan-disabled"),
        "ELAN_NO_UPDATE_CHECK": "1",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": str(git_config),
        "LEANSEARCH_SANDBOX_ACTIVE": "1",
    }


def build_sandbox_policy(
    *,
    scratch_dir: Path,
    project_dir: Path,
    toolchain: InstalledLeanToolchain,
    timeout_s: float,
    memory_limit_mb: int | None = None,
    extra_read_execute_paths: Iterable[Path] = (),
    writable_dir: Path | None = None,
) -> dict[str, Any]:
    """Construct one fail-closed Landlock/seccomp policy."""

    abi = landlock_abi()
    if abi < 3:
        raise SandboxConfigurationError(
            f"Landlock ABI >=3 is required for truncate control; found ABI {abi}"
        )
    scratch = scratch_dir.resolve()
    project = project_dir.resolve()
    writable = (writable_dir or (scratch / "work")).resolve()
    try:
        writable.relative_to(scratch)
    except ValueError as exc:
        raise SandboxConfigurationError(
            f"sandbox writable directory must be inside its scratch root: {writable}"
        ) from exc
    writable.mkdir(parents=True, exist_ok=True)
    extras = [Path(path).resolve() for path in extra_read_execute_paths]
    environment = clean_sandbox_environment(writable, toolchain)
    system_read_paths = _existing_real_paths(
        Path(path)
        for path in (
            "/usr",
            "/lib",
            "/lib64",
            "/etc/ld.so.cache",
            "/etc/localtime",
            "/etc/nsswitch.conf",
            "/etc/hosts",
            "/dev/null",
            "/dev/urandom",
            "/dev/random",
        )
    )
    read_paths = _existing_real_paths(
        [Path(path) for path in system_read_paths]
        + [toolchain.root, project, scratch]
        + extras
    )
    runtime_executables = [
        Path("/lib64/ld-linux-x86-64.so.2"),
        Path("/lib/ld-linux-aarch64.so.1"),
    ]
    git_path = shutil.which("git")
    if git_path:
        runtime_executables.append(Path(git_path))
    execute_paths = _existing_real_paths(
        [toolchain.root] + extras + runtime_executables
    )
    process_limit = _sandbox_process_limit()
    return {
        "schema_version": 1,
        "landlock_abi": abi,
        "read_paths": read_paths,
        "execute_paths": execute_paths,
        # Policy and launch shims live in the read-only scratch root. Only
        # this child subtree is mutable after Landlock is active.
        "write_paths": [str(writable)],
        # Git opens /dev/null O_RDWR while Lake checks dependency metadata.
        # This character-device sink stores no data; regular filesystem writes
        # remain confined to write_paths (the isolated scratch directory).
        "read_write_device_paths": _existing_real_paths([Path("/dev/null")]),
        "cwd": str(project),
        "environment": environment,
        "rlimits": {
            "core_bytes": 0,
            "file_bytes": 256 * 1024 * 1024,
            "open_files": 256,
            # RLIMIT_NPROC is per real UID and counts threads. Derive the
            # ceiling immediately before launch so the untrusted process gets
            # bounded headroom above trusted ambient activity, not thousands
            # of extra processes merely because this is a shared account.
            "processes": process_limit,
            "cpu_seconds": max(2, int(timeout_s) + 2),
            "memory_bytes": (memory_limit_mb or 8192) * 1024 * 1024,
        },
        "allowed_executable": str(toolchain.lake.resolve()),
        "network": "deny",
    }


def write_sandbox_policy(path: Path, policy: dict[str, Any]) -> None:
    path.write_text(
        json.dumps(policy, ensure_ascii=False, sort_keys=True, separators=(",", ":")),
        encoding="utf-8",
    )
    path.chmod(0o600)


def sandbox_command(
    policy_path: Path,
    executable: Path,
    args: Iterable[str],
) -> list[str]:
    return [
        sys.executable,
        str(sandbox_exec_path()),
        str(policy_path),
        "--",
        str(executable.resolve()),
        *list(args),
    ]


def write_sandboxed_lake_shim(
    path: Path,
    *,
    policy_path: Path,
    lake_path: Path,
) -> None:
    """Write a trusted executable shim for lean-interact's lake_path slot."""

    argv_prefix = [
        sys.executable,
        str(sandbox_exec_path()),
        str(policy_path),
        "--",
        str(lake_path.resolve()),
    ]
    path.write_text(
        "#!" + sys.executable + "\n"
        "import os, sys\n"
        f"prefix = {argv_prefix!r}\n"
        "os.execv(prefix[0], prefix + sys.argv[1:])\n",
        encoding="utf-8",
    )
    path.chmod(0o700)
