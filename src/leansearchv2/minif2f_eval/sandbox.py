"""Host-side policy construction for untrusted Lean compiler processes."""

from __future__ import annotations

import ctypes
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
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
LEAN_PROJECT_ENV_KEYS = (
    "LEAN_PATH",
    "LEAN_SRC_PATH",
    "LEAN_SYSROOT",
    "LD_LIBRARY_PATH",
)


class SandboxConfigurationError(RuntimeError):
    """Raised when mandatory OS sandbox enforcement cannot be configured."""


@dataclass(frozen=True)
class InstalledLeanToolchain:
    version: str
    root: Path
    lake: Path
    lean: Path


@dataclass(frozen=True)
class ProjectLeanEnvironment:
    """Canonical Lake-derived paths safe to copy into the child environment."""

    values: dict[str, str]
    read_paths: tuple[Path, ...]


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
                timeout=30,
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


def _is_within(path: Path, roots: tuple[Path, ...]) -> bool:
    return any(path == root or path.is_relative_to(root) for root in roots)


def _canonical_project_path(raw_path: str, roots: tuple[Path, ...], key: str) -> Path:
    path = Path(raw_path)
    if not path.is_absolute():
        raise SandboxConfigurationError(f"{key} contains a non-absolute path: {raw_path!r}")
    resolved = path.resolve(strict=False)
    if not _is_within(resolved, roots):
        raise SandboxConfigurationError(
            f"{key} escapes the trusted project/toolchain roots: {resolved}"
        )
    return resolved


def resolve_project_environment(
    project_dir: str | Path,
    toolchain: InstalledLeanToolchain,
) -> ProjectLeanEnvironment:
    """Ask exact trusted Lake for paths, then canonicalize every returned entry."""

    project = Path(project_dir).resolve()
    roots = (project, toolchain.root.resolve())
    with tempfile.TemporaryDirectory(prefix="leansearchv2-lake-env-") as temporary:
        completed = subprocess.run(
            [str(toolchain.lake), "env", "printenv", *LEAN_PROJECT_ENV_KEYS],
            cwd=project,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=30,
            env={
                "HOME": temporary,
                "TMPDIR": temporary,
                "PATH": os.pathsep.join((str(toolchain.root / "bin"), "/usr/bin", "/bin")),
                "LANG": "C.UTF-8",
                "LC_ALL": "C.UTF-8",
                "ELAN_TOOLCHAIN": EXPECTED_LEAN_TOOLCHAIN,
                "ELAN_NO_UPDATE_CHECK": "1",
                "GIT_CONFIG_NOSYSTEM": "1",
                "GIT_CONFIG_GLOBAL": os.devnull,
            },
            check=False,
        )
    lines = completed.stdout.rstrip("\n").split("\n") if completed.stdout else []
    if completed.returncode != 0 or len(lines) != len(LEAN_PROJECT_ENV_KEYS):
        detail = completed.stderr.strip() or f"exit code {completed.returncode}"
        raise SandboxConfigurationError(
            f"exact Lake could not derive the Lean project environment: {detail}"
        )

    values: dict[str, str] = {}
    read_paths: list[Path] = []
    for key, raw_value in zip(LEAN_PROJECT_ENV_KEYS, lines, strict=True):
        raw_paths = raw_value.split(os.pathsep)
        if not raw_value or any(not item for item in raw_paths):
            raise SandboxConfigurationError(f"exact Lake returned an empty {key} entry")
        canonical = [
            path
            for item in raw_paths
            if (path := _canonical_project_path(item, roots, key)).exists()
        ]
        if not canonical:
            raise SandboxConfigurationError(f"exact Lake returned no existing {key} paths")
        if key == "LEAN_SYSROOT" and canonical != [toolchain.root.resolve()]:
            raise SandboxConfigurationError(
                f"LEAN_SYSROOT must be the exact installed toolchain: {toolchain.root}"
            )
        values[key] = os.pathsep.join(str(path) for path in canonical)
        for path in canonical:
            if path not in read_paths:
                read_paths.append(path)
    return ProjectLeanEnvironment(values=values, read_paths=tuple(read_paths))


def _resolve_linked_libraries(
    executable: Path,
    project_environment: ProjectLeanEnvironment,
) -> list[Path]:
    ldd = Path("/usr/bin/ldd")
    if not ldd.is_file():
        raise SandboxConfigurationError("trusted /usr/bin/ldd is unavailable")
    completed = subprocess.run(
        [str(ldd), str(executable)],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=10,
        env={
            "PATH": "/usr/bin:/bin",
            "LANG": "C",
            "LC_ALL": "C",
            "LD_LIBRARY_PATH": project_environment.values["LD_LIBRARY_PATH"],
        },
        check=False,
    )
    if completed.returncode != 0 or "not found" in completed.stdout:
        detail = completed.stderr.strip() or completed.stdout.strip()
        raise SandboxConfigurationError(
            f"cannot resolve runtime libraries for {executable}: {detail}"
        )
    libraries: list[Path] = []
    for raw_line in completed.stdout.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("linux-vdso"):
            continue
        candidate = line.split("=>", 1)[1].strip().split()[0] if "=>" in line else line.split()[0]
        if not candidate.startswith("/"):
            continue
        path = Path(candidate).resolve(strict=True)
        if path not in libraries:
            libraries.append(path)
    if not libraries:
        raise SandboxConfigurationError(f"no runtime libraries resolved for {executable}")
    return libraries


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
    project_environment: ProjectLeanEnvironment,
) -> dict[str, str]:
    """Build a small environment from scratch; never copy the parent env."""

    home = writable_dir / "home"
    cache = writable_dir / "cache"
    config = writable_dir / "config"
    tmp = writable_dir / "tmp"
    for directory in (home, cache, config, tmp):
        directory.mkdir(parents=True, exist_ok=True)
    environment = {
        "PATH": str(toolchain.root / "bin"),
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
        "LEANSEARCH_SANDBOX_ACTIVE": "1",
    }
    environment.update(project_environment.values)
    return environment


def build_sandbox_policy(
    *,
    scratch_dir: Path,
    project_dir: Path,
    toolchain: InstalledLeanToolchain,
    timeout_s: float,
    memory_limit_mb: int | None = None,
    executable: Path | None = None,
    project_environment: ProjectLeanEnvironment | None = None,
    extra_read_paths: Iterable[Path] = (),
    writable_dir: Path | None = None,
    allow_regular_file_writes: bool = False,
) -> dict[str, Any]:
    """Construct one fail-closed Landlock/seccomp policy."""

    abi = landlock_abi()
    if abi < 3:
        raise SandboxConfigurationError(
            f"Landlock ABI >=3 is required for truncate control; found ABI {abi}"
        )
    scratch = scratch_dir.resolve()
    project = project_dir.resolve()
    trusted_executable = (executable or toolchain.lean).resolve()
    if not trusted_executable.is_file() or not os.access(trusted_executable, os.X_OK):
        raise SandboxConfigurationError(
            f"sandbox executable is unavailable or not executable: {trusted_executable}"
        )
    if type(allow_regular_file_writes) is not bool:
        raise SandboxConfigurationError("allow_regular_file_writes must be a bool")
    if memory_limit_mb is not None and (
        type(memory_limit_mb) is not int or memory_limit_mb < 1
    ):
        raise SandboxConfigurationError(
            "memory_limit_mb must be a positive integer or None"
        )
    writable = (writable_dir or (scratch / "work")).resolve()
    try:
        writable.relative_to(scratch)
    except ValueError as exc:
        raise SandboxConfigurationError(
            f"sandbox writable directory must be inside its scratch root: {writable}"
        ) from exc
    writable.mkdir(parents=True, exist_ok=True)
    resolved_environment = project_environment or resolve_project_environment(
        project, toolchain
    )
    extras = [Path(path).resolve(strict=True) for path in extra_read_paths]
    environment = clean_sandbox_environment(writable, toolchain, resolved_environment)
    system_read_paths = _existing_real_paths(
        Path(path)
        for path in (
            "/etc/ld.so.cache",
            "/dev/null",
            "/dev/urandom",
            "/dev/random",
        )
    )
    linked_libraries = _resolve_linked_libraries(
        trusted_executable, resolved_environment
    )
    dynamic_loaders = [
        path for path in linked_libraries if path.name.startswith("ld-linux-")
    ]
    if len(dynamic_loaders) != 1:
        raise SandboxConfigurationError(
            f"expected one exact dynamic loader for {trusted_executable}, found {dynamic_loaders}"
        )
    read_paths = _existing_real_paths(
        [Path(path) for path in system_read_paths]
        + list(resolved_environment.read_paths)
        + linked_libraries
        + [trusted_executable, scratch]
        + extras
    )
    process_limit = _sandbox_process_limit()
    return {
        "schema_version": 1,
        "landlock_abi": abi,
        "read_paths": read_paths,
        "execute_paths": [str(trusted_executable), str(dynamic_loaders[0])],
        # Policy and source controls live in the read-only scratch root. Only
        # this child subtree is mutable after Landlock is active.
        "write_paths": [str(writable)] if allow_regular_file_writes else [],
        # This character-device sink stores no data; regular filesystem writes
        # remain confined to write_paths (the isolated work directory).
        "read_write_device_paths": _existing_real_paths([Path("/dev/null")]),
        "cwd": str(writable),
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
            "memory_bytes": (memory_limit_mb if memory_limit_mb is not None else 8192)
            * 1024
            * 1024,
        },
        "allowed_executable": str(trusted_executable),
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
