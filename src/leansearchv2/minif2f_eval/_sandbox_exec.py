#!/usr/bin/env python3
"""Trusted child entry point that applies OS policy before executing Lean."""

from __future__ import annotations

import ctypes
import errno
import json
import os
import resource
import sys
from pathlib import Path
from typing import Any


CONFIGURATION_PREFIX = "LEANSEARCH_SANDBOX_CONFIGURATION_ERROR:"
INFRASTRUCTURE_PREFIX = "LEANSEARCH_SANDBOX_INFRASTRUCTURE_ERROR:"

_LANDLOCK_CREATE_RULESET_VERSION = 1
_LANDLOCK_RULE_PATH_BENEATH = 1
_PR_SET_NO_NEW_PRIVS = 38
_SCMP_ACT_ALLOW = 0x7FFF0000
_SCMP_ACT_ERRNO_BASE = 0x00050000
_SCMP_CMP_EQ = 4
_SCMP_CMP_MASKED_EQ = 7
_CLONE_THREAD = 0x00010000

_FS_EXECUTE = 1 << 0
_FS_WRITE_FILE = 1 << 1
_FS_READ_FILE = 1 << 2
_FS_READ_DIR = 1 << 3
_FS_REMOVE_DIR = 1 << 4
_FS_REMOVE_FILE = 1 << 5
_FS_MAKE_CHAR = 1 << 6
_FS_MAKE_DIR = 1 << 7
_FS_MAKE_REG = 1 << 8
_FS_MAKE_SOCK = 1 << 9
_FS_MAKE_FIFO = 1 << 10
_FS_MAKE_BLOCK = 1 << 11
_FS_MAKE_SYM = 1 << 12
_FS_REFER = 1 << 13
_FS_TRUNCATE = 1 << 14

_READ_ACCESS = _FS_READ_FILE | _FS_READ_DIR
_WRITE_ACCESS = (
    _FS_WRITE_FILE
    | _FS_REMOVE_DIR
    | _FS_REMOVE_FILE
    | _FS_MAKE_CHAR
    | _FS_MAKE_DIR
    | _FS_MAKE_REG
    | _FS_MAKE_SOCK
    | _FS_MAKE_FIFO
    | _FS_MAKE_BLOCK
    | _FS_MAKE_SYM
    | _FS_REFER
    | _FS_TRUNCATE
)


class SandboxConfigurationError(RuntimeError):
    pass


class _RulesetAttr(ctypes.Structure):
    _fields_ = [("handled_access_fs", ctypes.c_uint64)]


class _PathBeneathAttr(ctypes.Structure):
    _fields_ = [
        ("allowed_access", ctypes.c_uint64),
        ("parent_fd", ctypes.c_int),
    ]


class _ScmpArgCmp(ctypes.Structure):
    _fields_ = [
        ("arg", ctypes.c_uint),
        ("op", ctypes.c_int),
        ("datum_a", ctypes.c_uint64),
        ("datum_b", ctypes.c_uint64),
    ]


_ALLOWED_SYSCALLS = frozenset(
    {
        "access",
        "arch_prctl",
        "brk",
        "clock_getres",
        "clock_gettime",
        "clock_nanosleep",
        "close",
        "dup",
        "dup2",
        "dup3",
        "epoll_create",
        "epoll_create1",
        "epoll_ctl",
        "epoll_pwait",
        "epoll_pwait2",
        "epoll_wait",
        "eventfd",
        "eventfd2",
        "exit",
        "exit_group",
        "faccessat",
        "faccessat2",
        "fcntl",
        "fdatasync",
        "flock",
        "fstat",
        "fstatfs",
        "fsync",
        "ftruncate",
        "futex",
        "getcpu",
        "getcwd",
        "getdents",
        "getdents64",
        "getegid",
        "geteuid",
        "getgid",
        "getpid",
        "getrandom",
        "getresgid",
        "getresuid",
        "getrlimit",
        "gettid",
        "gettimeofday",
        "getuid",
        "ioctl",
        "lseek",
        "lstat",
        "madvise",
        "membarrier",
        "mkdir",
        "mkdirat",
        "mmap",
        "mprotect",
        "mremap",
        "munmap",
        "nanosleep",
        "newfstatat",
        "open",
        "openat",
        "pipe",
        "pipe2",
        "poll",
        "ppoll",
        "pread64",
        "pselect6",
        "pwrite64",
        "read",
        "readahead",
        "readlink",
        "readlinkat",
        "readv",
        "rename",
        "renameat",
        "renameat2",
        "restart_syscall",
        "rmdir",
        "rseq",
        "rt_sigaction",
        "rt_sigprocmask",
        "rt_sigreturn",
        "sched_getaffinity",
        "sched_yield",
        "select",
        "set_robust_list",
        "set_tid_address",
        "sigaltstack",
        "stat",
        "statfs",
        "statx",
        "sysinfo",
        "time",
        "truncate",
        "umask",
        "uname",
        "unlink",
        "unlinkat",
        "write",
        "writev",
    }
)

_ERRNO_OVERRIDES = {
    "clone3": errno.ENOSYS,
    "io_uring_setup": errno.ENOSYS,
}


def seccomp_contract() -> dict[str, Any]:
    """Return the auditable policy contract used by the child wrapper."""

    return {
        "default_action": "errno",
        "allowed_syscalls": _ALLOWED_SYSCALLS,
        "clone_thread_only": True,
        "execve_path_pointer_only": True,
        "errno_overrides": {
            name: errno.errorcode[number] for name, number in _ERRNO_OVERRIDES.items()
        },
    }


def _syscall_numbers() -> tuple[int, int, int]:
    if os.uname().machine not in {"x86_64", "aarch64"}:
        raise SandboxConfigurationError("unsupported architecture for Landlock syscalls")
    return 444, 445, 446


def _landlock_abi(libc: ctypes.CDLL) -> int:
    create_ruleset, _, _ = _syscall_numbers()
    result = libc.syscall(
        create_ruleset,
        ctypes.c_void_p(),
        ctypes.c_size_t(0),
        ctypes.c_uint(_LANDLOCK_CREATE_RULESET_VERSION),
    )
    if result < 1:
        raise SandboxConfigurationError(
            f"Landlock unavailable (errno {ctypes.get_errno()})"
        )
    return int(result)


def _apply_landlock(policy: dict[str, Any]) -> None:
    libc = ctypes.CDLL(None, use_errno=True)
    create_ruleset, add_rule, restrict_self = _syscall_numbers()
    abi = _landlock_abi(libc)
    if abi < 3 or abi < int(policy.get("landlock_abi", 3)):
        raise SandboxConfigurationError(f"insufficient Landlock ABI {abi}")

    handled = _READ_ACCESS | _FS_EXECUTE | _WRITE_ACCESS
    ruleset_attr = _RulesetAttr(handled_access_fs=handled)
    ruleset_fd = libc.syscall(
        create_ruleset,
        ctypes.byref(ruleset_attr),
        ctypes.sizeof(ruleset_attr),
        ctypes.c_uint(0),
    )
    if ruleset_fd < 0:
        raise SandboxConfigurationError(
            f"landlock_create_ruleset failed (errno {ctypes.get_errno()})"
        )
    try:
        masks: dict[str, int] = {}

        def read_mask(path: str) -> int:
            return _READ_ACCESS if os.path.isdir(path) else _FS_READ_FILE

        for path in policy["read_paths"]:
            masks[path] = masks.get(path, 0) | read_mask(path)
        for path in policy["execute_paths"]:
            masks[path] = masks.get(path, 0) | read_mask(path) | _FS_EXECUTE
        for path in policy["write_paths"]:
            writable = _WRITE_ACCESS if os.path.isdir(path) else (_FS_WRITE_FILE | _FS_TRUNCATE)
            masks[path] = masks.get(path, 0) | read_mask(path) | writable
        for path in policy.get("read_write_device_paths", []):
            masks[path] = masks.get(path, 0) | _FS_READ_FILE | _FS_WRITE_FILE

        for path, mask in masks.items():
            try:
                parent_fd = os.open(
                    path,
                    os.O_PATH | os.O_CLOEXEC,
                )
            except OSError as exc:
                raise SandboxConfigurationError(
                    f"cannot open Landlock allowlist path {path!r}: {exc}"
                ) from exc
            try:
                rule_attr = _PathBeneathAttr(
                    allowed_access=mask,
                    parent_fd=parent_fd,
                )
                result = libc.syscall(
                    add_rule,
                    ruleset_fd,
                    _LANDLOCK_RULE_PATH_BENEATH,
                    ctypes.byref(rule_attr),
                    ctypes.c_uint(0),
                )
                if result != 0:
                    raise SandboxConfigurationError(
                        f"landlock_add_rule failed for {path!r} (errno {ctypes.get_errno()})"
                    )
            finally:
                os.close(parent_fd)

        if libc.prctl(_PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0:
            raise SandboxConfigurationError(
                f"PR_SET_NO_NEW_PRIVS failed (errno {ctypes.get_errno()})"
            )
        if libc.syscall(restrict_self, ruleset_fd, ctypes.c_uint(0)) != 0:
            raise SandboxConfigurationError(
                f"landlock_restrict_self failed (errno {ctypes.get_errno()})"
            )
    finally:
        os.close(ruleset_fd)


def _load_seccomp() -> ctypes.CDLL:
    for library in (
        "/lib/x86_64-linux-gnu/libseccomp.so.2",
        "/usr/lib/x86_64-linux-gnu/libseccomp.so.2",
        "/lib/aarch64-linux-gnu/libseccomp.so.2",
        "/usr/lib/aarch64-linux-gnu/libseccomp.so.2",
    ):
        try:
            return ctypes.CDLL(library, use_errno=True)
        except OSError:
            continue
    raise SandboxConfigurationError("libseccomp.so.2 is unavailable")


def _apply_seccomp(
    seccomp: Any | None = None,
    *,
    execve_path_address: int,
) -> None:
    seccomp = seccomp or _load_seccomp()
    seccomp.seccomp_init.argtypes = [ctypes.c_uint32]
    seccomp.seccomp_init.restype = ctypes.c_void_p
    seccomp.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    seccomp.seccomp_syscall_resolve_name.restype = ctypes.c_int
    seccomp.seccomp_rule_add.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_int,
        ctypes.c_uint,
    ]
    seccomp.seccomp_rule_add.restype = ctypes.c_int
    seccomp.seccomp_rule_add_array.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_int,
        ctypes.c_uint,
        ctypes.POINTER(_ScmpArgCmp),
    ]
    seccomp.seccomp_rule_add_array.restype = ctypes.c_int
    seccomp.seccomp_load.argtypes = [ctypes.c_void_p]
    seccomp.seccomp_load.restype = ctypes.c_int
    seccomp.seccomp_release.argtypes = [ctypes.c_void_p]

    default_action = _SCMP_ACT_ERRNO_BASE | errno.EPERM
    context = seccomp.seccomp_init(default_action)
    if not context:
        raise SandboxConfigurationError("seccomp_init failed")
    try:
        for name in sorted(_ALLOWED_SYSCALLS):
            number = seccomp.seccomp_syscall_resolve_name(name.encode("ascii"))
            if number < 0:
                continue
            result = seccomp.seccomp_rule_add(context, _SCMP_ACT_ALLOW, number, 0)
            if result not in (0, -errno.EEXIST):
                raise SandboxConfigurationError(
                    f"seccomp_rule_add failed for {name} ({result})"
                )

        for name, error_number in _ERRNO_OVERRIDES.items():
            number = seccomp.seccomp_syscall_resolve_name(name.encode("ascii"))
            if number < 0:
                continue
            action = _SCMP_ACT_ERRNO_BASE | error_number
            result = seccomp.seccomp_rule_add(context, action, number, 0)
            if result not in (0, -errno.EEXIST):
                raise SandboxConfigurationError(
                    f"seccomp errno override failed for {name} ({result})"
                )

        clone_number = seccomp.seccomp_syscall_resolve_name(b"clone")
        if clone_number < 0:
            raise SandboxConfigurationError("libseccomp cannot resolve clone")
        clone_comparison = _ScmpArgCmp(
            arg=0,
            op=_SCMP_CMP_MASKED_EQ,
            datum_a=_CLONE_THREAD,
            datum_b=_CLONE_THREAD,
        )
        result = seccomp.seccomp_rule_add_array(
            context,
            _SCMP_ACT_ALLOW,
            clone_number,
            1,
            ctypes.pointer(clone_comparison),
        )
        if result != 0:
            raise SandboxConfigurationError(
                f"seccomp clone thread rule failed ({result})"
            )

        prlimit_number = seccomp.seccomp_syscall_resolve_name(b"prlimit64")
        if prlimit_number >= 0:
            self_comparison = _ScmpArgCmp(
                arg=0,
                op=_SCMP_CMP_EQ,
                datum_a=0,
                datum_b=0,
            )
            result = seccomp.seccomp_rule_add_array(
                context,
                _SCMP_ACT_ALLOW,
                prlimit_number,
                1,
                ctypes.pointer(self_comparison),
            )
            if result != 0:
                raise SandboxConfigurationError(
                    f"seccomp self-prlimit rule failed ({result})"
                )

        execve_number = seccomp.seccomp_syscall_resolve_name(b"execve")
        if execve_number < 0:
            raise SandboxConfigurationError("libseccomp cannot resolve execve")
        path_comparison = _ScmpArgCmp(
            arg=0,
            op=_SCMP_CMP_EQ,
            datum_a=execve_path_address,
            datum_b=0,
        )
        result = seccomp.seccomp_rule_add_array(
            context,
            _SCMP_ACT_ALLOW,
            execve_number,
            1,
            ctypes.pointer(path_comparison),
        )
        if result != 0:
            raise SandboxConfigurationError(
                f"seccomp one-shot execve rule failed ({result})"
            )
        result = seccomp.seccomp_load(context)
        if result != 0:
            raise SandboxConfigurationError(f"seccomp_load failed ({result})")
    finally:
        seccomp.seccomp_release(context)


def _set_rlimits(values: dict[str, int]) -> None:
    limits = (
        (resource.RLIMIT_CORE, values["core_bytes"], values["core_bytes"]),
        (resource.RLIMIT_FSIZE, values["file_bytes"], values["file_bytes"]),
        (resource.RLIMIT_NOFILE, values["open_files"], values["open_files"]),
        (resource.RLIMIT_NPROC, values["processes"], values["processes"]),
        (resource.RLIMIT_CPU, values["cpu_seconds"], values["cpu_seconds"] + 1),
        (resource.RLIMIT_AS, values["memory_bytes"], values["memory_bytes"]),
    )
    for resource_id, soft, hard in limits:
        current_soft, current_hard = resource.getrlimit(resource_id)
        if current_hard != resource.RLIM_INFINITY:
            hard = min(hard, current_hard)
        soft = min(soft, hard)
        resource.setrlimit(resource_id, (soft, hard))


def _main(argv: list[str]) -> int:
    if len(argv) < 4 or argv[2] != "--":
        raise SandboxConfigurationError("usage: _sandbox_exec.py POLICY -- COMMAND [ARGS...]")
    policy_path = Path(argv[1]).resolve()
    policy = json.loads(policy_path.read_text(encoding="utf-8"))
    command = [str(Path(argv[3]).resolve()), *argv[4:]]
    allowed = str(Path(policy["allowed_executable"]).resolve())
    if command[0] != allowed:
        raise SandboxConfigurationError(
            f"executable {command[0]!r} is not the allowed executable {allowed!r}"
        )
    child_environment = dict(policy["environment"])
    path_buffer = ctypes.create_string_buffer(os.fsencode(command[0]))
    argument_buffers = [ctypes.create_string_buffer(os.fsencode(item)) for item in command]
    environment_buffers = [
        ctypes.create_string_buffer(os.fsencode(f"{key}={value}"))
        for key, value in child_environment.items()
    ]
    argument_array = (ctypes.c_char_p * (len(argument_buffers) + 1))()
    environment_array = (ctypes.c_char_p * (len(environment_buffers) + 1))()
    for index, buffer in enumerate(argument_buffers):
        argument_array[index] = ctypes.cast(buffer, ctypes.c_char_p)
    for index, buffer in enumerate(environment_buffers):
        environment_array[index] = ctypes.cast(buffer, ctypes.c_char_p)

    seccomp = _load_seccomp()
    libc = ctypes.CDLL(None, use_errno=True)
    libc.execve.argtypes = [
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_char_p),
        ctypes.POINTER(ctypes.c_char_p),
    ]
    libc.execve.restype = ctypes.c_int
    os.chdir(policy["cwd"])
    _set_rlimits(policy["rlimits"])
    _apply_landlock(policy)
    _apply_seccomp(
        seccomp,
        execve_path_address=ctypes.addressof(path_buffer),
    )
    libc.execve(
        ctypes.cast(path_buffer, ctypes.c_char_p),
        argument_array,
        environment_array,
    )
    error_number = ctypes.get_errno()
    raise OSError(error_number, os.strerror(error_number), command[0])


if __name__ == "__main__":
    try:
        raise SystemExit(_main(sys.argv))
    except SandboxConfigurationError as exc:
        print(f"{CONFIGURATION_PREFIX} {exc}", file=sys.stderr, flush=True)
        raise SystemExit(125)
    except Exception as exc:
        print(
            f"{INFRASTRUCTURE_PREFIX} {type(exc).__name__}: {exc}",
            file=sys.stderr,
            flush=True,
        )
        raise SystemExit(126)
