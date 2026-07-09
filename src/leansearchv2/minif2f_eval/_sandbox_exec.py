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


def _apply_seccomp() -> None:
    seccomp = None
    for library in (
        "libseccomp.so.2",
        "/lib/x86_64-linux-gnu/libseccomp.so.2",
        "/usr/lib/x86_64-linux-gnu/libseccomp.so.2",
        "/lib/aarch64-linux-gnu/libseccomp.so.2",
        "/usr/lib/aarch64-linux-gnu/libseccomp.so.2",
    ):
        try:
            seccomp = ctypes.CDLL(library, use_errno=True)
            break
        except OSError:
            continue
    if seccomp is None:
        raise SandboxConfigurationError("libseccomp.so.2 is unavailable")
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
    seccomp.seccomp_load.argtypes = [ctypes.c_void_p]
    seccomp.seccomp_load.restype = ctypes.c_int
    seccomp.seccomp_release.argtypes = [ctypes.c_void_p]

    allow = 0x7FFF0000
    deny = 0x00050000 | errno.EPERM
    context = seccomp.seccomp_init(allow)
    if not context:
        raise SandboxConfigurationError("seccomp_init failed")
    try:
        network_syscalls = (
            "socket",
            "socketpair",
            "connect",
            "bind",
            "listen",
            "accept",
            "accept4",
            "sendto",
            "sendmsg",
            "sendmmsg",
            "recvfrom",
            "recvmsg",
            "recvmmsg",
            "shutdown",
            "getsockname",
            "getpeername",
        )
        dangerous_syscalls = (
            "mount",
            "umount2",
            "pivot_root",
            "chroot",
            "unshare",
            "setns",
            "ptrace",
            "process_vm_readv",
            "process_vm_writev",
            "open_by_handle_at",
            "name_to_handle_at",
            "bpf",
            "userfaultfd",
            "perf_event_open",
            "kexec_load",
            "init_module",
            "finit_module",
            "delete_module",
            "reboot",
            "swapon",
            "swapoff",
        )
        required = {"socket", "connect", "bind"}
        for name in network_syscalls + dangerous_syscalls:
            number = seccomp.seccomp_syscall_resolve_name(name.encode("ascii"))
            if number < 0:
                if name in required:
                    raise SandboxConfigurationError(
                        f"libseccomp cannot resolve required syscall {name}"
                    )
                continue
            result = seccomp.seccomp_rule_add(context, deny, number, 0)
            if result != 0:
                raise SandboxConfigurationError(
                    f"seccomp_rule_add failed for {name} ({result})"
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
    _set_rlimits(policy["rlimits"])
    _apply_seccomp()
    _apply_landlock(policy)
    os.chdir(policy["cwd"])
    os.execve(command[0], command, dict(policy["environment"]))
    return 127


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
