"""Durable, content-addressed artifacts for resumable MiniF2F runs."""

from __future__ import annotations

import copy
import fcntl
import hashlib
import json
import os
import tempfile
import threading
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

from .schema import TrajectoryKey, TrajectoryRecord, record_key


class ArtifactCorruptionError(ValueError):
    """Raised when an existing append-only artifact cannot be trusted."""


class ConfigHashMismatchError(ValueError):
    """Raised when a trajectory file belongs to another frozen config."""


class TrajectoryConflictError(ValueError):
    """Raised when an existing trajectory key has a different payload."""


_LOCKS_GUARD = threading.Lock()
_THREAD_LOCKS: dict[str, threading.RLock] = {}


def _thread_lock(path: Path) -> threading.RLock:
    key = str(path.resolve())
    with _LOCKS_GUARD:
        return _THREAD_LOCKS.setdefault(key, threading.RLock())


@contextmanager
def _file_lock(path: Path) -> Iterator[None]:
    """Hold a same-process and advisory cross-process exclusive lock."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with _thread_lock(path):
        with path.open("a+b") as handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _jsonable(value: Any) -> Any:
    if is_dataclass(value) and not isinstance(value, type):
        return asdict(value)
    model_dump = getattr(value, "model_dump", None)
    if callable(model_dump):
        return model_dump(mode="json")
    to_dict = getattr(value, "to_dict", None)
    if callable(to_dict):
        return to_dict()
    return value


def _canonical_json(value: Any) -> str:
    return json.dumps(
        _jsonable(value),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _normalized_json(value: Any) -> Any:
    return json.loads(_canonical_json(value))


def canonical_json_hash(value: Any) -> str:
    """Return the SHA-256 of stable UTF-8 JSON for ``value``."""

    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _fsync_directory(directory: Path) -> None:
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    descriptor = os.open(directory, flags)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


class AtomicArtifactStore:
    """Atomically read and replace JSON artifacts below one root directory."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._resolved_root = self.root.resolve()
        self._lock_path = self.root / ".artifact-store.lock"

    def _path(self, relative_path: str | Path) -> Path:
        relative = Path(relative_path)
        candidate = relative if relative.is_absolute() else self.root / relative
        resolved = candidate.resolve()
        if not resolved.is_relative_to(self._resolved_root):
            raise ValueError(f"artifact path is outside store root: {relative_path}")
        return candidate

    def write_json(self, relative_path: str | Path, payload: Any) -> Path:
        target = self._path(relative_path)
        serialized = json.dumps(
            _jsonable(payload),
            ensure_ascii=False,
            sort_keys=True,
            indent=2,
            allow_nan=False,
        ) + "\n"
        with _file_lock(self._lock_path):
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary_path: Path | None = None
            try:
                with tempfile.NamedTemporaryFile(
                    mode="w",
                    encoding="utf-8",
                    dir=target.parent,
                    prefix=f".{target.name}.",
                    suffix=".tmp",
                    delete=False,
                ) as handle:
                    temporary_path = Path(handle.name)
                    handle.write(serialized)
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(temporary_path, target)
                _fsync_directory(target.parent)
            except BaseException:
                if temporary_path is not None:
                    temporary_path.unlink(missing_ok=True)
                raise
        return target

    def read_json(self, relative_path: str | Path) -> Any:
        target = self._path(relative_path)
        with _file_lock(self._lock_path):
            with target.open("r", encoding="utf-8") as handle:
                return json.load(handle)


class TrajectoryStore:
    """Locked append-only JSONL with exact-key idempotent resume semantics."""

    def __init__(self, path: str | Path, config_hash: str) -> None:
        self.path = Path(path)
        self.config_hash = str(config_hash)
        if not self.config_hash:
            raise ValueError("config_hash must not be empty")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock_path = self.path.with_name(f"{self.path.name}.lock")
        self._records: dict[TrajectoryKey, dict[str, Any]] = {}
        with _file_lock(self._lock_path):
            self._records = self._scan_locked()

    def _scan_locked(self) -> dict[TrajectoryKey, dict[str, Any]]:
        records: dict[TrajectoryKey, dict[str, Any]] = {}
        if not self.path.exists():
            return records
        with self.path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    raise ArtifactCorruptionError(
                        f"blank trajectory record at line {line_number} in {self.path}"
                    )
                try:
                    payload = json.loads(line)
                except json.JSONDecodeError as error:
                    raise ArtifactCorruptionError(
                        f"invalid trajectory JSON at line {line_number} in {self.path}: {error}"
                    ) from error
                if not isinstance(payload, dict):
                    raise ArtifactCorruptionError(
                        f"trajectory line {line_number} is not an object in {self.path}"
                    )
                found_hash = str(payload.get("config_hash", ""))
                if found_hash != self.config_hash:
                    raise ConfigHashMismatchError(
                        f"existing config hash {found_hash!r} does not match requested "
                        f"config hash {self.config_hash!r} at line {line_number}"
                    )
                try:
                    key = record_key(payload)
                except (KeyError, TypeError, ValueError) as error:
                    raise ArtifactCorruptionError(
                        f"invalid trajectory key at line {line_number} in {self.path}: {error}"
                    ) from error
                existing = records.get(key)
                if existing is not None and _canonical_json(existing) != _canonical_json(payload):
                    raise ArtifactCorruptionError(
                        f"conflicting duplicate trajectory key {key!r} at line {line_number}"
                    )
                records.setdefault(key, payload)
        return records

    def _refresh(self) -> None:
        with _file_lock(self._lock_path):
            self._records = self._scan_locked()

    def append(self, record: TrajectoryRecord | Mapping[str, Any]) -> bool:
        payload = _normalized_json(record)
        if not isinstance(payload, dict):
            raise TypeError("trajectory record must serialize to a JSON object")
        found_hash = str(payload.get("config_hash", ""))
        if found_hash != self.config_hash:
            raise ConfigHashMismatchError(
                f"trajectory config hash {found_hash!r} does not match store config hash "
                f"{self.config_hash!r}"
            )
        key = record_key(payload)
        serialized = _canonical_json(payload)

        with _file_lock(self._lock_path):
            self._records = self._scan_locked()
            existing = self._records.get(key)
            if existing is not None:
                if _canonical_json(existing) == serialized:
                    return False
                raise TrajectoryConflictError(
                    f"trajectory key {key!r} already exists with a different payload"
                )

            file_was_missing = not self.path.exists()
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(serialized + "\n")
                handle.flush()
                os.fsync(handle.fileno())
            if file_was_missing:
                _fsync_directory(self.path.parent)
            self._records[key] = payload
            return True

    def get(self, key: TrajectoryKey) -> dict[str, Any] | None:
        self._refresh()
        payload = self._records.get(key)
        return copy.deepcopy(payload) if payload is not None else None

    def has(self, key: TrajectoryKey) -> bool:
        self._refresh()
        return key in self._records

    @property
    def records(self) -> list[dict[str, Any]]:
        self._refresh()
        return copy.deepcopy(list(self._records.values()))

    def __len__(self) -> int:
        self._refresh()
        return len(self._records)
