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

from .schema import (
    TrajectoryKey,
    TrajectoryRecord,
    TrajectoryValidationError,
    record_key,
    validate_trajectory_payload,
)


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

    def write_json_exclusive(self, relative_path: str | Path, payload: Any) -> Path:
        """Atomically publish JSON only when the target does not yet exist.

        The temporary file is fully written and synced before ``link`` makes
        the target visible.  Unlike ``write_json``, the link operation is an
        atomic no-replace commit: concurrent publishers cannot overwrite an
        already visible terminal marker.
        """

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
                # Hard-link creation is atomic and fails with FileExistsError
                # rather than replacing a competing publisher's target.
                os.link(temporary_path, target)
                temporary_path.unlink()
                temporary_path = None
                _fsync_directory(target.parent)
            except BaseException:
                if temporary_path is not None:
                    temporary_path.unlink(missing_ok=True)
                raise
        return target

    def write_bytes(self, relative_path: str | Path, payload: bytes) -> Path:
        """Atomically replace an artifact with exact bytes."""

        target = self._path(relative_path)
        with _file_lock(self._lock_path):
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary_path: Path | None = None
            try:
                with tempfile.NamedTemporaryFile(
                    mode="wb",
                    dir=target.parent,
                    prefix=f".{target.name}.",
                    suffix=".tmp",
                    delete=False,
                ) as handle:
                    temporary_path = Path(handle.name)
                    handle.write(payload)
                    handle.flush()
                    os.fsync(handle.fileno())
                os.replace(temporary_path, target)
                _fsync_directory(target.parent)
            except BaseException:
                if temporary_path is not None:
                    temporary_path.unlink(missing_ok=True)
                raise
        return target

    def read_bytes(self, relative_path: str | Path) -> bytes:
        target = self._path(relative_path)
        with _file_lock(self._lock_path):
            return target.read_bytes()

    def read_json(self, relative_path: str | Path) -> Any:
        target = self._path(relative_path)
        with _file_lock(self._lock_path):
            with target.open("r", encoding="utf-8") as handle:
                return json.load(handle)


class TrajectoryStore:
    """Locked append-only JSONL with resumable infrastructure-error replacement.

    A completed key is immutable.  An infrastructure-error record may be
    followed by another record for the same key; readers retain the latest
    such record.  This preserves every failed execution attempt while allowing
    a later resume to recover from transient service failures.
    """

    @staticmethod
    def _replacement_allowed(
        existing: Mapping[str, Any], payload: Mapping[str, Any]
    ) -> bool:
        return existing.get("status") == "infrastructure_error"

    def __init__(self, path: str | Path, config_hash: str) -> None:
        self.path = Path(path)
        self.config_hash = str(config_hash)
        if not self.config_hash:
            raise ValueError("config_hash must not be empty")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock_path = self.path.with_name(f"{self.path.name}.lock")
        self._records: dict[TrajectoryKey, dict[str, Any]] = {}
        self._offset = 0
        self._line_count = 0
        self._file_identity: tuple[int, int] | None = None
        with _file_lock(self._lock_path):
            self._sync_locked()

    def _parse_line(
        self, raw_line: bytes, line_number: int
    ) -> tuple[TrajectoryKey, dict[str, Any]]:
        if not raw_line.strip():
            raise ArtifactCorruptionError(
                f"blank trajectory record at line {line_number} in {self.path}"
            )
        try:
            decoded = json.loads(raw_line)
        except (json.JSONDecodeError, UnicodeDecodeError) as error:
            raise ArtifactCorruptionError(
                f"invalid trajectory JSON at line {line_number} in {self.path}: {error}"
            ) from error
        if not isinstance(decoded, dict):
            raise ArtifactCorruptionError(
                f"trajectory line {line_number} is not an object in {self.path}"
            )
        try:
            payload = validate_trajectory_payload(decoded)
        except TrajectoryValidationError as error:
            raise ArtifactCorruptionError(
                f"invalid trajectory schema at line {line_number} in {self.path}: {error}"
            ) from error
        found_hash = payload["config_hash"]
        if found_hash != self.config_hash:
            raise ConfigHashMismatchError(
                f"existing config hash {found_hash!r} does not match requested "
                f"config hash {self.config_hash!r} at line {line_number}"
            )
        return record_key(payload), payload

    def _sync_locked(self) -> None:
        if not self.path.exists():
            if self._file_identity is not None or self._offset or self._records:
                raise ArtifactCorruptionError(
                    f"trajectory file was truncated or removed: {self.path}"
                )
            return

        stat = self.path.stat()
        identity = (stat.st_dev, stat.st_ino)
        if self._file_identity is not None and identity != self._file_identity:
            raise ArtifactCorruptionError(
                f"trajectory file was replaced while open: {self.path}"
            )
        if stat.st_size < self._offset:
            raise ArtifactCorruptionError(
                f"trajectory file was truncated from {self._offset} to {stat.st_size} bytes: "
                f"{self.path}"
            )
        self._file_identity = identity
        if stat.st_size == self._offset:
            return

        with self.path.open("rb") as handle:
            handle.seek(self._offset)
            appended = handle.read(stat.st_size - self._offset)
        if len(appended) != stat.st_size - self._offset:
            raise ArtifactCorruptionError(
                f"trajectory file changed while reading appended bytes: {self.path}"
            )
        if not appended.endswith(b"\n"):
            raise ArtifactCorruptionError(
                f"trajectory file has a non-newline-terminated tail at byte {stat.st_size}: "
                f"{self.path}"
            )

        delta: dict[TrajectoryKey, dict[str, Any]] = {}
        line_count = self._line_count
        for raw_line in appended[:-1].split(b"\n"):
            line_count += 1
            key, payload = self._parse_line(raw_line, line_count)
            existing = delta.get(key)
            if existing is None:
                existing = self._records.get(key)
            if existing is not None and _canonical_json(existing) != _canonical_json(payload):
                if not self._replacement_allowed(existing, payload):
                    raise ArtifactCorruptionError(
                        f"conflicting duplicate trajectory key {key!r} at line {line_count}"
                    )
                delta[key] = payload
            elif existing is None:
                delta[key] = payload
        self._records.update(delta)
        self._line_count = line_count
        self._offset = stat.st_size

    def _refresh(self) -> None:
        with _file_lock(self._lock_path):
            self._sync_locked()

    def append(self, record: TrajectoryRecord | Mapping[str, Any]) -> bool:
        payload = _normalized_json(validate_trajectory_payload(record))
        found_hash = payload["config_hash"]
        if found_hash != self.config_hash:
            raise ConfigHashMismatchError(
                f"trajectory config hash {found_hash!r} does not match store config hash "
                f"{self.config_hash!r}"
            )
        key = record_key(payload)
        serialized = _canonical_json(payload)

        with _file_lock(self._lock_path):
            self._sync_locked()
            existing = self._records.get(key)
            if existing is not None:
                if _canonical_json(existing) == serialized:
                    return False
                if not self._replacement_allowed(existing, payload):
                    raise TrajectoryConflictError(
                        f"trajectory key {key!r} already exists with a different payload"
                    )

            file_was_missing = not self.path.exists()
            encoded = (serialized + "\n").encode("utf-8")
            with self.path.open("ab") as handle:
                if handle.tell() != self._offset:
                    raise ArtifactCorruptionError(
                        f"trajectory file changed before append: {self.path}"
                    )
                handle.write(encoded)
                handle.flush()
                os.fsync(handle.fileno())
                new_offset = handle.tell()
            if file_was_missing:
                _fsync_directory(self.path.parent)
            stat = self.path.stat()
            self._file_identity = (stat.st_dev, stat.st_ino)
            self._offset = new_offset
            self._line_count += 1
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
