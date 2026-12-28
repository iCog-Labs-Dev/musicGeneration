"""Bounded private snapshots, bound to retained file identity and captured bytes.

Sources are on trusted local filesystems. Parent aliases (e.g. macOS /var) are
canonicalized at planning; leaf links/reparse points are never followed. Missing
native no-follow/nonblocking primitives fail closed, not to a path-based read.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import stat

MAX_INPUT_BYTES = 32 * 1024**2
MAX_SOUNDFONT_BYTES = 2 * 1024**3
PACKAGE_NAMES = ('score.mid', 'score.json', 'structure.json', 'tuning.json', 'manifest.json', 'beatstates.jsonl')
CHUNK_BYTES = 1024 * 1024


@dataclass(frozen=True)
class FileStamp:
    device: int
    inode: int
    size: int
    mtime_ns: int
    ctime_ns: int

    @classmethod
    def inspect(cls, info: os.stat_result, limit: int) -> FileStamp:
        if not stat.S_ISREG(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400:
            raise ValueError('input changed or is not a regular file')
        if info.st_size > limit:
            raise ValueError('input changed or byte budget exceeded')
        return cls(info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)


@dataclass(frozen=True)
class PlannedInput:
    source: Path
    stamp: FileStamp | None
    limit: int

    def verify(self) -> None:
        try:
            info = self.source.lstat()
        except FileNotFoundError:
            if self.stamp is None:
                return
            raise ValueError('input changed since planning; retry') from None
        if self.stamp != FileStamp.inspect(info, self.limit):
            raise ValueError('input changed since planning; retry')


InputPlan = tuple[PlannedInput, ...]


def _paths(source: Path, package: bool) -> tuple[Path, ...]:
    paths = tuple(source / name for name in PACKAGE_NAMES) if package else (source,)
    return tuple(path.parent.resolve(strict=True) / path.name for path in paths)


def plan_inputs(source: Path, *, package: bool = False, limit: int = MAX_INPUT_BYTES) -> InputPlan:
    """Retain preflight identity and caps; this metadata check grants no read authority."""
    if type(limit) is not int or limit < 0:
        raise ValueError('invalid input byte budget')
    result = []
    for path in _paths(source, package):
        try:
            stamp = FileStamp.inspect(path.lstat(), limit)
        except FileNotFoundError:
            if not package or path.name != 'beatstates.jsonl':
                raise
            stamp = None
        result.append(PlannedInput(path, stamp, limit))
    return tuple(result)


def _windows_fd(path: Path) -> int:
    # OPEN_REPARSE_POINT plus share-read-only retains a non-writable/non-renamable
    # disk leaf. Transfer its ownership to a CRT descriptor only after validation.
    from importlib import import_module
    from aimusic.audio.windows_native import READ, WindowsAPI, leaf_name
    leaf_name(path.name)
    api = WindowsAPI()
    with api.open(path, READ) as handle:
        api.information(handle).require(directory=False)
        fd = import_module('msvcrt').open_osfhandle(handle.value, os.O_RDONLY | getattr(os, 'O_BINARY'))
        handle.closed = True  # The CRT now owns (and closes) the native handle.
        return int(fd)


def _open_fd(path: Path) -> int:
    if os.name == 'nt':
        return _windows_fd(path)
    try:
        flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    except AttributeError as exc:
        raise RuntimeError('safe input reads require no-follow/nonblocking descriptors') from exc
    return os.open(path, flags)


def read_bounded(file: PlannedInput, *, write: Callable[[bytes], object] | None = None) -> tuple[str, int]:
    """Hash/copy at most the planned size + one sentinel byte, in bounded chunks.

    Both the retained descriptor and the named leaf must still match at EOF.
    Never read a FIFO/device, even if it replaced a regular leaf after preflight.
    """
    file.verify()
    if file.stamp is None:
        raise ValueError('cannot read an absent optional input')
    fd = _open_fd(file.source)
    try:
        if FileStamp.inspect(os.fstat(fd), file.limit) != file.stamp:
            raise ValueError('input changed before descriptor read; retry')
        digest, size = hashlib.sha256(), 0
        while True:
            data = os.read(fd, min(CHUNK_BYTES, file.stamp.size - size + 1))
            if not data:
                break
            size += len(data)
            if size > file.stamp.size:
                raise ValueError('input changed or byte budget exceeded during read')
            digest.update(data)
            if write is not None:
                write(data)
        if size != file.stamp.size or FileStamp.inspect(os.fstat(fd), file.limit) != file.stamp:
            raise ValueError('input changed during descriptor read; retry')
        file.verify()
        return digest.hexdigest(), size
    finally:
        os.close(fd)


@dataclass(frozen=True)
class SnapshotFile:
    source: Path
    path: Path
    sha256: str | None
    size: int
    source_stamp: FileStamp | None
    snapshot_stamp: FileStamp | None

    def verify(self) -> None:
        try:
            for path, stamp in ((self.source, self.source_stamp), (self.path, self.snapshot_stamp)):
                if stamp is not None:
                    current = FileStamp.inspect(path.lstat(), self.size)
                    if (current.device, current.inode, current.size) != (stamp.device, stamp.inode, stamp.size):
                        raise ValueError('file identity changed')
                    # After capture, restored bytes on the same file remain valid.
                    # Fresh timestamps still guard the entire verification read.
                    stamp = current
                file = PlannedInput(path, stamp, self.size)
                if self.sha256 is None:
                    file.verify()
                elif read_bounded(file) != (self.sha256, self.size):
                    raise ValueError('digest mismatch')
        except (OSError, ValueError) as exc:
            raise ValueError(f'input bytes/identity changed since snapshot: {self.source.name}; retry') from exc


@dataclass(frozen=True)
class InputSnapshot:
    files: tuple[SnapshotFile, ...]

    @classmethod
    def capture(cls, source: Path, directory: Path, *, package: bool = False,
                limit: int = MAX_INPUT_BYTES, expected: InputPlan | None = None) -> InputSnapshot:
        plan = plan_inputs(source, package=package, limit=limit) if expected is None else expected
        if tuple(file.source for file in plan) != _paths(source, package):
            raise ValueError('input paths changed since preflight')
        directory.mkdir()
        files = []
        for file in plan:
            target = directory / file.source.name
            file.verify()
            if file.stamp is None:
                digest, size, stamp = None, 0, None
            else:
                with target.open('xb') as stream:
                    digest, size = read_bounded(file, write=stream.write)
                stamp = FileStamp.inspect(target.lstat(), file.limit)
            files.append(SnapshotFile(file.source, target, digest, size, file.stamp, stamp))
        snapshot = cls(tuple(files))
        snapshot.verify()
        return snapshot

    def verify(self) -> None:
        for file in self.files:
            file.verify()
