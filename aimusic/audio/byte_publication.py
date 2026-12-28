"""Create-only publication of one complete byte artifact, independent of its format.

Retain transaction ownership until the public bytes and caller's final input
checks pass. The existing platform backend owns staging, no-replace and rollback;
there is no path-based copy/overwrite fallback or crash-atomicity claim.
"""
from __future__ import annotations

from collections.abc import Callable
import os
from pathlib import Path
import stat
import tempfile

from aimusic.audio.publication import FileIdentity, PinnedOutput, pin_output
from aimusic.audio.review_bundle import read_relative


def _compare(read: Callable[[int], bytes], expected: bytes) -> None:
    offset = 0
    while chunk := read(min(1024 * 1024, len(expected) - offset + 1)):
        if chunk != expected[offset:offset + len(chunk)]:
            raise ValueError('published bytes differ from verified bytes')
        offset += len(chunk)
    if offset != len(expected):
        raise ValueError('published bytes were truncated')


def _verify_public(pinned: PinnedOutput, name: str, data: bytes, identity: FileIdentity) -> None:
    if os.name == 'nt':
        from aimusic.audio.windows_native import READ, SHARE_ALL, WindowsAPI
        api = WindowsAPI()
        with api.open(pinned.path / name, READ, share=SHARE_ALL) as handle:
            info = api.information(handle)
            info.require(directory=False)
            if info.identity != identity or info.size != len(data):
                raise ValueError('published ownership or size changed')
            _compare(lambda size: api.read(handle, size), data)
    else:
        from aimusic.audio.publication_posix import PosixBackend, _required_flag
        if not isinstance(pinned.backend, PosixBackend):
            raise NotImplementedError('retained POSIX directory descriptor required')
        flags = os.O_RDONLY | _required_flag('O_NOFOLLOW') | _required_flag('O_NONBLOCK')
        fd = os.open(name, flags, dir_fd=pinned.backend.fd)
        try:
            posix_info = os.fstat(fd)
            if (not stat.S_ISREG(posix_info.st_mode) or FileIdentity.from_stat(posix_info) != identity
                    or posix_info.st_size != len(data)):
                raise ValueError('published ownership or size changed')
            _compare(lambda size: os.read(fd, size), data)
        finally:
            os.close(fd)


def publish_bytes(out: Path, data: bytes, *, before_commit: Callable[[], None] | None = None) -> None:
    """Publish complete bytes without replacement; roll back on live failures.

    Parents must already exist. ``before_commit`` runs while rollback still owns
    the published leaf. It must not treat that temporarily visible file as success.
    """
    if type(data) is not bytes:
        raise ValueError('immutable byte payload required')
    out = Path(out)
    with pin_output(out.parent) as pinned:
        pinned.check_new_files([out.name])
        with tempfile.TemporaryDirectory(prefix='byte-publication-') as tmp:
            staging = Path(tmp).resolve()
            with (staging / out.name).open('xb') as stream:
                stream.write(data)
                stream.flush()
                os.fsync(stream.fileno())
            if read_relative(staging, out.name, limit=len(data)) != data:
                raise ValueError('staged bytes differ from verified bytes')
            with pinned.publication(staging, [out.name]) as owners:
                pinned.verify()
                _verify_public(pinned, out.name, data, owners[0].identity)
                if before_commit is not None:
                    before_commit()
                _verify_public(pinned, out.name, data, owners[0].identity)
                pinned.verify()


__all__ = ['publish_bytes']
