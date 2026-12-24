"""Bounded readback of transaction-owned files, not pathname decoys."""
from __future__ import annotations

import hashlib
import os
import stat
from collections.abc import Callable

from pathlib import Path
from typing import Protocol
from aimusic.audio.publication_records import FileIdentity


class ReadbackRoot(Protocol):
    @property
    def path(self) -> Path: ...
    def verify(self) -> None: ...


def verify_owned_backend(root: ReadbackRoot, name: str, identity: FileIdentity, digest: str, size: int) -> None:
    from aimusic.audio.publication_posix import PosixBackend, _required_flag
    from aimusic.audio.publication_windows import WindowsBackend
    root.verify()

    def compare(read: Callable[[int], bytes]) -> None:
        result, total = hashlib.sha256(), 0
        while chunk := read(min(1024 * 1024, size - total + 1)):
            total += len(chunk)
            if total > size:
                raise ValueError('published scoring evidence exceeds bound')
            result.update(chunk)
        if total != size or result.hexdigest() != digest:
            raise ValueError('published scoring evidence bytes changed')

    if isinstance(root, PosixBackend):
        flags = os.O_RDONLY | _required_flag('O_NOFOLLOW') | _required_flag('O_NONBLOCK')
        fd = os.open(name, flags, dir_fd=root.fd)
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or FileIdentity.from_stat(info) != identity or info.st_size != size:
                raise ValueError('published scoring ownership changed')
            compare(lambda count: os.read(fd, count))
        finally:
            os.close(fd)
    elif isinstance(root, WindowsBackend):
        from aimusic.audio.windows_native import READ, SHARE_ALL
        api = root.api
        with api.open(root.path / name, READ, share=SHARE_ALL) as handle:
            observed = api.information(handle)
            observed.require(directory=False)
            if observed.identity != identity or observed.size != size:
                raise ValueError('published scoring ownership changed')
            compare(lambda count: api.read(handle, count))
    else:
        raise NotImplementedError('scoring publication requires a retained supported backend')
    root.verify()
