"""Host-independent WindowsWorkspace integration, NOT native Windows evidence.

Only the Win32 handle API is simulated with local descriptors. The production
Windows workspace, handoff, transaction, no-replace and rollback paths execute.
"""
from __future__ import annotations

from contextlib import contextmanager
import os
from pathlib import Path
import stat
from unittest.mock import patch

from aimusic.audio.publication_records import FileIdentity
from aimusic.audio.publication_windows import WindowsBackend, WindowsWorkspace
from aimusic.audio.windows_native import Information, WRITE
from tests import test_audio_scoring_orchestration as integration


class Handle:
    def __init__(self, path, fd):
        self.path, self.fd, self.closed = path, fd, False

    def close(self):
        if not self.closed:
            os.close(self.fd)
            self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


class LocalHandleAPI:
    def open(self, path, access, *, create=False, share=None):
        path = Path(path)
        flags = os.O_RDWR if access & WRITE and not path.is_dir() else os.O_RDONLY
        if create:
            flags |= os.O_CREAT | os.O_EXCL
        return Handle(path, os.open(path, flags, 0o600))

    def information(self, handle):
        info = os.fstat(handle.fd)
        return Information(FileIdentity.from_stat(info), 0x10 if stat.S_ISDIR(info.st_mode) else 0,
                           info.st_size, info.st_nlink)

    def read(self, handle, count=1024 * 1024):
        return os.read(handle.fd, count)

    def write(self, handle, data):
        view = memoryview(data)
        while view:
            view = view[os.write(handle.fd, view):]

    def rewrite(self, handle, data):
        os.lseek(handle.fd, 0, os.SEEK_SET)
        os.ftruncate(handle.fd, 0)
        self.write(handle, data)

    def flush(self, handle):
        os.fsync(handle.fd)

    def rename(self, handle, name):
        destination = handle.path.parent / name
        os.link(handle.path, destination)  # atomic create-only surrogate
        handle.path.unlink()
        handle.path = destination

    def dispose(self, handle):
        # Model deletion of the retained object, not unlink of a stale pathname.
        # This deterministic surrogate is not an unrestricted-writer primitive.
        try:
            named = handle.path.lstat()
        except FileNotFoundError:
            return
        if FileIdentity.from_stat(named) == FileIdentity.from_stat(os.fstat(handle.fd)):
            handle.path.unlink()


@contextmanager
def simulated_windows(output):
    path = Path(output)
    path.mkdir(parents=True, exist_ok=True)
    api = LocalHandleAPI()
    with api.open(path, 0) as handle:
        identity = api.information(handle).identity
        yield WindowsBackend(path, api, ((path, handle, identity),))


class WindowsScoringPublicationTests(integration.ScoringOrchestrationTests):
    """Inherit cache/identity controls and run them through WindowsWorkspace."""
    def setUp(self):
        super().setUp()
        self.enterContext(patch('aimusic.audio.publication._open_backend', simulated_windows))
        self.enterContext(patch('aimusic.audio.publication_windows.long_path', lambda path: str(path)))

    def test_stage_order_and_final_publication_are_explicit(self):
        # POSIX-specific instrumentation in the base test has its own coverage.
        events = []
        real = WindowsWorkspace.publish

        def publish(work, private, name, **kwargs):
            if work.root.path == self.root / 'out1':
                self.assertTrue((self.root / 'cache/scoring').is_dir())
                events.append(name)
            return real(work, private, name, **kwargs)

        with patch.object(WindowsWorkspace, 'publish', publish):
            self.run_audio()
        self.assertIn('audio.run.json', events)

    def test_failure_during_publication_rolls_back_both_roots(self):
        real = WindowsWorkspace.publish
        out = self.root / 'out1'
        out.mkdir()
        (out / 'sentinel').write_bytes(b'unchanged')

        def publish(work, private, name, **kwargs):
            if work.root.path == out / 'stems' and name == 'rough_mix.wav':
                raise OSError('injected simulated Windows publication failure')
            return real(work, private, name, **kwargs)

        with patch.object(WindowsWorkspace, 'publish', publish), self.assertRaisesRegex(OSError, 'injected'):
            self.run_audio()
        self.assertEqual([p.relative_to(out).as_posix() for p in out.rglob('*') if p.is_file()], ['sentinel'])

    def test_late_receipt_collision_preserves_competitor_and_unrelated(self):
        real = WindowsWorkspace.publish
        out = self.root / 'out1'
        out.mkdir()
        (out / 'sentinel').write_bytes(b'unchanged')

        def publish(work, private, name, **kwargs):
            if work.root.path == out and name == 'audio.run.json':
                (out / name).write_bytes(b'other writer')
            return real(work, private, name, **kwargs)

        with patch.object(WindowsWorkspace, 'publish', publish), self.assertRaises(FileExistsError):
            self.run_audio()
        files = {p.relative_to(out).as_posix(): p.read_bytes() for p in out.rglob('*') if p.is_file()}
        self.assertEqual(files, {'sentinel': b'unchanged', 'audio.run.json': b'other writer'})
