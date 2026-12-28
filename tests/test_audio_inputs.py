"""Snapshot reads reject replacement/growth and retain exact byte identity."""
import hashlib
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from aimusic.audio.inputs import InputSnapshot


class TestBoundedInputSnapshots(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.source = self.root / 'input.mid'
        self.source.write_bytes(b'original bytes')

    def test_identical_byte_replacement_between_planning_and_capture_is_rejected(self):
        mkdir = Path.mkdir
        def replace(path, *args, **kwargs):
            mkdir(path, *args, **kwargs)
            if path == self.root / 'snapshot':
                replacement = self.root / 'replacement'
                replacement.write_bytes(self.source.read_bytes())
                replacement.replace(self.source)
        with patch.object(Path, 'mkdir', new=replace):
            with self.assertRaisesRegex(ValueError, 'changed'):
                InputSnapshot.capture(self.source, self.root / 'snapshot')

    @unittest.skipIf(os.name == 'nt', 'Windows share-read pins deny mutation during reads')
    def test_growth_and_same_size_mutation_during_descriptor_read_are_rejected(self):
        read = os.read
        for mode in ('growth', 'same-size', 'replacement'):
            with self.subTest(mode=mode):
                self.source.write_bytes(b'original bytes')
                changed = False
                def interleave(fd, count):
                    nonlocal changed
                    result = read(fd, count)
                    if not changed:
                        if mode == 'replacement':
                            replacement = self.root / 'replacement'
                            replacement.write_bytes(b'original bytes')
                            replacement.replace(self.source)
                        else:
                            self.source.write_bytes(b'x' * (1024 if mode == 'growth' else len(result)))
                        changed = True
                    return result
                with patch('os.read', side_effect=interleave):
                    with self.assertRaisesRegex(ValueError, 'changed|budget'):
                        InputSnapshot.capture(self.source, self.root / ('snapshot-' + mode))
                self.assertTrue(changed, 'capture did not use bounded descriptor reads')

    def test_snapshot_verification_rejects_identical_byte_replacement(self):
        for kind in ('source', 'snapshot'):
            with self.subTest(kind=kind):
                captured = InputSnapshot.capture(self.source, self.root / ('snapshot-' + kind))
                path = self.source if kind == 'source' else captured.files[0].path
                replacement = self.root / 'replacement'
                replacement.write_bytes(path.read_bytes())
                replacement.replace(path)
                with self.assertRaisesRegex(ValueError, 'changed'):
                    captured.verify()

    def test_restored_source_bytes_after_capture_preserve_consumed_snapshot_identity(self):
        original = self.source.read_bytes()
        captured = InputSnapshot.capture(self.source, self.root / 'snapshot')
        self.source.write_bytes(b'changed while consumer uses private snapshot')
        self.source.write_bytes(original)
        captured.verify()
        self.assertEqual(captured.files[0].path.read_bytes(), original)

    def test_snapshot_digest_and_size_are_of_the_bytes_written(self):
        captured = InputSnapshot.capture(self.source, self.root / 'snapshot')
        file = captured.files[0]
        self.assertEqual(file.sha256, hashlib.sha256(file.path.read_bytes()).hexdigest())
        self.assertEqual(file.size, len(file.path.read_bytes()))
        captured.verify()

    @unittest.skipIf(os.name == 'nt', 'POSIX descriptor race; Windows pins deny writes/deletes')
    def test_swaps_at_open_are_nonblocking_nofollow_and_never_read_special_files(self):
        from aimusic.audio import inputs
        open_fd, open_file = inputs._open_fd, os.open
        for kind in ('fifo', 'symlink', 'directory', 'device', 'replacement'):
            with self.subTest(kind=kind):
                source = self.root / kind
                source.write_bytes(b'original bytes')
                plan = inputs.plan_inputs(source)[0]
                def replace(path):
                    path.unlink()
                    if kind == 'fifo':
                        os.mkfifo(path)
                    elif kind == 'symlink':
                        path.symlink_to(self.source)
                    elif kind == 'directory':
                        path.mkdir()
                    elif kind == 'device':
                        return os.open(os.devnull, os.O_RDONLY)
                    else:
                        path.write_bytes(b'original bytes')
                    return open_fd(path)
                def require_safe_flags(path, flags):
                    if path == source:
                        self.assertTrue(flags & os.O_NONBLOCK, 'unsafe open could block on a FIFO')
                        self.assertTrue(flags & os.O_NOFOLLOW, 'unsafe open could follow a link')
                    return open_file(path, flags)
                with patch.object(inputs, '_open_fd', side_effect=replace), patch(
                        'os.open', side_effect=require_safe_flags), patch('os.read') as read:
                    with self.assertRaises((OSError, ValueError)):
                        inputs.read_bounded(plan)
                    read.assert_not_called()

    def test_all_descriptor_read_requests_are_capped_and_eof_uses_one_byte(self):
        from aimusic.audio import inputs
        original = b'x' * (inputs.CHUNK_BYTES + 3)
        self.source.write_bytes(original)
        read = os.read
        counts = []
        def bounded(fd, count):
            counts.append(count)
            self.assertLessEqual(count, inputs.CHUNK_BYTES)
            return read(fd, count)
        with patch('os.read', side_effect=bounded):
            captured = InputSnapshot.capture(self.source, self.root / 'snapshot')
        self.assertEqual(captured.files[0].size, len(original))
        self.assertIn(1, counts)  # EOF is checked with just one sentinel byte.

    def test_optional_absence_is_bound_and_dangling_links_are_not_absence(self):
        from aimusic.audio.inputs import PACKAGE_NAMES
        package = self.root / 'package'
        package.mkdir()
        for name in PACKAGE_NAMES[:-1]:
            (package / name).write_bytes(b'fixture')
        snapshot = InputSnapshot.capture(package, self.root / 'snapshot', package=True)
        snapshot.verify()
        optional = package / PACKAGE_NAMES[-1]
        optional.write_bytes(b'appeared')
        with self.assertRaisesRegex(ValueError, 'changed'):
            snapshot.verify()
        optional.unlink()
        if os.name != 'nt':
            optional.symlink_to(package / 'missing')
            with self.assertRaisesRegex(ValueError, 'regular'):
                InputSnapshot.capture(package, self.root / 'another', package=True)

    def test_windows_reader_rejects_reparse_before_crt_transfer_and_closes_handle(self):
        from aimusic.audio.inputs import _windows_fd
        with patch('aimusic.audio.windows_native.WindowsAPI') as api, patch('importlib.import_module') as transfer:
            handle = api.return_value.open.return_value.__enter__.return_value
            api.return_value.information.return_value.require.side_effect = ValueError('reparse point')
            with self.assertRaisesRegex(ValueError, 'reparse'):
                _windows_fd(self.source)
            transfer.assert_not_called()
            api.return_value.information.assert_called_once_with(handle)
            api.return_value.open.return_value.__exit__.assert_called_once()
