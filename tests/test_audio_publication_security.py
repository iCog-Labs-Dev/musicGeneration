"""Caught-interruption reconciliation and identity-safe rollback regressions."""
from pathlib import Path
import os
import tempfile
import unittest
from unittest.mock import patch

from aimusic.audio.publication import pin_output
from aimusic.audio.publication_posix import PosixBackend


class PublicationSecurityTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.staging = self.root / 'staging'
        self.staging.mkdir()
        self.out = self.root / 'out'
        self.out.mkdir()
        (self.out / 'sentinel').write_bytes(b'keep')
        for name in ('score.report.json', 'audio.run.json', 'rough_mix.wav'):
            (self.staging / name).write_bytes(b'owned ' + name.encode())

    def test_interrupt_after_kernel_link_before_success_record_removes_attempt(self):
        real_link = os.link
        for name in ('score.report.json', 'audio.run.json', 'rough_mix.wav'):
            with self.subTest(name=name):
                def link(source, destination, **kwargs):
                    real_link(source, destination, **kwargs)
                    if destination == name:
                        raise KeyboardInterrupt('after link before journal')
                with pin_output(self.out) as root, patch('aimusic.audio.publication_posix.os.link', link), \
                        self.assertRaises(KeyboardInterrupt):
                    root.publish(self.staging, [name])
                self.assertEqual({p.name: p.read_bytes() for p in self.out.iterdir()}, {'sentinel': b'keep'})

    def test_competitor_swapped_after_ownership_check_survives_rollback(self):
        real_info = PosixBackend.info
        swapped = False
        rejecting = False
        def info(root, name):
            nonlocal swapped
            observed = real_info(root, name)
            if rejecting and not swapped and root.path == self.out and name == 'score.report.json':
                swapped = True
                competitor = self.root / 'competitor'
                competitor.write_bytes(b'competitor')
                os.replace(competitor, self.out / name)
            return observed
        with pin_output(self.out) as root, patch.object(PosixBackend, 'info', info), self.assertRaisesRegex(ValueError, 'reject'):
            with root.publication(self.staging, ['score.report.json', 'audio.run.json']):
                rejecting = True
                raise ValueError('reject')
        self.assertTrue(swapped)
        self.assertEqual({p.name: p.read_bytes() for p in self.out.iterdir()},
                         {'sentinel': b'keep', 'score.report.json': b'competitor'})

    def test_quarantined_competitor_is_retained_if_another_writer_wins_restore(self):
        real_info = PosixBackend.info
        real_link = os.link
        swapped = False
        rejecting = False
        def info(root, name):
            nonlocal swapped
            observed = real_info(root, name)
            if rejecting and not swapped and name == 'score.report.json':
                swapped = True
                competitor = self.root / 'competitor'
                competitor.write_bytes(b'first competitor')
                os.replace(competitor, self.out / name)
            return observed
        def link(source, destination, **kwargs):
            if str(source).startswith('.rollback-'):
                (self.out / destination).write_bytes(b'second competitor')
            return real_link(source, destination, **kwargs)
        with pin_output(self.out) as root, patch.object(PosixBackend, 'info', info), \
                patch('aimusic.audio.publication_posix.os.link', link), self.assertRaisesRegex(OSError, 'recovery files retained'):
            with root.publication(self.staging, ['score.report.json']):
                rejecting = True
                raise ValueError('reject')
        self.assertEqual((self.out / 'score.report.json').read_bytes(), b'second competitor')
        quarantine = list(self.out.glob('.stems-*/.rollback-*'))
        self.assertEqual(len(quarantine), 1)
        self.assertEqual(quarantine[0].read_bytes(), b'first competitor')
        self.assertEqual((self.out / 'sentinel').read_bytes(), b'keep')

    def test_generic_group_rechecks_prior_participant_after_late_disposal(self):
        from aimusic.audio.publication_posix import PosixWorkspace
        from aimusic.audio.publication_transaction import publication_group
        stems = self.out / 'stems'
        stems.mkdir()
        real_discard = PosixWorkspace.discard_staged
        def discard(work):
            real_discard(work)
            if work.root.path == self.out:
                target = stems / 'rough_mix.wav'
                data = target.read_bytes()
                target.write_bytes(data[:-1] + bytes([data[-1] ^ 1]))
        with pin_output(self.out) as root, pin_output(stems) as stem_root, \
                patch.object(PosixWorkspace, 'discard_staged', discard), self.assertRaises(ValueError):
            with publication_group() as group:
                group.enter_context(root.publication(self.staging, ['score.report.json']))
                group.enter_context(stem_root.publication(self.staging, ['rough_mix.wav']))
        self.assertEqual({p.relative_to(self.out).as_posix(): p.read_bytes() for p in self.out.rglob('*') if p.is_file()},
                         {'sentinel': b'keep'})

    def test_replacement_restore_never_overwrites_competitor_after_owned_check(self):
        (self.out / 'score.report.json').write_bytes(b'original')
        real_info = PosixBackend.info
        rejecting = False
        swapped = False
        def info(root, name):
            nonlocal swapped
            observed = real_info(root, name)
            if rejecting and not swapped and root.path == self.out and name == 'score.report.json':
                swapped = True
                competitor = self.root / 'competitor'
                competitor.write_bytes(b'competitor')
                os.replace(competitor, self.out / name)
            return observed
        with pin_output(self.out) as root, patch.object(PosixBackend, 'info', info), \
                self.assertRaisesRegex(OSError, 'recovery files retained'):
            with root.publication(self.staging, ['score.report.json'], replace=True):
                rejecting = True
                raise ValueError('reject')
        self.assertEqual((self.out / 'score.report.json').read_bytes(), b'competitor')
        backups = list(self.out.glob('.groove-*/backup-*'))
        self.assertEqual([p.read_bytes() for p in backups], [b'original'])


class SimulatedWindowsSecurityTests(unittest.TestCase):
    def setUp(self):
        from tests import test_audio_scoring_windows as simulated
        PublicationSecurityTests.setUp(self)
        self.enterContext(patch('aimusic.audio.publication._open_backend', simulated.simulated_windows))
        self.enterContext(patch('aimusic.audio.publication_windows.long_path', lambda path: str(path)))

    def test_interrupt_after_rename_before_leaf_metadata_removes_attempt(self):
        from tests.test_audio_scoring_windows import LocalHandleAPI
        real = LocalHandleAPI.rename
        for name in ('score.report.json', 'audio.run.json', 'rough_mix.wav'):
            with self.subTest(name=name):
                def rename(api, handle, destination):
                    real(api, handle, destination)
                    if destination == name:
                        raise KeyboardInterrupt('after rename before metadata')
                with pin_output(self.out) as root, patch.object(LocalHandleAPI, 'rename', rename), \
                        self.assertRaises(KeyboardInterrupt):
                    root.publish(self.staging, [name])
                self.assertEqual({p.name: p.read_bytes() for p in self.out.iterdir()}, {'sentinel': b'keep'})

    def test_retained_handle_disposal_preserves_swapped_competitor(self):
        from aimusic.audio.publication_windows import WindowsWorkspace
        real = WindowsWorkspace.verify_leaf
        rejecting = False
        swapped = False
        def verify(work, leaf):
            nonlocal swapped
            real(work, leaf)
            if rejecting and not swapped and leaf.name == 'score.report.json':
                swapped = True
                competitor = self.root / 'competitor'
                competitor.write_bytes(b'competitor')
                os.replace(competitor, self.out / leaf.name)
        with pin_output(self.out) as root, patch.object(WindowsWorkspace, 'verify_leaf', verify), self.assertRaisesRegex(ValueError, 'reject'):
            with root.publication(self.staging, ['score.report.json']):
                rejecting = True
                raise ValueError('reject')
        self.assertTrue(swapped)
        self.assertEqual({p.name: p.read_bytes() for p in self.out.iterdir()},
                         {'sentinel': b'keep', 'score.report.json': b'competitor'})
