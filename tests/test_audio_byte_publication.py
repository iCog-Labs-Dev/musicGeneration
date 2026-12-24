"""Neutral single-byte-artifact publication uses real create-only transactions."""
import importlib
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from aimusic.audio.publication import PinnedOutput
from tests.test_audio_publication import _observe_public_bytes


class TestBytePublication(unittest.TestCase):
    def setUp(self):
        self.module = importlib.import_module('aimusic.audio.byte_publication')
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.out = self.root / 'archive.zip'
        self.data = b'complete byte archive' * 100

    def test_complete_bytes_only_and_existing_file_never_overwritten(self):
        with _observe_public_bytes(self.root, {self.out.name: (None, self.data)}):
            self.module.publish_bytes(self.out, self.data)
        self.assertEqual(self.out.read_bytes(), self.data)
        with self.assertRaises(FileExistsError):
            self.module.publish_bytes(self.out, b'overwrite')
        self.assertEqual(self.out.read_bytes(), self.data)
        self.assertEqual(list(self.root.iterdir()), [self.out])

    def test_post_publication_failure_rolls_back_owned_file(self):
        original = PinnedOutput.verify
        def fail_after_publish(pinned):
            original(pinned)
            if self.out.exists():
                raise ValueError('post-publication verification failed')
        with patch.object(PinnedOutput, 'verify', fail_after_publish):
            with self.assertRaisesRegex(ValueError, 'post-publication'):
                self.module.publish_bytes(self.out, self.data)
        self.assertFalse(self.out.exists())
        self.assertEqual(list(self.root.iterdir()), [])

    def test_verification_callback_failure_rolls_back(self):
        def refuse():
            raise ValueError('source changed at publication')
        with self.assertRaisesRegex(ValueError, 'source changed'):
            self.module.publish_bytes(self.out, self.data, before_commit=refuse)
        self.assertFalse(self.out.exists())

    def test_casefold_alias_and_directory_never_replaced(self):
        alias = self.root / 'ARCHIVE.ZIP'
        alias.write_bytes(b'keep')
        with self.assertRaises(FileExistsError):
            self.module.publish_bytes(self.out, self.data)
        self.assertEqual(alias.read_bytes(), b'keep')
        alias.unlink()
        self.out.mkdir()
        with self.assertRaises((ValueError, OSError)):
            self.module.publish_bytes(self.out, self.data)
        self.assertTrue(self.out.is_dir())
