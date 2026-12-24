"""Byte-level compatibility between sealed reviews and additive showcases."""
from __future__ import annotations

from aimusic.audio import showcase_archive
from tests.test_audio_review_archive import ArchiveCase
from tests.test_audio_showcase_archive import payloads


class TestReviewArchiveCompatibility(ArchiveCase):
    def test_showcase_use_does_not_change_review_bytes_or_wire_acceptance(self):
        review_before = self.assemble()

        showcase, files = payloads()
        capability = showcase_archive.assemble_archive(
            showcase=showcase,
            files=files,
            expected_showcase_sha256=showcase.sha256,
        )

        review_after = self.assemble()
        self.assertEqual(review_after, review_before)
        self.module.verify_archive(review_before.data,
                                   expected_sha256=review_before.sha256)
        with self.assertRaises(ValueError):
            self.module.verify_archive(capability.data,
                                       expected_sha256=capability.sha256)
        with self.assertRaises(ValueError):
            showcase_archive.verify_archive(review_before.data,
                                             expected_sha256=review_before.sha256)
