"""Render evidence retains exact bytes through active publication ownership."""
from __future__ import annotations

from dataclasses import replace
import hashlib
from pathlib import Path
import tempfile
import unittest

from aimusic.audio.publication import pin_output
from aimusic.audio.publication_records import FileIdentity, Ownership
from aimusic.audio.publication_transaction import publication_check, publication_group
from aimusic.audio.scoring.stage import _retain
from aimusic.audio.spine import RenderEvidence


class RenderEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        self.source = self.root / 'source'
        self.source.mkdir()
        self.manifest = b'{"schema":"fixture"}'
        (self.source / 'render.json').write_bytes(self.manifest)
        self.diff = self.source / 'source.diff.json'
        self.diff.write_bytes(b'{"changes":[]}')
        self.evidence = RenderEvidence(lambda: None, _retain(self.diff),
                                       hashlib.sha256(self.manifest).hexdigest(), len(self.manifest))

    def test_owned_readback_with_live_transactions_and_diff(self):
        out = self.root / 'out'
        with pin_output(out) as root, pin_output(out / 'stems') as stems:
            with publication_group() as group:
                owners = group.enter_context(root.publication(self.source, ['render.json', self.diff.name]))
                stem_owners = group.enter_context(stems.publication(self.source, ['render.json']))
                publication_check(lambda: self.evidence.verify_published(root, owners, stems, stem_owners))
                # Neither a matching pathname nor matching bytes can replace ownership.
                forged = tuple(Ownership(o.name, FileIdentity(0, 0)) if o.name == 'render.json' else o for o in owners)
                with self.assertRaises(ValueError):
                    self.evidence.verify_published(root, forged, stems, stem_owners)
                with self.assertRaises(ValueError):
                    replace(self.evidence, manifest_sha256='0' * 64).verify_published(root, owners, stems, stem_owners)
                with self.assertRaises(ValueError):
                    replace(self.evidence, manifest_size=len(self.manifest) + 1).verify_published(root, owners, stems, stem_owners)
        self.assertEqual((out / 'render.json').read_bytes(), self.manifest)
        self.assertEqual((out / 'stems/render.json').read_bytes(), self.manifest)

    def test_private_diff_remains_retained_without_republication(self):
        with pin_output(self.source) as root, pin_output(self.source / 'stems') as stems:
            staging = self.root / 'staging'
            staging.mkdir()
            (staging / 'render.json').write_bytes(self.manifest)
            # The spine already produced its diff; only manifests are published.
            (self.source / 'render.json').unlink()
            with publication_group() as group:
                owners = group.enter_context(root.publication(staging, ['render.json']))
                stem_owners = group.enter_context(stems.publication(staging, ['render.json']))
                publication_check(lambda: self.evidence.verify_published(root, owners, stems, stem_owners))

    def test_invalid_evidence_rolls_back_both_roots(self):
        out = self.root / 'out'
        bad = replace(self.evidence, manifest_sha256='0' * 64)
        with pin_output(out) as root, pin_output(out / 'stems') as stems:
            with self.assertRaises(ValueError):
                with publication_group() as group:
                    owners = group.enter_context(root.publication(self.source, ['render.json', self.diff.name]))
                    stem_owners = group.enter_context(stems.publication(self.source, ['render.json']))
                    publication_check(lambda: bad.verify_published(root, owners, stems, stem_owners))
        self.assertEqual([p for p in out.rglob('*') if p.is_file()], [])
