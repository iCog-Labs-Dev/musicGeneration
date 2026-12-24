"""Offline showcase archive verification against synthetic, untrusted ZIPs."""
from __future__ import annotations

from dataclasses import replace
import hashlib
import io
import json
from pathlib import Path
import struct
import tempfile
import zipfile
import unittest

from aimusic.audio.showcase_archive import (
    MANIFEST, SHOWCASE, ArchiveLimits, ArchiveManifest, assemble_archive,
    verify_archive,
)
from aimusic.audio.showcase_model import Showcase, ShowcaseFile, canonical_bytes
from aimusic.audio.showcase_pages import render_readme
from aimusic.audio.showcase_pages_legacy import render_legacy_index_v1, render_legacy_readme_v2
from aimusic.audio.showcase_model_v1 import Showcase as LegacyShowcase
from tests.showcase_legacy_fixture import example as legacy_example
from tests.test_audio_showcase_model import decoy_package_document, example, wav_bytes


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def payloads() -> tuple[Showcase, dict[str, bytes]]:
    showcase = example()
    files = {ref.path: wav_bytes() if ref.path.endswith('.wav') else b'x'
             for ref in showcase.references()}
    for render in showcase.renders:
        evidence = next(item for item in render.evidence if item.name == 'controlled_tuning')
        for output in render.outputs:
            if output.kind == 'tuning_report':
                files[output.file.path] = canonical_bytes(evidence.observations)
    return showcase, files


def members(data: bytes) -> dict[str, bytes]:
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        return {info.filename: archive.read(info) for info in archive.infolist()}


def zip_bytes(items: dict[str, bytes], *, compression: int = zipfile.ZIP_STORED,
              reverse: bool = False, mode: int = 0o100644) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w', compression=compression, allowZip64=False) as archive:
        for name in sorted(items, reverse=reverse):
            info = zipfile.ZipInfo(name, (1980, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = mode << 16
            info.compress_type = compression
            archive.writestr(info, items[name])
    return buffer.getvalue()


def rebound(items: dict[str, bytes]) -> bytes:
    old = ArchiveManifest.from_bytes(items[MANIFEST])
    refs = tuple(ShowcaseFile(name, sha(data), len(data))
                 for name, data in sorted(items.items()) if name != MANIFEST)
    manifest = ArchiveManifest(old.schema, sha(items[SHOWCASE]), refs)
    items[MANIFEST] = manifest.to_bytes()
    assert old.schema == manifest.schema
    return zip_bytes(items)


def rehashed_decoy_archive(data: bytes) -> bytes:
    """Forge matching JSON, Markdown and hashes without bypassing the verifier itself."""
    items = members(data)
    graph = Showcase.from_bytes(items[SHOWCASE])
    doc = decoy_package_document(graph)
    items[SHOWCASE] = canonical_bytes(doc)
    return rebound(items)


def rewrite_file_ref(value: object, path: str, data: bytes) -> object:
    if isinstance(value, dict):
        if set(value) == {'path', 'sha256', 'size'} and value['path'] == path:
            return {'path': path, 'sha256': sha(data), 'size': len(data)}
        return {key: rewrite_file_ref(child, path, data) for key, child in value.items()}
    if isinstance(value, list):
        return [rewrite_file_ref(child, path, data) for child in value]
    return value


# Fixed synthetic v1 bytes, assembled independently of the current assembly API.
# The pinned digest detects drift in either the legacy record or HTML contract.
LEGACY_SHA256 = 'b61feb7901dbb0c8abd250933d1422b6d9d86d50d5172fd760279776961b449f'


def legacy_v1_fixture() -> bytes:
    graph = legacy_example(matrix_revision='aimusic.showcase-matrix/1')
    files = {ref.path: wav_bytes() if ref.path.endswith('.wav') else b'x'
             for ref in graph.references()}
    files[SHOWCASE] = graph.to_bytes()
    files['index.html'] = render_legacy_index_v1(graph)
    files[MANIFEST] = canonical_bytes({
        'schema': 'aimusic.showcase-archive/1', 'showcase_sha256': graph.sha256,
        'members': [{'path': name, 'sha256': sha(data), 'size': len(data)}
                    for name, data in sorted(files.items())],
    })
    return zip_bytes(files)


LEGACY_V2_SHA256 = '6f11036c526840b4d815e475805d1cd3b8033b2de551232146561f0d27804953'


def legacy_v2_fixture() -> bytes:
    graph = legacy_example(matrix_revision='aimusic.showcase-matrix/2')
    files = {ref.path: wav_bytes() if ref.path.endswith('.wav') else b'x'
             for ref in graph.references()}
    files[SHOWCASE] = graph.to_bytes()
    files['README.md'] = render_legacy_readme_v2(graph)
    files[MANIFEST] = canonical_bytes({
        'schema': 'aimusic.showcase-archive/2', 'showcase_sha256': graph.sha256,
        'members': [{'path': name, 'sha256': sha(data), 'size': len(data)}
                    for name, data in sorted(files.items())],
    })
    return zip_bytes(files)


class TestShowcaseArchive(unittest.TestCase):
    def setUp(self) -> None:
        showcase, files = payloads()
        self.sealed = assemble_archive(showcase=showcase, files=files,
                                       expected_showcase_sha256=showcase.sha256)

    def assert_rejected(self, data: bytes,
                        *, limits: ArchiveLimits = ArchiveLimits()) -> None:
        with self.assertRaises(ValueError):
            verify_archive(data, expected_sha256=sha(data), limits=limits)

    def test_valid_archive_is_canonical_and_fully_verified(self):
        verified = verify_archive(self.sealed.data, expected_sha256=self.sealed.sha256)
        self.assertEqual(verified.sha256, self.sealed.sha256)
        self.assertEqual(dict(verified.members), members(self.sealed.data))

    def test_rehashed_tuning_report_must_equal_admitted_observations(self):
        items = members(self.sealed.data)
        graph = Showcase.from_bytes(items[SHOWCASE])
        render = next(row for row in graph.renders if row.id == 'reference-19')
        report = next(row.file for row in render.outputs if row.kind == 'tuning_report')
        changed = canonical_bytes({'coverage': 1, 'mean_abs_cents': 1,
                                   'p95_abs_cents': 14, 'passed': True})
        document = rewrite_file_ref(graph.to_dict(), report.path, changed)
        changed_graph = Showcase.from_dict(document)
        items[report.path] = changed
        items[SHOWCASE] = changed_graph.to_bytes()
        items['README.md'] = render_readme(changed_graph)
        forged = rebound(items)
        with self.assertRaisesRegex(ValueError, 'tuning report'):
            verify_archive(forged, expected_sha256=sha(forged))

    def test_bridge_peak_exception_cannot_be_claimed_by_native_output(self):
        items = members(self.sealed.data)
        graph = Showcase.from_bytes(items[SHOWCASE])
        original = next(output.file for render in graph.renders for output in render.outputs
                        if output.file.path.endswith('.wav'))
        changed = bytearray(items[original.path])
        peak = b'PEAK' + struct.pack('<I', 16) + struct.pack('<IIfI', 1, 1, 1.0, 0)
        changed.extend(peak)
        struct.pack_into('<I', changed, 4, len(changed) - 8)
        path = 'bridge/native.wav'
        del items[original.path]
        items[path] = bytes(changed)

        def relocate(value):
            if isinstance(value, dict):
                if set(value) == {'path', 'sha256', 'size'} and value['path'] == original.path:
                    return {'path': path, 'sha256': sha(bytes(changed)), 'size': len(changed)}
                return {key: relocate(child) for key, child in value.items()}
            if isinstance(value, list):
                return [relocate(child) for child in value]
            return value
        changed_graph = Showcase.from_dict(relocate(graph.to_dict()))
        items[SHOWCASE] = changed_graph.to_bytes()
        items['README.md'] = render_readme(changed_graph)
        forged = rebound(items)
        with self.assertRaisesRegex(ValueError, 'namespaces overlap'):
            verify_archive(forged, expected_sha256=sha(forged))

    def test_assembly_emits_only_v3_with_exact_readme_inventory(self):
        items = members(self.sealed.data)
        manifest = ArchiveManifest.from_bytes(items[MANIFEST])
        self.assertEqual(manifest.schema, 'aimusic.showcase-archive/3')
        graph, files = payloads()
        self.assertEqual(set(items), {MANIFEST, SHOWCASE, 'README.md', *files})
        self.assertEqual({ref.path for ref in manifest.members}, set(items) - {MANIFEST})
        self.assertEqual(items['README.md'], render_readme(graph))
        self.assertFalse(any(name.casefold().endswith('.html') for name in items))
        again = assemble_archive(showcase=graph, files=files, expected_showcase_sha256=graph.sha256)
        self.assertEqual(again, self.sealed)

    def test_v1_fixture_is_verified_read_only_without_reinterpretation(self):
        data = legacy_v1_fixture()
        self.assertEqual(sha(data), LEGACY_SHA256)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory).resolve() / 'legacy.zip'
            path.write_bytes(data)
            before = path.stat()
            result = verify_archive(path, expected_sha256=LEGACY_SHA256)
            self.assertEqual(path.read_bytes(), data)
            self.assertEqual(path.stat().st_mtime_ns, before.st_mtime_ns)
            self.assertEqual(list(Path(directory).resolve().iterdir()), [path])
        self.assertEqual(dict(result.members), members(data))
        self.assertEqual(result.showcase.matrix_revision, 'aimusic.showcase-matrix/1')
        self.assertIn('index.html', dict(result.members))
        self.assertNotIn('README.md', dict(result.members))
        changed = members(data)
        changed['index.html'] += b'changed'
        self.assert_rejected(rebound(changed))

    def test_v2_fixture_keeps_exact_markdown_bytes_and_read_only_verification(self):
        data = legacy_v2_fixture()
        self.assertEqual(sha(data), LEGACY_V2_SHA256)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory).resolve() / 'legacy-v2.zip'
            path.write_bytes(data)
            before = path.stat().st_mtime_ns
            result = verify_archive(path, expected_sha256=LEGACY_V2_SHA256)
            self.assertEqual(path.stat().st_mtime_ns, before)
            self.assertEqual(path.read_bytes(), data)
            self.assertEqual(dict(result.members), members(data))
        self.assertIs(type(result.showcase), LegacyShowcase)
        with self.assertRaises(ValueError):
            assemble_archive(showcase=result.showcase, files={},
                             expected_showcase_sha256=result.showcase.sha256)

    def test_v1_bridge_invocation_uses_its_original_matrix_recipe(self):
        from aimusic.audio.showcase_model_v1 import BridgeProvenance, ShowcaseFile
        items = members(legacy_v1_fixture())
        graph = LegacyShowcase.from_bytes(items[SHOWCASE])
        package = graph.package_source()
        inventory = (ShowcaseFile('score.mid', sha(b'x'), 1),
                     ShowcaseFile('rough_mix.wav', sha(wav_bytes()), len(wav_bytes())))
        baseline = graph.renders[0]
        provenance = BridgeProvenance(
            'aimusic.showcase-bridge/1', 'm2a',
            {'distribution': 'midi2audio-generative', 'version': 'synthetic-test',
             'url': 'https://github.com/arsenylosev/midi2audio_generative.git',
             'commit_id': '46b3dfe' + '0' * 33, 'code_sha256': 'e' * 64},
            {key: value for key, value in baseline.config.items() if key != 'transformation'},
            baseline.runtime, 'direct_12', baseline.invocation,
            {'package_sha256': package.identity['package_sha256'],
             'midi_sha256': package.identity['midi_sha256'], 'source_sha256': 'c' * 64}, inventory)
        items['bridge/score.mid'] = b'x'
        items['bridge/rough_mix.wav'] = wav_bytes()
        items['bridge/provenance.json'] = provenance.to_bytes()
        bridge = replace(graph.bridge, status='demonstrated', reason='pinned_identity',
                         outputs=tuple(ShowcaseFile(name, sha(data), len(data))
                                       for name, data in sorted(items.items()) if name.startswith('bridge/')))
        graph = replace(graph, bridge=bridge)
        items[SHOWCASE] = graph.to_bytes()
        items['index.html'] = render_legacy_index_v1(graph)
        data = rebound(items)
        verified = verify_archive(data, expected_sha256=sha(data))
        self.assertEqual(verified.showcase, graph)
        self.assertEqual(dict(verified.members), items)

    def test_cross_version_projection_substitution_is_rejected(self):
        versions = ((legacy_v1_fixture(), 'index.html'), (legacy_v2_fixture(), 'README.md'),
                    (self.sealed.data, 'README.md'))
        for index, (data, current) in enumerate(versions):
            for other_index, (other_data, other) in enumerate(versions):
                if index == other_index:
                    continue
                with self.subTest(version=index + 1, substituted=other_index + 1):
                    items = members(data)
                    del items[current]
                    items[other] = members(other_data)[other]
                    self.assert_rejected(rebound(items))
                    if current != other:
                        items[current] = members(data)[current]
                        self.assert_rejected(rebound(items))
        # A matching current projection cannot upgrade an old graph by relabelling.
        items = members(legacy_v2_fixture())
        manifest = json.loads(items[MANIFEST])
        manifest['schema'] = 'aimusic.showcase-archive/3'
        items[MANIFEST] = canonical_bytes(manifest)
        self.assert_rejected(rebound(items))

    def test_markdown_link_rebinding_is_rejected_after_rehashing(self):
        items = members(self.sealed.data)
        original = items['README.md']
        targets = [name for name in items if name.endswith('.wav')]
        items['README.md'] = original.replace(
            ('(' + targets[0] + ')').encode(), ('(' + targets[1] + ')').encode())
        self.assertNotEqual(items['README.md'], original)
        self.assert_rejected(rebound(items))

    def test_v3_rejects_even_declared_html_members(self):
        graph, files = payloads()
        for name in ('index.html', 'evidence/extra.html', 'evidence/extra.HTML'):
            with self.subTest(name=name):
                ref = ShowcaseFile(name, sha(b'x'), 1)
                sources = (replace(graph.sources[0], files=(*graph.sources[0].files, ref)),
                           *graph.sources[1:])
                changed = replace(graph, sources=sources)
                with self.assertRaisesRegex(ValueError, 'HTML|html|reserved'):
                    assemble_archive(showcase=changed, files={**files, name: b'x'},
                                     expected_showcase_sha256=changed.sha256)
                items = members(self.sealed.data)
                items[name] = b'x'
                items[SHOWCASE] = changed.to_bytes()
                items['README.md'] = render_readme(changed)
                self.assert_rejected(rebound(items))

    def test_unsupported_manifest_versions_are_rejected(self):
        for version in ('aimusic.showcase-archive/0', 'aimusic.showcase-archive/4', 2, None):
            with self.subTest(version=version):
                items = members(self.sealed.data)
                manifest = json.loads(items[MANIFEST])
                manifest['schema'] = version
                items[MANIFEST] = canonical_bytes(manifest)
                self.assert_rejected(zip_bytes(items))

    def test_readme_is_reserved_against_graph_references(self):
        graph, files = payloads()
        for name in ('README.md', 'readme.md'):
            with self.subTest(name=name):
                ref = ShowcaseFile(name, sha(b'x'), 1)
                graph_with_collision = replace(graph, sources=(
                    replace(graph.sources[0], files=(*graph.sources[0].files, ref)),
                    *graph.sources[1:]))
                with self.assertRaisesRegex(ValueError, 'reserved'):
                    assemble_archive(showcase=graph_with_collision, files={**files, name: b'x'},
                                     expected_showcase_sha256=graph_with_collision.sha256)

    def test_independent_digest_is_mandatory_and_must_match(self):
        with self.assertRaises(ValueError):
            verify_archive(self.sealed.data, expected_sha256='0' * 64)
        with self.assertRaises((TypeError, ValueError)):
            verify_archive(self.sealed.data, expected_sha256=None)  # type: ignore[arg-type]

    def test_malformed_and_noncanonical_zip_encodings_are_rejected(self):
        original = members(self.sealed.data)
        for changed in (
            self.sealed.data[:-1],
            self.sealed.data + b'x',
            zip_bytes(original, compression=zipfile.ZIP_DEFLATED),
            zip_bytes(original, reverse=True),
        ):
            with self.subTest(size=len(changed)):
                self.assert_rejected(changed)

    def test_unsafe_colliding_names_and_special_metadata_are_rejected(self):
        original = members(self.sealed.data)
        for name in ('../escape', '/absolute', 'MEDIA/collision.wav', 'a\\b'):
            changed = dict(original)
            changed[name] = b'x'
            with self.subTest(name=name):
                self.assert_rejected(zip_bytes(changed))
        self.assert_rejected(zip_bytes(original, mode=0o120777))

    def test_missing_extra_and_changed_inventory_are_rejected(self):
        original = members(self.sealed.data)
        missing = dict(original)
        missing.pop(next(name for name in missing if name.endswith('.mid')))
        self.assert_rejected(zip_bytes(missing))
        extra = dict(original)
        extra['unrelated.txt'] = b'private'
        self.assert_rejected(zip_bytes(extra))
        altered = dict(original)
        target = next(name for name in altered if name.endswith('.mid'))
        altered[target] += b'changed'
        self.assert_rejected(zip_bytes(altered))
        drifted = dict(original)
        drifted['README.md'] = drifted['README.md'].replace(
            b'production-quality claim', b'production-quality result')
        self.assert_rejected(rebound(drifted))

    def test_count_byte_and_duration_budgets_are_enforced(self):
        count = len(members(self.sealed.data))
        self.assert_rejected(self.sealed.data, limits=ArchiveLimits(max_members=count - 1))
        self.assert_rejected(self.sealed.data,
                             limits=ArchiveLimits(max_archive_bytes=len(self.sealed.data) - 1))
        self.assert_rejected(self.sealed.data, limits=ArchiveLimits(max_wav_frames=1))
        items = members(self.sealed.data)
        self.assert_rejected(self.sealed.data, limits=ArchiveLimits(
            max_member_bytes=max(map(len, items.values())) - 1))
        self.assert_rejected(self.sealed.data, limits=ArchiveLimits(
            max_expanded_bytes=sum(map(len, items.values())) - 1))
        frames = 80 * sum(name.endswith('.wav') for name in items)
        self.assert_rejected(self.sealed.data, limits=ArchiveLimits(max_total_wav_frames=frames - 1))

    def test_altered_member_references_and_invalid_wavs_are_rejected(self):
        for invalid in (b'not a wav', wav_bytes()[:20] + b'\x03\x00' + wav_bytes()[22:]):
            original = members(self.sealed.data)
            target = next(name for name in original if name.endswith('.wav'))
            document = json.loads(original[SHOWCASE])
            document = rewrite_file_ref(document, target, invalid)
            original[target] = invalid
            original[SHOWCASE] = canonical_bytes(document)
            original['README.md'] = render_readme(Showcase.from_bytes(original[SHOWCASE]))
            self.assert_rejected(rebound(original))

    def test_unsupported_claims_are_rejected_even_when_rehashed(self):
        original = members(self.sealed.data)
        document = json.loads(original[SHOWCASE])
        document['limitations'].remove('production_quality')
        original[SHOWCASE] = canonical_bytes(document)
        self.assert_rejected(rebound(original))

        original = members(self.sealed.data)
        document = json.loads(original[SHOWCASE])
        evidence_file = document['renders'][0]['outputs'][0]['file']
        document['renders'][0]['evidence'].append({
            'name': 'clap', 'state': 'passed', 'reason': 'fabricated',
            'method': 'fake/1', 'files': [evidence_file], 'observations': {},
        })
        original[SHOWCASE] = canonical_bytes(document)
        self.assert_rejected(rebound(original))

    def test_rehashed_archive_rejects_different_package_and_import_midi(self):
        items = members(self.sealed.data)
        doc = json.loads(items[SHOWCASE])
        source = next(s for s in doc['sources'] if s['kind'] == 'imported_midi')
        midi_path = next(ref['path'] for ref in source['files'] if ref['path'].endswith('.mid'))
        items[midi_path] = b'other supplied MIDI'
        source['identity']['midi_sha256'] = sha(items[midi_path])
        doc = rewrite_file_ref(doc, midi_path, items[midi_path])
        items[SHOWCASE] = canonical_bytes(doc)
        # The v3 README has no source digests, so its projection is unchanged.
        # Rebind every payload, graph and archive hash to the substituted bytes.
        data = rebound(items)
        with self.assertRaisesRegex(ValueError, 'same supplied MIDI'):
            verify_archive(data, expected_sha256=sha(data))

    def test_rehashed_archive_rejects_unused_decoy_package(self):
        data = rehashed_decoy_archive(self.sealed.data)
        with self.assertRaisesRegex(ValueError, 'package'):
            verify_archive(data, expected_sha256=sha(data))

    def test_assembly_rejects_missing_extra_or_mismatched_input_bytes(self):
        showcase, files = payloads()
        target = next(iter(files))
        for changed in (
            {name: data for name, data in files.items() if name != target},
            {**files, 'extra.txt': b'x'},
            {**files, target: files[target] + b'x'},
        ):
            with self.assertRaises(ValueError):
                assemble_archive(showcase=showcase, files=changed,
                                 expected_showcase_sha256=showcase.sha256)
        with self.assertRaises(ValueError):
            assemble_archive(showcase=replace(showcase, code_revision='changed'), files=files,
                             expected_showcase_sha256=showcase.sha256)


if __name__ == '__main__':
    unittest.main()
