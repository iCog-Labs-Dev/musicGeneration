"""Allowlisted, digest-bound reproduction records, without local/private data."""
from __future__ import annotations

from dataclasses import replace
import hashlib
import importlib
import io
import json
from pathlib import Path
import re
import struct
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from aimusic.audio.render import registry
from aimusic.audio.showcase_archive import assemble_archive, verify_archive
from aimusic.audio.showcase_matrix import (
    generate_base_conditions, generate_groove_conditions,
    generate_parity_conditions, generate_tuning_conditions,
)
from aimusic.audio.showcase_model import (
    MATRIX_REVISION, ConditionRecord, InvocationRecord, Showcase, ShowcaseFile,
)
from aimusic.audio.showcase_pages import render_readme
from tests.test_audio_review_matrix import BACKEND
from tests.test_audio_showcase_model import example
from tests.test_audio_showcase_pages import markdown_links
from tests import test_audio_showcase_tuning as tuning_tests


class TestPublicProvenanceRejection(unittest.TestCase):
    def test_embedded_paths_credentials_and_private_metadata_are_rejected(self):
        render = example().renders[0]
        for value in ('--soundfont=/Users/alice/private.sf2', r'--out=C:\Users\alice\audio',
                      r'\\server\private\file', 'Bearer abcdef', 'api_key=abcdef'):
            with self.subTest(value=value), self.assertRaises(ValueError):
                replace(render.invocation, arguments=('generate', value))
        with self.assertRaises(ValueError):
            replace(render.evidence[0], observations={'/Users/alice/path': 1})
        for key in ('reviewer', 'assignments', 'findings', 'blind_map', 'cache', 'soundfont_bytes'):
            with self.subTest(key=key), self.assertRaises(ValueError):
                replace(render, runtime={**render.runtime, key: 'private'})

    def test_midi_names_reject_paths_emails_and_reviewer_text(self):
        import mido
        from aimusic.audio.showcase_provenance import _public_midi

        for kind in ('track_name', 'instrument_name'):
            for name in ('/Users/alice/private.mid', r'C:\Users\alice\private.mid',
                         'source:/Users/alice/private.mid', 'alice@example.test',
                         'Reviewed by Alice: approved take'):
                midi = mido.MidiFile()
                midi.tracks.append(mido.MidiTrack([mido.MetaMessage(kind, name=name)]))
                stream = io.BytesIO()
                midi.save(file=stream)
                with self.subTest(kind=kind, name=name), self.assertRaisesRegex(ValueError, 'metadata'):
                    _public_midi(stream.getvalue())

    def test_midi_names_accept_only_documented_generated_vocabulary(self):
        import mido
        from aimusic.audio.showcase_provenance import _public_midi

        for kind in ('track_name', 'instrument_name'):
            for name in ('Conductor', 'default', '12-EDO Export', '19-EDO Export',
                         'fixture-12', 'reference-19', 'multitrack-19',
                         'reference', 'drums', 'bass', 'comping', 'lead'):
                midi = mido.MidiFile()
                midi.tracks.append(mido.MidiTrack([mido.MetaMessage(kind, name=name)]))
                stream = io.BytesIO()
                midi.save(file=stream)
                with self.subTest(kind=kind, name=name):
                    _public_midi(stream.getvalue())

    def test_public_midi_rejects_unparsed_smf_bytes(self):
        from aimusic.audio.showcase_provenance import _public_midi

        header = b'MThd' + struct.pack('>IHHH', 6, 1, 1, 480)
        end = b'\x00\xff\x2f\x00'
        track = b'MTrk' + struct.pack('>I', len(end)) + end
        private = b'reviewer=Alice alice@example.test'
        private_events = b'\x00\xff\x01' + bytes([len(private)]) + private + end
        private_track = b'MTrk' + struct.pack('>I', len(private_events)) + private_events
        # Known meta decoders can also discard excess bytes in their payloads.
        excess_end = b'\x00\xff\x2f' + bytes([len(private)]) + private
        mutations = {
            'appended-private-track': header + track + private_track,
            'trailing-private-data': header + track + private,
            'extra-header-payload': b'MThd' + struct.pack('>I', 6 + len(private)) + header[8:] + private + track,
            'short-header': b'MThd' + struct.pack('>I', 5) + header[8:13] + track,
            'zero-declared-tracks': header[:10] + b'\x00\x00' + header[12:] + track,
            'missing-declared-track': header[:10] + b'\x00\x02' + header[12:] + track,
            'short-track': header + b'MTrk' + struct.pack('>I', len(end) - 1) + end,
            'long-track': header + b'MTrk' + struct.pack('>I', len(end) + 1) + end,
            'empty-track': header + b'MTrk' + struct.pack('>I', 0),
            'ignored-meta-payload': header + b'MTrk' + struct.pack('>I', len(excess_end)) + excess_end,
        }
        for name, data in mutations.items():
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, 'SMF'):
                _public_midi(data)

    def test_public_midi_accepts_complete_generated_smf_framing(self):
        from aimusic.audio.showcase_provenance import _public_midi

        track = b'MTrk\x00\x00\x00\x04\x00\xff\x2f\x00'
        for format_id, count in ((0, 1), (1, 1), (1, 2)):
            data = b'MThd' + struct.pack('>IHHH', 6, format_id, count, 480) + track * count
            with self.subTest(format=format_id, count=count):
                _public_midi(data)

    def test_only_bound_semantic_variables_are_permitted(self):
        for args, variables in ((('generate', '$UNKNOWN'), {'PACKAGE': 'a' * 64}),
                                (('generate', '$PACKAGE'), {}),
                                (('generate', '$PACKAGE'), {'PACKAGE': 'a' * 64, 'UNUSED': 'b' * 64})):
            with self.subTest(args=args, variables=variables), self.assertRaises(ValueError):
                InvocationRecord('aimusic.audio.showcase', args, variables)

    def test_soundfont_cache_reviewer_and_license_members_are_forbidden(self):
        for name in ('media/asset.sf2', 'media/asset.sf3', 'cache/run.json',
                     'evidence/reviewer.json', 'evidence/blind_map.json',
                     'evidence/findings.json', 'sources/LICENSE.txt'):
            with self.subTest(name=name), self.assertRaises(ValueError):
                ShowcaseFile(name, 'a' * 64, 1)

    def test_provenance_fields_are_allowlisted_and_disguised_assets_rejected(self):
        graph = example()
        render = graph.renders[0]
        for field in ('config', 'runtime', 'backend'):
            with self.subTest(field=field), self.assertRaises(ValueError):
                replace(render, **{field: {**getattr(render, field), 'arbitrary': 'payload'}})
        with self.assertRaises(ValueError):
            replace(graph.sources[0], identity={**graph.sources[0].identity, 'arbitrary': 'payload'})
        with self.assertRaises(ValueError):
            replace(graph, asset=replace(graph.asset, soundfont_sha256=graph.renders[0].outputs[0].file.sha256))



class TestProvenanceCapture(unittest.TestCase):
    def setUp(self):
        self.module = importlib.import_module('aimusic.audio.showcase_provenance')
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        self.inputs = tuning_tests.TestShowcaseTuningMatrix().inputs(self.root)
        patcher = patch.dict(registry._BACKENDS, {'fluidsynth': lambda asset: BACKEND})
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_all_conditions_capture_exact_public_identity_and_readme_links(self):
        runs = {**generate_base_conditions(self.inputs), **generate_parity_conditions(self.inputs),
                **generate_groove_conditions(self.inputs), **generate_tuning_conditions(self.inputs)}
        revision = self.module.capture_code_revision()
        self.assertRegex(revision, r'(git:[0-9a-f]{40}\+)?audio-sha256:[0-9a-f]{64}')
        captures = [self.module.capture_native(self.inputs, run, code_revision=revision)
                    for run in runs.values()]
        sources, files = {}, {}
        for capture, run in zip(captures, runs.values()):
            sources[capture.source.id] = capture.source
            for name, data in capture.files:
                if name in files:
                    self.assertEqual(files[name], data)
                files[name] = data
            render = capture.render
            self.assertEqual(render.id, run.condition)
            self.assertEqual(render.backend['code_revision'], revision)
            self.assertEqual(render.runtime['python'], run.candidate.render.runtime['python'])
            self.assertEqual(render.runtime['platform'], run.candidate.render.runtime['platform'])
            for dep, version in run.candidate.render.runtime['dependencies'].items():
                self.assertEqual(render.runtime['dependencies'][dep], version)
            if run.condition in ('groove-on', 'light-cleanup'):
                self.assertTrue(render.runtime['dependencies']['pydantic'])
            self.assertTrue(render.runtime['dependencies']['numpy'])
            self.assertTrue(render.backend['code'])
            self.assertEqual(render.backend['renderers'], run.candidate.render.renderers)
            self.assertEqual(render.config['render'], run.candidate.render.effective_config['render'])
            self.assertEqual(render.config['stages'], run.candidate.render.effective_config['stages'])
            self.assertEqual(render.invocation.variables['SOUNDFONT'], self.inputs.asset.soundfont_sha256)
            self.assertEqual(render.invocation.variables['SOUNDFONT_LICENSE'], self.inputs.asset.license_sha256)
            self.assertEqual(render.invocation.variables['PACKAGE'],
                             runs['package-12'].candidate.source.identity['package_hash'])
            variables = set(re.findall(r'\$([A-Z][A-Z0-9_]*)', ' '.join(render.invocation.arguments)))
            self.assertEqual(variables, set(render.invocation.variables))
            self.assertEqual(render.tuning_route, 'channel_pitch' if run.condition in
                             ('reference-19', 'multitrack-19') else 'direct_12')
        base = example()
        graph = Showcase(base.schema, MATRIX_REVISION, revision, self.inputs.asset,
                         tuple(sources.values()), tuple(c.render for c in captures),
                         tuple(ConditionRecord.fixed(c.render.id, c.render.classification, c.render.id)
                               for c in captures), base.bridge, base.limitations)
        for mutation in ('code', 'asset', 'package'):
            render = graph.renders[0]
            if mutation == 'code':
                changed = {**render.backend, 'code': [{'arbitrary': 'payload'}]}
                with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                    replace(render, backend=changed)
            else:
                variables = {**render.invocation.variables,
                             'SOUNDFONT' if mutation == 'asset' else 'PACKAGE': 'f' * 64}
                altered = replace(render, invocation=replace(render.invocation, variables=variables))
                with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                    replace(graph, renders=(altered, *graph.renders[1:]))
        self.assertEqual(graph.asset.approval_reference, 'approval')
        self.assertEqual(graph.asset.license_sha256,
                         hashlib.sha256(self.inputs.soundfont_license.read_bytes()).hexdigest())
        package = next(s for s in graph.sources if s.kind == 'render_package')
        imported = next(s for s in graph.sources if s.kind == 'imported_midi')
        self.assertEqual(package.identity['midi_sha256'], imported.identity['midi_sha256'])
        for ref in graph.references():
            self.assertEqual(ref.sha256, hashlib.sha256(files[ref.path]).hexdigest())
            self.assertEqual(ref.size, len(files[ref.path]))
        sealed = assemble_archive(showcase=graph, files=files, expected_showcase_sha256=graph.sha256)
        verified = verify_archive(sealed.data, expected_sha256=sealed.sha256)
        members = dict(verified.members)
        self.assertEqual(Showcase.from_bytes(members['showcase.json']), graph)
        self.assertEqual(members['README.md'], render_readme(graph))
        self.assertEqual(json.loads(members['manifest.json'])['schema'], 'aimusic.showcase-archive/3')
        self.assertFalse(any(name.casefold().endswith('.html') for name in members))
        self.assertEqual(graph.matrix_revision, 'aimusic.showcase-matrix/3')
        for source_id in ('fixture-12', 'reference-19', 'multitrack-19', 'flattened-12-control'):
            source = sources[source_id]
            midi, intent = (members[f'sources/{source_id}/{name}']
                            for name in ('source.mid', 'expected.json'))
            self.assertEqual(source.identity['midi_sha256'], hashlib.sha256(midi).hexdigest())
            self.assertEqual(source.identity['intent_sha256'], hashlib.sha256(intent).hexdigest())
            self.assertEqual(json.loads(intent)['schema'], 'aimusic.listening-sources/3')
            self.assertEqual(source.identity['source_schema'], 'aimusic.listening-sources/3')
            self.assertEqual(source.identity['composition_id'], json.loads(intent)['composition_id'])
            self.assertEqual(source.identity['composition_id'], sources['fixture-12'].identity['composition_id'])
            self.assertTrue(all('logical_note_id' in row and 'scale_degree' in row
                                for row in json.loads(intent)['notes']))
        links = markdown_links(members['README.md'])
        self.assertEqual(links, {ref.path for ref in graph.references()} | {'showcase.json', 'manifest.json'})
        self.assertTrue(links <= set(members))
        for data in members.values():
            self.assertNotIn(str(self.root).encode(), data)
            self.assertNotEqual(data, self.inputs.soundfont.read_bytes())
            self.assertNotEqual(data, self.inputs.soundfont_license.read_bytes())
        self.assertFalse(any('cache' in path or path.endswith('.sf2') for path in members))

    def test_simple_native_generation_captures_portable_code_module_names(self):
        run = generate_base_conditions(self.inputs)['simple-12']
        capture = self.module.capture_native(
            self.inputs, run, code_revision=self.module.capture_code_revision())
        modules = [row['module'] for row in capture.render.backend['code']]
        self.assertTrue(modules)
        self.assertFalse(any('\\' in name for name in modules))

    def test_capture_reverifies_original_source_output_and_asset_pins(self):
        run = generate_base_conditions(self.inputs)['simple-12']
        output = run.output / 'stems/rough_mix.wav'
        output.write_bytes(output.read_bytes() + b'changed')
        with self.assertRaises(ValueError):
            self.module.capture_native(self.inputs, run, code_revision=self.module.capture_code_revision())
        self.assertFalse(self.inputs.archive.exists())

    def test_public_source_payload_does_not_silently_copy_private_fields(self):
        run = generate_base_conditions(self.inputs)['simple-12']
        bad = replace(run.candidate.source, identity={**run.candidate.source.identity,
                                                     'reviewer': 'private reviewer'})
        run = replace(run, candidate=replace(run.candidate, source=bad))
        with self.assertRaises(ValueError):
            self.module.capture_native(self.inputs, run, code_revision=self.module.capture_code_revision())

    def test_source_midi_with_private_text_is_rejected_before_export(self):
        import mido
        from aimusic.audio import showcase_matrix
        original = showcase_matrix.write_source

        def contaminated(name, directory):
            path = original(name, directory)
            midi = mido.MidiFile(path)
            midi.tracks[0].append(mido.MetaMessage('text', text='api_key=private-test-value'))
            midi.save(path)
            return path

        with patch('aimusic.audio.showcase_matrix.write_source', side_effect=contaminated):
            run = generate_base_conditions(self.inputs)['simple-12']
        with self.assertRaisesRegex(ValueError, 'credential|private|metadata'):
            self.module.capture_native(self.inputs, run, code_revision=self.module.capture_code_revision())

    def test_named_source_midi_is_checked_before_native_export(self):
        import mido
        from aimusic.audio import showcase_matrix
        original = showcase_matrix.write_source

        for kind in ('track_name', 'instrument_name'):
            def contaminated(name, directory):
                path = original(name, directory)
                midi = mido.MidiFile(path)
                if kind == 'track_name':
                    midi.tracks[0][0] = mido.MetaMessage(kind, name='alice@example.test')
                else:
                    midi.tracks[0].insert(0, mido.MetaMessage(kind, name='alice@example.test'))
                midi.save(path)
                return path

            inputs = tuning_tests.TestShowcaseTuningMatrix().inputs(self.root / kind)
            with patch('aimusic.audio.showcase_matrix.write_source', side_effect=contaminated):
                run = generate_base_conditions(inputs)['simple-12']
            with self.subTest(kind=kind), self.assertRaisesRegex(ValueError, 'metadata'):
                self.module.capture_native(inputs, run, code_revision=self.module.capture_code_revision())
            self.assertFalse(inputs.archive.exists())

    def test_appended_private_track_is_rejected_before_native_export(self):
        from aimusic.audio import showcase_matrix
        original = showcase_matrix.write_source

        def contaminated(name, directory):
            path = original(name, directory)
            private = b'\x00\xff\x01\x07private\x00\xff\x2f\x00'
            path.write_bytes(path.read_bytes() + b'MTrk' + struct.pack('>I', len(private)) + private)
            return path

        with patch('aimusic.audio.showcase_matrix.write_source', side_effect=contaminated):
            run = generate_base_conditions(self.inputs)['simple-12']
        with self.assertRaisesRegex(ValueError, 'SMF'):
            self.module.capture_native(self.inputs, run, code_revision=self.module.capture_code_revision())
        self.assertFalse(self.inputs.archive.exists())

    def test_capture_refuses_a_revision_that_does_not_identify_running_code(self):
        run = generate_base_conditions(self.inputs)['simple-12']
        with self.assertRaisesRegex(ValueError, 'revision'):
            self.module.capture_native(self.inputs, run, code_revision='wrong-revision')

    def test_provenance_import_preserves_optional_boundaries(self):
        subprocess.run([sys.executable, '-c', '''
import sys
import aimusic.audio.showcase_provenance
assert not any(n in sys.modules for n in ('numpy', 'soundfile', 'm2a', 'aimusic.audio.orchestrator'))
'''], check=True)


if __name__ == '__main__':
    unittest.main()
