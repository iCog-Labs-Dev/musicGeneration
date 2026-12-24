"""Transparent showcase graph contracts; synthetic metadata and media only."""
from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
import hashlib
import io
import json
import math
import struct
import subprocess
import sys
from typing import Any, Literal
import unittest
import wave

from aimusic.audio.showcase_model import (
    MATRIX_REVISION, REQUIRED_CONDITIONS, REQUIRED_LIMITATIONS, AssetRecord, BridgeRecord,
    ConditionRecord, EvidenceRecord, InvocationRecord, OutputRecord,
    RenderRecord, Showcase, ShowcaseFile, SourceRecord, canonical_bytes,
)


MatrixRevision = Literal['aimusic.showcase-matrix/3']
OutputKind = Literal['rough_mix', 'role_stem', 'click', 'expressive_midi',
                     'groove_diff', 'tuning_report']
EvidenceState = Literal['passed', 'failed', 'event_only', 'unmeasured', 'excluded',
                        'not_applicable']


def file(path: str = 'a', data: bytes = b'x') -> ShowcaseFile:
    return ShowcaseFile(path, hashlib.sha256(data).hexdigest(), len(data))


def wav_bytes() -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, 'wb') as stream:
        stream.setparams((1, 2, 8000, 80, 'NONE', 'not compressed'))
        stream.writeframes(struct.pack('<80h', *([1024] * 80)))
    return buffer.getvalue()


CODE_REVISION = 'audio-sha256:' + 'e' * 64


def invocation(asset: AssetRecord, package: str = 'd' * 64,
               matrix_revision: str = MATRIX_REVISION) -> InvocationRecord:
    recipe = hashlib.sha256(canonical_bytes({'matrix_revision': matrix_revision,
                                            'package_sha256': package, 'asset': asset})).hexdigest()
    return InvocationRecord('aimusic.audio.showcase', (
        'generate', '--package', '$PACKAGE', '--soundfont', '$SOUNDFONT',
        '--soundfont-license', '$SOUNDFONT_LICENSE', '--asset-name', asset.name,
        '--asset-approval-reference', asset.approval_reference,
        '--work-root', '$WORK_ROOT', '--out', '$ARCHIVE',
    ), {'PACKAGE': package, 'SOUNDFONT': asset.soundfont_sha256,
        'SOUNDFONT_LICENSE': asset.license_sha256, 'WORK_ROOT': recipe, 'ARCHIVE': recipe})


def render_provenance(renderer: str, tuning: str, transform: str, asset: AssetRecord) -> dict[str, Any]:
    """Complete synthetic identities; never import the optional renderer to fake them."""
    config = {
        'render': {'backend': renderer, 'sample_rate': 8000, 'allow_simple_fallback': False,
                   'allow_environment_soundfont': False,
                   'routing': {role: {'default': renderer, 'microtonal': renderer}
                               for role in ('drums', 'bass', 'comping', 'lead')},
                   'release_tail_sec': .25, 'mix_peak': .9},
        'stages': {name: (name in ('analysis', 'render') or
                          (name == 'expressivization' and transform in ('groove', 'light_cleanup'))) for name in
                   ('analysis', 'expressivization', 'render', 'prompts', 'restyle', 'scoring', 'mixmaster')},
        'paths': {}, 'transformation': transform,
        **({'groove': {'spec': {}, 'light_cleanup': transform == 'light_cleanup'}}
           if transform in ('none', 'groove', 'light_cleanup') else {}),
    }
    pitch = ({'subset': 'rpn0-2-semitones-v1', 'audio_pitch_accuracy': 'unmeasured',
              'notes': [{'track': 1, 'channel': 1, 'tick': 0, 'midi_note': 69, 'wheel': 0, 'hz': 440}]}
             if tuning == 'channel_pitch' else None)
    backend = {
        'application': 'native', 'renderer': renderer, 'fallback': False, 'code_revision': CODE_REVISION,
        'code': [{'module': 'orchestrator.py', 'sha256': 'e' * 64}],
        'renderers': [{
            'requested_backend': renderer, 'effective_backend': renderer, 'fallback_reason': None,
            'required_tuning': tuning, 'soundfont_sha256': asset.soundfont_sha256 if renderer == 'fluidsynth' else None,
            'source_track_index': 1, 'role': 'bass', 'role_source': 'inferred', 'tuning_evidence': pitch,
            'backend': {'name': renderer, 'version': 'synthetic-test', 'code_digest': 'e' * 64,
                        'native_versions': [['engine', 'synthetic-test']], 'settings': [],
                        'capabilities': {'tuning_modes': ['direct_12', 'channel_pitch'],
                                         'revision': 'synthetic-test/1', 'instrument_fidelity': True}},
        }],
    }
    return {'config': config, 'backend': backend,
            'runtime': {'python': '3.12', 'platform': 'test', 'dependencies': {'numpy': 'synthetic-test'}}}


def tuning_observations(name: str) -> dict[str, Any]:
    error = 1.0 if name == 'reference-19' else 25.0
    expected = 440.0
    measured = expected * 2 ** (error / 1200)
    passed = name == 'reference-19'
    failures = [] if passed else [
        'tone tone: 25 cents > 5.0', 'mean: 25 cents > 15.0', 'p95: 25 cents > 15.0',
    ]
    return {
        'windows': [{
            'window': {'name': 'tone', 'start_sample': 0, 'stop_sample': 4000,
                       'expected_hz': expected, 'percussion': False},
            'measured_hz': measured, 'confidence': 1.0, 'exclusion': None,
            'coverage': 1.0, 'absolute_cents': error,
        }],
        'sample_rate': 8000,
        'config': {'min_hz': 40.0, 'max_hz': 2000.0, 'min_confidence': .9,
                   'min_rms': 1e-5, 'max_tone_cents': 5.0,
                   'max_mean_cents': 15.0, 'max_p95_cents': 15.0},
        'controlled': True, 'passed': passed, 'failures': failures,
        'coverage': 1.0, 'mean_abs_cents': error, 'p95_abs_cents': error,
        'evidence': 'controlled_monophonic_audio',
        'polyphonic_accuracy': 'unmeasured',
        'method': 'interpolated-autocorrelation+hann-fft-v2',
        'range_tolerance_bin_fraction': .002,
    }


def example(matrix_revision: MatrixRevision = MATRIX_REVISION) -> Showcase:
    asset = AssetRecord('Approved Synth', 'approved-local-manifest', 'a' * 64, 100, 'b' * 64)
    sources = tuple(SourceRecord(name, ('render_package' if name == 'package-12' else
                                        'imported_midi' if name == 'imported-12' else 'fixture'),
                                 (file(f'sources/{name}/source.mid'),
                                  *((file(f'sources/{name}/expected.json'),)
                                    if name not in ('package-12', 'imported-12') else ())),
                                 {'midi_sha256': file().sha256,
                                  **({'package_sha256': 'd' * 64} if name == 'package-12' else {}),
                                  **({'intent_sha256': file().sha256, 'source_schema': 'aimusic.listening-sources/3',
                                      'composition_id': 'c' * 64}
                                     if name not in ('package-12', 'imported-12') else {}),
                                  'edo': 19 if '19' in name or name == 'flattened-12-control' else 12})
                    for name in ('fixture-12', 'package-12', 'imported-12',
                                 'reference-19', 'multitrack-19', 'flattened-12-control'))
    renders = []
    conditions = []
    for name in REQUIRED_CONDITIONS:
        source = ('package-12' if name == 'package-12' else
                  'imported-12' if name == 'imported-12' else
                  name if name in ('reference-19', 'flattened-12-control') else
                  'multitrack-19' if name == 'multitrack-19' else 'fixture-12')
        classification: Literal['admitted', 'rejected_control'] = (
            'rejected_control' if name == 'flattened-12-control' else 'admitted')
        wav = file(f'media/{name}/rough_mix.wav', wav_bytes())
        event_tuning = ('channel_pitch' if name in ('reference-19', 'multitrack-19')
                        else 'direct_12')
        evidence = []
        for gate in ('integrity', 'source_identity', 'backend_asset', 'finite_audio',
                     'alignment', 'bounded_peak', 'expected_signal', 'events', 'routing'):
            observations = ({'stems': [{'required_tuning': event_tuning}]}
                            if gate == 'events' else {})
            evidence.append(EvidenceRecord(gate, 'event_only' if gate == 'events' else 'passed',
                                           'recomputed', 'showcase-test/1', (wav,), observations))
        evidence_states: tuple[tuple[str, EvidenceState], ...] = (
            ('reconciliation', 'passed' if name == 'package-12' else 'not_applicable'),
            ('controlled_tuning', 'passed' if name == 'reference-19' else
             'failed' if name == 'flattened-12-control' else 'not_applicable'),
            ('negative_control', 'passed' if name == 'flattened-12-control'
             else 'not_applicable'),
            ('expressive_midi_diff', 'passed' if name in ('groove-on', 'light-cleanup')
             else 'not_applicable'),
            ('mix_attenuation', 'passed'),
        )
        for gate, state in evidence_states:
            measured = state in ('passed', 'failed')
            gate_observations: dict[str, Any] = (
                tuning_observations(name)
                if gate == 'controlled_tuning' and measured else {})
            evidence.append(EvidenceRecord(gate, state, 'recomputed',
                                           'showcase-test/1' if measured else None,
                                           (wav,) if measured else (), gate_observations))
        for metric in ('polyphonic_f0', 'rhythm_scorer', 'note_scorer'):
            evidence.append(EvidenceRecord(metric, 'unmeasured', 'not implemented', None, (), {}))
        for metric in ('role_recognizability', 'aesthetic_groove', 'clap', 'fad', 'restyle',
                       'mastering', 'paid_services', 'production_quality'):
            evidence.append(EvidenceRecord(metric, 'excluded', 'not claimed', None, (), {}))
        output_kinds: list[OutputKind] = ['rough_mix']
        if name == 'fluidsynth-12':
            output_kinds += ['role_stem', 'click']
        if name in ('groove-on', 'light-cleanup'):
            output_kinds += ['expressive_midi', 'groove_diff']
        if name in ('reference-19', 'flattened-12-control'):
            output_kinds += ['tuning_report']
        outputs = []
        for kind in output_kinds:
            if kind == 'rough_mix':
                outputs.append(OutputRecord(kind, wav, None, 8000, 80))
            elif kind in ('role_stem', 'click'):
                output_wav = file(f'media/{name}/{kind}.wav', wav_bytes())
                outputs.append(OutputRecord(kind, output_wav,
                                            'bass' if kind == 'role_stem' else None, 8000, 80))
            else:
                suffix = 'mid' if kind == 'expressive_midi' else 'json'
                data = (canonical_bytes(tuning_observations(name))
                        if kind == 'tuning_report' else b'x')
                outputs.append(OutputRecord(kind, file(f'evidence/{name}/{kind}.{suffix}', data),
                                             None, None, None))
        transformation = ('groove' if name == 'groove-on' else
                          'light_cleanup' if name == 'light-cleanup' else
                          'flattened_control' if name == 'flattened-12-control' else 'none')
        provenance = render_provenance('simple' if name == 'simple-12' else 'fluidsynth',
                                       event_tuning, transformation, asset)
        render = RenderRecord(name, source, classification, invocation(asset, matrix_revision=matrix_revision),
                              provenance['config'], provenance['runtime'], provenance['backend'],
                              'channel_pitch' if name in ('reference-19', 'multitrack-19') else 'direct_12',
                              tuple(outputs), tuple(evidence))
        renders.append(render)
        conditions.append(ConditionRecord.fixed(name, classification, name))
    return Showcase('aimusic.showcase/2', matrix_revision, CODE_REVISION, asset,
                    sources, tuple(renders), tuple(conditions),
                    BridgeRecord('unavailable', 'not_installed', '46b3dfe',
                                 "pip install -e '.[audio-bridge]'", ()), REQUIRED_LIMITATIONS)


def decoy_package_document(graph: Showcase, *, substitute: bool = True) -> dict[str, Any]:
    """Untrusted document: invocations bind the unused first package, not package-12."""
    doc = graph.to_dict()
    package = next(source for source in doc['sources'] if source['kind'] == 'render_package')
    decoy = {**package, 'id': 'unused-package'}
    if substitute:
        package['identity'] = {**package['identity'], 'package_sha256': 'f' * 64}
    doc['sources'].insert(0, decoy)
    return doc


class TestShowcaseModel(unittest.TestCase):
    def test_every_condition_has_strict_bounded_canonical_explanations(self):
        graph = example()
        self.assertEqual(graph.schema, 'aimusic.showcase/2')
        self.assertEqual(graph.matrix_revision, 'aimusic.showcase-matrix/3')
        for condition in graph.conditions:
            record = condition.to_dict()
            for field in ('demonstrates', 'included_because'):
                with self.subTest(condition=condition.id, field=field):
                    self.assertIn(field, record)
                    self.assertTrue(record[field].strip())
                    self.assertLessEqual(len(record[field]), 160)
                    self.assertLessEqual(len(record[field].split()), 20)
                    for bad in ('', 'x' * 161, 'unsubstantiated quality claim'):
                        with self.assertRaises(ValueError):
                            ConditionRecord.from_dict({**record, field: bad})
                    missing = dict(record)
                    missing.pop(field)
                    with self.assertRaises(ValueError):
                        ConditionRecord.from_dict(missing)

    def test_current_matrix_identity_and_recipe_cannot_be_relabelled(self):
        graph = example()
        self.assertEqual(MATRIX_REVISION, 'aimusic.showcase-matrix/3')
        self.assertEqual(graph.matrix_revision, MATRIX_REVISION)
        for render in graph.renders:
            render.invocation.validate_bindings(graph.asset, graph.package_source().identity['package_sha256'])
        with self.assertRaises(ValueError):
            replace(graph, matrix_revision='aimusic.showcase-matrix/1')

    def test_channel_pitch_route_allows_only_percussion_to_remain_direct(self):
        graph = example()
        render = next(r for r in graph.renders if r.id == 'multitrack-19')
        event = next(e for e in render.evidence if e.name == 'events')
        for role in ('drums', 'lead'):
            changed = replace(event, observations={'stems': [
                {'role': 'lead', 'required_tuning': 'channel_pitch'},
                {'role': role, 'required_tuning': 'direct_12'}]})
            evidence = tuple(changed if e.name == 'events' else e for e in render.evidence)
            if role == 'drums':
                replace(render, evidence=evidence)
            else:
                with self.assertRaisesRegex(ValueError, 'tuning route'):
                    replace(render, evidence=evidence)

    def test_source_revision_composition_and_required_mapping_cannot_be_mixed(self):
        graph = example()
        for source in graph.sources:
            if source.kind != 'fixture':
                continue
            self.assertEqual(source.identity['source_schema'], 'aimusic.listening-sources/3')
            for field, value in (('source_schema', 'aimusic.listening-sources/2'),
                                 ('composition_id', 'f' * 64)):
                doc = graph.to_dict()
                next(s for s in doc['sources'] if s['id'] == source.id)['identity'][field] = value
                with self.subTest(source=source.id, field=field), self.assertRaises(ValueError):
                    Showcase.from_dict(doc)
        with self.assertRaisesRegex(ValueError, 'mapping'):
            replace(graph, renders=(*graph.renders, replace(graph.renders[0], id='unused')))
        doc = graph.to_dict()
        doc['renders'][-1]['source_id'] = 'reference-19'
        with self.assertRaisesRegex(ValueError, 'mapping'):
            Showcase.from_dict(doc)

    def test_round_trip_is_canonical_frozen_and_deeply_immutable(self):
        showcase = example()
        parsed = Showcase.from_bytes(showcase.to_bytes(), expected_sha256=showcase.sha256)
        self.assertEqual(parsed, showcase)
        self.assertEqual(parsed.to_bytes(), canonical_bytes(parsed.to_dict()))
        with self.assertRaises(FrozenInstanceError):
            parsed.schema = 'other'
        with self.assertRaises(TypeError):
            parsed.renders[0].config['render']['backend'] = 'other'
        changed = replace(showcase, code_revision='other', renders=tuple(
            replace(render, backend={**render.backend, 'code_revision': 'other'}) for render in showcase.renders))
        self.assertNotEqual(changed.sha256, showcase.sha256)

    def test_strict_fields_json_types_numbers_and_bounds(self):
        doc = example().to_dict()
        for field_name in doc:
            changed = dict(doc)
            changed.pop(field_name)
            with self.subTest(field=field_name), self.assertRaises(ValueError):
                Showcase.from_bytes(canonical_bytes(changed))
        with self.assertRaises(ValueError):
            Showcase.from_bytes(b'{"schema":"x","schema":"y"}')
        with self.assertRaises(ValueError):
            Showcase.from_bytes(canonical_bytes({**doc, 'unknown': True}))
        for value in (True, -1, 2**63, math.inf, math.nan):
            with self.subTest(value=value), self.assertRaises(ValueError):
                replace(example().renders[0].outputs[0], frames=value)
        with self.assertRaises(ValueError):
            replace(example(), code_revision='x' * 4097)

    def test_canonical_public_records_require_code_and_renderer_identities(self):
        original = example().renders[0].to_dict()
        for field in ('code_revision', 'code', 'renderers'):
            doc = json.loads(canonical_bytes(original))
            doc['backend'].pop(field)
            data = canonical_bytes(doc)
            with self.subTest(field=field), self.assertRaises(ValueError):
                RenderRecord.from_bytes(data, expected_sha256=hashlib.sha256(data).hexdigest())
        original['backend']['code_revision'] = ''
        with self.assertRaises(ValueError):
            RenderRecord.from_bytes(canonical_bytes(original))

    def test_canonical_invocation_cannot_omit_bindings_and_their_arguments(self):
        original = example().renders[0].invocation.to_dict()
        for name in ('PACKAGE', 'SOUNDFONT', 'SOUNDFONT_LICENSE', 'WORK_ROOT', 'ARCHIVE'):
            doc = json.loads(canonical_bytes(original))
            doc['variables'].pop(name)
            args = doc['arguments']
            index = args.index('$' + name)
            del args[index - 1:index + 1]
            data = canonical_bytes(doc)
            with self.subTest(name=name), self.assertRaises(ValueError):
                InvocationRecord.from_bytes(data, expected_sha256=hashlib.sha256(data).hexdigest())

    def test_rehashing_cannot_bypass_invocation_or_renderer_asset_bindings(self):
        original = example().to_dict()
        for name in ('PACKAGE', 'SOUNDFONT', 'SOUNDFONT_LICENSE', 'WORK_ROOT', 'ARCHIVE', 'renderer_asset'):
            doc = json.loads(canonical_bytes(original))
            if name == 'renderer_asset':
                doc['renders'][1]['backend']['renderers'][0]['soundfont_sha256'] = 'f' * 64
            else:
                # Previously removing this optional key disabled root binding checks.
                doc['renders'][0]['backend'].pop('code_revision')
                doc['renders'][0]['invocation']['variables'][name] = 'f' * 64
            data = canonical_bytes(doc)
            with self.subTest(name=name), self.assertRaises(ValueError):
                Showcase.from_bytes(data, expected_sha256=hashlib.sha256(data).hexdigest())

    def test_rehashing_cannot_hide_contradictory_effective_condition_config(self):
        original = example().to_dict()
        for mutation in ('config-backend', 'routing', 'fallback', 'environment', 'renderer-row',
                         'expressivization', 'cleanup'):
            doc = json.loads(canonical_bytes(original))
            target = next(row for row in doc['renders'] if row['id'] ==
                          ('light-cleanup' if mutation == 'cleanup' else 'fluidsynth-12'))
            if mutation == 'config-backend':
                target['config']['render']['backend'] = 'simple'
            elif mutation == 'routing':
                target['config']['render']['routing']['lead']['default'] = 'simple'
            elif mutation == 'fallback':
                target['config']['render']['allow_simple_fallback'] = True
            elif mutation == 'environment':
                target['config']['render']['allow_environment_soundfont'] = True
            elif mutation == 'renderer-row':
                target['backend']['renderers'][0].update(
                    requested_backend='simple', effective_backend='simple')
            elif mutation == 'expressivization':
                target['config']['stages']['expressivization'] = True
            else:
                target['config']['groove']['light_cleanup'] = False
            data = canonical_bytes(doc)
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                Showcase.from_bytes(data, expected_sha256=hashlib.sha256(data).hexdigest())

    def test_required_bindings_still_match_when_code_identity_is_present(self):
        original = example().to_dict()
        for name in ('PACKAGE', 'SOUNDFONT', 'SOUNDFONT_LICENSE', 'WORK_ROOT', 'ARCHIVE'):
            doc = json.loads(canonical_bytes(original))
            doc['renders'][0]['invocation']['variables'][name] = 'f' * 64
            data = canonical_bytes(doc)
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, 'invocation'):
                Showcase.from_bytes(data, expected_sha256=hashlib.sha256(data).hexdigest())

    def test_unused_decoy_package_cannot_supply_invocation_identity(self):
        for substitute in (False, True):
            doc = decoy_package_document(example(), substitute=substitute)
            data = canonical_bytes(doc)
            with self.subTest(substitute=substitute), self.assertRaisesRegex(ValueError, 'package'):
                Showcase.from_bytes(data, expected_sha256=hashlib.sha256(data).hexdigest())

    def test_package_identity_follows_condition_links_not_record_names_or_order(self):
        doc = example().to_dict()
        for source in doc['sources']:
            if source['id'] == 'package-12':
                source['id'] = 'supplied-source'
        doc['sources'].reverse()
        for render in doc['renders']:
            if render['id'] == 'package-12':
                render['id'] = 'supplied-render'
                render['source_id'] = 'supplied-source'
        for condition in doc['conditions']:
            if condition['id'] == 'package-12':
                condition['render_id'] = 'supplied-render'
        data = canonical_bytes(doc)
        self.assertEqual(Showcase.from_bytes(data).to_bytes(), data)

    def test_package_import_midi_identity_follows_links_not_names_or_order(self):
        doc = example().to_dict()
        supplied = file(data=b'supplied MIDI distinct from fixtures')
        for name in ('package-12', 'imported-12'):
            condition = next(c for c in doc['conditions'] if c['id'] == name)
            render = next(r for r in doc['renders'] if r['id'] == condition['render_id'])
            source = next(s for s in doc['sources'] if s['id'] == render['source_id'])
            source['id'] = 'renamed-source-' + name
            source['identity']['midi_sha256'] = supplied.sha256
            source['files'][0].update(sha256=supplied.sha256, size=supplied.size)
            render.update(id='renamed-render-' + name, source_id=source['id'])
            condition['render_id'] = render['id']
        doc['sources'].reverse()
        doc['renders'].reverse()
        data = canonical_bytes(doc)
        graph = Showcase.from_bytes(data, expected_sha256=hashlib.sha256(data).hexdigest())
        self.assertEqual(graph.to_bytes(), data)
        self.assertEqual(graph.package_source().identity['midi_sha256'], supplied.sha256)

        # Individually valid source bytes and a fresh root hash must not hide a
        # different MIDI on the imported route, even after renaming all links.
        imported = next(s for s in doc['sources'] if s['kind'] == 'imported_midi')
        other = file(data=b'other supplied MIDI')
        imported['identity']['midi_sha256'] = other.sha256
        imported['files'][0].update(sha256=other.sha256, size=other.size)
        SourceRecord.from_dict(imported)
        data = canonical_bytes(doc)
        with self.assertRaisesRegex(ValueError, 'same supplied MIDI'):
            Showcase.from_bytes(data, expected_sha256=hashlib.sha256(data).hexdigest())

    def test_paths_digests_and_vocabularies_are_fixed(self):
        for path in ('../x', '/x', 'C:/x', 'a\\b', 'a//b', './x', 'a/../b', 'a/CON.wav',
                     'a/x.', 'a/x ', 'a:x', 'https://x', 'a/%2e', 'media/a#b.wav', 'media/a?b.wav'):
            with self.subTest(path=path), self.assertRaises(ValueError):
                file(path)
        for digest in ('abc', 'A' * 64, 'g' * 64):
            with self.assertRaises(ValueError):
                ShowcaseFile('a', digest, 1)
        with self.assertRaises(ValueError):
            replace(example().conditions[0], status='almost')
        with self.assertRaises(ValueError):
            replace(example().renders[0].evidence[0], state='claimed')
        with self.assertRaises(ValueError):
            replace(example().renders[0].outputs[0], kind='secret_log')

    def test_cross_record_identity_fixed_matrix_and_control_boundaries(self):
        showcase = example()
        with self.assertRaisesRegex(ValueError, 'conditions'):
            replace(showcase, conditions=showcase.conditions[:-1])
        with self.assertRaisesRegex(ValueError, 'render'):
            replace(showcase, conditions=(replace(showcase.conditions[0], render_id='missing'),
                                          *showcase.conditions[1:]))
        with self.assertRaisesRegex(ValueError, 'source'):
            replace(showcase, renders=(replace(showcase.renders[0], source_id='missing'), *showcase.renders[1:]))
        with self.assertRaisesRegex(ValueError, 'control'):
            replace(showcase, conditions=tuple(replace(c, status='admitted')
                    if c.id == 'flattened-12-control' else c for c in showcase.conditions))
        with self.assertRaisesRegex(ValueError, 'mapping|capability identity'):
            replace(showcase, conditions=(replace(showcase.conditions[0],
                                                  render_id='fluidsynth-12'),
                                          *showcase.conditions[1:]))
        with self.assertRaisesRegex(ValueError, 'bridge'):
            replace(showcase, bridge=replace(showcase.bridge, outputs=(file('bridge/output.wav'),)))

    def test_evidence_states_and_required_limitations_cannot_overclaim(self):
        showcase = example()
        with self.assertRaises(ValueError):
            EvidenceRecord('metric', 'passed', 'measured', None, (), {})
        with self.assertRaises(ValueError):
            EvidenceRecord('metric', 'unmeasured', 'not run', 'method', (file('evidence/a.json'),), {'x': 1})
        with self.assertRaisesRegex(ValueError, 'limitations'):
            replace(showcase, limitations=showcase.limitations[:-1])
        with self.assertRaisesRegex(ValueError, 'polyphonic'):
            changed = list(showcase.renders)
            changed[0] = replace(changed[0], evidence=tuple(e for e in changed[0].evidence
                                                            if e.name != 'polyphonic_f0'))
            replace(showcase, renders=tuple(changed))

    def test_public_metadata_rejects_paths_credentials_and_nonfinite_values(self):
        render = example().renders[0]
        for value in ('/Users/alice/secret', r'C:\Users\alice\secret', 'https://u:p@example.test/x?token=abc',
                      {'nested': float('inf')}, {'password': 'secret'}):
            with self.subTest(value=value), self.assertRaises(ValueError):
                replace(render, config={'render': {'backend': 'simple'},
                                        'transformation': 'none', 'value': value})
        for argument in ('/Users/alice/private.sf2', 'https://u:p@example.test/x?token=abc'):
            with self.assertRaises(ValueError):
                replace(render.invocation, arguments=('generate', argument))

    def test_source_identity_and_unsupported_evidence_cannot_be_fabricated(self):
        source = example().sources[0]
        with self.assertRaisesRegex(ValueError, 'MIDI identity'):
            replace(source, identity={**source.identity, 'midi_sha256': 'f' * 64})
        with self.assertRaisesRegex(ValueError, 'excluded'):
            EvidenceRecord('clap', 'passed', 'claimed', 'fake/1', (file(),), {})

    def test_public_admission_and_tuning_states_cannot_be_rehashed(self):
        showcase = example()
        reference_index = next(index for index, render in enumerate(showcase.renders)
                               if render.id == 'reference-19')
        flattened_index = next(index for index, render in enumerate(showcase.renders)
                               if render.id == 'flattened-12-control')

        def changed_render(index, name, **changes):
            renders = list(showcase.renders)
            evidence = list(renders[index].evidence)
            evidence_index = next(i for i, item in enumerate(evidence) if item.name == name)
            evidence[evidence_index] = replace(evidence[evidence_index], **changes)
            renders[index] = replace(renders[index], evidence=tuple(evidence))
            return tuple(renders)

        with self.assertRaisesRegex(ValueError, 'gate'):
            replace(showcase, renders=changed_render(reference_index, 'integrity', state='failed'))
        with self.assertRaisesRegex(ValueError, 'complete fixed'):
            renders = list(showcase.renders)
            renders[reference_index] = replace(
                renders[reference_index], evidence=tuple(
                    item for item in renders[reference_index].evidence if item.name != 'clap'))
            replace(showcase, renders=tuple(renders))
        with self.assertRaisesRegex(ValueError, 'controlled tuning'):
            replace(showcase, renders=changed_render(
                reference_index, 'controlled_tuning', observations={'coverage': .5,
                                                                    'p95_abs_cents': 2}))
        baseline = next(item for item in showcase.renders[reference_index].evidence
                        if item.name == 'controlled_tuning').observations
        for changed in (
            {**baseline, 'p95_abs_cents': -1},
            {**baseline, 'mean_abs_cents': 100000},
            {**baseline, 'passed': False},
            {**baseline, 'failures': ['tone contradiction']},
        ):
            with self.subTest(observations=changed), self.assertRaisesRegex(
                    ValueError, 'controlled tuning'):
                replace(showcase, renders=changed_render(
                    reference_index, 'controlled_tuning', observations=changed))
        tone_failure = json.loads(canonical_bytes(baseline))
        error = 6.0
        tone_failure['windows'][0]['measured_hz'] = 440 * 2 ** (error / 1200)
        tone_failure['windows'][0]['absolute_cents'] = error
        tone_failure['mean_abs_cents'] = error
        tone_failure['p95_abs_cents'] = error
        tone_failure['failures'] = ['tone tone: 6 cents > 5.0']
        tone_failure['passed'] = False
        with self.assertRaisesRegex(ValueError, 'did not pass'):
            replace(showcase, renders=changed_render(
                reference_index, 'controlled_tuning', observations=tone_failure))
        flattened = next(item for item in showcase.renders[flattened_index].evidence
                         if item.name == 'controlled_tuning').observations
        boundary = json.loads(canonical_bytes(flattened))
        error = 15.0000000005
        boundary['windows'][0]['measured_hz'] = 440 * 2 ** (error / 1200)
        boundary['windows'][0]['absolute_cents'] = error
        boundary['mean_abs_cents'] = error
        boundary['p95_abs_cents'] = error
        boundary['failures'] = ['tone tone: 15 cents > 5.0']
        with self.assertRaisesRegex(ValueError, 'negative control'):
            replace(showcase, renders=changed_render(
                flattened_index, 'controlled_tuning', observations=boundary))
        with self.assertRaisesRegex(ValueError, 'controlled tuning'):
            replace(showcase, renders=changed_render(flattened_index, 'negative_control',
                                                      state='not_applicable', method=None,
                                                      files=(), observations={}))
        renamed = list(showcase.renders)
        reference = renamed[reference_index]
        evidence = tuple(replace(item, state='not_applicable', method=None, files=(),
                                 observations={}) if item.name == 'controlled_tuning' else item
                         for item in reference.evidence)
        renamed[reference_index] = replace(reference, id='renamed-reference', evidence=evidence)
        conditions = tuple(replace(item, render_id='renamed-reference')
                           if item.id == 'reference-19' else item for item in showcase.conditions)
        with self.assertRaisesRegex(ValueError, 'controlled tuning'):
            replace(showcase, renders=tuple(renamed), conditions=conditions)

    def test_import_does_not_load_optional_audio_modules(self):
        program = """
import sys
import aimusic.audio.showcase_model
blocked = [n for n in sys.modules if n == 'numpy' or n == 'soundfile' or n.startswith('aimusic.audio.render') or n == 'aimusic.audio.orchestrator']
assert not blocked, blocked
"""
        subprocess.run([sys.executable, '-c', program], check=True)


if __name__ == '__main__':
    unittest.main()
