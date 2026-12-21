"""Canonical reference targets: MIDI evidence, never candidate-waveform estimates."""
from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
import hashlib
import inspect
import io
import json
from pathlib import Path
import tempfile
import unittest

import mido

from aimusic.audio.scoring.fidelity_model import InputRef, canonical_bytes
from aimusic.audio.scoring.targets import (
    BoundDocument, MidiReference, OriginalReference, Transformation, derive_targets,
)
from aimusic.core.core_types import NoteEvent, Score
from aimusic.core.diagnostics import RunManifest
from aimusic.core.render_package import write_render_package
from aimusic.render.midi_render import render_midi
from aimusic.theory.edo import EDO
from aimusic.core.config import EDOConfig


def midi_bytes(midi):
    buffer = io.BytesIO()
    midi.save(file=buffer)
    return buffer.getvalue()


def ref(payload, path='renderer.mid', kind='midi'):
    return InputRef(path, hashlib.sha256(payload).hexdigest(), len(payload), kind)


def reference(midi, path='renderer.mid'):
    payload = midi_bytes(midi)
    return MidiReference(ref(payload, path), payload)


def document(value, path='transform.json'):
    payload = canonical_bytes(value)
    return BoundDocument(ref(payload, path, 'json'), payload)


def fixture(midi_type=1):
    midi = mido.MidiFile(type=midi_type, ticks_per_beat=480)
    conductor = [mido.MetaMessage('set_tempo', tempo=500000),
                 mido.MetaMessage('set_tempo', tempo=1000000, time=480)]
    notes = [mido.MetaMessage('track_name', name='lead'),
             mido.Message('control_change', control=64, value=127),
             mido.Message('note_on', note=60, velocity=80, time=240),
             mido.Message('note_on', note=64, velocity=90),
             mido.Message('note_off', note=60, time=240),
             mido.Message('note_on', note=64, velocity=0),
             mido.Message('control_change', control=64, value=0, time=240),
             mido.Message('note_on', note=67, velocity=100),
             mido.Message('note_off', note=67, time=240)]
    if midi_type == 0:
        # Same absolute events as type 1; conductor first at equal ticks.
        absolute = []
        for stream_id, stream in enumerate((conductor, notes)):
            tick = 0
            for order, msg in enumerate(stream):
                tick += msg.time
                absolute.append((tick, stream_id, order, msg))
        last = 0
        track = mido.MidiTrack()
        for tick, _, _, msg in sorted(absolute, key=lambda row: row[:3]):
            track.append(msg.copy(time=tick - last))
            last = tick
        midi.tracks.append(track)
    else:
        midi.tracks.extend((mido.MidiTrack(conductor), mido.MidiTrack(notes)))
    return midi


class TestFidelityTargets(unittest.TestCase):
    def test_ppqn_tempo_sustain_and_exact_onset_groups(self):
        for kind, track in ((0, 0), (1, 1)):
            with self.subTest(midi_type=kind):
                source = reference(fixture(kind))
                target = derive_targets(source, roles={track: 'lead'})
                rows = target.to_dict()['notes']
                self.assertEqual([r['onset_sec'] for r in rows], [0.25, 0.25, 1.0])
                self.assertEqual([r['release_sec'] for r in rows], [0.5, 0.5, 1.5])
                self.assertEqual([r['sounding_end_sec'] for r in rows], [1.0, 1.0, 1.5])
                self.assertEqual([r['source_track_index'] for r in rows], [track] * 3)
                self.assertEqual(target.to_dict()['onset_groups'], [
                    {'tick': 240, 'onset_sec': 0.25, 'note_ids': [0, 1]},
                    {'tick': 720, 'onset_sec': 1.0, 'note_ids': [2]},
                ])
                self.assertEqual(rows[0]['midi_key'], 60)
                self.assertAlmostEqual(rows[0]['expected_hz'], 261.6255653005986)
                self.assertEqual(target.to_dict()['tracks'][0]['role_source'], 'explicit_import_mapping')

    def test_groups_do_not_merge_nearby_expressive_onsets_by_tolerance(self):
        midi = fixture()
        midi.tracks[1][3].time = 1
        midi.tracks[1][4].time -= 1
        groups = derive_targets(reference(midi)).to_dict()['onset_groups']
        self.assertEqual([g['tick'] for g in groups], [240, 241, 720])

    def test_imported_roles_are_explicit_not_inferred_from_names_or_programs(self):
        source = reference(fixture())
        target = derive_targets(source).to_dict()
        self.assertIsNone(target['tracks'][0]['role'])
        self.assertEqual(target['tracks'][0]['role_source'], 'unavailable')
        self.assertEqual(target['original']['kind'], 'imported_midi')
        self.assertEqual(target['original']['documents'], [])
        self.assertEqual(target['original']['intended_lattice'], 'unknown')
        self.assertIn('imported_midi_has_no_score_or_controlled_tuning_intent', target['limitations'])
        self.assertEqual(derive_targets(source, roles={1: 'comp'}).to_dict()['tracks'][0]['role'], 'comping')

    def test_documented_direct_reference_schema_is_generated(self):
        documentation = (Path(__file__).parents[1] / 'docs' / 'audio-fidelity-scoring.md').read_text(
            encoding='utf-8')
        self.assertIn('`aimusic.audio-fidelity-targets/1`', documentation)
        generated = derive_targets(reference(fixture()), roles={1: 'lead'}).to_dict()
        self.assertEqual(generated['schema'], 'aimusic.audio-fidelity-targets/1')
        self.assertEqual(set(generated), {
            'schema', 'renderer_input', 'original', 'transformations', 'midi_type',
            'ticks_per_beat', 'notes', 'tracks', 'onset_groups', 'onset_grouping',
            'limitations',
        })

    def test_percussion_keeps_keys_without_frequency_targets(self):
        midi = fixture(0)
        for msg in midi.tracks[0]:
            if hasattr(msg, 'channel'):
                msg.channel = 9
        target = derive_targets(reference(midi), roles={0: 'drums'}).to_dict()
        self.assertEqual([n['midi_key'] for n in target['notes']], [60, 64, 67])
        self.assertTrue(all(n['expected_hz'] is None and n['pitch_mode'] == 'percussion'
                            for n in target['notes']))
        with self.assertRaisesRegex(ValueError, 'percussion|role'):
            derive_targets(reference(midi), roles={0: 'lead'})

    def test_multiple_source_tracks_keep_shared_role_identity(self):
        midi = fixture()
        second = mido.MidiTrack(msg.copy() for msg in midi.tracks[1])
        for msg in second:
            if hasattr(msg, 'channel'):
                msg.channel = 1
        midi.tracks.append(second)
        target = derive_targets(reference(midi), roles={2: 'lead', 1: 'lead'}).to_dict()
        self.assertEqual([t['source_track_index'] for t in target['tracks']], [1, 2])
        self.assertEqual(target['onset_groups'][0]['note_ids'], [0, 1, 2, 3])

    def test_supported_channel_pitch_state_is_independent_event_evidence(self):
        midi = mido.MidiFile(type=0, ticks_per_beat=480)
        track = mido.MidiTrack()
        for control, value in ((101, 0), (100, 0), (6, 2), (38, 0), (101, 127), (100, 127)):
            track.append(mido.Message('control_change', channel=1, control=control, value=value))
        track.extend([mido.Message('pitchwheel', channel=1, pitch=2048),
                      mido.Message('note_on', channel=1, note=69, velocity=100),
                      mido.Message('note_off', channel=1, note=69, time=480),
                      mido.Message('pitchwheel', channel=1, pitch=-2048),
                      mido.Message('note_on', channel=1, note=69, velocity=100),
                      mido.Message('note_off', channel=1, note=69, time=480)])
        midi.tracks.append(track)
        target = derive_targets(reference(midi), roles={0: 'lead'}).to_dict()
        self.assertEqual([n['wheel'] for n in target['notes']], [2048, -2048])
        self.assertAlmostEqual(target['notes'][0]['expected_hz'], 440 * 2 ** (0.5 / 12))
        self.assertEqual(target['notes'][0]['pitch_mode'], 'channel_pitch')
        self.assertEqual(target['original']['intended_lattice'], 'unknown')
        track.insert(8, mido.Message('pitchwheel', channel=1, pitch=1024))
        with self.assertRaisesRegex(ValueError, 'channel_pitch'):
            derive_targets(reference(midi))

    def test_retained_type_zero_and_one_canonical_target_hashes(self):
        # Captured before baseline reconciliation; no target schema/bytes migration.
        for kind, track, expected in (
            (0, 0, '4e22929b640424f09ef4c82d1dd26e43d810c49a39ea1cd44deec22bcdf86d9f'),
            (1, 1, '1e64005ee8d85ba450be543751b4455b6fe0c5c8d5721a4374cde1d74ea19df8'),
        ):
            with self.subTest(midi_type=kind):
                self.assertEqual(derive_targets(reference(fixture(kind)), roles={track: 'lead'}).sha256,
                                 expected)

    def test_deterministic_frozen_bytes_and_candidate_independence(self):
        source = reference(fixture())
        roles = {1: 'lead'}
        first = derive_targets(source, roles=roles)
        before = first.canonical_bytes()
        roles[1] = 'bass'
        exported = first.to_dict()
        exported['notes'][0]['onset_sec'] = 999
        self.assertEqual(first.canonical_bytes(), before)
        second = derive_targets(source, roles={1: 'lead'})
        self.assertEqual(before, second.canonical_bytes())
        self.assertEqual(first.sha256, hashlib.sha256(before).hexdigest())
        self.assertEqual(first.sha256, second.sha256)
        with self.assertRaises(FrozenInstanceError):
            first.notes = ()
        self.assertFalse(any('candidate' in name or 'audio' in name for name in inspect.signature(derive_targets).parameters))
        with tempfile.TemporaryDirectory() as tmp:
            candidate = Path(tmp) / 'candidate.wav'
            for payload in (b'silence', b'corrupted audio'):
                candidate.write_bytes(payload)
                self.assertEqual(derive_targets(source, roles={1: 'lead'}).sha256, first.sha256)

    def test_unsupported_and_contradictory_references_reject(self):
        for type_, ppqn in ((2, 480), (1, -24)):
            midi = fixture()
            midi.type, midi.ticks_per_beat = type_, ppqn
            with self.subTest(type=type_, ppqn=ppqn), self.assertRaises(ValueError):
                derive_targets(reference(midi))
        source = reference(fixture())
        for roles in ({99: 'lead'}, {True: 'lead'}, {1: 'mix'}, {1: 'unknown'}, {1: 'drums'}):
            with self.subTest(roles=roles), self.assertRaises(ValueError):
                derive_targets(source, roles=roles)
        midi = fixture()
        midi.tracks[1].insert(0, mido.MetaMessage('set_tempo', tempo=750000))
        with self.assertRaisesRegex(ValueError, 'Conflicting'):
            derive_targets(reference(midi))
        midi = fixture()
        midi.tracks[1].insert(0, mido.Message('sysex', data=(0x7e, 0x7f, 8, 1)))
        with self.assertRaisesRegex(ValueError, 'tuning|unsupported'):
            derive_targets(reference(midi))
        with self.assertRaisesRegex(ValueError, 'identity|digest'):
            MidiReference(replace(source.identity, sha256='0' * 64), source.payload)

    def test_unmodeled_note_lifetime_controls_reject(self):
        for control in (66, 69, 120, 121, 123, 124, 125, 126, 127):
            midi = fixture()
            midi.tracks[1].insert(4, mido.Message('control_change', control=control, value=127))
            with self.subTest(control=control), self.assertRaisesRegex(ValueError, 'unsupported.*control'):
                derive_targets(reference(midi))

    def test_ambiguous_or_unpaired_notes_and_unreleased_sustain_reject(self):
        midi = fixture()
        midi.tracks[1].insert(3, mido.Message('note_on', note=60, velocity=80))
        with self.assertRaisesRegex(ValueError, 'overlapping'):
            derive_targets(reference(midi))
        midi = fixture()
        midi.tracks[1][5].time += midi.tracks[1][4].time
        del midi.tracks[1][4]
        with self.assertRaisesRegex(ValueError, 'unmatched'):
            derive_targets(reference(midi))
        midi = fixture()
        midi.tracks[1] = mido.MidiTrack(m for m in midi.tracks[1] if m.type != 'control_change' or m.value != 0)
        with self.assertRaisesRegex(ValueError, 'sustain'):
            derive_targets(reference(midi))

    def test_bound_documents_reject_nonfinite_duplicate_and_mismatched_evidence(self):
        for payload in (b'{"x":NaN}', b'{"x":1,"x":2}', b'[]', b'not json'):
            with self.subTest(payload=payload), self.assertRaises(ValueError):
                BoundDocument(ref(payload, 'bad.json', 'json'), payload)
        with self.assertRaisesRegex(ValueError, 'digest'):
            BoundDocument(ref(b'{}', 'bad.json', 'json'), b'{ }')
        source = reference(fixture())
        with self.assertRaisesRegex(ValueError, 'contradicts'):
            Transformation(source.identity.sha256, '0' * 64, (document({'input_sha256': '1' * 64}),))

    def test_package_19edo_keeps_original_lattice_separate_from_event_pitch(self):
        with tempfile.TemporaryDirectory() as tmp:
            package = self.package(Path(tmp), edo=19)
            original = OriginalReference.from_package_snapshot(package.root)
            target = derive_targets(original.midi, original=original).to_dict()
            self.assertEqual(target['notes'][0]['pitch_mode'], 'channel_pitch')
            self.assertIsInstance(target['notes'][0]['wheel'], int)
            tuning = next(d['value'] for d in target['original']['documents'] if d['identity']['kind'] == 'tuning')
            self.assertEqual(tuning['edo'], 19)
            score = next(d['value'] for d in target['original']['documents'] if d['identity']['kind'] == 'score')
            self.assertEqual(score['note_events'][0]['h'], 60)
            self.assertNotEqual(target['notes'][0]['midi_key'], 60)

    def test_imported_transform_chain_binds_original_without_inventing_score(self):
        original = OriginalReference('imported_midi', reference(fixture(), 'original.mid'))
        midi = fixture()
        midi.tracks[1][2].time += 10
        rendered = reference(midi)
        transform = Transformation(original.midi.identity.sha256, rendered.identity.sha256,
                                   (document({'stage': 'expressivization'}),))
        target = derive_targets(rendered, original=original, transformations=(transform,))
        self.assertEqual(target.to_dict()['original']['midi'], original.midi.identity.to_dict())
        self.assertEqual(target.to_dict()['original']['documents'], [])
        self.assertAlmostEqual(target.notes[0].onset_sec, 250 / 960)
        self.assertNotEqual(target.sha256, derive_targets(rendered).sha256)

    def package(self, root, edo=12):
        score = Score(note_events=(NoteEvent(ton=240, toff=720, h=60, v=0.8, track='lead'),))
        path = root / 'source.mid'
        render_midi(score, EDO(EDOConfig(n=edo, base_tuning=0, pitch_bend_range=2)), str(path))
        if edo != 12:
            # Complete the explicit RPN0/null subset supported by the renderer.
            midi = mido.MidiFile(path)
            for control in (101, 100):
                midi.tracks[0].insert(-1, mido.Message('control_change', channel=1, control=control, value=127))
            midi.save(path)
        return write_render_package(root, score=score, midi_path=path,
                                    manifest=RunManifest(seed=1, config_dump={}), edo=edo)

    def two_role_package(self, root):
        score = Score(note_events=(
            NoteEvent(ton=0, toff=240, h=48, v=0.8, track='bass'),
            NoteEvent(ton=240, toff=480, h=72, v=0.8, track='lead'),
        ))
        path = root / 'two-role.mid'
        render_midi(score, EDO(EDOConfig(n=12, base_tuning=0, pitch_bend_range=2)), str(path))
        return write_render_package(root, score=score, midi_path=path,
                                    manifest=RunManifest(seed=2, config_dump={}), edo=12)

    def test_package_metadata_and_transform_are_bound_but_timing_is_rendered(self):
        with tempfile.TemporaryDirectory() as tmp:
            package = self.package(Path(tmp))
            original = OriginalReference.from_package_snapshot(package.root)
            midi = mido.MidiFile(file=io.BytesIO(original.midi.payload))
            # Shift the whole note interval without changing its duration.
            next(msg for msg in midi.tracks[1] if msg.type == 'note_on').time += 48
            expressive = reference(midi, 'expressive.mid')
            provenance = document({'stage': 'expressivization', 'offset_ticks': 48})
            transform = Transformation(original.midi.identity.sha256, expressive.identity.sha256, (provenance,))
            targets = derive_targets(expressive, original=original, transformations=(transform,))
            data = targets.to_dict()
            self.assertEqual(data['notes'][0]['onset_sec'], 0.3)
            self.assertEqual(data['notes'][0]['release_sec'], 0.8)
            self.assertEqual(data['tracks'][0]['role_source'], 'structure.json')
            self.assertEqual(data['original']['source_hash'], package.source_hash)
            self.assertEqual(data['original']['package_hash'], package.content_hash)
            docs = {d['identity']['kind']: d for d in data['original']['documents']}
            self.assertEqual(set(docs), {'score', 'structure', 'tuning', 'manifest', 'reconciliation'})
            self.assertEqual(docs['score']['value']['note_events'][0]['ton'], 240)
            self.assertTrue(docs['reconciliation']['value']['passed'])
            self.assertEqual(data['transformations'][0]['documents'][0]['identity']['sha256'], provenance.identity.sha256)
            self.assertEqual(data['renderer_input'], expressive.identity.to_dict())
            # No reopening original files during pure target derivation.
            package.score_path.unlink()
            self.assertEqual(derive_targets(expressive, original=original, transformations=(transform,)).sha256, targets.sha256)
            with self.assertRaisesRegex(ValueError, 'transformation'):
                derive_targets(expressive, original=original)
            with self.assertRaisesRegex(ValueError, 'transformation'):
                derive_targets(expressive, original=original, transformations=(replace(transform, input_sha256='0' * 64),))
            with self.assertRaisesRegex(ValueError, 'role'):
                derive_targets(expressive, original=original, transformations=(transform,), roles={1: 'bass'})

    def test_invalid_package_and_imported_metadata_cannot_claim_original_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            package = self.package(Path(tmp))
            package.tuning_path.write_text('{}', encoding='utf-8')
            with self.assertRaises(ValueError):
                OriginalReference.from_package_snapshot(package.root)
        source = reference(fixture())
        with self.assertRaisesRegex(ValueError, 'imported'):
            OriginalReference('imported_midi', source, (document({'passed': True}),))
        with self.assertRaisesRegex(ValueError, 'document|provenance'):
            Transformation(source.identity.sha256, '0' * 64, ())

    def test_transformed_tracks_cannot_swap_authoritative_roles(self):
        with tempfile.TemporaryDirectory() as tmp:
            package = self.two_role_package(Path(tmp))
            original = OriginalReference.from_package_snapshot(package.root)
            midi = mido.MidiFile(file=io.BytesIO(original.midi.payload))
            self.assertGreaterEqual(len(midi.tracks), 3)
            midi.tracks[1], midi.tracks[2] = midi.tracks[2], midi.tracks[1]
            expressive = reference(midi, 'swapped.mid')
            transform = Transformation(original.midi.identity.sha256, expressive.identity.sha256,
                                       (document({'stage': 'expressivization'}),))
            with self.assertRaisesRegex(ValueError, 'track identity|track name'):
                derive_targets(expressive, original=original, transformations=(transform,))

    def test_reconciliation_cannot_manufacture_track_authority(self):
        with tempfile.TemporaryDirectory() as tmp:
            package = self.two_role_package(Path(tmp))
            original = OriginalReference.from_package_snapshot(package.root)
            report_doc = next(d for d in original.documents if d.identity.kind == 'reconciliation')

            def rebuilt(value):
                payload = canonical_bytes(value)
                changed = BoundDocument(ref(payload, report_doc.identity.path, 'reconciliation'), payload)
                documents = tuple(changed if d is report_doc else d for d in original.documents)
                return replace(original, documents=documents)

            malformed = json.loads(report_doc.payload)
            malformed['checks'] = [{}]
            with self.assertRaisesRegex(ValueError, 'reconciliation'):
                rebuilt(malformed)

            swapped = json.loads(report_doc.payload)
            left, right = swapped['tracks'][:2]
            left['source_track_index'], right['source_track_index'] = (
                right['source_track_index'], left['source_track_index'])
            with self.assertRaisesRegex(ValueError, 'track identity'):
                rebuilt(swapped)

    def test_beatstate_evidence_cannot_remain_caller_mutable(self):
        with tempfile.TemporaryDirectory() as tmp:
            original = OriginalReference.from_package_snapshot(self.package(Path(tmp)).root)
            with self.assertRaisesRegex(ValueError, 'beatstates'):
                replace(original, beatstates=bytearray(original.beatstates))


if __name__ == '__main__':
    unittest.main()

