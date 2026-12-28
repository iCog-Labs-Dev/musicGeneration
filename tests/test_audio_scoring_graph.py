"""Complete graph admission and verification use real MIDI-derived targets."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import hashlib
import unittest
from unittest.mock import patch

import numpy as np

from aimusic.audio.scoring.fidelity_model import InputRef, ScoringRequest, canonical_bytes
from aimusic.audio.scoring.profile import FidelityProfile
from aimusic.audio.scoring.graph import produce_report, validate_score_report, activity_coverage
from aimusic.audio.scoring.target_validation import validate_targets
from tests.test_audio_scoring_tuning import targets, signal, RATE
from tests.test_audio_scoring_rhythm import wav


def ref(path: str, payload: bytes, kind: str, role: str | None = None) -> InputRef:
    return InputRef(path, hashlib.sha256(payload).hexdigest(), len(payload), kind, role)


class ScoreGraphTests(unittest.TestCase):
    def fixture(self, *, duration: float = 2.0, percussion: bool = False):
        target = targets(percussion=percussion)
        audio = signal(target, target.notes[0].expected_hz or 440)[:round(duration * RATE)]
        if percussion:
            audio = np.zeros(round(duration * RATE))
            for note in target.notes:
                start = round(note.onset_sec * RATE)
                audio[start:start + 8] = (0.8, -0.7, 0.6, -0.5, 0.4, -0.3, 0.2, -0.1)
        payload = wav(audio)
        manifest = canonical_bytes({'fixture': 'explicit admitted renderer identity'})
        request = ScoringRequest(target.renderer_input, (ref('stem.wav', payload, 'audio',
                                 'drums' if percussion else 'lead'),),
                                 ref('render.json', manifest, 'render_manifest'), FidelityProfile.defaults(),
                                 ('score.targets.json', 'score.report.json'))
        report = produce_report(request, target, {'stem.wav': payload}, source_tracks={'stem.wav': 0})
        return target, request, report

    def test_fixture_peak_clock_does_not_change_report_bytes(self):
        import struct
        from tests.test_audio_scoring_rhythm import sf
        original_write = sf.write
        timestamps = iter((1, 2))

        def write(stream, *args, **kwargs):
            original_write(stream, *args, **kwargs)
            payload = bytearray(stream.getvalue())
            offset = 12
            found = False
            while offset + 8 <= len(payload):
                size = struct.unpack_from('<I', payload, offset + 4)[0]
                if payload[offset:offset + 4] == b'PEAK':
                    struct.pack_into('<I', payload, offset + 12, next(timestamps))
                    found = True
                offset += 8 + size + size % 2
            self.assertTrue(found, 'FLOAT fixture must exercise timestamped PEAK metadata')
            stream.seek(0)
            stream.write(payload)

        with patch.object(sf, 'write', write):
            first = self.fixture()[2]
            second = self.fixture()[2]
        self.assertEqual(first.canonical_bytes(), second.canonical_bytes())

    def test_cold_warm_bytes_and_independent_validation_without_dsp(self):
        target, request, first = self.fixture()
        second = self.fixture()[2]
        self.assertEqual(first.canonical_bytes(), second.canonical_bytes())
        self.assertEqual(first.aggregate.state, 'passed')
        with patch('aimusic.audio.scoring.graph.score_notes', side_effect=AssertionError('DSP')):
            validated = validate_score_report(first.canonical_bytes(), target.canonical_bytes(), request=request)
        self.assertEqual(validated.canonical_bytes(), first.canonical_bytes())
        self.assertIsNone(first.aggregate.ranking)

    def test_target_stub_and_malformed_records_fail_closed(self):
        target = targets()
        validate_targets(target.canonical_bytes())
        for mutate in (
            lambda d: d['notes'][0].update(channel=True),
            lambda d: d['notes'][0].update(expected_hz=-1),
            lambda d: d['notes'][0].update(sounding_end_sec=0),
            lambda d: d['tracks'][0].update(note_ids=[0]),
            lambda d: d['onset_groups'][0].update(note_ids=[1]),
            lambda d: d.update(notes=d['notes'] * 2),
            lambda d: d.update(onset_grouping='nearby'),
        ):
            data = target.to_dict()
            mutate(data)
            with self.subTest(data=data), self.assertRaises(ValueError):
                validate_targets(canonical_bytes(data))
        with self.assertRaises(ValueError):
            validate_targets(canonical_bytes({'schema': 'aimusic.audio-fidelity-targets/1',
                                              'renderer_input': target.renderer_input.to_dict()}))

    def test_coverage_uses_percussion_onset_not_release_or_optional_tail(self):
        target = targets(percussion=True)
        coverage = activity_coverage(target.notes, 1.0, FidelityProfile.defaults())
        self.assertEqual(coverage['required_activity_end_sec'], 1.05)
        self.assertEqual(coverage['state'], 'passed')
        self.assertEqual(self.fixture(duration=1.1, percussion=True)[2].aggregate.state, 'passed')

    def test_passing_metrics_cannot_hide_late_truncation(self):
        target, request, report = self.fixture(duration=1.60)
        self.assertEqual(report.artifacts[0].metrics[0].state, 'passed')
        self.assertEqual(report.aggregate.state, 'failed')
        self.assertEqual(report.graph['analyses']['stem.wav']['coverage']['state'], 'failed')
        validate_score_report(report.canonical_bytes(), target.canonical_bytes(), request=request)

    def test_tampering_with_every_graph_boundary_is_rejected(self):
        target, request, report = self.fixture()
        for mutate in (
            lambda d: d['aggregate'].update(state='failed'),
            lambda d: d['aggregate'].update(ranking=1),
            lambda d: d['request']['output_names'].append('other.json'),
            lambda d: d['scorer'].update(source_sha256='0' * 64),
            lambda d: d['runtime'].update(python='invented'),
            lambda d: d.update(limitations=['quality']),
            lambda d: d['graph']['analyses']['stem.wav']['coverage'].update(required_activity_end_sec=0),
            lambda d: d['graph']['analyses']['stem.wav'].update(source_track_index=9),
            lambda d: d['graph']['analyses']['stem.wav']['pcm'].update(frames=1),
            lambda d: d['artifacts'][0]['metrics'][0]['observations'].update(candidate_count=99),
            lambda d: d['artifacts'][0]['metrics'][0]['observations'].update(matches=[[0, 0], [1, 0]]),
            lambda d: d['artifacts'][0]['metrics'][1]['observations']['extraction']['candidates'][0].update(hz=40),
            lambda d: d['graph']['roles']['lead'].update(state='failed'),
            lambda d: d.update(artifacts=[]),
        ):
            data = deepcopy(report.to_dict())
            mutate(data)
            with self.subTest(data=data), self.assertRaises(ValueError):
                validate_score_report(canonical_bytes(data), target.canonical_bytes(), request=request)
        with self.assertRaises(ValueError):
            validate_score_report(report.canonical_bytes() + b' ', target.canonical_bytes())
        duplicate = report.canonical_bytes().replace(b'"ranking":null', b'"ranking":1,"ranking":null')
        with self.assertRaises(ValueError):
            validate_score_report(duplicate, target.canonical_bytes())
        with self.assertRaises(ValueError):
            validate_score_report(report.canonical_bytes(), target.canonical_bytes() + b' ')

    def test_positive_weight_unsupported_role_is_failed_not_hidden(self):
        target = targets()
        # Changing declared mapping must be done by actual target derivation.
        from aimusic.audio.scoring.targets import derive_targets
        target = derive_targets(target.original.midi, roles={0: 'comping'})
        data = wav(signal(target))
        request = ScoringRequest(target.renderer_input, (ref('stem.wav', data, 'audio', 'comping'),),
                                 ref('render.json', b'{}', 'render_manifest'), FidelityProfile.defaults(),
                                 ('score.targets.json', 'score.report.json'))
        report = produce_report(request, target, {'stem.wav': data}, source_tracks={'stem.wav': 0})
        self.assertEqual(report.aggregate.state, 'failed')
        self.assertEqual(report.artifacts[0].metrics[1].state, 'unmeasured')
        self.assertTrue(report.artifacts[0].metrics[1].required)
        validate_score_report(report.canonical_bytes(), target.canonical_bytes())
        with self.assertRaises(ValueError):
            replace(report, aggregate=replace(report.aggregate, state='passed'))


    def test_near_end_truncation_keeps_both_floors_but_fails_coverage(self):
        from aimusic.audio.scoring.targets import MidiReference, derive_targets
        events = b''
        for index in range(10):
            events += bytes((0 if index == 0 else 48, 0x90, 69, 80))
            events += bytes.fromhex('8110') + bytes((0x80, 69, 0))
        events += bytes.fromhex('00ff2f00')
        midi = bytes.fromhex('4d54686400000006000000010060') + b'MTrk' + len(events).to_bytes(4, 'big') + events
        target = derive_targets(MidiReference(ref('original.mid', midi, 'midi'), midi), roles={0: 'lead'})
        samples = np.zeros(round(9.60 * RATE))
        for note in target.notes:
            start, stop = round(note.onset_sec * RATE), min(len(samples), round(note.sounding_end_sec * RATE))
            samples[start:stop] = .25 * np.sin(2 * np.pi * 440 * np.arange(stop - start) / RATE)
        audio = wav(samples)
        request = ScoringRequest(target.renderer_input, (ref('stem.wav', audio, 'audio', 'lead'),),
                                 ref('render.json', b'{}', 'render_manifest'), FidelityProfile.defaults(),
                                 ('score.targets.json', 'score.report.json'))
        report = produce_report(request, target, {'stem.wav': audio}, source_tracks={'stem.wav': 0})
        self.assertEqual([m.state for m in report.artifacts[0].metrics[:2]], ['passed', 'passed'])
        self.assertEqual(report.aggregate.state, 'failed')
        self.assertEqual(report.graph['roles']['lead']['state'], 'failed')

    def test_compound_tuning_failure_cannot_be_hidden_by_passing_p95(self):
        from tests.test_audio_scoring_tuning import intent
        target = targets()
        hz = target.notes[0].expected_hz
        assert hz is not None
        samples = signal(target, hz)
        first = target.notes[0]
        start, stop = round(first.onset_sec * RATE), round(first.sounding_end_sec * RATE)
        samples[start:stop] = .25 * np.sin(2 * np.pi * hz * 2 ** (6 / 1200) * np.arange(stop - start) / RATE)
        for audio, expected in ((wav(samples), 'failed'), (wav(signal(target, hz)), 'passed'),
                                (wav(np.zeros(2 * RATE)), 'failed')):
            request = ScoringRequest(target.renderer_input, (ref('stem.wav', audio, 'audio', 'lead'),),
                                     ref('render.json', b'{}', 'render_manifest'), FidelityProfile.defaults(),
                                     ('score.targets.json', 'score.report.json'))
            report = produce_report(request, target, {'stem.wav': audio}, source_tracks={'stem.wav': 0},
                                    tuning_intents={'stem.wav': intent(target, hz)})
            metric = report.artifacts[0].metrics[2]
            self.assertEqual(metric.state, expected)
            self.assertEqual(report.aggregate.state, expected)
            if metric.value is not None:
                self.assertLess(metric.value, 15)
            validate_score_report(report.canonical_bytes(), target.canonical_bytes())
            for mutate in (
                lambda d: d['artifacts'][0]['metrics'][2]['observations']['report'].update(coverage=0.5),
                lambda d: d['artifacts'][0]['metrics'][2]['observations']['report'].update(passed=not (expected == 'passed')),
                lambda d: d['artifacts'][0]['metrics'][2]['observations']['report']['windows'][0]['window'].update(expected_hz=440),
                lambda d: d['artifacts'][0]['metrics'][2]['observations']['report']['config'].update(max_mean_cents=15),
                lambda d: d['artifacts'][0]['metrics'][2].update(required=False),
            ):
                data = report.to_dict()
                mutate(data)
                with self.assertRaises(ValueError):
                    validate_score_report(canonical_bytes(data), target.canonical_bytes())

    def test_complete_same_role_stems_are_count_aggregated_and_mix_digest_bound(self):
        from aimusic.audio.scoring.targets import MidiReference, derive_targets
        original = targets().original.midi.payload
        track = original[22:]
        second = track.replace(bytes((0x90,)), bytes((0x91,))).replace(bytes((0x80,)), bytes((0x81,)))
        midi = bytes.fromhex('4d54686400000006000100020060')
        midi += b'MTrk' + len(track).to_bytes(4, 'big') + track
        midi += b'MTrk' + len(second).to_bytes(4, 'big') + second
        target = derive_targets(MidiReference(ref('original.mid', midi, 'midi'), midi), roles={0: 'lead', 1: 'lead'})
        samples = signal(target, target.notes[0].expected_hz or 440)
        audio = wav(samples)
        profile = replace(FidelityProfile.defaults(), weights={'rhythm': .5, 'notes': .5, 'tuning': 0})
        candidates = tuple(ref(path, audio, 'audio', role) for path, role in
                           (('a.wav', 'lead'), ('b.wav', 'lead'), ('mix.wav', 'mix')))
        request = ScoringRequest(target.renderer_input, candidates, ref('render.json', b'{}', 'render_manifest'),
                                 profile, ('score.targets.json', 'score.report.json'))
        report = produce_report(request, target, {c.path: audio for c in candidates},
                                source_tracks={'a.wav': 0, 'b.wav': 1, 'mix.wav': None})
        self.assertEqual(report.aggregate.state, 'passed')
        self.assertEqual(report.graph['roles']['lead']['metrics']['notes']['tp'], 4)
        mix = next(a for a in report.artifacts if a.role == 'mix')
        self.assertEqual(mix.metrics[1].observations['tp'], 4)
        self.assertEqual(len(report.graph['analyses']['mix.wav']['stem_bindings']), 2)
        tampered = report.to_dict()
        tampered['graph']['analyses']['mix.wav']['stem_bindings'][0]['audio_sha256'] = '0' * 64
        with self.assertRaises(ValueError):
            validate_score_report(canonical_bytes(tampered), target.canonical_bytes())
        request = replace(request, candidates=(candidates[-1],))
        missing = produce_report(request, target, {'mix.wav': audio}, source_tracks={'mix.wav': None})
        self.assertEqual(missing.artifacts[0].metrics[1].state, 'unmeasured')
        self.assertEqual(missing.aggregate.state, 'failed')

    def test_verification_binds_local_bytes_and_rederives_target_semantics(self):
        target, request, report = self.fixture()
        audio = wav(signal(target, target.notes[0].expected_hz or 440))
        inputs = {request.reference.path: target.original.midi.payload, 'stem.wav': audio,
                  'render.json': canonical_bytes({'fixture': 'explicit admitted renderer identity'})}
        with patch('aimusic.audio.scoring.graph.load_pcm', side_effect=AssertionError('decoded PCM')):
            validate_score_report(report.canonical_bytes(), target.canonical_bytes(), inputs=inputs)
        for key in tuple(inputs):
            changed = dict(inputs)
            changed[key] += b' '
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_score_report(report.canonical_bytes(), target.canonical_bytes(), inputs=changed)
        # A coherent rewritten target timing still fails against independently derived MIDI.
        forged = target.to_dict()
        forged['notes'][0]['release_sec'] = forged['notes'][0]['sounding_end_sec'] = .74
        with self.assertRaises(ValueError):
            validate_targets(canonical_bytes(forged), expected=target)


    def test_unlabelled_import_keeps_rhythm_but_cannot_hide_note_requirements(self):
        from aimusic.audio.scoring.targets import derive_targets
        target = derive_targets(targets().original.midi)
        audio = wav(signal(target, target.notes[0].expected_hz or 440))
        request = ScoringRequest(target.renderer_input, (ref('stem.wav', audio, 'audio'),),
                                 ref('render.json', b'{}', 'render_manifest'), FidelityProfile.defaults(),
                                 ('score.targets.json', 'score.report.json'))
        report = produce_report(request, target, {'stem.wav': audio}, source_tracks={'stem.wav': 0})
        self.assertEqual(report.artifacts[0].metrics[0].state, 'passed')
        self.assertEqual(report.artifacts[0].metrics[1].state, 'unmeasured')
        self.assertEqual(report.aggregate.state, 'failed')

    def test_producer_rederives_targets_instead_of_trusting_mutated_records(self):
        target, request, _ = self.fixture()
        forged = replace(target, notes=(replace(target.notes[0], release_sec=.74, sounding_end_sec=.74),
                                        target.notes[1]))
        validate_targets(forged.canonical_bytes())  # structurally plausible, not the renderer's timing
        audio = wav(signal(target, target.notes[0].expected_hz or 440))
        with self.assertRaisesRegex(ValueError, 'semantics'):
            produce_report(request, forged, {'stem.wav': audio}, source_tracks={'stem.wav': 0})

    def test_coverage_tolerance_boundary_is_independent_of_release_tail(self):
        target = targets()
        profile = FidelityProfile.defaults()
        end = max(n.sounding_end_sec for n in target.notes)
        boundary = end - profile.tolerances['activity_tolerance_sec']
        self.assertEqual(activity_coverage(target.notes, boundary, profile)['state'], 'passed')
        self.assertEqual(activity_coverage(target.notes, boundary - 1e-5, profile)['state'], 'failed')
        self.assertEqual(activity_coverage(target.notes, end, profile)['state'], 'passed')

    def test_package_target_graph_preserves_original_track_roles(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from tests.test_audio_fidelity_targets import TestFidelityTargets
        from aimusic.audio.scoring.targets import OriginalReference, derive_targets
        with TemporaryDirectory() as directory:
            package = TestFidelityTargets().package(Path(directory))
            original = OriginalReference.from_package_snapshot(package.root)
            target = derive_targets(original.midi, original=original)
            validate_targets(target.canonical_bytes())
            forged = target.to_dict()
            forged['tracks'][0]['role'] = 'bass'
            for row in forged['notes']:
                row['role'] = 'bass'
            with self.assertRaises(ValueError):
                validate_targets(canonical_bytes(forged))


if __name__ == '__main__':
    unittest.main()
