"""Bounded tuning showcase contracts using synthetic audio only."""
from __future__ import annotations

from dataclasses import replace
import json

import mido
import numpy as np
import soundfile as sf
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from aimusic.audio.demo_sources import build_source
from aimusic.audio.midi_events import MidiEvents
from aimusic.audio.render import registry
from aimusic.audio.render.registry import MissingRendererResource, RendererCapabilities
from aimusic.audio.review_bundle import canonical_bytes
from aimusic.audio.showcase_evidence import adapt_evidence
from aimusic.audio.showcase_matrix import generate_tuning_conditions, prepare_inputs
from tests.test_audio_entry import _generate_package
from tests.test_audio_review_matrix import BACKEND, synthetic_renderer


class TestShowcaseTuningMatrix(unittest.TestCase):
    def inputs(self, root: Path):
        package = _generate_package(root / 'generated')
        soundfont = root / 'approved.sf2'
        soundfont.write_bytes(b'synthetic test asset')
        license_file = root / 'LICENSE.txt'
        license_file.write_text('synthetic approval', encoding='utf-8')
        return prepare_inputs(root / 'work', archive=root / 'showcase.zip',
                              package=package, soundfont=soundfont,
                              soundfont_license=license_file, asset_name='Asset',
                              approval_reference='approval')

    def test_reference_multitrack_and_flattened_control_have_bounded_states(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(
                registry._BACKENDS, {'fluidsynth': lambda asset: BACKEND}):
            prepared = self.inputs(Path(tmp).resolve())
            runs = generate_tuning_conditions(prepared)
            self.assertEqual(tuple(runs),
                             ('reference-19', 'multitrack-19', 'flattened-12-control'))
            reference = runs['reference-19']
            multitrack = runs['multitrack-19']
            flattened = runs['flattened-12-control']
            states = [{metric.name: metric.state for metric in run.candidate.render.metrics}
                      for run in (reference, multitrack, flattened)]
            self.assertEqual(states[0]['controlled_tuning'], 'passed')
            self.assertEqual(states[1]['controlled_tuning'], 'not_applicable')
            self.assertEqual(states[2]['controlled_tuning'], 'failed')
            self.assertEqual(states[2]['negative_control'], 'passed')
            self.assertTrue(all(row['polyphonic_f0'] == 'unmeasured' for row in states))
            self.assertEqual(flattened.classification, 'rejected_control')
            self.assertEqual(reference.classification, multitrack.classification)
            self.assertTrue(all(renderer['required_tuning'] == 'channel_pitch'
                                for renderer in reference.candidate.render.renderers))
            self.assertEqual({r['role']: r['required_tuning'] for r in multitrack.candidate.render.renderers},
                             {'drums': 'direct_12', 'bass': 'channel_pitch',
                              'comping': 'channel_pitch', 'lead': 'channel_pitch'})
            self.assertTrue(all(renderer['required_tuning'] == 'direct_12'
                                for renderer in flattened.candidate.render.renderers))
            good = next(metric for metric in reference.candidate.render.metrics
                        if metric.name == 'controlled_tuning')
            bad = next(metric for metric in flattened.candidate.render.metrics
                       if metric.name == 'controlled_tuning')
            self.assertEqual(good.evidence[0], bad.evidence[0])
            self.assertEqual(len(good.observations['windows']), 64)
            self.assertEqual(len(bad.observations['windows']), 64)
            self.assertEqual(good.observations['coverage'], 1)
            self.assertEqual(bad.observations['coverage'], 1)
            self.assertGreater(bad.observations['p95_abs_cents'], 15)
            self.assertEqual([run.condition for run in runs.values()
                              if run.classification == 'admitted'],
                             ['reference-19', 'multitrack-19'])
            for name, run in runs.items():
                run.candidate.render.require_admitted()  # Review control admission stays unchanged.
                for media in run.candidate.media:
                    if media.path.endswith('.wav'):
                        with sf.SoundFile(prepared.work_root / media.path) as audio:
                            self.assertEqual((audio.frames, audio.samplerate), (780000, 48000))
                public = adapt_evidence(prepared.work_root, run.request,
                                        report_path=f'evidence/{name}/admission.json')
                self.assertEqual(public.classification, run.classification)
                public_metrics = {record.name: record for record in public.records}
                self.assertEqual(public_metrics['events'].state, 'event_only')
                self.assertEqual(public_metrics['polyphonic_f0'].state, 'unmeasured')
                event_rows = public_metrics['events'].observations['stems']
                self.assertEqual(len(event_rows), len(run.candidate.render.renderers))
                for observed, renderer in zip(event_rows, run.candidate.render.renderers):
                    self.assertEqual(observed['tuning_evidence'], renderer['tuning_evidence'])
                    self.assertEqual(observed['required_tuning'], renderer['required_tuning'])
                self.assertEqual(public_metrics['controlled_tuning'].state,
                                 states[list(runs).index(name)]['controlled_tuning'])
                if name != 'multitrack-19':
                    self.assertEqual(json.loads(public.payload)['intent_sha256'],
                                     good.evidence[0].sha256)
                self.assertFalse(run.candidate.render.effective_config['render']['allow_simple_fallback'])
                self.assertFalse(run.candidate.render.effective_config['stages']['expressivization'])
                for ref in run.source_evidence:
                    ref.read_verified(prepared.work_root)
                if name != 'multitrack-19':
                    report = next(ref for ref in run.candidate.render.reports
                                  if ref.path.endswith('/tuning-check.json'))
                    measured = good if name == 'reference-19' else bad
                    self.assertEqual(report.read_verified(prepared.work_root),
                                     canonical_bytes(measured.observations))
            original = MidiEvents.load(prepared.work_root / reference.request.source)
            flat = MidiEvents.load(prepared.work_root / flattened.request.source)
            self.assertEqual(original.notes, flat.notes)
            self.assertEqual(len(original.events), len(flat.events))
            for before, after in zip(original.events, flat.events):
                self.assertEqual((before.tick, before.track), (after.tick, after.track))
                self.assertEqual(after.message, before.message.copy(pitch=0)
                                 if before.message.type == 'pitchwheel' else before.message)
            poly = MidiEvents.load(prepared.work_root / multitrack.request.source)
            self.assertEqual(len({note.track for note in poly.notes}), 4)
            self.assertGreater(sum(note.start == 0 for note in poly.notes), 1)
            _, intent = build_source('multitrack-19')
            observed = [note for renderer in multitrack.candidate.render.renderers
                        if renderer['tuning_evidence'] is not None
                        for note in renderer['tuning_evidence']['notes']]
            pitched = [note for note in intent['notes'] if note['role'] != 'drums']
            self.assertEqual(len(observed), len(pitched))
            self.assertEqual(len(pitched), 128)
            drums = [note for note in poly.notes if note.channel == 9]
            self.assertEqual([(n.start, n.end, n.pitch, n.velocity) for n in drums],
                             [(n['start_tick'], n['end_tick'], n['drum_key'], n['velocity'])
                              for n in intent['notes'] if n['role'] == 'drums'])
            for target in pitched:
                event = next(row for row in observed
                             if (row['channel'], row['tick']) ==
                             (target['channel'], target['start_tick']))
                self.assertLess(abs(1200 * np.log2(event['hz'] / target['expected_hz'])), 1)
            self.assertTrue(any(ref.path == 'sources/multitrack-19/expected.json'
                                for ref in multitrack.source_evidence))
            # Re-supplied historical reports cannot slide the measurement window.
            report = reference.output / 'tuning-check.json'
            document = json.loads(report.read_bytes())
            document['windows'][0]['window']['start_sample'] += 1
            report.write_bytes(canonical_bytes(document))
            with self.assertRaisesRegex(ValueError, 'tuning report'):
                adapt_evidence(prepared.work_root, reference.request,
                               report_path='evidence/altered.json')

    def test_missing_channel_pitch_capability_never_falls_back(self):
        unsupported = replace(BACKEND, capabilities=RendererCapabilities(('direct_12',)))
        with tempfile.TemporaryDirectory() as tmp, patch.dict(
                registry._BACKENDS, {'fluidsynth': lambda asset: unsupported}):
            prepared = self.inputs(Path(tmp).resolve())
            with self.assertRaisesRegex(ValueError, 'channel_pitch|tuning'):
                generate_tuning_conditions(prepared)
            self.assertFalse(prepared.archive.exists())

    def test_mts_and_shared_channel_sources_are_rejected(self):
        from aimusic.audio import showcase_matrix
        original = showcase_matrix.write_source
        for mutation in ('mts', 'shared-channel'):
            def corrupt(name: str, output: Path, *, seed: int = 11) -> Path:
                path = original(name, output, seed=seed)
                if name == 'multitrack-19':
                    midi = mido.MidiFile(path)
                    if mutation == 'mts':
                        midi.tracks[0].insert(0, mido.Message('sysex', data=(0x7e, 0x7f, 8, 1)))
                    else:
                        for track in midi.tracks:
                            for msg in track:
                                if getattr(msg, 'channel', None) in (3, 4):
                                    msg.channel = 2
                    midi.save(path)
                return path

            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as tmp, patch.dict(
                    registry._BACKENDS, {'fluidsynth': lambda asset: BACKEND}), patch(
                        'aimusic.audio.showcase_matrix.write_source', side_effect=corrupt):
                prepared = self.inputs(Path(tmp).resolve())
                with self.assertRaises(ValueError):
                    generate_tuning_conditions(prepared)
                self.assertFalse(prepared.archive.exists())

    def test_missing_or_altered_reference_targets_fail_without_success(self):
        from aimusic.audio import showcase_matrix
        original = showcase_matrix.write_source
        for mutation in ('missing-file', 'missing-target', 'retarget', 'window', 'missing-window'):
            def corrupt(name: str, output: Path, *, seed: int = 11) -> Path:
                path = original(name, output, seed=seed)
                if name == 'reference-19':
                    target = output / 'expected.json'
                    if mutation == 'missing-file':
                        target.unlink()
                    else:
                        document = json.loads(target.read_bytes())
                        if mutation == 'missing-target':
                            document['notes'][0].pop('expected_hz')
                        elif mutation == 'retarget':
                            document['notes'][0]['expected_hz'] = 440
                            document['windows'][0]['expected_hz'] = 440
                        elif mutation == 'window':
                            document['windows'][0]['start_sample'] += 1
                        else:
                            document['windows'].pop()
                        target.write_bytes(canonical_bytes(document))
                return path

            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as tmp, patch.dict(
                    registry._BACKENDS, {'fluidsynth': lambda asset: BACKEND}), patch(
                        'aimusic.audio.showcase_matrix.write_source', side_effect=corrupt):
                prepared = self.inputs(Path(tmp).resolve())
                with self.assertRaises((ValueError, OSError)):
                    generate_tuning_conditions(prepared)
                self.assertFalse(prepared.archive.exists())

    def test_missing_renderer_and_attempted_substitution_fail_without_fallback(self):
        def missing(asset):
            raise MissingRendererResource('synthetic missing renderer')

        for provider in (missing, lambda asset: replace(BACKEND, name='simple')):
            with self.subTest(provider=provider), tempfile.TemporaryDirectory() as tmp, patch.dict(
                    registry._BACKENDS, {'fluidsynth': provider}):
                prepared = self.inputs(Path(tmp).resolve())
                with self.assertRaises((ValueError, RuntimeError)):
                    generate_tuning_conditions(prepared)
                self.assertFalse(prepared.archive.exists())

    def test_negative_control_requires_full_coverage_and_p95_breach(self):
        for mutation in ('missing-window', 'correct-pitch', 'only-tone-floor-breach'):
            def render(request):
                if request.required_tuning != 'direct_12':
                    return synthetic_renderer(request)
                synthetic_renderer(request)
                pcm, rate = sf.read(request.output_path)
                _, intent = build_source('reference-19')
                for index, (note, window) in enumerate(zip(intent['notes'], intent['windows'])):
                    if mutation == 'missing-window':
                        if index == 0:
                            pcm[window['start_sample']:window['stop_sample']] = 0
                    else:
                        a, b = note['start_tick'] * 50, note['end_tick'] * 50
                        hz = note['expected_hz'] * (2 ** (10 / 1200)
                                                   if mutation == 'only-tone-floor-breach' else 1)
                        pcm[a:b] = .05 * np.sin(2 * np.pi * hz * np.arange(b - a) / rate)
                sf.write(request.output_path, pcm, rate, subtype='FLOAT')
                return request.output_path

            with self.subTest(mutation=mutation), tempfile.TemporaryDirectory() as tmp, patch.dict(
                    registry._BACKENDS, {'fluidsynth': lambda asset: replace(BACKEND, render=render)}):
                prepared = self.inputs(Path(tmp).resolve())
                with self.assertRaisesRegex(ValueError, 'negative control admission'):
                    generate_tuning_conditions(prepared)
                self.assertFalse(prepared.archive.exists())

    def test_false_polyphonic_frequency_claim_is_rejected_not_sanitized(self):
        from aimusic.audio import showcase_matrix
        original = showcase_matrix.read_candidate

        def fabricated(root, request):
            candidate = original(root, request)
            measured = next(metric for metric in candidate.render.metrics if metric.name == 'events')
            metrics = tuple(replace(measured, name='polyphonic_f0')
                            if metric.name == 'polyphonic_f0' else metric
                            for metric in candidate.render.metrics)
            return replace(candidate, render=replace(candidate.render, metrics=metrics))

        with tempfile.TemporaryDirectory() as tmp, patch.dict(
                registry._BACKENDS, {'fluidsynth': lambda asset: BACKEND}), patch(
                    'aimusic.audio.showcase_matrix.read_candidate', side_effect=fabricated):
            prepared = self.inputs(Path(tmp).resolve())
            with self.assertRaisesRegex(ValueError, 'polyphonic_f0|unmeasured'):
                generate_tuning_conditions(prepared)
            self.assertFalse(prepared.archive.exists())


if __name__ == '__main__':
    unittest.main()
