"""Showcase projection recomputes objective review gates without promoting claims."""
from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import mido
import numpy as np
import soundfile as sf

from aimusic.audio.review_bundle import COMMON_GATES, canonical_bytes
from aimusic.audio.render import registry
from aimusic.audio.showcase_evidence import adapt_evidence
from aimusic.audio.showcase_matrix import generate_groove_conditions, generate_parity_conditions
from tests.test_audio_review_matrix import BACKEND
from tests import test_audio_showcase_tuning as tuning_tests
from tests import test_audio_review_admission as admission_tests


class TestShowcaseEvidence(unittest.TestCase):
    def setUp(self):
        self.helper = admission_tests.TestCandidateAdmission()
        self.helper.setUp()
        self.addCleanup(self.helper.doCleanups)
        self.root = self.helper.root

    def adapt(self):
        return adapt_evidence(self.root, self.helper.request,
                              report_path='evidence/simple-12/admission.json')

    def test_projection_is_canonical_digest_bound_and_explicit_about_nonclaims(self):
        result = self.adapt()
        self.assertEqual(result.candidate, self.helper.read())
        self.assertEqual(result.classification, 'admitted')
        self.assertEqual(result.report.sha256, hashlib.sha256(result.payload).hexdigest())
        self.assertEqual(result.report.size, len(result.payload))
        self.assertEqual(result.payload, canonical_bytes(json.loads(result.payload)))
        metrics = {record.name: record for record in result.records}
        for name in COMMON_GATES:
            record = metrics[name]
            self.assertEqual(record.state, 'event_only' if name == 'events' else 'passed')
            self.assertEqual(record.files, (result.report,))
            self.assertEqual(record.method, 'review-admission/1')
        for name in ('polyphonic_f0', 'rhythm_scorer', 'note_scorer'):
            self.assertEqual(metrics[name].state, 'unmeasured')
        for name in ('clap', 'fad', 'role_recognizability', 'aesthetic_groove', 'mastering',
                     'restyle', 'paid_services', 'production_quality'):
            self.assertEqual(metrics[name].state, 'excluded')
        for record in result.records:
            if record.state in ('unmeasured', 'excluded', 'not_applicable'):
                self.assertEqual((record.method, record.files, dict(record.observations)), (None, (), {}))
        self.assertEqual(metrics['mix_attenuation'].state, 'passed')
        self.assertEqual(metrics['expressive_midi_diff'].state, 'not_applicable')
        self.assertEqual(metrics['reconciliation'].state, 'not_applicable')
        self.assertEqual(metrics['controlled_tuning'].state, 'not_applicable')
        self.assertEqual(metrics['negative_control'].state, 'not_applicable')
        # The projection carries digest identities, not private manifests or cache payloads.
        doc = json.loads(result.payload)
        self.assertEqual(doc['render_sha256'], result.candidate.render.sha256)
        self.assertEqual(doc['source_sha256'], result.candidate.source.sha256)
        self.assertNotIn(str(self.root), result.payload.decode())
        self.assertNotIn('cache_manifest', result.payload.decode())
        self.assertFalse((self.root / result.report.path).exists())

    def test_integrity_source_identity_and_backend_asset_are_recomputed(self):
        for changes in ({'manifest_sha256': 'f' * 64},
                        {'expected_identity': {'midi_sha256': 'f' * 64}},
                        {'expected_backend': 'fluidsynth'},
                        {'expected_asset_sha256': 'f' * 64}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                adapt_evidence(self.root, replace(self.helper.request, **changes),
                               report_path='evidence/bad.json')

    def test_signal_gates_and_attenuation_sum_are_recomputed_despite_reapproved_hashes(self):
        wav = self.root / 'run/stems/rough_mix.wav'
        original = wav.read_bytes()
        for mutation in ('finite_audio', 'alignment', 'bounded_peak', 'expected_signal', 'mix'):
            wav.write_bytes(original)
            pcm, rate = sf.read(wav)
            if mutation == 'finite_audio':
                pcm[10] = np.nan
            elif mutation == 'alignment':
                pcm = pcm[:-1]
            elif mutation == 'bounded_peak':
                pcm[10] = 1
            elif mutation == 'expected_signal':
                pcm[:] = 0
            else:
                pcm *= .5
            sf.write(wav, pcm, rate, subtype='FLOAT')
            self.helper.resign()
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                self.adapt()

    def test_events_routing_and_reconciliation_are_recomputed(self):
        index_path = self.root / 'run/stems/role_index.json'
        index = json.loads(index_path.read_bytes())
        midi = self.root / 'run/stems' / index['stems'][0]['midi']
        original = midi.read_bytes()
        events = mido.MidiFile(midi)
        for track in events.tracks:
            for message in track:
                if message.type == 'note_on':
                    message.velocity = 1
        events.save(midi)
        self.helper.resign()
        with self.assertRaisesRegex(ValueError, 'event'):
            self.adapt()
        midi.write_bytes(original)
        index_path.write_bytes(canonical_bytes({**index, 'roles': {'wrong': []}}))
        self.helper.resign()
        with self.assertRaisesRegex(ValueError, 'routing'):
            self.adapt()
        index_path.write_bytes(canonical_bytes(index))
        self.helper.resign()
        (self.root / 'run/source.reconciliation.json').write_bytes(b'{"passed":true}')
        with self.assertRaisesRegex(ValueError, 'reconciliation'):
            self.adapt()

    def test_fabricated_scorers_are_rejected_instead_of_relabelled_unmeasured(self):
        candidate = self.helper.read()
        measured = next(metric for metric in candidate.render.metrics if metric.name == 'events')
        for name in ('CLAP', 'FAD', 'LUFS', 'rhythm_f_score', 'note_f1', 'polyphonic_f0'):
            metrics = tuple(replace(measured, name=name) if item.name == name else item
                            for item in candidate.render.metrics)
            false = replace(candidate, render=replace(candidate.render, metrics=metrics))
            with self.subTest(name=name), patch('aimusic.audio.showcase_evidence.read_candidate',
                                               return_value=false):
                with self.assertRaisesRegex(ValueError, 'unmeasured'):
                    self.adapt()

    def test_review_admission_rules_are_not_weakened_for_projection(self):
        candidate = self.helper.read()
        for gate in COMMON_GATES:
            metrics = tuple(replace(metric, state='failed') if metric.name == gate else metric
                            for metric in candidate.render.metrics)
            false = replace(candidate, render=replace(candidate.render, metrics=metrics))
            with self.subTest(gate=gate):
                with self.assertRaisesRegex(ValueError, gate):
                    false.render.require_admitted()
                with patch('aimusic.audio.showcase_evidence.read_candidate', return_value=false):
                    with self.assertRaisesRegex(ValueError, gate):
                        self.adapt()


class TestShowcaseExpressiveEvidence(unittest.TestCase):
    def test_package_reconciliation_and_groove_reports_keep_their_distinct_states(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(
                registry._BACKENDS, {'fluidsynth': lambda asset: BACKEND}):
            prepared = tuning_tests.TestShowcaseTuningMatrix().inputs(Path(tmp).resolve())
            runs = {**generate_parity_conditions(prepared), **generate_groove_conditions(prepared)}
            for name, run in runs.items():
                result = adapt_evidence(prepared.work_root, run.request,
                                        report_path=f'evidence/{name}/admission.json')
                metrics = {record.name: record for record in result.records}
                self.assertEqual(metrics['reconciliation'].state,
                                 'passed' if name == 'package-12' else 'not_applicable')
                self.assertEqual(metrics['expressive_midi_diff'].state,
                                 'passed' if name in ('groove-on', 'light-cleanup') else 'not_applicable')
                self.assertEqual(metrics['aesthetic_groove'].state, 'excluded')
            run = runs['groove-on']
            report = run.output / 'source.expressive.mid.diff.json'
            doc = json.loads(report.read_bytes())
            doc['note_diffs'][0]['velocity_out'] += 1
            report.write_bytes(canonical_bytes(doc))
            with self.assertRaisesRegex(ValueError, 'groove report'):
                adapt_evidence(prepared.work_root, run.request, report_path='evidence/altered.json')


if __name__ == '__main__':
    unittest.main()
