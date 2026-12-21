"""Asset-free monophonic note fidelity and corruption acceptance."""
from dataclasses import replace
import hashlib
import itertools
import unittest
from unittest.mock import patch

import numpy as np

from aimusic.audio.scoring.fidelity_model import _validate_profile_metric
from aimusic.audio.scoring.profile import FidelityProfile
from aimusic.audio.scoring.targets import NoteTarget
from aimusic.audio.scoring.notes import (
    NoteCandidate, NoteDSPConfig, StemNoteBinding, BoundStemNotes,
    classify_note_domain, extract_notes, match_notes, score_notes,
    aggregate_role_notes, aggregate_mix_notes,
)


SR = 16000
PROFILE = FidelityProfile.defaults()


def target(index=0, onset=0.1, end=0.4, hz=220.0, track=1, role='lead'):
    return NoteTarget(index, track, role, 0, 57, 90, int(onset * 960),
                      int(end * 960), int(end * 960), onset, end, end,
                      'direct_12', 0, hz)


def synth(notes, duration=1.8, harmonics=(1.0,), envelope='flat'):
    """Independent analytic oscillator; no production renderer or estimator."""
    signal = np.zeros(round(duration * SR))
    for note in notes:
        start, stop = round(note.onset_sec * SR), round(note.sounding_end_sec * SR)
        stop = min(stop, len(signal))
        if stop <= start:
            continue
        time = np.arange(stop - start) / SR
        tone = sum(amplitude * np.sin(2 * np.pi * note.expected_hz * harmonic * time)
                   for harmonic, amplitude in enumerate(harmonics, 1))
        env = np.ones(len(time))
        if envelope == 'ramp':
            env = np.minimum(1.0, time / 0.015) * np.minimum(1.0, (len(time) / SR - time) / 0.025)
        elif envelope == 'decay':
            env = np.exp(-3 * time)
        signal[start:stop] += 0.2 * tone * env
    return signal


class DomainTests(unittest.TestCase):
    def test_reference_overlap_uses_sounding_end_and_half_open_intervals(self):
        a, b = target(), target(1, 0.4, 0.7)
        self.assertEqual(classify_note_domain((a, b), 'lead').state, 'supported')
        overlap = replace(a, sounding_end_sec=0.41)
        domain = classify_note_domain((overlap, b), 'lead')
        self.assertEqual((domain.state, domain.polyphony), ('unmeasured', 2))

    def test_simultaneous_notes_refused_before_dsp_even_with_larger_profile_limit(self):
        notes = (target(), target(1, hz=330))
        with patch('aimusic.audio.scoring.notes.extract_notes', side_effect=AssertionError('DSP called')):
            result = score_notes(np.zeros(SR), SR, notes, role='lead',
                                 profile=replace(PROFILE, max_polyphony=8))
        self.assertEqual(result.state, 'unmeasured')
        self.assertIsNone(result.f1)
        self.assertFalse(result.admitted)

    def test_roles_empty_missing_pitch_and_out_of_range(self):
        for notes, role, reason in (
            ((), 'lead', 'empty_reference'),
            ((target(),), None, 'unsupported_role'),
            ((target(role='comping'),), 'comping', 'unsupported_role'),
            ((replace(target(), expected_hz=None),), 'lead', 'unsupported_pitch'),
            ((target(hz=39.9),), 'lead', 'frequency_range'),
        ):
            with self.subTest(reason=reason):
                result = classify_note_domain(notes, role)
                self.assertEqual((result.state, result.reason), ('unmeasured', reason))
        drum = replace(target(role='drums'), channel=9, pitch_mode='percussion', expected_hz=None)
        self.assertEqual(classify_note_domain((drum,), 'drums').state, 'not_applicable')

    def test_reference_identity_and_malformed_intervals_fail_closed(self):
        for notes in ((target(), target()), (replace(target(), sounding_end_sec=float('nan')),),
                      (replace(target(), sounding_end_sec=0.05),),
                      (target(), target(1, 0.7, 0.9, track=2))):
            with self.subTest(notes=notes), self.assertRaises(ValueError):
                classify_note_domain(notes, 'lead')

    def test_candidate_declared_polyphony_cannot_pass(self):
        result = score_notes(synth((target(),)), SR, (target(),), role='lead', candidate_polyphony=2)
        self.assertEqual(result.state, 'unmeasured')


class ExtractionTests(unittest.TestCase):
    def test_fixed_spectral_peak_and_harmonic_fundamental(self):
        for harmonics in ((1.0,), (0.08, 1.0, 0.6), (1.0, 0.5, 0.25, 0.125)):
            with self.subTest(harmonics=harmonics):
                extracted = extract_notes(synth((target(),), harmonics=harmonics), SR)
                self.assertEqual(len(extracted.candidates), 1)
                candidate = extracted.candidates[0]
                self.assertLess(abs(1200 * np.log2(candidate.hz / 220)), 10)
                self.assertGreaterEqual(candidate.confidence, 0.75)

    def test_envelopes_and_timbres_pass_and_repeat_exactly(self):
        refs = (target(), target(1, 0.65, 0.95, 330), target(2, 1.2, 1.55, 440))
        for envelope in ('flat', 'ramp', 'decay'):
            for harmonics in ((1.0,), (0.08, 1.0, 0.6)):
                with self.subTest(envelope=envelope, harmonics=harmonics):
                    signal = synth(refs, envelope=envelope, harmonics=harmonics)
                    a = score_notes(signal, SR, refs, role='lead')
                    b = score_notes(signal, SR, refs, role='lead')
                    self.assertEqual(a.to_dict(), b.to_dict())
                    self.assertEqual((a.state, a.true_positive, a.false_positive, a.false_negative),
                                     ('passed', 3, 0, 0))
                    self.assertTrue(a.admitted)

    def test_segmentation_includes_extra_content_outside_reference_windows(self):
        refs = (target(), target(1, 0.4, 0.7, 330))
        candidate = refs + (target(2, 1.1, 1.4, 440),)
        report = score_notes(synth(candidate), SR, refs, role='lead')
        self.assertEqual((report.true_positive, report.false_positive, report.false_negative), (2, 1, 0))

    def test_unresolved_extra_activity_cannot_keep_a_perfect_admitted_score(self):
        ref = target()
        for extra in (target(1, 0.8, 1.1, 3000), target(1, 0.8, 0.81, 440)):
            with self.subTest(extra_hz=extra.expected_hz, duration=extra.sounding_end_sec - extra.onset_sec):
                report = score_notes(synth((ref, extra)), SR, (ref,), role='lead')
                self.assertGreater(report.false_positive, 0)
                self.assertLess(report.f1, 1.0)
                self.assertFalse(report.admitted)
        noisy = synth((ref,))
        noisy[round(0.8 * SR):round(1.1 * SR)] = np.random.default_rng(9).normal(
            0, 0.1, round(0.3 * SR))
        report = score_notes(noisy, SR, (ref,), role='lead')
        self.assertGreater(report.false_positive, 0)
        self.assertFalse(report.admitted)

    def test_rearticulated_same_pitch_is_two_segments(self):
        refs = (target(), target(1, 0.5, 0.8))
        self.assertEqual(score_notes(synth(refs), SR, refs, role='lead').true_positive, 2)

    def test_frequency_edges_are_inclusive_and_not_clamped(self):
        config = NoteDSPConfig()
        for hz in (config.min_hz, config.max_hz):
            with self.subTest(hz=hz):
                ref = target(end=0.7, hz=hz)
                result = score_notes(synth((ref,)), SR, (ref,), role='lead')
                self.assertEqual(result.true_positive, 1)
        ref = target(end=0.7, hz=220)
        result = score_notes(synth((replace(ref, expected_hz=2010),)), SR, (ref,), role='lead')
        self.assertEqual(result.true_positive, 0)
        self.assertIn('frequency_range', result.extraction.exclusions)

    def test_edges_short_activity_and_low_confidence_diagnostics(self):
        ref = target(onset=0, end=0.5)
        evidence = extract_notes(synth((ref,), duration=0.5), SR)
        self.assertGreater(evidence.edge_frames, 0)
        short = extract_notes(synth((target(end=0.11),)), SR)
        self.assertIn('short_segment', short.exclusions)
        rng = np.random.default_rng(314)
        noise = extract_notes(rng.normal(0, 0.1, SR), SR)
        self.assertIn('low_confidence', noise.exclusions)

    def test_supported_rates_keep_clean_note_pitch_and_timing(self):
        ref = target()
        for rate in (8000, 22050, 44100, 48000, 96000):
            signal = np.zeros(rate)
            start, end = round(ref.onset_sec * rate), round(ref.sounding_end_sec * rate)
            signal[start:end] = 0.2 * np.sin(2 * np.pi * 220 * np.arange(end - start) / rate)
            with self.subTest(rate=rate):
                self.assertEqual(score_notes(signal, rate, (ref,), role='lead').true_positive, 1)

    def test_configuration_resource_bounds(self):
        for kwargs in ({'window_sec': 1000}, {'hop_sec': 1e-12},
                       {'range_epsilon_hz': 100}, {'max_duration_sec': 601}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                NoteDSPConfig(**kwargs)

    def test_input_bounds_finite_pcm_and_stereo_mono(self):
        mono = synth((target(),))
        stereo = np.column_stack((mono, mono))
        self.assertEqual(extract_notes(mono, SR).to_dict(), extract_notes(stereo, SR).to_dict())
        for pcm, rate in (([float('nan')], SR), (np.zeros((10, 3)), SR), ([], SR),
                          ([2.0], SR), ([0.0], 2000), ([0.0], True), (np.array([1 + 2j]), SR)):
            with self.subTest(rate=rate), self.assertRaises(ValueError):
                extract_notes(pcm, rate)

    def test_metric_projection_uses_canonical_report_counts(self):
        evidence = score_notes(synth((target(),)), SR, (target(),), role='lead')
        metric = evidence.metric(required=True)
        self.assertEqual(tuple(metric.observations[key] for key in ('tp', 'fp', 'fn')),
                         (1, 0, 0))


class MatchingTests(unittest.TestCase):
    def test_matching_all_tolerance_boundaries_and_duplicates(self):
        ref = target()
        tol = PROFILE.tolerances
        exact = NoteCandidate(ref.onset_sec + tol['onset_tolerance_sec'],
                              ref.sounding_end_sec + tol['activity_tolerance_sec'],
                              ref.expected_hz * 2 ** (tol['pitch_tolerance_cents'] / 1200), 1.0)
        counts = match_notes((ref,), (exact, exact), PROFILE)
        self.assertEqual((counts.true_positive, counts.false_positive, counts.false_negative), (1, 1, 0))
        self.assertAlmostEqual(counts.f1, 2 / 3)
        for bad in (replace(exact, onset_sec=exact.onset_sec + 1e-5),
                    replace(exact, end_sec=exact.end_sec + 1e-5),
                    replace(exact, hz=exact.hz * 2 ** (1 / 1200))):
            self.assertEqual(match_notes((ref,), (bad,), PROFILE).true_positive, 0)

    def test_one_to_one_maximum_cardinality_not_greedy_loss(self):
        refs = (target(), target(1, 0.14, 0.4))
        candidates = (NoteCandidate(0.12, 0.4, 220, 1), NoteCandidate(0.06, 0.4, 220, 1))
        self.assertEqual(match_notes(refs, candidates, PROFILE).true_positive, 2)

    def test_independent_exhaustive_assignment_oracle(self):
        # Enumerate all assignments rather than reuse production graph traversal.
        for onsets in itertools.product((0.06, 0.1, 0.14, 0.18), repeat=3):
            refs = (target(), target(1, 0.14, 0.4), target(2, 0.18, 0.4))
            candidates = tuple(NoteCandidate(onset, 0.4, 220, 1) for onset in onsets)
            best = 0
            for assignment in itertools.product((-1, 0, 1, 2), repeat=3):
                used = [index for index in assignment if index >= 0]
                if len(used) != len(set(used)):
                    continue
                if all(index < 0 or abs(ref.onset_sec - candidates[index].onset_sec) <= 0.050000001
                       for ref, index in zip(refs, assignment)):
                    best = max(best, len(used))
            self.assertEqual(match_notes(refs, candidates, PROFILE).true_positive, best)

    def test_empty_counts_no_division_by_zero(self):
        empty = match_notes((), (), PROFILE)
        self.assertEqual((empty.precision, empty.recall, empty.f1), (0.0, 0.0, 0.0))
        no_candidate = match_notes((target(),), (), PROFILE)
        self.assertEqual((no_candidate.true_positive, no_candidate.false_negative), (0, 1))


class CorruptionTests(unittest.TestCase):
    def test_metric_adapter_satisfies_shared_profile_count_contract(self):
        ref = target()
        result = score_notes(synth((ref,)), SR, (ref,), role='lead')
        metric = result.metric(required=True)
        _validate_profile_metric(metric, PROFILE)
        self.assertEqual(metric.observations['tp'], 1)
        unsupported = score_notes(np.zeros(SR), SR, (ref, target(1, hz=330)), role='lead')
        metric = unsupported.metric(required=True)
        _validate_profile_metric(metric, PROFILE)
        self.assertEqual(metric.state, 'unmeasured')

    def test_deletion_insertion_substitution_silence_strictly_degrade_f1(self):
        refs = (target(), target(1, 0.65, 0.95, 330), target(2, 1.2, 1.55, 440))
        baseline = score_notes(synth(refs), SR, refs, role='lead')
        mutations = {
            'deletion': (refs[:-1], (2, 0, 1)),
            'insertion': (refs + (target(3, 1.6, 1.75, 550),), (3, 1, 0)),
            'substitution': ((refs[0], replace(refs[1], expected_hz=370), refs[2]), (2, 1, 1)),
            'silence': ((), (0, 0, 3)),
        }
        for name, (notes, counts) in mutations.items():
            with self.subTest(name=name):
                measured = score_notes(synth(notes), SR, refs, role='lead')
                self.assertEqual((measured.true_positive, measured.false_positive, measured.false_negative), counts)
                self.assertLess(measured.f1, baseline.f1)

    def test_near_end_truncation_fails_coverage_with_otherwise_passing_f1(self):
        refs = tuple(target(i, 0.1 + i * 0.4, 0.35 + i * 0.4, 220 + i * 20) for i in range(10))
        signal = synth(refs, duration=4.2)
        truncated = signal[:round(3.79 * SR)]
        measured = score_notes(truncated, SR, refs, role='lead')
        self.assertGreaterEqual(measured.f1, PROFILE.floors['notes_f1'])
        self.assertEqual(measured.state, 'passed')
        self.assertFalse(measured.activity_covered)
        self.assertFalse(measured.admitted)

    def test_optional_release_tail_not_required(self):
        ref = target()
        result = score_notes(synth((ref,), duration=0.4), SR, (ref,), role='lead')
        self.assertTrue(result.activity_covered)
        self.assertTrue(result.admitted)


class AggregationTests(unittest.TestCase):
    def bound(self, track, refs, candidate_refs):
        evidence = score_notes(synth(candidate_refs, duration=5), SR, refs, role='lead')
        return BoundStemNotes(track, f'stems/{track}.wav', 'a' * 64, 'b' * 64, 'lead', evidence)

    def test_source_track_counts_aggregate_before_f1(self):
        one = (target(track=1),)
        nine = tuple(target(i, 0.1 + i * 0.4, 0.35 + i * 0.4, track=2) for i in range(9))
        stems = (self.bound(1, one, one), self.bound(2, nine, ()))
        roles = aggregate_role_notes(stems)
        result = roles['lead']
        self.assertEqual((result.true_positive, result.false_positive, result.false_negative), (1, 0, 9))
        self.assertAlmostEqual(result.f1, 2 / 11)
        self.assertNotEqual(result.f1, 0.5)
        with self.assertRaises(ValueError):
            aggregate_role_notes((stems[0], stems[0]))

    def test_mix_requires_complete_digest_bound_reports(self):
        refs = (target(),)
        stem = self.bound(1, refs, refs)
        binding = StemNoteBinding(1, stem.path, stem.audio_sha256, stem.targets_sha256,
                                  stem.role, stem.sha256)
        self.assertEqual(aggregate_mix_notes((stem,), (binding,)).state, 'passed')
        self.assertEqual(stem.sha256, hashlib.sha256(stem.canonical_bytes()).hexdigest())
        for stems, expected in (((), (binding,)), ((stem,), ()),
                                ((stem,), (replace(binding, report_sha256='c' * 64),)),
                                ((stem,), (replace(binding, audio_sha256='c' * 64),)),
                                ((stem,), (replace(binding, targets_sha256='c' * 64),)),
                                ((stem,), (replace(binding, source_track_index=2),))):
            with self.subTest(stems=stems, expected=expected):
                result = aggregate_mix_notes(stems, expected)
                self.assertEqual(result.state, 'unmeasured')
                self.assertIsNone(result.f1)

    def test_stem_binding_rejects_relabelled_source_track_and_count_tamper(self):
        refs = (target(),)
        stem = self.bound(1, refs, refs)
        with self.assertRaises(ValueError):
            replace(stem, source_track_index=2)
        with self.assertRaises(ValueError):
            replace(stem.evidence, counts=replace(stem.evidence.counts, false_positive=1))

    def test_role_aggregation_keeps_percussion_not_applicable(self):
        drum = replace(target(role='drums'), channel=9, pitch_mode='percussion', expected_hz=None)
        evidence = score_notes(np.zeros(SR), SR, (drum,), role='drums')
        stem = BoundStemNotes(1, 'drums.wav', 'a' * 64, 'b' * 64, 'drums', evidence)
        self.assertEqual(aggregate_role_notes((stem,))['drums'].state, 'not_applicable')

    def test_polyphonic_stem_cannot_promote_mix_or_role_to_measured(self):
        refs = (target(), target(1, hz=330))
        stem = self.bound(1, refs, refs)
        binding = StemNoteBinding(1, stem.path, stem.audio_sha256, stem.targets_sha256,
                                  stem.role, stem.sha256)
        self.assertEqual(aggregate_mix_notes((stem,), (binding,)).state, 'unmeasured')
        self.assertEqual(aggregate_role_notes((stem,))['lead'].state, 'unmeasured')


if __name__ == '__main__':
    unittest.main()
