"""Controlled tuning adapter: independent intent, complete windows, hard gates."""
from dataclasses import replace
import hashlib
import unittest
from unittest.mock import patch

import numpy as np
from numpy.typing import NDArray

from aimusic.audio.scoring.fidelity_model import InputRef, canonical_bytes
from aimusic.audio.scoring.profile import FidelityProfile
from aimusic.audio.scoring.targets import (
    MidiReference, ReferenceTargets, derive_targets,
)
from aimusic.audio.scoring.tuning_check import (
    TuningCheckConfig, TuningReport, TuningWindowResult, analyze_tuning,
)
from aimusic.audio.scoring.tuning import (
    ControlledTuningIntent, adapt_tuning_report, derive_tone_windows, score_tuning,
)


RATE = 8000
HZ = 440 * 2 ** (1 / 19)


def targets(*, percussion: bool = False) -> ReferenceTargets:
    # Canonical targets really come from renderer MIDI, not hand-authored times.
    channel = 9 if percussion else 0
    track = (bytes((0, 0x90 + channel, 70, 80)) + bytes.fromhex('8110')
             + bytes((0x80 + channel, 70, 0, 48, 0x90 + channel, 70, 80))
             + bytes.fromhex('8110') + bytes((0x80 + channel, 70, 0)) + bytes.fromhex('00ff2f00'))
    payload = bytes.fromhex('4d54686400000006000000010060') + b'MTrk' + len(track).to_bytes(4, 'big') + track
    identity = InputRef('original.mid', hashlib.sha256(payload).hexdigest(), len(payload), 'midi')
    midi = MidiReference(identity, payload)
    return derive_targets(midi, roles={0: 'drums' if percussion else 'lead'})


def intent(reference: ReferenceTargets, hz: float = HZ) -> ControlledTuningIntent:
    frequencies = tuple((n.id, hz) for n in reference.notes if n.pitch_mode != 'percussion')
    payload = canonical_bytes({'intended_hz': frequencies})
    source = InputRef('original-tuning.json', hashlib.sha256(payload).hexdigest(), len(payload), 'tuning')
    return ControlledTuningIntent(reference.sha256, reference.original.midi.identity.sha256, source, frequencies)


def signal(reference: ReferenceTargets, hz: float = HZ) -> NDArray[np.float64]:
    audio = np.zeros(2 * RATE)
    for note in reference.notes:
        first, last = round(note.onset_sec * RATE), round(note.release_sec * RATE)
        audio[first:last] = 0.25 * np.sin(2 * np.pi * hz * np.arange(last - first) / RATE)
    return audio


class ControlledTuningAdapterTests(unittest.TestCase):
    def test_windows_use_canonical_timing_but_original_intent_not_event_hz(self) -> None:
        reference = targets()
        windows = derive_tone_windows(reference, RATE, source_track_index=0, intent=intent(reference))
        self.assertEqual([(w.start_sample, w.stop_sample) for w in windows], [(400, 5600), (8400, 13600)])
        self.assertEqual([w.expected_hz for w in windows], [HZ, HZ])
        self.assertNotEqual(windows[0].expected_hz, reference.notes[0].expected_hz)
        changed = replace(reference, notes=tuple(replace(n, onset_sec=n.onset_sec + 0.125,
                                                        release_sec=n.release_sec + 0.125,
                                                        sounding_end_sec=n.sounding_end_sec + 0.125)
                                                  for n in reference.notes))
        shifted = derive_tone_windows(changed, RATE, source_track_index=0, intent=intent(changed))
        self.assertEqual(shifted[0].start_sample - windows[0].start_sample, 1000)

    def test_original_microtonal_audio_passes_and_flattened_candidate_fails(self) -> None:
        reference = targets()
        original = score_tuning(signal(reference), RATE, reference, source_track_index=0, intent=intent(reference))
        flattened = score_tuning(signal(reference, 440 * 2 ** (1 / 12)), RATE, reference,
                                 source_track_index=0, intent=intent(reference))
        self.assertEqual(original.state, 'passed')
        self.assertTrue(original.passed)
        self.assertEqual(flattened.state, 'failed')
        self.assertFalse(flattened.passed)
        assert original.report is not None and flattened.report is not None
        self.assertEqual(original.report.coverage, 1.0)
        self.assertLess(original.report.mean_abs_cents or 0, 5)
        self.assertGreater(flattened.report.p95_abs_cents or 0, 15)
        self.assertEqual(original.report.config.max_mean_cents, 5)
        self.assertEqual(original.report.config.max_tone_cents, 5)
        self.assertEqual(original.report.config.max_p95_cents, 15)
        self.assertEqual(original.to_dict()['polyphonic_accuracy'], 'unmeasured')

    def test_existing_analyzer_is_the_only_f0_implementation(self) -> None:
        reference = targets()
        with patch('aimusic.audio.scoring.tuning.analyze_tuning', wraps=analyze_tuning) as analyze:
            evidence = score_tuning(signal(reference), RATE, reference, source_track_index=0, intent=intent(reference))
        analyze.assert_called_once()
        expected = analyze_tuning(signal(reference), RATE,
                                  derive_tone_windows(reference, RATE, source_track_index=0, intent=intent(reference)),
                                  config=TuningCheckConfig(max_mean_cents=5))
        assert evidence.report is not None
        self.assertEqual(evidence.report.to_dict(), expected.to_dict())

    def test_per_tone_failure_is_not_hidden_by_passing_mean_and_p95(self) -> None:
        reference = targets()
        windows = derive_tone_windows(reference, RATE, source_track_index=0, intent=intent(reference))
        report = TuningReport(tuple(TuningWindowResult(w, HZ * 2 ** (c / 1200), 1.0)
                                    for w, c in zip(windows, (6.0, 0.0))), RATE,
                              TuningCheckConfig(max_mean_cents=5))
        self.assertLess(report.mean_abs_cents or 0, 5)
        self.assertLess(report.p95_abs_cents or 0, 15)
        result = adapt_tuning_report(report, RATE, reference, source_track_index=0, intent=intent(reference))
        self.assertEqual(result.state, 'failed')
        self.assertFalse(result.passed)
        self.assertTrue(any('tone' in reason for reason in result.to_dict()['report']['failures']))

    def test_missing_incomplete_or_rewritten_intent_fails_closed(self) -> None:
        reference = targets()
        complete = intent(reference)
        for supplied in (None, replace(complete, frequencies=complete.frequencies[:1]),
                         replace(complete, targets_sha256='0' * 64),
                         replace(complete, original_midi_sha256='0' * 64)):
            with self.subTest(supplied=supplied), patch('aimusic.audio.scoring.tuning.analyze_tuning') as analyze:
                result = score_tuning(signal(reference), RATE, reference, source_track_index=0, intent=supplied)
                self.assertEqual(result.state, 'unmeasured')
                self.assertFalse(result.passed)
                analyze.assert_not_called()

    def test_missing_or_changed_report_windows_fail_closed(self) -> None:
        reference = targets()
        windows = derive_tone_windows(reference, RATE, source_track_index=0, intent=intent(reference))
        good = analyze_tuning(signal(reference), RATE, windows, config=TuningCheckConfig(max_mean_cents=5))
        wrong = replace(good.windows[0], window=replace(windows[0], expected_hz=440.0))
        for rows in (good.windows[:1], (wrong, good.windows[1]), (good.windows[0], good.windows[0])):
            result = adapt_tuning_report(replace(good, windows=rows), RATE, reference,
                                         source_track_index=0, intent=intent(reference))
            self.assertEqual(result.state, 'unmeasured')
            self.assertFalse(result.passed)

    def test_silence_and_truncation_do_not_drop_required_windows(self) -> None:
        reference = targets()
        for audio in (np.zeros(2 * RATE), signal(reference)[:RATE], np.array([])):
            result = score_tuning(audio, RATE, reference, source_track_index=0, intent=intent(reference))
            self.assertEqual(result.state, 'failed')
            assert result.report is not None
            self.assertEqual(len(result.report.windows), 2)
            self.assertLess(result.report.coverage, 1.0)

    def test_confidence_and_range_remain_hard_gates(self) -> None:
        reference = targets()
        windows = derive_tone_windows(reference, RATE, source_track_index=0, intent=intent(reference))
        for hz, confidence in ((HZ, 0.89), (39.0, 1.0), (2001.0, 1.0)):
            report = TuningReport(tuple(TuningWindowResult(w, hz, confidence) for w in windows), RATE,
                                  TuningCheckConfig(max_mean_cents=5))
            result = adapt_tuning_report(report, RATE, reference, source_track_index=0, intent=intent(reference))
            self.assertEqual(result.state, 'failed')
            self.assertEqual(report.coverage, 0)

    def test_report_settings_cannot_relax_the_contract(self) -> None:
        reference = targets()
        windows = derive_tone_windows(reference, RATE, source_track_index=0, intent=intent(reference))
        good = analyze_tuning(signal(reference), RATE, windows, config=TuningCheckConfig(max_mean_cents=5))
        for report in (replace(good, controlled=False), replace(good, sample_rate=16000),
                       replace(good, config=TuningCheckConfig()),
                       replace(good, config=TuningCheckConfig(max_mean_cents=5, min_confidence=0.5)),
                       replace(good, config=TuningCheckConfig(max_mean_cents=5, max_hz=3000))):
            result = adapt_tuning_report(report, RATE, reference, source_track_index=0, intent=intent(reference))
            self.assertEqual(result.state, 'unmeasured')

    def test_polyphonic_reference_candidate_and_mix_cannot_inherit_report(self) -> None:
        reference = targets()
        mono = score_tuning(signal(reference), RATE, reference, source_track_index=0, intent=intent(reference))
        assert mono.report is not None
        overlapping = replace(reference, notes=(replace(reference.notes[0], sounding_end_sec=1.25), reference.notes[1]))
        for candidate, track, polyphony in ((overlapping, 0, 1), (reference, 0, 2), (reference, None, 1)):
            with self.subTest(track=track, polyphony=polyphony):
                result = adapt_tuning_report(mono.report, RATE, candidate, source_track_index=track,
                                             intent=intent(candidate), candidate_polyphony=polyphony)
                self.assertEqual(result.state, 'unmeasured')
                self.assertIsNone(result.report)
                with patch('aimusic.audio.scoring.tuning.analyze_tuning') as analyze:
                    result = score_tuning(signal(reference), RATE, candidate, source_track_index=track,
                                          intent=intent(candidate), candidate_polyphony=polyphony)
                    self.assertEqual(result.state, 'unmeasured')
                    analyze.assert_not_called()

    def test_percussion_is_not_pitched_evidence(self) -> None:
        reference = targets(percussion=True)
        with patch('aimusic.audio.scoring.tuning.analyze_tuning') as analyze:
            result = score_tuning([], RATE, reference, source_track_index=0, intent=None)
            self.assertEqual(result.state, 'not_applicable')
            self.assertFalse(result.passed)
            self.assertIsNone(result.report)
            analyze.assert_not_called()
        with self.assertRaises(ValueError):
            derive_tone_windows(reference, RATE, source_track_index=0, intent=intent(reference))

    def test_short_note_cannot_be_omitted(self) -> None:
        reference = targets()
        reference = replace(reference, notes=(replace(reference.notes[0], release_sec=0.09, sounding_end_sec=0.09),
                                               reference.notes[1]))
        result = score_tuning(signal(reference), RATE, reference, source_track_index=0, intent=intent(reference))
        self.assertEqual(result.state, 'unmeasured')
        self.assertIn('window', result.reason or '')

    def test_stricter_profile_applies_and_looser_profile_never_weakens_limits(self) -> None:
        reference = targets()
        base = FidelityProfile.defaults()
        for floor in (1.0, 30.0):
            profile = replace(base, floors={**base.floors, 'tuning_cents_p95': floor})
            result = score_tuning(signal(reference), RATE, reference, source_track_index=0,
                                  intent=intent(reference), profile=profile)
            assert result.report is not None
            self.assertEqual(result.report.config.max_p95_cents, min(15, floor))
            self.assertEqual(result.report.config.max_mean_cents, 5)

    def test_bad_pcm_rate_and_reference_bounds_are_rejected(self) -> None:
        reference = targets()
        for audio in (np.array([complex(0, 1)]), np.array([np.nan]), np.zeros((2, 2)), np.array([2.0]), np.array([-2**63], dtype=np.int64)):
            with self.subTest(audio=audio), self.assertRaises(ValueError):
                score_tuning(audio, RATE, reference, source_track_index=0, intent=intent(reference))
        for rate in (True, 4000, 96001):
            with self.subTest(rate=rate), self.assertRaises(ValueError):
                score_tuning([], rate, reference, source_track_index=0, intent=intent(reference))
        invalid = replace(reference, notes=(replace(reference.notes[0], onset_sec=-1), reference.notes[1]))
        with self.assertRaises(ValueError):
            derive_tone_windows(invalid, RATE, source_track_index=0, intent=intent(invalid))

    def test_intent_rejects_duplicate_invalid_and_percussion_frequency_rows(self) -> None:
        reference = targets()
        good = intent(reference)
        for frequencies in (((0, HZ), (0, HZ)), ((0, float('nan')),), ((True, HZ),), ((0, True),)):
            with self.subTest(frequencies=frequencies), self.assertRaises(ValueError):
                replace(good, frequencies=frequencies)
        drums = targets(percussion=True)
        wrong = replace(intent(drums), frequencies=((0, HZ), (1, HZ)))
        result = score_tuning([], RATE, drums, source_track_index=0, intent=wrong)
        self.assertEqual(result.state, 'not_applicable')
        self.assertIsNone(result.report)

    def test_exact_five_cents_is_inclusive_without_relaxing_tone_floor(self) -> None:
        reference = targets()
        windows = derive_tone_windows(reference, RATE, source_track_index=0, intent=intent(reference))
        for cents, state in ((5.0, 'passed'), (5.001, 'failed')):
            report = TuningReport(tuple(TuningWindowResult(w, HZ * 2 ** (cents / 1200), 1.0)
                                       for w in windows), RATE, TuningCheckConfig(max_mean_cents=5))
            result = adapt_tuning_report(report, RATE, reference, source_track_index=0, intent=intent(reference))
            self.assertEqual(result.state, state)

    def test_fft_window_and_input_budgets_are_fixed_not_candidate_selected(self) -> None:
        reference = targets()
        reference = replace(reference, notes=(replace(reference.notes[0], release_sec=5, sounding_end_sec=5),),
                            tracks=(replace(reference.tracks[0], note_ids=(0,)),))
        windows = derive_tone_windows(reference, RATE, source_track_index=0, intent=intent(reference))
        self.assertEqual(windows[0].start_sample, 400)
        self.assertEqual(windows[0].stop_sample - windows[0].start_sample, RATE)
        with patch('aimusic.audio.scoring.tuning.MAX_SAMPLES', 10):
            with self.assertRaisesRegex(ValueError, 'sample bound'):
                score_tuning(np.zeros(11), RATE, reference, source_track_index=0, intent=intent(reference))

    def test_adjacent_notes_are_monophonic_even_if_profile_allows_more(self) -> None:
        reference = targets()
        reference = replace(reference, notes=(replace(reference.notes[0], sounding_end_sec=1), reference.notes[1]))
        result = score_tuning(signal(reference), RATE, reference, source_track_index=0, intent=intent(reference))
        self.assertEqual(result.state, 'passed')
        overlap = replace(reference, notes=(replace(reference.notes[0], sounding_end_sec=1.001), reference.notes[1]))
        result = score_tuning(signal(reference), RATE, overlap, source_track_index=0, intent=intent(overlap),
                              profile=replace(FidelityProfile.defaults(), max_polyphony=8))
        self.assertEqual(result.state, 'unmeasured')

    def test_canonical_records_are_repeatable_and_bind_intent(self) -> None:
        reference = targets()
        results = [score_tuning(signal(reference), RATE, reference, source_track_index=0,
                                 intent=intent(reference)).to_dict() for _ in range(2)]
        self.assertEqual(canonical_bytes(results[0]), canonical_bytes(results[1]))
        self.assertEqual(results[0]['targets_sha256'], reference.sha256)
        self.assertEqual(results[0]['intent']['source'], intent(reference).source.to_dict())


if __name__ == '__main__':
    unittest.main()
