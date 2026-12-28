"""Sample-domain frame budgets and independently verifiable exclusions."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import unittest
from unittest.mock import patch

import numpy as np

from aimusic.audio.scoring.fidelity_model import ScoringRequest, canonical_bytes
from aimusic.audio.scoring.graph import _validate_note_extraction, produce_report, validate_score_report
from aimusic.audio.scoring.notes import NoteDSPConfig, NoteExtraction, extract_notes
from aimusic.audio.scoring.tuning import load_tuning_report
from aimusic.audio.scoring.profile import FidelityProfile
from aimusic.audio.scoring.targets import MidiReference, derive_targets
from tests import test_audio_scoring_graph as graph_fixtures
from tests.test_audio_scoring_graph import ref
from tests.test_audio_scoring_rhythm import wav
from tests.test_audio_scoring_tuning import intent


def single_target(*, short: bool = False):
    # 384 ticks / 96 PPQN = 2 seconds; 203 ticks / 1000 PPQN = .1015 seconds.
    ticks, ppqn = (bytes.fromhex('814b'), 1000) if short else (bytes.fromhex('8300'), 96)
    track = bytes.fromhex('00904550') + ticks + bytes.fromhex('80450000ff2f00')
    midi = bytes.fromhex('4d5468640000000600000001') + ppqn.to_bytes(2, 'big')
    midi += b'MTrk' + len(track).to_bytes(4, 'big') + track
    return derive_targets(MidiReference(ref('original.mid', midi, 'midi'), midi), roles={0: 'lead'})


def report_for_rate(rate: int, *, short: bool = False, duration: float | None = None, silence: bool = False):
    target = single_target(short=short)
    frames = round((target.notes[0].sounding_end_sec if duration is None else duration) * rate)
    samples = np.zeros(frames) if silence else .25 * np.sin(2 * np.pi * 440 * np.arange(frames) / rate)
    audio = wav(samples, rate)
    request = ScoringRequest(target.renderer_input, (ref('stem.wav', audio, 'audio', 'lead'),),
                             ref('render.json', b'{}', 'render_manifest'), FidelityProfile.defaults(),
                             ('score.targets.json', 'score.report.json'))
    tuning_intents = {'stem.wav': intent(target, 440)} if short or duration is not None or silence else None
    report = produce_report(request, target, {'stem.wav': audio}, source_tracks={'stem.wav': 0},
                            tuning_intents=tuning_intents)
    return target, report


class GraphSampleBoundsTests(unittest.TestCase):
    def test_continuous_tone_round_trips_at_nonintegral_hop_rates(self):
        for rate in (44100, 22050):
            with self.subTest(rate=rate):
                target, report = report_for_rate(rate)
                extraction = report.artifacts[0].metrics[1].observations['extraction']
                self.assertEqual(extraction['frames'], 401)
                self.assertEqual(report.aggregate.state, 'passed')
                self.assertEqual(validate_score_report(report.canonical_bytes(), target.canonical_bytes()).canonical_bytes(),
                                 report.canonical_bytes())

    def test_short_in_bounds_tuning_window_is_a_valid_failed_diagnostic(self):
        target, report = report_for_rate(96000, short=True)
        tuning = report.artifacts[0].metrics[2]
        window = tuning.observations['report']['windows'][0]
        self.assertEqual(window['exclusion'], 'insufficient_samples')
        self.assertGreaterEqual(window['window']['stop_sample'] - window['window']['start_sample'], 64)
        self.assertEqual(tuning.state, 'failed')
        self.assertIsNone(tuning.value)
        self.assertEqual(report.aggregate.state, 'failed')
        with patch('aimusic.audio.scoring.tuning.analyze_tuning', side_effect=AssertionError('DSP')):
            validate_score_report(report.canonical_bytes(), target.canonical_bytes())

    def test_nonempty_candidates_require_sufficient_analyzed_frames(self):
        target, _, report = graph_fixtures.ScoreGraphTests().fixture()
        for frames in (0, 1, 2, 13):  # two retained groups each require >= seven analyzed blocks
            data = deepcopy(report.to_dict())
            extraction = data['artifacts'][0]['metrics'][1]['observations']['extraction']
            extraction.update(frames=frames, edge_frames=0, low_confidence_frames=0, exclusions=[])
            with self.subTest(frames=frames), self.assertRaises(ValueError):
                validate_score_report(canonical_bytes(data), target.canonical_bytes())

    def test_diagnostics_and_exclusions_must_be_coherent_and_bounded(self):
        target, _, report = graph_fixtures.ScoreGraphTests().fixture()
        cases = (
            {'low_confidence_frames': 1, 'exclusions': []},
            {'low_confidence_frames': 0, 'exclusions': ['low_confidence']},
            {'exclusions': ['short_segment', 'short_segment']},
            {'exclusions': ['short_segment', 'frequency_range']},
            {'frames': 14, 'edge_frames': 0, 'low_confidence_frames': 14, 'exclusions': ['low_confidence']},
            {'edge_frames': 30},  # only 19 physical analysis blocks can touch the PCM edges
            {'unresolved_segments': 401, 'exclusions': ['short_segment']},
        )
        for changes in cases:
            data = deepcopy(report.to_dict())
            extraction = data['artifacts'][0]['metrics'][1]['observations']['extraction']
            extraction.update(changes)
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                validate_score_report(canonical_bytes(data), target.canonical_bytes())

    def test_truncated_tuning_window_round_trips_without_dsp(self):
        target, report = report_for_rate(8000, duration=.2)
        tuning = report.artifacts[0].metrics[2]
        self.assertEqual(tuning.observations['report']['windows'][0]['exclusion'], 'insufficient_samples')
        self.assertEqual(tuning.state, 'failed')
        with patch('aimusic.audio.scoring.tuning.analyze_tuning', side_effect=AssertionError('DSP')):
            self.assertEqual(validate_score_report(report.canonical_bytes(), target.canonical_bytes()).canonical_bytes(),
                             report.canonical_bytes())

    def test_coherent_but_impossible_tuning_exclusions_are_rejected(self):
        for target, report, exclusion, confidence in (
            (*report_for_rate(96000, short=True), 'silence', 0),
            (*report_for_rate(96000, short=True), 'insufficient_samples', .5),
            (*report_for_rate(8000, duration=.2), 'silence', 0),
            (*report_for_rate(8000, silence=True), 'insufficient_samples', 0),
        ):
            data = report.to_dict()
            raw = data['artifacts'][0]['metrics'][2]['observations']
            tuning = load_tuning_report(raw['report'])
            forged = replace(tuning, windows=(replace(tuning.windows[0], exclusion=exclusion, confidence=confidence),))
            raw['report'] = forged.to_dict()  # recompute compound arithmetic, not merely stale derived fields
            with self.subTest(exclusion=exclusion, confidence=confidence), self.assertRaisesRegex(ValueError, 'tuning'):
                validate_score_report(canonical_bytes(data), target.canonical_bytes())

    def test_unresolved_runs_cannot_reuse_the_analyzed_frame_budget(self):
        for extracted, pcm_frames in (
            (NoteExtraction((), 400, 0, 0, 400, ('short_segment',)), 16000),
            (NoteExtraction((), 7, 0, 0, 2, ('frequency_range',)), 16000),
        ):
            with self.subTest(extracted=extracted), self.assertRaises(ValueError):
                _validate_note_extraction(extracted, 8000, pcm_frames, NoteDSPConfig())

    def test_valid_gapped_pitch_group_and_unanalyzed_short_activity(self):
        config = NoteDSPConfig()
        rows = [(440., 1., None) if i % 2 == 0 else (None, 0., 'low_confidence') for i in range(7)]
        with patch('aimusic.audio.scoring.notes._spectral_pitch', side_effect=rows):
            extracted = extract_notes(np.ones(280) * .1, 8000)
        self.assertEqual(len(extracted.candidates), 1)
        self.assertEqual(extracted.low_confidence_frames, 3)
        _validate_note_extraction(extracted, 8000, 280, config)
        short = extract_notes(np.ones(40) * .1, 8000)
        self.assertEqual((short.frames, short.unresolved_segments), (0, 1))
        _validate_note_extraction(short, 8000, 40, config)


if __name__ == '__main__':
    unittest.main()
