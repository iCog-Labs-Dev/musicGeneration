"""Asset-free rhythm evidence, including independent corruption controls."""
from __future__ import annotations

import io
import itertools
import json
import struct
from pathlib import Path
import tempfile
import unittest
from typing import Any
from unittest.mock import patch

import numpy as np
import soundfile as sf

from aimusic.audio.scoring.fidelity_model import MetricResult, STATES, canonical_bytes
from aimusic.audio.scoring.pcm import PCM, PCMLimits, load_pcm
from aimusic.audio.scoring.rhythm import (
    RHYTHM_DOMAIN, RhythmAnalysis, extract_onsets, match_onsets, numerical_identity,
    rhythm_metric, score_rhythm,
)


RATE = 8000


def clicks(times: tuple[float, ...], duration: float = 2.0) -> PCM:
    samples = np.zeros(int(duration * RATE), dtype=np.float64)
    # Short deterministic broadband impulses, no reference-informed extraction.
    for time in times:
        start = round(time * RATE)
        samples[start:start + 8] = (0.8, -0.7, 0.6, -0.5, 0.4, -0.3, 0.2, -0.1)
    return PCM(samples, RATE, 1)


def wav(samples: np.ndarray, rate: int = RATE, subtype: str = 'FLOAT') -> bytes:
    stream = io.BytesIO()
    sf.write(stream, samples, rate, format='WAV', subtype=subtype)
    payload = bytearray(stream.getvalue())
    # FLOAT WAVs include a wall-clock PEAK timestamp. Fixture identity must
    # depend on samples, not the second in which libsndfile wrote the header.
    offset = 12
    while offset + 8 <= len(payload):
        size = struct.unpack_from('<I', payload, offset + 4)[0]
        if payload[offset:offset + 4] == b'PEAK':
            struct.pack_into('<I', payload, offset + 12, 0)
        offset += 8 + size + size % 2
    return bytes(payload)


class PCMTests(unittest.TestCase):
    def test_mono_is_arithmetic_channel_mean_without_normalization(self) -> None:
        channels = np.array([[0.5, 0.25], [-0.5, -0.25], [0.0, 0.0]])
        first = load_pcm(wav(channels))
        second = load_pcm(wav(channels))
        np.testing.assert_array_equal(first.samples, [0.375, -0.375, 0.0])
        np.testing.assert_array_equal(first.samples, second.samples)
        self.assertEqual((first.sample_rate, first.channels), (RATE, 2))
        self.assertFalse(first.samples.flags.writeable)

    def test_path_and_integer_pcm_are_supported(self) -> None:
        data = wav(np.array([0.0, 0.25, -0.25]), subtype='PCM_16')
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'candidate.wav'
            path.write_bytes(data)
            np.testing.assert_array_equal(load_pcm(path).samples, load_pcm(data).samples)

    def test_rejects_nonfinite_empty_out_of_range_and_malformed(self) -> None:
        for samples in (np.array([np.nan]), np.array([np.inf]), np.array([1.5]), np.zeros(0)):
            with self.subTest(samples=samples), self.assertRaises(ValueError):
                load_pcm(wav(samples))
        for data in (b'not wave', wav(np.zeros(80))[:-1]):
            with self.subTest(data=data[:10]), self.assertRaises(ValueError):
                load_pcm(data)

    def test_rejects_rate_channels_duration_frame_and_byte_limits(self) -> None:
        cases = (
            (wav(np.zeros(80), 4000), PCMLimits()),
            (wav(np.zeros((80, 3))), PCMLimits()),
            (wav(np.zeros(800)), PCMLimits(max_duration_sec=0.05)),
            (wav(np.zeros(800)), PCMLimits(max_frames=100)),
            (wav(np.zeros(800)), PCMLimits(max_bytes=100)),
        )
        for data, limits in cases:
            with self.subTest(limits=limits), self.assertRaises(ValueError):
                load_pcm(data, limits=limits)

    def test_rejects_partial_pcm_frame_and_nonfinite_channel_before_mix(self) -> None:
        original = wav(np.zeros((4, 2)), subtype='PCM_16')
        # Complete RIFF chunks, but the data chunk has a half stereo frame.
        data_offset = original.index(b'data')
        malformed = bytearray(original[:-2])
        struct.pack_into('<I', malformed, 4, len(malformed) - 8)
        struct.pack_into('<I', malformed, data_offset + 4, 14)
        with self.assertRaisesRegex(ValueError, 'frame'):
            load_pcm(bytes(malformed))
        with self.assertRaises(ValueError):
            load_pcm(wav(np.array([[np.inf, -np.inf]])))

    def test_rejects_compressed_wav(self) -> None:
        with self.assertRaisesRegex(ValueError, 'uncompressed'):
            load_pcm(wav(np.zeros(80), subtype='ULAW'))

    def test_header_limits_checked_before_decode(self) -> None:
        data = wav(np.zeros(800))
        with patch.object(sf.SoundFile, 'read', side_effect=AssertionError('decoded')):
            with self.assertRaisesRegex(ValueError, 'duration'):
                load_pcm(data, limits=PCMLimits(max_duration_sec=0.05))

    def test_direct_pcm_validation_and_copy(self) -> None:
        source = np.zeros(20)
        pcm = PCM(source, RATE, 1)
        source[0] = 1.0
        self.assertEqual(pcm.samples[0], 0.0)
        for samples, rate in ((np.zeros((2, 2)), RATE), (np.array([np.nan]), RATE),
                              (np.array([-9223372036854775808], dtype=np.int64), RATE),
                              (np.zeros(20), True), (np.zeros(20), 4000)):
            with self.subTest(rate=rate), self.assertRaises(ValueError):
                PCM(samples, rate, 1)  # type: ignore[arg-type]

    def test_invalid_limits(self) -> None:
        for kwargs in ({'max_bytes': True}, {'max_frames': 0},
                       {'max_duration_sec': float('nan')}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                PCMLimits(**kwargs)


class MatchingTests(unittest.TestCase):
    def test_tolerance_edges_duplicate_candidates_and_order(self) -> None:
        matches = match_onsets((1.0, 2.0), (2.05, 1.05, 1.05), 0.05)
        self.assertEqual(matches, ((0, 1), (1, 0)))
        self.assertEqual(match_onsets((1.0,), (1.050001,), 0.05), ())
        self.assertEqual(match_onsets((1.0,), (1.0,), 0.0), ((0, 0),))

    def test_maximum_cardinality_before_minimum_distance(self) -> None:
        # Nearest-edge greedy would consume .06 for reference .05, losing .1.
        self.assertEqual(match_onsets((0.05, 0.10), (0.0, 0.06), 0.05), ((0, 0), (1, 1)))
        self.assertEqual(match_onsets((0.1,), (0.08, 0.11), 0.05), ((0, 1),))

    def test_exhaustive_small_oracle_minimum_total_distance(self) -> None:
        grid = (0.0, 0.04, 0.08)
        for refs in itertools.combinations_with_replacement(grid, 2):
            for candidates in itertools.combinations_with_replacement(grid, 3):
                possible = []
                for count in range(3):
                    for rr in itertools.combinations(range(2), count):
                        for cc in itertools.permutations(range(3), count):
                            distances = [abs(refs[r] - candidates[c]) for r, c in zip(rr, cc)]
                            if all(d <= 0.05 + 1e-12 for d in distances):
                                possible.append((-count, sum(distances)))
                actual = match_onsets(refs, candidates, 0.05)
                key = (-len(actual), sum(abs(refs[r] - candidates[c]) for r, c in actual))
                expected = min(possible)
                self.assertEqual(key[0], expected[0])
                self.assertAlmostEqual(key[1], expected[1], places=12)

    def test_exact_counts_and_empty_states(self) -> None:
        metric = rhythm_metric((0.2, 0.6), (0.2, 0.2, 1.0), tolerance_sec=0.05)
        self.assertEqual(metric.state, 'failed')
        self.assertEqual(metric.value, 0.4)
        self.assertEqual(dict(metric.observations)['tp'], 1)
        self.assertEqual(dict(metric.observations)['fp'], 2)
        self.assertEqual(dict(metric.observations)['fn'], 1)
        empty_candidate = rhythm_metric((0.2,), ())
        self.assertEqual((empty_candidate.state, empty_candidate.value), ('failed', 0.0))
        self.assertEqual(empty_candidate.observations['fn'], 1)
        for candidates in ((), (0.2,)):
            empty_reference = rhythm_metric((), candidates)
            self.assertEqual((empty_reference.state, empty_reference.value), ('unmeasured', None))
            self.assertEqual(empty_reference.observations['fp'], len(candidates))
            self.assertEqual(empty_reference.reason, 'no_reference_onsets')

    def test_exact_rational_floor_is_not_changed_by_report_rounding(self) -> None:
        metric = rhythm_metric(tuple(float(i) for i in range(6)), (0.0,),
                               tolerance_sec=0.0, floor=2 / 7)
        self.assertEqual(metric.value, 2 / 7)
        self.assertEqual(metric.state, 'passed')

    def test_rejects_invalid_numbers_and_bounded_matching_work(self) -> None:
        for refs, candidates, tolerance in (((float('nan'),), (), 0.05),
                                             ((), (-1.0,), 0.05), ((), (), float('inf'))):
            with self.assertRaises(ValueError):
                match_onsets(refs, candidates, tolerance)
        with self.assertRaisesRegex(ValueError, 'matching.*bound'):
            match_onsets(tuple(0.1 for _ in range(2100)), tuple(0.1 for _ in range(2100)), 0.05)


class RhythmTests(unittest.TestCase):
    def test_fixed_flux_silence_and_known_click_positions(self) -> None:
        self.assertEqual(extract_onsets(clicks(())), ())
        observed = extract_onsets(clicks((0.2, 0.6, 1.0, 1.4)))
        self.assertEqual(len(observed), 4)
        for actual, expected in zip(observed, (0.2, 0.6, 1.0, 1.4)):
            self.assertLessEqual(abs(actual - expected), 0.016)
        self.assertEqual(observed, extract_onsets(clicks((0.2, 0.6, 1.0, 1.4))))

    def test_sample_rate_edges_and_pitched_attacks(self) -> None:
        for rate in (8000, 44100, 48000, 96000):
            samples = np.zeros(rate * 2)
            for onset in (0.2, 0.6, 1.0, 1.4):
                start, length = round(onset * rate), round(0.16 * rate)
                time = np.arange(length) / rate
                samples[start:start + length] = (
                    0.7 * np.sin(2 * np.pi * 440 * time) * np.minimum(time / 0.005, 1.0)
                    * np.minimum((0.16 - time) / 0.01, 1.0))
            with self.subTest(rate=rate):
                result = score_rhythm(PCM(samples, rate, 1), (0.2, 0.6, 1.0, 1.4),
                                      required_activity_end_sec=1.6)
                self.assertEqual((result.metric.state, result.metric.value), ('passed', 1.0))
                self.assertEqual(result.metric.observations['candidate_count'], 4)

    def test_edge_attacks_and_too_close_peaks_are_explicit(self) -> None:
        self.assertEqual(extract_onsets(clicks((0.0,), duration=0.1)), (0.0,))
        self.assertEqual(len(extract_onsets(clicks((0.2, 0.23)))), 1)

    def test_corruptions_have_exact_counts_and_never_improve(self) -> None:
        refs = (0.2, 0.6, 1.0, 1.4)
        baseline = score_rhythm(clicks(refs), refs, required_activity_end_sec=1.6)
        self.assertTrue(baseline.passed)
        self.assertEqual(baseline.metric.value, 1.0)
        cases = (
            ('shift', tuple(t + 0.12 for t in refs), (0, 4, 4), 0.0),
            ('delete', refs[:-1], (3, 0, 1), 6 / 7),
            ('insert', refs + (1.8,), (4, 1, 0), 8 / 9),
            ('silence', (), (0, 0, 4), 0.0),
        )
        for name, times, counts, score in cases:
            with self.subTest(control=name):
                result = score_rhythm(clicks(times), refs, required_activity_end_sec=1.6)
                observed = result.metric.observations
                self.assertEqual(tuple(observed[k] for k in (
                    'tp', 'fp', 'fn')), counts)
                self.assertEqual(result.metric.value, score)
                assert result.metric.value is not None and baseline.metric.value is not None
                self.assertLessEqual(result.metric.value, baseline.metric.value + 1e-9)

    def test_truncation_fails_coverage_independently_of_passing_floor(self) -> None:
        refs = (0.2, 0.6, 1.0, 1.4)
        result = score_rhythm(clicks(refs, duration=1.6), refs, required_activity_end_sec=1.9)
        self.assertEqual((result.metric.state, result.metric.value), ('passed', 1.0))
        self.assertFalse(result.coverage_passed)
        self.assertFalse(result.passed)
        self.assertEqual(result.to_dict()['coverage']['state'], 'failed')
        # Optional renderer release after the required horizon is not required.
        full = score_rhythm(clicks(refs, duration=1.9), refs, required_activity_end_sec=1.9)
        self.assertTrue(full.passed)

    def test_rejects_invalid_horizon_and_configuration(self) -> None:
        invalid: tuple[dict[str, Any], ...] = ({'required_activity_end_sec': 0.1},
                       {'required_activity_end_sec': float('nan')},
                       {'required_activity_end_sec': 1.0, 'activity_tolerance_sec': -1.0},
                       {'required_activity_end_sec': 1.0, 'floor': 1.1})
        for kwargs in invalid:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                score_rhythm(clicks((0.2,)), (0.2,), **kwargs)

    def test_result_records_reject_invalid_coverage(self) -> None:
        metric = rhythm_metric((0.2,), (0.2,))
        for duration, horizon, tolerance in ((float('nan'), 1.0, 0.08),
                                              (1.0, -1.0, 0.08), (1.0, 1.0, -0.08)):
            with self.assertRaises(ValueError):
                RhythmAnalysis(metric, duration, horizon, tolerance, RATE)

    def test_activity_tolerance_boundary(self) -> None:
        pcm = clicks((0.2,), duration=0.92)
        self.assertTrue(score_rhythm(pcm, (0.2,), required_activity_end_sec=1.0).coverage_passed)
        self.assertFalse(score_rhythm(pcm, (0.2,), required_activity_end_sec=1.001).coverage_passed)

    def test_stereo_analysis_is_identical_and_antiphase_not_hidden(self) -> None:
        mono = clicks((0.2, 0.6))
        stereo = load_pcm(wav(np.column_stack((mono.samples, mono.samples))))
        self.assertEqual(extract_onsets(mono), extract_onsets(stereo))
        cancelling = load_pcm(wav(np.column_stack((mono.samples, -mono.samples))))
        self.assertEqual(extract_onsets(cancelling), ())

    def test_canonical_identity_and_records_repeat(self) -> None:
        pcm = clicks((0.2, 0.6))
        first = score_rhythm(pcm, (0.2, 0.6), required_activity_end_sec=0.8)
        second = score_rhythm(pcm, (0.2, 0.6), required_activity_end_sec=0.8)
        self.assertEqual(canonical_bytes(first.to_dict()), canonical_bytes(second.to_dict()))
        identity = numerical_identity(RATE)
        for field in ('method', 'numpy', 'python', 'machine', 'dtype', 'window_samples',
                      'hop_samples', 'report_decimal_places', 'comparison_epsilon'):
            self.assertIn(field, identity)
        self.assertEqual(first.to_dict()['numerical_identity'], identity)
        MetricResult.from_dict(first.metric.to_dict())
        self.assertIn(first.metric.state, STATES)
        self.assertEqual(first.metric.domain, RHYTHM_DOMAIN)

    def test_docs_use_actual_domain_states_and_claim_limits(self) -> None:
        docs = Path('docs/audio-rhythm-fidelity.md').read_text()
        self.assertIn(RHYTHM_DOMAIN, docs)
        for state in STATES:
            self.assertIn(f'`{state}`', docs)
        self.assertIn('not groove aesthetics or production quality', docs)
        self.assertIn('activity', docs)
        # JSON-compatible output, with no NaN or noncanonical metric values.
        result = score_rhythm(clicks((0.2,)), (0.2,), required_activity_end_sec=0.4)
        self.assertEqual(json.loads(canonical_bytes(result.to_dict())), result.to_dict())


if __name__ == '__main__':
    unittest.main()
