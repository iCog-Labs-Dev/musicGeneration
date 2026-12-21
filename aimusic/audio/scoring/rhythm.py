"""Fixed spectral-flux reference onset fidelity, not aesthetic quality.

Signal analysis is target-independent. Onset matching maximizes one-to-one
cardinality, then minimizes total absolute timing error, with stable ties.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import platform
from typing import Any, Sequence

import numpy as np

from aimusic.audio.scoring.fidelity_model import MetricResult
from aimusic.audio.scoring.pcm import PCM


RHYTHM_DOMAIN = 'reference_onset_fidelity'
METHOD = 'hann-positive-spectral-flux-v1'
WINDOW_SEC = 0.032
HOP_SEC = 0.008
MIN_FLUX = 0.005
MIN_SEPARATION_SEC = 0.05
MIN_ENERGY_RISE_RATIO = 0.01
MIN_ENERGY_RISE = 1e-8
REPORT_DECIMALS = 12
COMPARISON_EPSILON = 1e-9
MAX_ONSETS = 8192
MAX_MATCH_CELLS = 4_000_000


def _number(value: float, name: str) -> float:
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or value < 0):
        raise ValueError(f'{name} must be finite and nonnegative')
    return float(value)


def numerical_identity(sample_rate: int) -> dict[str, Any]:
    """Exact analysis settings plus the supported same-runtime replay domain."""
    if type(sample_rate) is not int or not 8000 <= sample_rate <= 96000:
        raise ValueError('sample rate outside PCM domain')
    return {
        'method': METHOD, 'numpy': np.__version__, 'python': platform.python_version(),
        'system': platform.system(), 'machine': platform.machine(), 'dtype': 'float64',
        'sample_rate': sample_rate, 'window_samples': round(WINDOW_SEC * sample_rate),
        'hop_samples': round(HOP_SEC * sample_rate), 'centering': 'zero_pad_half_window',
        'fft': 'numpy.fft.rfft/backward', 'window': 'numpy.hanning/symmetric',
        'mono': 'arithmetic_channel_mean', 'min_flux': MIN_FLUX,
        'min_separation_sec': MIN_SEPARATION_SEC,
        'min_energy_rise_ratio': MIN_ENERGY_RISE_RATIO, 'min_energy_rise': MIN_ENERGY_RISE,
        'peak_tie': 'earliest', 'matching': 'maximum_cardinality_minimum_total_distance',
        'matching_bound_cells': MAX_MATCH_CELLS, 'max_onsets': MAX_ONSETS,
        'report_decimal_places': REPORT_DECIMALS, 'comparison_epsilon': COMPARISON_EPSILON,
    }


def extract_onsets(pcm: PCM) -> tuple[float, ...]:
    """Centered Hann flux with absolute threshold and deterministic peak NMS.

    Frames advance from time zero to the last sample; zero-padding covers edges.
    No global/adaptive threshold or reference timing is used. The fixed amplitude
    threshold and 50 ms separation are limitations, not universal transcription.
    """
    identity = numerical_identity(pcm.sample_rate)
    size, hop = identity['window_samples'], identity['hop_samples']
    window = np.hanning(size)
    previous = np.zeros(size // 2 + 1, dtype=np.float64)
    previous_energy = 0.0
    window_energy = float(np.sum(window * window))
    envelope = []
    for center in range(0, len(pcm.samples), hop):
        start = center - size // 2
        lo, hi = max(0, start), min(len(pcm.samples), start + size)
        frame = np.zeros(size, dtype=np.float64)
        frame[lo - start:hi - start] = pcm.samples[lo:hi]
        weighted = frame * window
        spectrum = np.abs(np.fft.rfft(weighted)) / size
        energy = float(np.sum(weighted * weighted)) / window_energy
        # Release edges can redistribute energy into new bins. Requiring a
        # fixed positive energy rise prevents those edges masquerading as attacks.
        rising = energy - previous_energy > max(MIN_ENERGY_RISE, previous_energy * MIN_ENERGY_RISE_RATIO)
        flux = float(np.sum(np.maximum(spectrum - previous, 0.0)))
        envelope.append(flux if rising else 0.0)
        previous, previous_energy = spectrum, energy
    peaks = [i for i, value in enumerate(envelope)
             if value >= MIN_FLUX
             and (i == 0 or value > envelope[i - 1])
             and (i + 1 == len(envelope) or value >= envelope[i + 1])]
    # Strongest local maximum first; equal-strength peaks prefer earlier time.
    selected: list[int] = []
    suppressed = np.zeros(len(envelope), dtype=np.bool_)
    radius = math.ceil(MIN_SEPARATION_SEC * pcm.sample_rate / hop) - 1
    for index in sorted(peaks, key=lambda i: (-envelope[i], i)):
        if not suppressed[index]:
            selected.append(index)
            suppressed[max(0, index - radius):index + radius + 1] = True
            if len(selected) > MAX_ONSETS:
                raise ValueError('candidate onset count outside bounded range')
    return tuple(index * hop / pcm.sample_rate for index in sorted(selected))


def _times(values: Sequence[float]) -> tuple[float, ...]:
    if len(values) > MAX_ONSETS:
        raise ValueError('onset count outside bounded range')
    return tuple(_number(value, 'onset time') for value in values)


def match_onsets(reference: Sequence[float], candidate: Sequence[float],
                 tolerance_sec: float = 0.05, *, epsilon: float = COMPARISON_EPSILON,
                 ) -> tuple[tuple[int, int], ...]:
    """Return original-index pairs, preserving duplicates as separate events.

    Ordered absolute-distance matching has a noncrossing optimum. A bounded
    dynamic program selects maximum cardinality then minimum summed distance.
    Equal optima retain earlier candidates; reference/candidate input order is
    only the tie-break within equal timestamps. No candidate is used twice.
    """
    refs, candidates = _times(reference), _times(candidate)
    tolerance = _number(tolerance_sec, 'onset tolerance')
    epsilon = _number(epsilon, 'comparison epsilon')
    rr = sorted(range(len(refs)), key=lambda i: (refs[i], i))
    cc = sorted(range(len(candidates)), key=lambda i: (candidates[i], i))
    n, m = len(rr), len(cc)
    if n * m > MAX_MATCH_CELLS:
        raise ValueError('onset matching work exceeds bounded cell budget')
    # Backtracking requires one byte/cell; objective rows require only O(m).
    decisions = np.zeros((n + 1, m + 1), dtype=np.uint8)
    previous: list[tuple[int, float]] = [(0, 0.0)] * (m + 1)
    for i in range(1, n + 1):
        current = [(0, 0.0)] * (m + 1)
        for j in range(1, m + 1):
            best, action = current[j - 1], 2  # skip candidate; stable earlier ties
            if previous[j] < best:
                best, action = previous[j], 1
            distance = abs(refs[rr[i - 1]] - candidates[cc[j - 1]])
            if distance <= tolerance + epsilon:
                count, cost = previous[j - 1]
                matched = (count - 1, cost + distance)
                if matched < best:
                    best, action = matched, 3
            current[j] = best
            decisions[i, j] = action
        previous = current
    pairs = []
    i, j = n, m
    while i and j:
        action = decisions[i, j]
        if action == 3:
            pairs.append((rr[i - 1], cc[j - 1]))
            i, j = i - 1, j - 1
        elif action == 1:
            i -= 1
        else:
            j -= 1
    return tuple(sorted(pairs))


def rhythm_metric(reference: Sequence[float], candidate: Sequence[float], *,
                  tolerance_sec: float = 0.05, floor: float = 0.85,
                  required: bool = True, epsilon: float = COMPARISON_EPSILON,
                  ) -> MetricResult:
    refs, candidates = _times(reference), _times(candidate)
    floor = _number(floor, 'rhythm floor')
    if floor > 1:
        raise ValueError('rhythm floor must be in [0, 1]')
    pairs = match_onsets(refs, candidates, tolerance_sec, epsilon=epsilon)
    tp, fp, fn = len(pairs), len(candidates) - len(pairs), len(refs) - len(pairs)
    measured = bool(refs)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f_score = 2 * tp / (2 * tp + fp + fn) if measured else None
    observations = {
        'tp': tp, 'fp': fp, 'fn': fn,
        'reference_count': len(refs), 'candidate_count': len(candidates),
        'precision': precision if measured else None,
        'recall': recall if measured else None,
        'f_score': f_score, 'matches': [list(pair) for pair in pairs],
        'reference_onsets_sec': [round(t, REPORT_DECIMALS) for t in refs],
        'candidate_onsets_sec': [round(t, REPORT_DECIMALS) for t in candidates],
        'onset_tolerance_sec': tolerance_sec, 'comparison_epsilon': epsilon,
        'method': METHOD,
    }
    state = 'unmeasured' if f_score is None else ('passed' if f_score >= floor else 'failed')
    return MetricResult('rhythm', state, RHYTHM_DOMAIN, required, f_score, floor, True,
                        observations, 'no_reference_onsets' if not measured else None)


@dataclass(frozen=True)
class RhythmAnalysis:
    metric: MetricResult
    candidate_duration_sec: float
    required_activity_end_sec: float
    activity_tolerance_sec: float
    sample_rate: int
    epsilon: float = COMPARISON_EPSILON

    def __post_init__(self) -> None:
        if not isinstance(self.metric, MetricResult) or self.metric.name != 'rhythm':
            raise ValueError('rhythm analysis requires a rhythm metric')
        self.metric.__post_init__()
        for name in ('candidate_duration_sec', 'required_activity_end_sec',
                     'activity_tolerance_sec', 'epsilon'):
            _number(getattr(self, name), name)
        numerical_identity(self.sample_rate)

    @property
    def coverage_passed(self) -> bool:
        return (self.candidate_duration_sec + self.activity_tolerance_sec + self.epsilon
                >= self.required_activity_end_sec)

    @property
    def passed(self) -> bool:
        return self.coverage_passed and self.metric.state == 'passed'

    def to_dict(self) -> dict[str, Any]:
        identity = numerical_identity(self.sample_rate)
        identity['comparison_epsilon'] = self.epsilon
        return {
            'metric': self.metric.to_dict(), 'numerical_identity': identity,
            'coverage': {
                'state': 'passed' if self.coverage_passed else 'failed',
                'candidate_duration_sec': round(self.candidate_duration_sec, REPORT_DECIMALS),
                'required_activity_end_sec': round(self.required_activity_end_sec, REPORT_DECIMALS),
                'activity_tolerance_sec': self.activity_tolerance_sec,
            },
            'state': 'passed' if self.passed else 'failed',
        }


def score_rhythm(pcm: PCM, reference: Sequence[float], *, required_activity_end_sec: float,
                 onset_tolerance_sec: float = 0.05, activity_tolerance_sec: float = 0.08,
                 floor: float = 0.85, required: bool = True,
                 epsilon: float = COMPARISON_EPSILON) -> RhythmAnalysis:
    """Score onsets and independently gate duration against canonical activity.

    ``required_activity_end_sec`` must come from reference note sounding ends
    and onset-only evaluation boundaries, never from detected candidate peaks.
    Renderer release tail is deliberately absent from this gate.
    """
    refs = _times(reference)
    horizon = _number(required_activity_end_sec, 'required activity horizon')
    tolerance = _number(activity_tolerance_sec, 'activity tolerance')
    epsilon = _number(epsilon, 'comparison epsilon')
    if refs and horizon < max(refs):
        raise ValueError('required activity horizon precedes reference onset')
    metric = rhythm_metric(refs, extract_onsets(pcm), tolerance_sec=onset_tolerance_sec,
                           floor=floor, required=required, epsilon=epsilon)
    return RhythmAnalysis(metric, pcm.duration_sec, horizon, tolerance, pcm.sample_rate, epsilon)
