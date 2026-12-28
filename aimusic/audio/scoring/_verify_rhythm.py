"""Fixed spectral-flux reference onset fidelity, not aesthetic quality.

Signal analysis is target-independent. Onset matching maximizes one-to-one
cardinality, then minimizes total absolute timing error, with stable ties.
"""


from __future__ import annotations
from aimusic.audio.scoring._verify_runtime import producer_runtime


import math


from typing import Any, Sequence


from aimusic.audio.scoring.fidelity_model import MetricResult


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
        'method': METHOD, 'numpy': producer_runtime()['numpy'], 'python': producer_runtime()['python'],
        'system': producer_runtime()['system'], 'machine': producer_runtime()['machine'], 'dtype': 'float64',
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
    decisions = [bytearray(m + 1) for _ in range(n + 1)]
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
            decisions[i][j] = action
        previous = current
    pairs = []
    i, j = n, m
    while i and j:
        action = decisions[i][j]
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

