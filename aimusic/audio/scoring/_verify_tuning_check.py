"""Deterministic evidence for explicitly designated, steady monophonic tones.

Intended Hz must come from the original Score/EDO or a reference sidecar, never
from the rendered signal. NumPy-only estimation is independent of that target.
No automatic window selection, percussion inference, or polyphonic certification.
"""


from __future__ import annotations


import math


from dataclasses import asdict, dataclass


from numbers import Real


from typing import Any


RANGE_TOLERANCE_BIN_FRACTION = 0.002


def _finite_number(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, Real):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


@dataclass(frozen=True)
class ToneWindow:
    """Half-open sample bounds in one mono buffer; exclude attacks/releases."""

    name: str
    start_sample: int
    stop_sample: int
    expected_hz: float | None
    percussion: bool = False

    def __post_init__(self) -> None:
        if type(self.percussion) is not bool:
            raise ValueError('percussion must be a boolean')
        if (type(self.start_sample) is not int or type(self.stop_sample) is not int
                or not 0 <= self.start_sample < self.stop_sample):
            raise ValueError('window sample bounds must be integers with 0 <= start < stop')
        if not self.percussion and (self.expected_hz is None or not _finite_number(self.expected_hz)
                                    or self.expected_hz <= 0):
            raise ValueError('pitched windows require explicit finite positive expected_hz')
        if self.percussion and self.expected_hz is not None:
            raise ValueError('percussion is drum-key based: expected_hz must be None')


@dataclass(frozen=True)
class TuningCheckConfig:
    """Analysis settings; confidence is periodic similarity, not a probability."""

    min_hz: float = 40.0
    max_hz: float = 2000.0
    min_confidence: float = 0.9
    min_rms: float = 1e-5
    max_tone_cents: float = 5.0
    max_mean_cents: float = 15.0
    max_p95_cents: float = 15.0

    def __post_init__(self) -> None:
        if not (_finite_number(self.min_hz) and _finite_number(self.max_hz)
                and 0 < self.min_hz < self.max_hz):
            raise ValueError('frequency bounds must be finite with 0 < min_hz < max_hz')
        if not _finite_number(self.min_confidence) or not 0 < self.min_confidence <= 1:
            raise ValueError('min_confidence must be in (0, 1]')
        if not _finite_number(self.min_rms) or self.min_rms <= 0:
            raise ValueError('min_rms must be finite and positive')
        for name, ceiling in (('max_tone_cents', 5), ('max_mean_cents', 15), ('max_p95_cents', 15)):
            value = getattr(self, name)
            if not _finite_number(value) or not 0 <= value <= ceiling:
                raise ValueError(f'{name} must be finite and in [0, {ceiling}]; limits may only tighten')


@dataclass(frozen=True)
class TuningWindowResult:
    window: ToneWindow
    measured_hz: float | None
    confidence: float
    exclusion: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.window, ToneWindow):
            raise ValueError('window must be a ToneWindow')
        self.window.__post_init__()
        if self.measured_hz is not None and (not _finite_number(self.measured_hz) or self.measured_hz <= 0):
            raise ValueError('measured_hz must be finite and positive, or None with an exclusion')
        if not _finite_number(self.confidence) or not 0 <= self.confidence <= 1:
            raise ValueError('confidence must be finite and in [0, 1]')
        if self.exclusion is not None and (not isinstance(self.exclusion, str) or not self.exclusion.strip()):
            raise ValueError('exclusion must be a nonempty reason or None')
        if (self.measured_hz is None) != (self.exclusion is not None):
            raise ValueError('exclusion is required exactly when measured_hz is missing')
        if self.window.percussion:
            if self.exclusion != 'percussion' or self.confidence != 0:
                raise ValueError('percussion requires its exclusion and zero confidence')
        elif self.exclusion == 'percussion':
            raise ValueError('percussion exclusion cannot hide a pitched window')

    @property
    def coverage(self) -> float:
        """Binary coverage: measurement present; the report also applies configured confidence."""
        return float(self.measured_hz is not None and self.exclusion is None)

    @property
    def absolute_cents(self) -> float | None:
        expected = self.window.expected_hz
        if not self.coverage or expected is None:
            return None
        assert self.measured_hz is not None
        return abs(1200 * (math.log2(self.measured_hz) - math.log2(expected)))

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), 'coverage': self.coverage, 'absolute_cents': self.absolute_cents}


@dataclass(frozen=True)
class TuningReport:
    windows: tuple[TuningWindowResult, ...]
    sample_rate: int
    config: TuningCheckConfig
    controlled: bool = True

    def __post_init__(self) -> None:
        _validate_settings(self.sample_rate, self.config, self.controlled)
        if not isinstance(self.windows, tuple) or not all(isinstance(row, TuningWindowResult) for row in self.windows):
            raise ValueError('windows must be a tuple of TuningWindowResult evidence')
        for row in self.windows:
            row.__post_init__()

    def _eligible(self, row: TuningWindowResult) -> bool:
        return bool(row.coverage and row.confidence >= self.config.min_confidence and not row.window.percussion
                    and _in_range(row.measured_hz, self.sample_rate,
                                  row.window.stop_sample - row.window.start_sample, self.config))

    @property
    def _errors(self) -> list[float]:
        return [c for row in self.windows if self._eligible(row) and (c := row.absolute_cents) is not None]

    @property
    def coverage(self) -> float:
        pitched = [row for row in self.windows if not row.window.percussion]
        return sum(self._eligible(row) for row in pitched) / len(pitched) if pitched else 0.0

    @property
    def mean_abs_cents(self) -> float | None:
        errors = self._errors
        return _pairwise_sum(errors) / len(errors) if errors else None

    @property
    def p95_abs_cents(self) -> float | None:
        errors = self._errors
        return _percentile95(errors) if errors else None

    @property
    def failures(self) -> tuple[str, ...]:
        # The public report gate does not assume analyze_tuning constructed it.
        try:
            self.__post_init__()
        except ValueError as exc:
            return (f'invalid tuning evidence: {exc}',)
        failures = []
        if not any(not row.window.percussion for row in self.windows):
            failures.append('insufficient evidence: no pitched reference windows')
        for row in self.windows:
            if row.window.percussion:
                continue
            if not row.coverage:
                failures.append(f'insufficient evidence: {row.window.name}: {row.exclusion}')
            elif row.confidence < self.config.min_confidence:
                failures.append(f'insufficient confidence: {row.window.name}: {row.confidence} < {self.config.min_confidence}')
            elif not _in_range(row.measured_hz, self.sample_rate,
                               row.window.stop_sample - row.window.start_sample, self.config):
                failures.append(f'out_of_range frequency evidence: {row.window.name}')
            elif row.absolute_cents is None or not math.isfinite(row.absolute_cents):
                failures.append(f'nonfinite or missing cents evidence: {row.window.name}')
            elif self.controlled:
                error = row.absolute_cents
                if _exceeds(error, self.config.max_tone_cents):
                    failures.append(f'tone {row.window.name}: {error:.9g} cents > {self.config.max_tone_cents}')
        for name, observed, limit in (
            ('mean', self.mean_abs_cents, self.config.max_mean_cents),
            ('p95', self.p95_abs_cents, self.config.max_p95_cents),
        ):
            if observed is None:
                failures.append(f'missing {name} cents evidence')
            elif not math.isfinite(observed):
                failures.append(f'nonfinite {name} cents evidence')
            elif _exceeds(observed, limit):
                failures.append(f'{name}: {observed:.9g} cents > {limit}')
        return tuple(failures)

    @property
    def passed(self) -> bool:
        return not self.failures

    def require_pass(self) -> None:
        """Hard gate for callers; rejected evidence remains attached to the error."""
        if not self.passed:
            raise TuningCheckError(self)

    def to_dict(self) -> dict[str, Any]:
        return {
            'windows': [{**row.to_dict(), 'coverage': float(self._eligible(row))} for row in self.windows],
            'sample_rate': self.sample_rate, 'config': asdict(self.config),
            'controlled': self.controlled, 'passed': self.passed, 'failures': list(self.failures),
            'coverage': self.coverage, 'mean_abs_cents': self.mean_abs_cents,
            'p95_abs_cents': self.p95_abs_cents,
            'evidence': 'controlled_monophonic_audio', 'polyphonic_accuracy': 'unmeasured',
            'method': 'interpolated-autocorrelation+hann-fft-v2',
            'range_tolerance_bin_fraction': RANGE_TOLERANCE_BIN_FRACTION,
        }


class TuningCheckError(ValueError):
    def __init__(self, report: TuningReport):
        self.report = report
        super().__init__('Tuning check failed: ' + '; '.join(report.failures))


def _validate_settings(sample_rate: int, config: TuningCheckConfig, controlled: bool) -> None:
    if type(controlled) is not bool:
        raise ValueError('controlled must be a boolean')
    if type(sample_rate) is not int or sample_rate <= 0:
        raise ValueError('sample_rate must be a positive integer')
    if not isinstance(config, TuningCheckConfig):
        raise ValueError('config must be TuningCheckConfig')
    config.__post_init__()
    if config.max_hz >= sample_rate / 2:
        raise ValueError('max_hz must be below the sample_rate Nyquist frequency')


def _in_range(hz: float | None, sample_rate: int, sample_count: int, config: TuningCheckConfig) -> bool:
    uncertainty_hz = RANGE_TOLERANCE_BIN_FRACTION * sample_rate / sample_count
    return hz is not None and config.min_hz - uncertainty_hz <= hz <= config.max_hz + uncertainty_hz


def _exceeds(observed: float, limit: float) -> bool:
    # Numerical roundoff only (Hz/log2 conversion), not additional DSP tolerance.
    return observed > limit + 1e-9


def _percentile95(values: list[float]) -> float:
    ordered = sorted(values)
    index = (len(ordered) - 1) * .95
    lower = math.floor(index)
    upper = math.ceil(index)
    fraction = index - lower
    # Match NumPy linear interpolation, including its upper-half subtraction.
    delta = ordered[upper] - ordered[lower]
    return (ordered[upper] - delta * (1 - fraction) if fraction >= .5
            else ordered[lower] + delta * fraction)


def _pairwise_sum(values: list[float]) -> float:
    """Replay the producer's float64 reduction order, not a new tuning estimate.

    NumPy loops_utils.h.src uses eight lanes and 128-value pairwise blocks.
    https://github.com/numpy/numpy/blob/main/numpy/_core/src/umath/loops_utils.h.src
    """
    count = len(values)
    if count < 8:
        total = -0.0
        for value in values:
            total += value
        return total
    if count <= 128:
        lanes = values[:8]
        stop = count - count % 8
        for offset in range(8, stop, 8):
            for lane in range(8):
                lanes[lane] += values[offset + lane]
        total = ((lanes[0] + lanes[1]) + (lanes[2] + lanes[3])) + ((lanes[4] + lanes[5]) + (lanes[6] + lanes[7]))
        for value in values[stop:]:
            total += value
        return total
    middle = count // 2
    middle -= middle % 8
    return _pairwise_sum(values[:middle]) + _pairwise_sum(values[middle:])
