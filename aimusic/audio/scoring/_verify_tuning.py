"""Complete controlled tuning evidence adapted from the existing tuning checker.

Timing comes only from canonical renderer targets. Intended Hz must be supplied
separately from the original Score/reference sidecar, never copied from event Hz
or inferred from candidate audio. The caller admits that source and the mapping
of original pitches to renderer note IDs before constructing the intent.

This record has a conjunctive gate, not a P95-only MetricResult: a passing P95
cannot hide failed coverage, confidence, range, per-tone or mean checks. Root
report/admission consumers must retain ``state`` and the complete report.
"""


from __future__ import annotations


from dataclasses import dataclass


import math


from typing import Any


from aimusic.audio.scoring.fidelity_model import InputRef, _sha


from aimusic.audio.scoring.profile import FidelityProfile


from aimusic.audio.scoring._verify_tuning_check import ToneWindow, TuningCheckConfig, TuningReport


TUNING_DOMAIN = 'controlled-monophonic-tuning-v1'


EDGE_TRIM_SEC = 0.05


MAX_WINDOW_SEC = 1.0


MAX_NOTES = 10000


MAX_DURATION_SEC = 600


MAX_SAMPLES = 16_000_000


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


@dataclass(frozen=True)
class ControlledTuningIntent:
    """Explicit original-frequency evidence keyed by renderer note ID.

    Source identity is an admitted original Score/tuning sidecar, not proof that
    arbitrary supplied frequencies are musically correct. Binding both the target
    digest and original MIDI digest prevents reuse after timing/source rewrites.
    """

    targets_sha256: str
    original_midi_sha256: str
    source: InputRef
    frequencies: tuple[tuple[int, float], ...]

    def __post_init__(self) -> None:
        _sha(self.targets_sha256)
        _sha(self.original_midi_sha256)
        if not isinstance(self.source, InputRef) or self.source.kind not in ('score', 'tuning'):
            raise ValueError('original tuning intent requires a bound Score or tuning source')
        self.source.__post_init__()
        rows = tuple(tuple(row) for row in self.frequencies)
        if len(rows) > MAX_NOTES:
            raise ValueError('controlled tuning intent note bound exceeded')
        if any(len(row) != 2 or type(row[0]) is not int or row[0] < 0
               or not _finite(row[1]) or row[1] <= 0 for row in rows):
            raise ValueError('intended frequencies require nonnegative note IDs and finite positive Hz')
        if len({row[0] for row in rows}) != len(rows):
            raise ValueError('duplicate intended-frequency note ID')
        object.__setattr__(self, 'frequencies', tuple(sorted(rows)))

    def to_dict(self) -> dict[str, Any]:
        return {'targets_sha256': self.targets_sha256, 'original_midi_sha256': self.original_midi_sha256,
                'source': self.source.to_dict(),
                'frequencies': [{'note_id': key, 'expected_hz': hz} for key, hz in self.frequencies]}


def _config(profile: FidelityProfile) -> TuningCheckConfig:
    if not profile.enabled or profile.name != 'fidelity-v1':
        raise ValueError('controlled tuning requires an enabled fidelity-v1 profile')
    return TuningCheckConfig(max_mean_cents=5.0, max_p95_cents=min(15.0, profile.floors['tuning_cents_p95']))


@dataclass(frozen=True)
class TuningEvidence:
    """Scoring-graph evidence with all checker gates preserved, not just P95."""

    state: str
    reason: str | None
    targets_sha256: str
    source_track_index: int | None
    intent: ControlledTuningIntent | None
    report: TuningReport | None
    floor: float

    def __post_init__(self) -> None:
        _sha(self.targets_sha256)
        if self.state not in ('passed', 'failed', 'unmeasured', 'not_applicable'):
            raise ValueError('invalid tuning evidence state')
        if not _finite(self.floor) or self.floor <= 0:
            raise ValueError('invalid tuning profile floor')
        if self.report is None:
            if self.state not in ('unmeasured', 'not_applicable') or not self.reason:
                raise ValueError('unmeasured tuning requires a reason and no report')
        elif (self.state not in ('passed', 'failed') or (self.state == 'passed') != self.report.passed):
            raise ValueError('tuning evidence state contradicts the complete checker gate')

    @property
    def passed(self) -> bool:
        return self.state == 'passed'

    def to_dict(self) -> dict[str, Any]:
        return {'name': 'tuning', 'state': self.state, 'domain': TUNING_DOMAIN,
                'reason': self.reason, 'targets_sha256': self.targets_sha256,
                'source_track_index': self.source_track_index,
                'intent': self.intent.to_dict() if self.intent else None,
                'report': self.report.to_dict() if self.report else None,
                'value': self.report.p95_abs_cents if self.report else None,
                'floor': self.floor, 'higher_is_better': False,
                'polyphonic_accuracy': 'unmeasured',
                'window_policy': {'edge_trim_sec': EDGE_TRIM_SEC, 'max_window_sec': MAX_WINDOW_SEC}}


def load_tuning_report(data: dict[str, Any]) -> TuningReport:
    """Reconstruct checker primitives and recompute every compound derived field.

    This verifies evidence without estimating f0. Unknown, missing or rewritten
    counts, coverage, failures, settings and outcomes cannot hide behind P95.
    """
    from aimusic.audio.scoring.fidelity_model import canonical_bytes
    from aimusic.audio.scoring._verify_tuning_check import TuningWindowResult
    try:
        report = TuningReport(tuple(TuningWindowResult(
            ToneWindow(**row['window']), row['measured_hz'], row['confidence'], row['exclusion'])
            for row in data['windows']), data['sample_rate'],
            TuningCheckConfig(**data['config']), data['controlled'])
        if canonical_bytes(report.to_dict()) != canonical_bytes(data):
            raise ValueError('compound tuning report contradicts independently computed evidence')
        return report
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError(f'malformed compound tuning report: {exc}') from exc

