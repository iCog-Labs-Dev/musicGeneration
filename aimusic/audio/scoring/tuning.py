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

import numpy as np
from numpy.typing import ArrayLike

from aimusic.audio.scoring.fidelity_model import InputRef, _sha
from aimusic.audio.scoring.profile import FidelityProfile
from aimusic.audio.scoring.targets import NoteTarget, ReferenceTargets, TrackTarget
from aimusic.audio.scoring.tuning_check import ToneWindow, TuningCheckConfig, TuningReport, analyze_tuning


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


def _rate(sample_rate: int) -> None:
    if type(sample_rate) is not int or not 8000 <= sample_rate <= 96000:
        raise ValueError('tuning sample rate must be an integer in [8000, 96000]')


def _select(targets: ReferenceTargets, index: int) -> tuple[TrackTarget, tuple[NoteTarget, ...]]:
    if type(index) is not int or index < 0:
        raise ValueError('source-track index must be a nonnegative integer')
    if len(targets.notes) > MAX_NOTES or len({n.id for n in targets.notes}) != len(targets.notes):
        raise ValueError('target note bound exceeded or duplicate identity')
    tracks = [t for t in targets.tracks if t.source_track_index == index]
    if len(tracks) != 1:
        raise ValueError('source-track identity must select exactly one canonical track')
    track = tracks[0]
    notes = tuple(n for n in targets.notes if n.source_track_index == index)
    if tuple(n.id for n in notes) != track.note_ids or any(n.role != track.role for n in notes):
        raise ValueError('source-track note inventory or role contradicts canonical targets')
    for note in notes:
        if (type(note.id) is not int or note.id < 0
                or not all(_finite(v) for v in (note.onset_sec, note.release_sec, note.sounding_end_sec))
                or not 0 <= note.onset_sec < note.release_sec <= note.sounding_end_sec <= MAX_DURATION_SEC):
            raise ValueError('invalid or unbounded canonical note timing')
        if (note.channel == 9) != (note.pitch_mode == 'percussion'):
            raise ValueError('percussion channel contradicts canonical pitch mode')
    return track, notes


def _domain(track: TrackTarget, notes: tuple[NoteTarget, ...]) -> tuple[str, str | None]:
    if track.role == 'drums' and notes and all(n.pitch_mode == 'percussion' for n in notes):
        return 'not_applicable', 'percussion_has_no_tuning_frequency'
    if track.role not in ('bass', 'lead'):
        return 'unmeasured', 'unsupported_tuning_role'
    if not notes:
        return 'unmeasured', 'no_controlled_reference_notes'
    if any(n.pitch_mode not in ('direct_12', 'channel_pitch') for n in notes):
        return 'unmeasured', 'unsupported_tuning_pitch_mode'
    ordered = sorted(notes, key=lambda n: (n.onset_sec, n.id))
    # Use sustain-expanded ends, not the shorter analysis windows or note-off.
    if any(left.sounding_end_sec > right.onset_sec for left, right in zip(ordered, ordered[1:])):
        return 'unmeasured', 'unsupported_polyphonic_tuning'
    return 'supported', None


def derive_tone_windows(targets: ReferenceTargets, sample_rate: int, *, source_track_index: int,
                        intent: ControlledTuningIntent) -> tuple[ToneWindow, ...]:
    """One deterministic steady window per pitched note, never candidate-selected.

    Exclude 50 ms at each key-down interval edge and cap each FFT window at one
    second. Short/missing windows reject the whole controlled request; no notes
    may silently disappear. Sustain is used to reject overlap, not as steady f0.
    """
    _rate(sample_rate)
    track, notes = _select(targets, source_track_index)
    state, reason = _domain(track, notes)
    if state != 'supported':
        raise ValueError(reason)
    if not isinstance(intent, ControlledTuningIntent):
        raise ValueError('missing original intended-frequency evidence')
    intent.__post_init__()
    if (intent.targets_sha256 != targets.sha256
            or intent.original_midi_sha256 != targets.original.midi.identity.sha256):
        raise ValueError('original intended-frequency evidence binding mismatch')
    frequencies = dict(intent.frequencies)
    if set(frequencies) != {n.id for n in notes}:
        raise ValueError('incomplete or extra original intended-frequency evidence')
    windows = []
    for note in notes:
        start = math.ceil((note.onset_sec + EDGE_TRIM_SEC) * sample_rate)
        stop = min(math.floor((note.release_sec - EDGE_TRIM_SEC) * sample_rate),
                   start + math.floor(MAX_WINDOW_SEC * sample_rate))
        if stop - start < 64:
            raise ValueError(f'incomplete controlled window for note {note.id}')
        windows.append(ToneWindow(f'track:{source_track_index}/note:{note.id}', start, stop, frequencies[note.id]))
    return tuple(windows)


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


def _prepare(targets: ReferenceTargets, sample_rate: int, index: int | None,
             intent: ControlledTuningIntent | None, profile: FidelityProfile,
             candidate_polyphony: int) -> tuple[ToneWindow, ...] | TuningEvidence:
    _rate(sample_rate)
    _config(profile)
    if type(candidate_polyphony) is not int or candidate_polyphony < 1:
        raise ValueError('candidate polyphony must be a positive integer')
    state, reason = 'unmeasured', None
    if index is None:
        reason = 'mix_tuning_is_unmeasured_not_inherited_from_stems'
    else:
        track, notes = _select(targets, index)
        state, reason = _domain(track, notes)
        if state == 'supported':
            state = 'unmeasured'
            if candidate_polyphony > 1:
                reason = 'unsupported_candidate_polyphonic_tuning'
            elif intent is None:
                reason = 'missing_original_intended_frequency_evidence'
            else:
                try:
                    return derive_tone_windows(targets, sample_rate, source_track_index=index, intent=intent)
                except ValueError as exc:
                    reason = str(exc)
    return TuningEvidence(state, reason, targets.sha256, index, intent, None, profile.floors['tuning_cents_p95'])


def adapt_tuning_report(report: TuningReport, sample_rate: int, targets: ReferenceTargets, *,
                        source_track_index: int | None, intent: ControlledTuningIntent | None,
                        profile: FidelityProfile = FidelityProfile.defaults(),
                        candidate_polyphony: int = 1) -> TuningEvidence:
    """Bind existing output to independently rederived complete controlled windows.

    The caller must bind the report's PCM to the artifact. This validates the
    reference/domain/configuration side; it neither trusts self-declared report
    windows nor promotes a prior mono measurement to a mix/polyphonic artifact.
    """
    expected = _prepare(targets, sample_rate, source_track_index, intent, profile, candidate_polyphony)
    if isinstance(expected, TuningEvidence):
        return expected
    reason = None
    try:
        if not isinstance(report, TuningReport):
            raise ValueError('missing tuning report')
        report.__post_init__()
        if (not report.controlled or report.sample_rate != sample_rate or report.config != _config(profile)
                or tuple(row.window for row in report.windows) != expected):
            raise ValueError('incomplete or contradictory controlled tuning report windows/settings')
    except ValueError as exc:
        reason = str(exc)
    if reason:
        return TuningEvidence('unmeasured', reason, targets.sha256, source_track_index, intent, None,
                              profile.floors['tuning_cents_p95'])
    return TuningEvidence('passed' if report.passed else 'failed',
                          None if report.passed else 'controlled_tuning_gate_failed', targets.sha256,
                          source_track_index, intent, report, profile.floors['tuning_cents_p95'])


def score_tuning(samples: ArrayLike, sample_rate: int, targets: ReferenceTargets, *,
                 source_track_index: int | None, intent: ControlledTuningIntent | None,
                 profile: FidelityProfile = FidelityProfile.defaults(),
                 candidate_polyphony: int = 1) -> TuningEvidence:
    """Offline, bounded mono PCM analysis; unsupported domains never reach DSP."""
    expected = _prepare(targets, sample_rate, source_track_index, intent, profile, candidate_polyphony)
    if isinstance(expected, TuningEvidence):
        return expected
    audio = np.asarray(samples)
    if audio.ndim != 1 or audio.dtype.kind not in 'fiu':
        raise ValueError('controlled tuning samples must be real normalized mono PCM')
    if len(audio) > min(MAX_SAMPLES, sample_rate * MAX_DURATION_SEC):
        raise ValueError('controlled tuning PCM sample bound exceeded')
    audio = np.asarray(audio, dtype=np.float64)
    if not np.isfinite(audio).all() or np.any(np.abs(audio) > 1):
        raise ValueError('controlled tuning PCM must be finite and normalized')
    report = analyze_tuning(audio, sample_rate, expected, config=_config(profile), controlled=True)
    return adapt_tuning_report(report, sample_rate, targets, source_track_index=source_track_index,
                               intent=intent, profile=profile, candidate_polyphony=candidate_polyphony)


def load_tuning_report(data: dict[str, Any]) -> TuningReport:
    """Reconstruct checker primitives and recompute every compound derived field.

    This verifies evidence without estimating f0. Unknown, missing or rewritten
    counts, coverage, failures, settings and outcomes cannot hide behind P95.
    """
    from aimusic.audio.scoring.fidelity_model import canonical_bytes
    from aimusic.audio.scoring.tuning_check import TuningWindowResult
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
