"""Bounded monophonic note evidence, never general transcription or tuning.

Candidate extraction is independent of target pitches and covers the entire
buffer. Admission also needs the independent duration/activity gate. Mix results
are aggregates of verified stem evidence, never estimates from a mix waveform.
"""


from __future__ import annotations
from aimusic.audio.scoring._verify_runtime import producer_runtime


from bisect import bisect_left, bisect_right


from collections import deque


from dataclasses import asdict, dataclass


import hashlib


import math


from typing import Any, Mapping, Sequence


from aimusic.audio.scoring.fidelity_model import MetricResult, _path, _sha, canonical_bytes


from aimusic.audio.scoring.profile import FidelityProfile


from aimusic.audio.scoring._verify_targets import NoteTarget


NOTE_DOMAIN = 'monophonic-pitched-stem-v1'


NOTE_SCORER = 'numpy-spectral-harmonic-notes/1'


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


@dataclass(frozen=True)
class NoteDSPConfig:
    """Versioned global analysis bounds, not reference-adaptive pitch priors."""

    min_hz: float = 40.0
    max_hz: float = 2000.0
    window_sec: float = 0.096
    hop_sec: float = 0.005
    min_segment_sec: float = 0.035
    min_confidence: float = 0.75
    min_rms: float = 1e-5
    activity_ratio: float = 0.015
    split_cents: float = 70.0
    range_epsilon_hz: float = 0.02
    max_duration_sec: float = 600.0

    def __post_init__(self) -> None:
        if any(not _finite(v) or v <= 0 for v in asdict(self).values()):
            raise ValueError('note DSP settings must be finite and positive')
        if (self.min_hz >= self.max_hz or self.hop_sec > self.min_segment_sec
                or self.min_segment_sec > self.window_sec or self.min_confidence > 1
                or self.activity_ratio >= 1 or self.max_duration_sec > 600
                or self.window_sec > 1 or self.hop_sec < 1e-5
                or self.range_epsilon_hz > 1):
            raise ValueError('invalid bounded note DSP settings')


@dataclass(frozen=True)
class NoteDomain:
    state: str
    domain: str
    polyphony: int
    reason: str | None


def _validate_targets(notes: Sequence[NoteTarget]) -> None:
    ids = [n.id for n in notes]
    if len(ids) != len(set(ids)):
        raise ValueError('duplicate reference note identity')
    for note in notes:
        if (not all(_finite(v) for v in (note.onset_sec, note.release_sec, note.sounding_end_sec))
                or not 0 <= note.onset_sec < note.sounding_end_sec
                or not note.onset_sec <= note.release_sec <= note.sounding_end_sec
                or (note.expected_hz is not None and
                    (not _finite(note.expected_hz) or note.expected_hz <= 0))):
            raise ValueError('invalid reference note interval or frequency')


def classify_note_domain(notes: Sequence[NoteTarget], role: str | None,
                         config: NoteDSPConfig = NoteDSPConfig()) -> NoteDomain:
    """Use half-open sounding intervals, role and event pitch; never waveform."""
    _validate_targets(notes)
    if len({n.source_track_index for n in notes}) > 1:
        raise ValueError('classify each source-track stem before role aggregation')
    if role is not None and any(n.role != role for n in notes):
        raise ValueError('reference role conflicts with source-track role')
    active = maximum = 0
    # Ends sort before beginnings: adjacent notes are not simultaneous.
    for _, delta in sorted((time, delta) for n in notes
                           for time, delta in ((n.onset_sec, 1), (n.sounding_end_sec, -1))):
        active += delta
        maximum = max(maximum, active)
    reason = None
    state = 'supported'
    if role == 'drums' and all(n.pitch_mode == 'percussion' and n.expected_hz is None for n in notes):
        return NoteDomain('not_applicable', 'percussion', maximum, 'percussion_has_no_pitched_note_metric')
    if role not in ('bass', 'lead'):
        reason = 'unsupported_role'
    elif not notes:
        reason = 'empty_reference'
    elif maximum > 1:
        reason = 'unsupported_polyphony'
    elif any(n.channel == 9 or n.pitch_mode not in ('direct_12', 'channel_pitch') or n.expected_hz is None for n in notes):
        reason = 'unsupported_pitch'
    elif any(n.expected_hz is None or not config.min_hz <= n.expected_hz <= config.max_hz
             for n in notes):
        reason = 'frequency_range'
    if reason:
        state = 'unmeasured'
    return NoteDomain(state, NOTE_DOMAIN, maximum, reason)


@dataclass(frozen=True)
class NoteCandidate:
    onset_sec: float
    end_sec: float
    hz: float
    confidence: float

    def __post_init__(self) -> None:
        if (not all(_finite(v) for v in asdict(self).values())
                or not 0 <= self.onset_sec < self.end_sec or self.hz <= 0
                or not 0 <= self.confidence <= 1):
            raise ValueError('invalid candidate note evidence')


@dataclass(frozen=True)
class NoteExtraction:
    candidates: tuple[NoteCandidate, ...]
    frames: int
    edge_frames: int
    low_confidence_frames: int
    unresolved_segments: int
    exclusions: tuple[str, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, 'candidates', tuple(self.candidates))
        object.__setattr__(self, 'exclusions', tuple(self.exclusions))
        if any(type(v) is not int or v < 0 for v in
               (self.frames, self.edge_frames, self.low_confidence_frames, self.unresolved_segments)):
            raise ValueError('invalid extraction counts')
        if self.edge_frames > self.frames or self.low_confidence_frames > self.frames:
            raise ValueError('extraction diagnostics exceed analyzed frames')
        if any(not isinstance(c, NoteCandidate) for c in self.candidates):
            raise ValueError('invalid extraction candidate')
        if any(reason not in ('low_confidence', 'frequency_range', 'short_segment') for reason in self.exclusions):
            raise ValueError('unknown extraction exclusion')

    def to_dict(self) -> dict[str, Any]:
        return {'candidates': [asdict(c) for c in self.candidates], 'frames': self.frames,
                 'edge_frames': self.edge_frames, 'low_confidence_frames': self.low_confidence_frames,
                 'unresolved_segments': self.unresolved_segments,
                 'exclusions': list(self.exclusions)}


@dataclass(frozen=True)
class NoteCounts:
    true_positive: int
    false_positive: int
    false_negative: int

    def __post_init__(self) -> None:
        if any(type(v) is not int or v < 0 for v in asdict(self).values()):
            raise ValueError('note counts must be nonnegative integers')

    @property
    def precision(self) -> float:
        total = self.true_positive + self.false_positive
        return self.true_positive / total if total else 0.0

    @property
    def recall(self) -> float:
        total = self.true_positive + self.false_negative
        return self.true_positive / total if total else 0.0

    @property
    def f1(self) -> float:
        total = 2 * self.true_positive + self.false_positive + self.false_negative
        return 2 * self.true_positive / total if total else 0.0


def match_notes(references: Sequence[NoteTarget], candidates: Sequence[NoteCandidate],
                profile: FidelityProfile = FidelityProfile.defaults()) -> NoteCounts:
    """Maximum-cardinality one-to-one matching with deterministic distance ties.

    Iterative augmenting paths avoid greedy duplicate-candidate assignment loss.
    All three tolerances are inclusive; only declared epsilon affects comparisons.
    """
    _validate_targets(references)
    if len(references) > 10000 or len(candidates) > 10000:
        raise ValueError('note matching event bound exceeded')
    tolerance = profile.tolerances
    epsilon = tolerance['numeric_epsilon']
    edges: list[list[int]] = []
    ordered = sorted(range(len(candidates)), key=lambda i: (candidates[i].onset_sec, i))
    onsets = [candidates[i].onset_sec for i in ordered]
    for reference in references:
        if reference.expected_hz is None:
            raise ValueError('note matching requires pitched targets')
        eligible: list[tuple[float, int]] = []
        onset_limit = tolerance['onset_tolerance_sec'] + epsilon
        left = bisect_left(onsets, reference.onset_sec - onset_limit)
        right = bisect_right(onsets, reference.onset_sec + onset_limit)
        for index in ordered[left:right]:
            candidate = candidates[index]
            distances = (abs(candidate.onset_sec - reference.onset_sec),
                         abs(candidate.end_sec - reference.sounding_end_sec),
                         abs(1200 * math.log2(candidate.hz / reference.expected_hz)))
            limits = (tolerance['onset_tolerance_sec'], tolerance['activity_tolerance_sec'],
                      tolerance['pitch_tolerance_cents'])
            if all(distance <= limit + epsilon for distance, limit in zip(distances, limits)):
                cost = sum(distance / max(limit, 1e-12) for distance, limit in zip(distances, limits))
                eligible.append((cost, index))
        edges.append([index for _, index in sorted(eligible)])
    owner: dict[int, int] = {}
    matched: dict[int, int] = {}
    for root in range(len(references)):
        queue = deque([root])
        seen = {root}
        parent: dict[int, tuple[int, int]] = {}
        endpoint: tuple[int, int] | None = None
        while queue and endpoint is None:
            current = queue.popleft()
            for candidate_index in edges[current]:
                previous = owner.get(candidate_index)
                if previous is None:
                    endpoint = (current, candidate_index)
                    break
                if previous not in seen:
                    seen.add(previous)
                    parent[previous] = (current, candidate_index)
                    queue.append(previous)
        if endpoint is not None:
            current, candidate_index = endpoint
            while True:
                owner[candidate_index] = current
                matched[current] = candidate_index
                if current == root:
                    break
                current, candidate_index = parent[current]
    count = len(matched)
    return NoteCounts(count, len(candidates) - count, len(references) - count)


@dataclass(frozen=True)
class NoteEvidence:
    state: str
    domain: str
    reason: str | None
    counts: NoteCounts | None
    floor: float
    activity_covered: bool
    required_end_sec: float
    duration_sec: float
    extraction: NoteExtraction | None
    analysis_sha256: str
    source_track_index: int | None = None
    reference_note_ids: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        _sha(self.analysis_sha256)
        object.__setattr__(self, 'reference_note_ids', tuple(self.reference_note_ids))
        if self.source_track_index is not None and (type(self.source_track_index) is not int or self.source_track_index < 0):
            raise ValueError('invalid evidence source-track identity')
        if len(set(self.reference_note_ids)) != len(self.reference_note_ids):
            raise ValueError('duplicate evidence reference-note identities')
        if (self.state not in ('passed', 'failed', 'unmeasured', 'not_applicable')
                or not _finite(self.floor) or not 0 <= self.floor <= 1
                or type(self.activity_covered) is not bool
                or not _finite(self.required_end_sec) or self.required_end_sec < 0
                or not _finite(self.duration_sec) or self.duration_sec < 0):
            raise ValueError('invalid note evidence')
        if self.counts is None:
            if self.state not in ('unmeasured', 'not_applicable') or not self.reason:
                raise ValueError('unmeasured note evidence requires a reason and no counts')
        elif (self.state == 'passed') != (self.counts.f1 >= self.floor) or self.state not in ('passed', 'failed'):
            raise ValueError('note state contradicts raw counts/floor')
        if self.counts is not None and self.extraction is not None:
            if (self.counts.true_positive + self.counts.false_positive
                    != len(self.extraction.candidates) + self.extraction.unresolved_segments
                    or self.counts.true_positive + self.counts.false_negative != len(self.reference_note_ids)):
                raise ValueError('note counts contradict extraction/reference identities')

    @property
    def true_positive(self) -> int | None:
        return self.counts.true_positive if self.counts else None

    @property
    def false_positive(self) -> int | None:
        return self.counts.false_positive if self.counts else None

    @property
    def false_negative(self) -> int | None:
        return self.counts.false_negative if self.counts else None

    @property
    def f1(self) -> float | None:
        return self.counts.f1 if self.counts else None

    @property
    def admitted(self) -> bool:
        return self.state == 'passed' and self.activity_covered

    def to_dict(self) -> dict[str, Any]:
        return {'state': self.state, 'domain': self.domain, 'reason': self.reason,
                'counts': asdict(self.counts) if self.counts else None,
                'precision': self.counts.precision if self.counts else None,
                'recall': self.counts.recall if self.counts else None, 'f1': self.f1,
                'floor': self.floor, 'activity_covered': self.activity_covered,
                'required_end_sec': self.required_end_sec, 'duration_sec': self.duration_sec,
                'extraction': self.extraction.to_dict() if self.extraction else None,
                'analysis_sha256': self.analysis_sha256, 'source_track_index': self.source_track_index,
                'reference_note_ids': list(self.reference_note_ids)}

    def metric(self, *, required: bool) -> MetricResult:
        """Coverage stays independent: the caller must include it in admission."""
        observations = self.to_dict()
        if self.counts is not None:
            observations.update({'tp': self.counts.true_positive,
                                 'fp': self.counts.false_positive,
                                 'fn': self.counts.false_negative})
        return MetricResult('notes', self.state, self.domain, required, self.f1, self.floor,
                            True, observations, self.reason)


def _analysis_sha(profile: FidelityProfile, config: NoteDSPConfig) -> str:
    return hashlib.sha256(canonical_bytes({'scorer': NOTE_SCORER, 'config': asdict(config),
                                          'profile': profile.to_dict(), 'numpy': producer_runtime()['numpy'],
                                          'dtype': 'float64', 'report_decimals': 9})).hexdigest()


@dataclass(frozen=True)
class StemNoteBinding:
    source_track_index: int
    path: str
    audio_sha256: str
    targets_sha256: str
    role: str
    report_sha256: str

    def __post_init__(self) -> None:
        if type(self.source_track_index) is not int or self.source_track_index < 0:
            raise ValueError('source-track identity must be a nonnegative integer')
        _path(self.path)
        for digest in (self.audio_sha256, self.targets_sha256, self.report_sha256):
            _sha(digest)
        if self.role not in ('lead', 'bass', 'drums', 'comping', 'pads', 'ornament', 'piano'):
            raise ValueError('unsupported stem role')


@dataclass(frozen=True)
class BoundStemNotes:
    source_track_index: int
    path: str
    audio_sha256: str
    targets_sha256: str
    role: str
    evidence: NoteEvidence

    def __post_init__(self) -> None:
        StemNoteBinding(self.source_track_index, self.path, self.audio_sha256,
                        self.targets_sha256, self.role, '0' * 64)
        if self.evidence.source_track_index != self.source_track_index:
            raise ValueError('stem report source-track identity mismatch')
        if self.evidence.state == 'not_applicable' and self.role != 'drums':
            raise ValueError('only percussion stem notes can be not applicable')
        if self.evidence.counts is not None and self.role not in ('lead', 'bass'):
            raise ValueError('unsupported stem role cannot carry measured notes')

    def canonical_bytes(self) -> bytes:
        return canonical_bytes({'schema': 'aimusic.bound-stem-notes/1',
                                'source_track_index': self.source_track_index, 'path': self.path,
                                'audio_sha256': self.audio_sha256, 'targets_sha256': self.targets_sha256,
                                'role': self.role, 'evidence': self.evidence.to_dict()})

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.canonical_bytes()).hexdigest()


def _unique_stems(stems: Sequence[BoundStemNotes]) -> None:
    if (len({s.source_track_index for s in stems}) != len(stems)
            or len({s.path for s in stems}) != len(stems)):
        raise ValueError('duplicate source-track stem identity or path')
    if len({s.targets_sha256 for s in stems}) > 1:
        raise ValueError('stems must bind the same complete reference targets')
    if len({s.evidence.analysis_sha256 for s in stems}) > 1:
        raise ValueError('stem scorer/profile/runtime identities differ')


def _aggregate(stems: Sequence[BoundStemNotes], domain: str) -> NoteEvidence:
    _unique_stems(stems)
    rows = [s.evidence for s in stems]
    base = rows[0] if rows else None
    floor = base.floor if base else FidelityProfile.defaults().floors['notes_f1']
    analysis = base.analysis_sha256 if base else _analysis_sha(FidelityProfile.defaults(), NoteDSPConfig())
    relevant = [r for r in rows if r.state != 'not_applicable']
    if not relevant and rows and domain == 'same-role-stem-note-aggregate-v1':
        return NoteEvidence('not_applicable', 'percussion', 'percussion_has_no_pitched_note_metric',
                            None, floor, False, 0, 0, None, analysis)
    if not relevant or any(r.counts is None for r in relevant):
        return NoteEvidence('unmeasured', domain, 'complete_supported_stem_evidence_required', None,
                            floor, False, 0, 0, None, analysis)
    counts = NoteCounts(sum(r.counts.true_positive for r in relevant if r.counts),
                        sum(r.counts.false_positive for r in relevant if r.counts),
                        sum(r.counts.false_negative for r in relevant if r.counts))
    state = 'passed' if counts.f1 >= floor else 'failed'
    return NoteEvidence(state, domain, None, counts, floor, all(r.activity_covered for r in relevant),
                        max(r.required_end_sec for r in relevant), min(r.duration_sec for r in relevant), None, analysis)


def aggregate_role_notes(stems: Sequence[BoundStemNotes]) -> Mapping[str, NoteEvidence]:
    """Group only after retaining source-track identities; sum counts, not F1."""
    _unique_stems(stems)
    return {role: _aggregate([s for s in stems if s.role == role], 'same-role-stem-note-aggregate-v1')
            for role in sorted({s.role for s in stems})}


def aggregate_mix_notes(stems: Sequence[BoundStemNotes],
                        expected: Sequence[StemNoteBinding]) -> NoteEvidence:
    """Expected inventory must come from the verified render manifest/report graph.

    Exact coverage and all audio/target/report digests are checked here. The
    caller binds the mix bytes and verifies the inventory's provenance. No
    waveform source separation, inference of missing stems, or trust-by-role.
    """
    reason = None
    try:
        _unique_stems(stems)
        if (not stems or not expected or len({b.source_track_index for b in expected}) != len(expected)
                or len({b.path for b in expected}) != len(expected)):
            reason = 'complete_bound_stem_inventory_required'
        observed = {s.source_track_index: StemNoteBinding(s.source_track_index, s.path, s.audio_sha256,
                                                        s.targets_sha256, s.role, s.sha256) for s in stems}
        if observed != {b.source_track_index: b for b in expected}:
            reason = 'stem_digest_or_inventory_mismatch'
        if reason is None:
            return _aggregate(stems, 'bound-stem-mix-note-aggregate-v1')
    except ValueError:
        reason = 'invalid_bound_stem_evidence'
    return NoteEvidence('unmeasured', 'bound-stem-mix-note-aggregate-v1', reason, None,
                        FidelityProfile.defaults().floors['notes_f1'], False, 0, 0, None,
                        _analysis_sha(FidelityProfile.defaults(), NoteDSPConfig()))

