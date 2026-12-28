"""Canonical producer and independent, non-DSP verifier for fidelity evidence.

This module does not publish, cache, orchestrate or discover inputs. The admitted
source-track mapping is explicit; verification with ``inputs`` additionally
checks local bytes and rederives MIDI targets. A hash is a binding, not a signature.
"""
from __future__ import annotations

from dataclasses import asdict
import hashlib
import math
from pathlib import Path
import platform
from typing import Any, Mapping, Sequence

from aimusic.audio.scoring.fidelity_model import (
    AggregateResult, ArtifactResult, FidelityReport, InputRef, MetricResult, ScoringRequest,
    _finite, _json_object, canonical_bytes, load_report,
)
from aimusic.audio.scoring.notes import (
    BoundStemNotes, NoteCandidate, NoteCounts, NoteDSPConfig, NoteEvidence, NoteExtraction,
    StemNoteBinding, _analysis_sha, aggregate_mix_notes, classify_note_domain, match_notes, score_notes,
)
from aimusic.audio.scoring.pcm import inspect_pcm, load_pcm
from aimusic.audio.scoring.profile import FidelityProfile
from aimusic.audio.scoring.rhythm import numerical_identity, rhythm_metric, score_rhythm
from aimusic.audio.scoring.target_validation import fields_exact, integer, validate_targets
from aimusic.audio.scoring.targets import NoteTarget, ReferenceTargets
from aimusic.audio.scoring.tuning import (
    ControlledTuningIntent, EDGE_TRIM_SEC, MAX_WINDOW_SEC, TUNING_DOMAIN, TuningEvidence,
    _config, load_tuning_report, score_tuning,
)
from aimusic.audio.scoring.tuning_check import ToneWindow


LIMITATIONS = (
    'reference_fidelity_not_aesthetic_or_production_quality',
    'monophonic_note_estimator_is_timbre_sensitive',
    'polyphonic_f0_and_source_separation_unmeasured',
    'clap_fad_mastering_recognizability_unmeasured',
    'optional_release_tail_excluded_from_activity_coverage',
    'ranking_absent_weights_not_renormalized',
)
COVERAGE_POLICY = 'pitched_sounding_end_percussion_onset_plus_onset_tolerance/1'
SOURCE_FILES = ('fidelity_model.py', 'graph.py', 'target_validation.py', 'targets.py', 'profile.py',
                'pcm.py', 'rhythm.py', 'notes.py', 'tuning.py', 'tuning_check.py',
                '../midi_events.py', '../render/tuning.py')


def scorer_identity() -> dict[str, Any]:
    root = Path(__file__).parent
    sources = {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in SOURCE_FILES}
    return {'name': 'fidelity-v1', 'version': 1, 'sources': sources,
            'source_sha256': hashlib.sha256(canonical_bytes(sources)).hexdigest()}


def runtime_identity() -> dict[str, Any]:
    import soundfile as sf
    identity = numerical_identity(8000)
    return {key: identity[key] for key in ('numpy', 'python', 'system', 'machine')} | {
        'implementation': platform.python_implementation(), 'dtype': 'float64',
        'soundfile': sf.__version__, 'libsndfile': sf.__libsndfile_version__}


def activity_coverage(notes: Sequence[NoteTarget], duration: float, profile: FidelityProfile) -> dict[str, Any]:
    """Independent activity horizon, never a scorer-supplied end or render tail."""
    duration = _finite(duration, 'candidate duration')
    if duration < 0 or not notes:
        raise ValueError('coverage needs nonempty reference activity and nonnegative duration')
    boundaries = [n.onset_sec + profile.tolerances['onset_tolerance_sec']
                  if n.pitch_mode == 'percussion' else n.sounding_end_sec for n in notes]
    for boundary in boundaries:
        if _finite(boundary, 'reference activity boundary') < 0:
            raise ValueError('negative activity boundary')
    horizon = max(boundaries)
    tolerance, epsilon = (profile.tolerances[k] for k in ('activity_tolerance_sec', 'numeric_epsilon'))
    covered = duration + tolerance + epsilon >= horizon
    return {'policy': COVERAGE_POLICY, 'state': 'passed' if covered else 'failed',
            'candidate_duration_sec': duration, 'required_activity_end_sec': horizon,
            'activity_tolerance_sec': tolerance, 'comparison_epsilon': epsilon,
            'reference_note_ids': [n.id for n in notes]}


def _selected(notes: Sequence[NoteTarget], index: int | None) -> tuple[NoteTarget, ...]:
    if index is not None:
        integer(index, 0, 65535)
    selected = tuple(n for n in notes if index is None or n.source_track_index == index)
    if not selected:
        raise ValueError('artifact source track has no target notes')
    return selected


def _required(profile: FidelityProfile, role: str, *, controlled: bool) -> dict[str, bool]:
    domains = profile.domain_for(role, controlled_tuning=controlled)
    # Unsupported *positive-weight* evidence is a required failed diagnostic,
    # not an invitation to silently renormalize the remaining metrics.
    return {name: status == 'required' or (status == 'unmeasured' and profile.weights.get(name, 0) > 0)
            for name, status in domains.items()}


def _tuning_metric(evidence: TuningEvidence, required: bool, role: str) -> MetricResult:
    state, reason = evidence.state, evidence.reason
    # Uncontrolled supported pitched roles deliberately do not require tuning.
    if not required and evidence.intent is None and role in ('bass', 'lead'):
        state, reason = 'not_applicable', 'no_controlled_tuning_intent'
    observations = evidence.to_dict()
    observations.update(state=state, reason=reason)
    return MetricResult('tuning', state, TUNING_DOMAIN, required,
                        evidence.report.p95_abs_cents if evidence.report else None,
                        evidence.floor, False, observations, reason)


def _stem_binding(artifact: ArtifactResult, analysis: Mapping[str, Any], request: ScoringRequest,
                  targets_sha: str, evidence: NoteEvidence) -> BoundStemNotes:
    candidate = next(c for c in request.candidates if c.path == artifact.path)
    return BoundStemNotes(analysis['source_track_index'], artifact.path, candidate.sha256,
                          targets_sha, artifact.role, evidence)


def _mix_evidence(stems: Sequence[BoundStemNotes], tracks: set[int], profile: FidelityProfile) -> NoteEvidence:
    expected = tuple(StemNoteBinding(s.source_track_index, s.path, s.audio_sha256, s.targets_sha256,
                                     s.role, s.sha256) for s in stems)
    if {s.source_track_index for s in stems} != tracks:
        expected = ()
    evidence = aggregate_mix_notes(stems, expected)
    # Legacy helper's unsupported defaults cannot replace the current profile.
    if evidence.counts is None:
        evidence = NoteEvidence(evidence.state, evidence.domain, evidence.reason, None,
                                profile.floors['notes_f1'], False, 0, 0, None,
                                _analysis_sha(profile, NoteDSPConfig()))
    return evidence


def _roles(artifacts: Sequence[ArtifactResult], analyses: Mapping[str, Any]) -> dict[str, Any]:
    result = {}
    for role in sorted({a.role for a in artifacts}):
        selected = [a for a in artifacts if a.role == role]
        metrics: dict[str, Any] = {}
        for name in ('rhythm', 'notes', 'tuning'):
            rows = [next(m for m in a.metrics if m.name == name) for a in selected]
            measured = all(row.state in ('passed', 'failed') for row in rows)
            record: dict[str, Any] = {'artifact_states': {a.path: row.state for a, row in zip(selected, rows)}}
            if name != 'tuning' and measured:
                counts = NoteCounts(*(sum(int(r.observations[k]) for r in rows) for k in ('tp', 'fp', 'fn')))
                record.update(tp=counts.true_positive, fp=counts.false_positive, fn=counts.false_negative,
                              precision=counts.precision, recall=counts.recall, f_score=counts.f1)
            record['required'] = any(row.required for row in rows)
            record['state'] = ('passed' if all(r.state == 'passed' for r in rows) else
                               'not_applicable' if all(r.state == 'not_applicable' for r in rows) else
                               'unmeasured' if any(r.state == 'unmeasured' for r in rows) else 'failed')
            if name != 'tuning' and measured:
                floor = rows[0].floor
                assert floor is not None
                record['state'] = 'passed' if counts.f1 >= floor else 'failed'
                record['floor'] = floor
            metrics[name] = record
        passed = all(analyses[a.path]['state'] == 'passed' for a in selected)
        result[role] = {'artifacts': [a.path for a in selected], 'metrics': metrics,
                        'state': 'passed' if passed else 'failed'}
    return result


def _assemble(request: ScoringRequest, targets_sha: str, artifacts: Sequence[ArtifactResult],
              analyses: Mapping[str, Any]) -> FidelityReport:
    artifacts = tuple(sorted(artifacts, key=lambda a: a.path))
    names = tuple(sorted({m.name for a in artifacts for m in a.metrics if m.required}))
    passed = all(analyses[a.path]['state'] == 'passed' for a in artifacts)
    return FidelityReport(request.sha256, (request.reference, *request.candidates, request.render_manifest),
                          request.profile, targets_sha, artifacts,
                          AggregateResult('passed' if passed else 'failed', None, names),
                          scorer_identity(), runtime_identity(), LIMITATIONS, request,
                          {'coverage_policy': COVERAGE_POLICY, 'analyses': dict(analyses),
                           'roles': _roles(artifacts, analyses)})


def _analysis(index: int | None, notes: Sequence[NoteTarget], frames: int, rate: int, channels: int,
              profile: FidelityProfile, metrics: Sequence[MetricResult], stems: Sequence[BoundStemNotes] = (),
              ) -> dict[str, Any]:
    coverage = activity_coverage(notes, frames / rate, profile)
    passed = coverage['state'] == 'passed' and all(m.state == 'passed' for m in metrics if m.required)
    numerical = numerical_identity(rate)
    numerical['comparison_epsilon'] = profile.tolerances['numeric_epsilon']
    return {'source_track_index': index, 'pcm': {'frames': frames, 'sample_rate': rate, 'channels': channels},
            'coverage': coverage, 'rhythm_numerical_identity': numerical,
            'notes_numerical_identity': {'config': asdict(NoteDSPConfig()),
                                         'analysis_sha256': _analysis_sha(profile, NoteDSPConfig())},
            'stem_bindings': [asdict(StemNoteBinding(s.source_track_index, s.path, s.audio_sha256,
                                                    s.targets_sha256, s.role, s.sha256)) for s in stems],
            'state': 'passed' if passed else 'failed'}


def produce_report(request: ScoringRequest, targets: ReferenceTargets, candidates: Mapping[str, bytes], *,
                   source_tracks: Mapping[str, int | None],
                   tuning_intents: Mapping[str, ControlledTuningIntent] | None = None,
                   reference_bytes: bytes | None = None,
                   inputs: Mapping[str, bytes] | None = None) -> FidelityReport:
    """Analyze exact candidate bytes; no paths, publication or cache side effects.

    Upstream admission owns source-track mappings and original controlled intents.
    Every requested candidate is required; mixes can only aggregate a complete
    set of target-bound source stems. Mix tuning deliberately remains unmeasured.
    """
    from aimusic.audio.scoring.targets import MidiReference, derive_targets
    validate_targets(targets.canonical_bytes(), expected=targets)
    if reference_bytes is None and inputs is not None:
        reference_bytes = inputs.get(request.reference.path)
    if reference_bytes is None and targets.original.midi.identity.sha256 == request.reference.sha256:
        reference_bytes = targets.original.midi.payload
    if reference_bytes is None:
        raise ValueError('transformed renderer MIDI bytes are required to verify target semantics')
    roles = {track.source_track_index: track.role for track in targets.tracks if track.role is not None}
    derived = derive_targets(MidiReference(request.reference, reference_bytes), original=targets.original,
                             transformations=targets.transformations, roles=roles)
    if derived.canonical_bytes() != targets.canonical_bytes():
        raise ValueError('supplied target semantics contradict exact renderer MIDI')
    if targets.renderer_input != request.reference:
        raise ValueError('request renderer identity contradicts targets')
    paths = {c.path for c in request.candidates}
    if set(candidates) != paths or set(source_tracks) != paths or set(tuning_intents or {}) - paths:
        raise ValueError('candidate/source-track/intent inventories contradict request')
    profile = request.profile
    artifacts: list[ArtifactResult] = []
    analyses: dict[str, Any] = {}
    stems: list[BoundStemNotes] = []
    seen: set[int] = set()
    for candidate in sorted(request.candidates, key=lambda c: (source_tracks[c.path] is None, c.path)):
        payload = candidates[candidate.path]
        if not isinstance(payload, bytes) or len(payload) != candidate.size or hashlib.sha256(payload).hexdigest() != candidate.sha256:
            raise ValueError('candidate bytes contradict admitted identity')
        index = source_tracks[candidate.path]
        notes = _selected(targets.notes, index)
        role = candidate.role or 'unknown'
        if index is None:
            if role != 'mix':
                raise ValueError('only a mix may omit source-track identity')
        else:
            if index in seen or any((n.role or 'unknown') != role for n in notes):
                raise ValueError('duplicate or contradictory source-track role identity')
            seen.add(index)
        pcm = load_pcm(payload)
        intent = (tuning_intents or {}).get(candidate.path)
        controlled = intent is not None or any(n.pitch_mode == 'channel_pitch' for n in notes)
        required = _required(profile, role, controlled=controlled)
        onset_times = tuple(n.onset_sec for n in sorted({n.onset_tick: n for n in notes}.values(), key=lambda n: n.onset_tick))
        rhythm = score_rhythm(pcm, onset_times,
                              required_activity_end_sec=activity_coverage(notes, pcm.duration_sec, profile)['required_activity_end_sec'],
                              onset_tolerance_sec=profile.tolerances['onset_tolerance_sec'],
                              activity_tolerance_sec=profile.tolerances['activity_tolerance_sec'],
                              floor=profile.floors['rhythm_f'], required=required['rhythm'],
                              epsilon=profile.tolerances['numeric_epsilon']).metric
        note = (_mix_evidence(stems, {t.source_track_index for t in targets.tracks}, profile) if index is None else
                score_notes(pcm.samples, pcm.sample_rate, notes, role=None if role == 'unknown' else role, profile=profile))
        tuning = score_tuning(pcm.samples, pcm.sample_rate, targets, source_track_index=index, intent=intent, profile=profile)
        metrics = (rhythm, note.metric(required=required['notes']), _tuning_metric(tuning, required['tuning'], role))
        artifact = ArtifactResult(candidate.path, role, 'mix' if index is None else note.domain, metrics)
        analysis = _analysis(index, notes, len(pcm.samples), pcm.sample_rate, pcm.channels, profile, metrics,
                             stems if index is None else ())
        artifacts.append(artifact)
        analyses[candidate.path] = analysis
        if index is not None and role != 'unknown':
            stems.append(_stem_binding(artifact, analysis, request, targets.sha256, note))
    report = _assemble(request, targets.sha256, artifacts, analyses)
    # Production output must pass the same independent verifier as a warm load.
    return validate_score_report(report.canonical_bytes(), targets.canonical_bytes(), request=request, inputs=inputs)


def _validate_note_extraction(extracted: NoteExtraction, rate: int, frames: int,
                              config: NoteDSPConfig) -> None:
    """Necessary sample/count relations, not a second waveform analysis."""
    hop = max(1, round(config.hop_sec * rate))
    window = max(16, round(config.window_sec * rate))
    blocks = (frames + hop - 1) // hop
    # Match the extractor's duration comparison, including floating-point edges.
    minimum = max(1, math.ceil(config.min_segment_sec * rate / hop))
    while minimum * hop / rate < config.min_segment_sec:
        minimum += 1
    while minimum > 1 and (minimum - 1) * hop / rate >= config.min_segment_sec:
        minimum -= 1
    count = len(extracted.candidates)
    exclusions = extracted.exclusions
    if exclusions != tuple(sorted(set(exclusions))):
        raise ValueError('note exclusions must be unique and canonical')
    if bool(extracted.low_confidence_frames) != ('low_confidence' in exclusions):
        raise ValueError('note low-confidence diagnostic contradicts exclusions')
    if extracted.unresolved_segments and not exclusions:
        raise ValueError('unresolved note segments require an exclusion')
    if (extracted.frames > blocks or count * minimum > extracted.frames
            or count * minimum + extracted.unresolved_segments > blocks
            or 0 < extracted.frames < minimum
            or extracted.frames and not count and not extracted.unresolved_segments):
        raise ValueError('note extraction cardinality contradicts PCM/analyzed frame bounds')
    unresolved_bound = (extracted.frames - count * minimum) // minimum
    if 'short_segment' in exclusions:
        # Short activity runs are not analyzed. Longer unresolved runs consume
        # at least minimum analyzed blocks, disjoint from retained groups.
        unresolved_bound += blocks - extracted.frames
    if extracted.unresolved_segments > unresolved_bound:
        raise ValueError('unresolved note runs exceed remaining frame budget')
    # A retained group spans at least minimum blocks. Neighboring successful
    # pitch rows can differ by two indices, so gaps need not be successful rows.
    successful_minimum = count * (minimum // 2 + 1)
    frequency_minimum = int('frequency_range' in exclusions)
    if successful_minimum + extracted.low_confidence_frames + frequency_minimum > extracted.frames:
        raise ValueError('note exclusions leave insufficient successful pitch frames')
    if 'short_segment' in exclusions and not extracted.unresolved_segments:
        # With no unresolved activity run, this reason needs a discarded pitch
        # group in an analyzed run, disjoint from all retained groups.
        if successful_minimum + extracted.low_confidence_frames + frequency_minimum >= extracted.frames:
            raise ValueError('short-segment exclusion has no discarded pitch frame')
    edge_bound = sum(1 for start in range(0, frames, hop)
                     if start + hop // 2 - window // 2 < 0
                     or start + hop // 2 - window // 2 + window > frames)
    if extracted.edge_frames > edge_bound:
        raise ValueError('note edge diagnostics exceed physical PCM edges')


def _verify_notes(metric: MetricResult, notes: Sequence[NoteTarget], role: str, rate: int, frames: int,
                   profile: FidelityProfile) -> NoteEvidence:
    duration = frames / rate
    raw = metric.to_dict()['observations']
    domain = classify_note_domain(notes, None if role == 'unknown' else role)
    sha = _analysis_sha(profile, NoteDSPConfig())
    end = max(n.sounding_end_sec for n in notes)
    if domain.state != 'supported':
        expected = NoteEvidence(domain.state, domain.domain, domain.reason, None, profile.floors['notes_f1'],
                                False, end, 0.0, None, sha, notes[0].source_track_index,
                                tuple(n.id for n in notes))
    else:
        extraction = raw['extraction']
        fields_exact(extraction, {'candidates', 'frames', 'edge_frames', 'low_confidence_frames',
                                  'unresolved_segments', 'exclusions'})
        candidates = tuple(NoteCandidate(**row) for row in extraction['candidates'])
        config = NoteDSPConfig()
        for candidate in candidates:
            if (candidate.end_sec > duration + 1e-9 or candidate.confidence < config.min_confidence
                    or not config.min_hz - config.range_epsilon_hz <= candidate.hz <= config.max_hz + config.range_epsilon_hz):
                raise ValueError('note candidate outside analysis domain')
        if list(candidates) != sorted(candidates, key=lambda c: c.onset_sec):
            raise ValueError('note candidates must retain canonical temporal order')
        extracted = NoteExtraction(candidates, extraction['frames'], extraction['edge_frames'],
                                   extraction['low_confidence_frames'], extraction['unresolved_segments'],
                                   tuple(extraction['exclusions']))
        _validate_note_extraction(extracted, rate, frames, config)
        counts = match_notes(notes, candidates, profile)
        counts = NoteCounts(counts.true_positive, counts.false_positive + extracted.unresolved_segments,
                            counts.false_negative)
        covered = duration + profile.tolerances['activity_tolerance_sec'] + profile.tolerances['numeric_epsilon'] >= end
        expected = NoteEvidence('passed' if counts.f1 >= profile.floors['notes_f1'] else 'failed',
                                domain.domain, None, counts, profile.floors['notes_f1'], covered, end, duration,
                                extracted, sha, notes[0].source_track_index, tuple(n.id for n in notes))
    if canonical_bytes(expected.metric(required=metric.required).to_dict()) != canonical_bytes(metric.to_dict()):
        raise ValueError('note report contradicts domain, candidates, counts or target matching')
    return expected


def _verify_tuning(metric: MetricResult, notes: Sequence[NoteTarget], role: str, index: int | None,
                   target: dict[str, Any], target_sha: str, rate: int, frames: int,
                   profile: FidelityProfile) -> tuple[MetricResult, bool]:
    raw = metric.to_dict()['observations']
    supplied_intent = raw.get('intent')
    intent = None
    if supplied_intent is not None:
        fields_exact(supplied_intent, {'targets_sha256', 'original_midi_sha256', 'source', 'frequencies'})
        for row in supplied_intent['frequencies']:
            fields_exact(row, {'note_id', 'expected_hz'})
        intent = ControlledTuningIntent(supplied_intent['targets_sha256'], supplied_intent['original_midi_sha256'],
                                        InputRef.from_dict(supplied_intent['source']),
                                        tuple((row['note_id'], row['expected_hz']) for row in supplied_intent['frequencies']))
    controlled = intent is not None or any(n.pitch_mode == 'channel_pitch' for n in notes)
    state, reason = 'unmeasured', None
    windows: tuple[ToneWindow, ...] | None = None
    if index is None:
        reason = 'mix_tuning_is_unmeasured_not_inherited_from_stems'
    elif role == 'drums':
        state, reason = 'not_applicable', 'percussion_has_no_tuning_frequency'
    elif role not in ('bass', 'lead'):
        reason = 'unsupported_tuning_role'
    else:
        ordered = sorted(notes, key=lambda n: (n.onset_sec, n.id))
        if any(a.sounding_end_sec > b.onset_sec for a, b in zip(ordered, ordered[1:])):
            reason = 'unsupported_polyphonic_tuning'
        elif intent is None:
            reason = 'missing_original_intended_frequency_evidence'
        elif intent.targets_sha256 != target_sha or intent.original_midi_sha256 != target['original']['midi']['sha256']:
            reason = 'original intended-frequency evidence binding mismatch'
        elif {key for key, _ in intent.frequencies} != {n.id for n in notes}:
            reason = 'incomplete or extra original intended-frequency evidence'
        else:
            frequencies = dict(intent.frequencies)
            rows = []
            for note in notes:
                start = math.ceil((note.onset_sec + EDGE_TRIM_SEC) * rate)
                stop = min(math.floor((note.release_sec - EDGE_TRIM_SEC) * rate), start + math.floor(MAX_WINDOW_SEC * rate))
                if stop - start < 64:
                    reason = f'incomplete controlled window for note {note.id}'
                    break
                rows.append(ToneWindow(f'track:{index}/note:{note.id}', start, stop, frequencies[note.id]))
            if reason is None:
                windows = tuple(rows)
    report = None
    if windows is not None:
        if raw.get('report') is None:
            raise ValueError('supported controlled tuning is missing its complete report')
        report = load_tuning_report(raw['report'])
        if (report.sample_rate != rate or report.config != _config(profile) or not report.controlled
                or tuple(row.window for row in report.windows) != windows):
            raise ValueError('controlled tuning windows/settings contradict canonical intent')
        for row in report.windows:
            length = row.window.stop_sample - row.window.start_sample
            low = max(2, math.floor(rate / report.config.max_hz))
            high = min(length // 4, math.ceil(rate / report.config.min_hz))
            insufficient = row.window.stop_sample > frames or length < 64 or high <= low
            if (row.exclusion == 'insufficient_samples') != insufficient:
                raise ValueError('tuning insufficient-samples reason contradicts PCM/period-search bounds')
            if insufficient and (row.measured_hz is not None or row.confidence != 0):
                raise ValueError('insufficient tuning window cannot carry a measurement/confidence')
        state = 'passed' if report.passed else 'failed'
        reason = None if report.passed else 'controlled_tuning_gate_failed'
    elif raw.get('report') is not None:
        raise ValueError('unsupported tuning domain cannot inherit measured evidence')
    evidence = TuningEvidence(state, reason, target_sha, index, intent, report, profile.floors['tuning_cents_p95'])
    expected = _tuning_metric(evidence, _required(profile, role, controlled=controlled)['tuning'], role)
    if canonical_bytes(expected.to_dict()) != canonical_bytes(metric.to_dict()):
        raise ValueError('tuning metric contradicts complete compound evidence/domain')
    return expected, controlled


def validate_score_report(payload: bytes, targets: bytes, *, request: ScoringRequest | None = None,
                          inputs: Mapping[str, bytes] | None = None,
                          expected_targets: ReferenceTargets | None = None) -> FidelityReport:
    """Validate canonical bytes and every derived relation without rerunning DSP.

    Optional ``inputs`` binds actual local bytes (including original reference
    documents), rederives MIDI semantics and checks PCM metadata, not features.
    Without it this is an internal graph validation, not file authentication.
    """
    try:
        return _validate_report(payload, targets, request, inputs, expected_targets)
    except (KeyError, TypeError, AttributeError, OverflowError, IndexError) as exc:
        raise ValueError(f'malformed complete fidelity graph: {exc}') from exc


def _validate_report(payload: bytes, targets: bytes, request: ScoringRequest | None,
                     inputs: Mapping[str, bytes] | None, expected_targets: ReferenceTargets | None) -> FidelityReport:
    data = _json_object(payload)
    if canonical_bytes(data) != payload:
        raise ValueError('report must use exact canonical bytes')
    report = load_report(payload)
    embedded = report.request
    if embedded is None or not report.graph:
        raise ValueError('complete report requires request reconstruction and analysis graph')
    if request is not None and request != embedded:
        raise ValueError('report contradicts supplied full request')
    request = embedded
    expected_inputs = (request.reference, *request.candidates, request.render_manifest)
    if report.inputs != expected_inputs:
        raise ValueError('report input inventory contradicts reconstructed request')
    target = validate_targets(targets, expected=expected_targets)
    target_sha = hashlib.sha256(targets).hexdigest()
    if report.targets_sha256 != target_sha or target['renderer_input'] != request.reference.to_dict():
        raise ValueError('target digest/renderer identity mismatch')
    if report.to_dict()['scorer'] != scorer_identity() or report.to_dict()['runtime'] != runtime_identity():
        raise ValueError('unsupported scorer/runtime identity')
    if report.limitations != LIMITATIONS:
        raise ValueError('missing or contradictory scoring limitations')
    graph = data['graph']
    fields_exact(graph, {'coverage_policy', 'analyses', 'roles'})
    if graph['coverage_policy'] != COVERAGE_POLICY:
        raise ValueError('unknown coverage policy')
    notes = tuple(NoteTarget(**row) for row in target['notes'])
    analyses: dict[str, Any] = {}
    verified: list[ArtifactResult] = []
    stems: list[BoundStemNotes] = []
    seen: set[int] = set()
    for artifact in sorted(report.artifacts, key=lambda a: (graph['analyses'][a.path]['source_track_index'] is None, a.path)):
        row = graph['analyses'][artifact.path]
        index = row['source_track_index']
        selected = _selected(notes, index)
        if index is None:
            if artifact.role != 'mix':
                raise ValueError('only mix artifacts may omit source-track identity')
        else:
            if index in seen or any((n.role or 'unknown') != artifact.role for n in selected):
                raise ValueError('source-track role/inventory contradiction')
            seen.add(index)
        pcm = row['pcm']
        fields_exact(pcm, {'frames', 'sample_rate', 'channels'})
        frames, rate, channels = integer(pcm['frames'], 1, 16_000_000), integer(pcm['sample_rate'], 8000, 96000), integer(pcm['channels'], 1, 2)
        duration = frames / rate
        if duration > 600:
            raise ValueError('PCM duration exceeds scorer domain')
        metrics = {m.name: m for m in artifact.metrics}
        tuning, controlled = _verify_tuning(metrics['tuning'], selected, artifact.role, index,
                                             target, target_sha, rate, frames, request.profile)
        required = _required(request.profile, artifact.role, controlled=controlled)
        onset_times = tuple(n.onset_sec for n in sorted({n.onset_tick: n for n in selected}.values(), key=lambda n: n.onset_tick))
        rhythm = metrics['rhythm']
        candidates = rhythm.observations['candidate_onsets_sec']
        if any(_finite(t, 'candidate onset') < 0 or t >= duration for t in candidates):
            raise ValueError('onset candidate outside PCM duration')
        if tuple(candidates) != tuple(sorted(candidates)):
            raise ValueError('candidate onsets must be in temporal order')
        hop = numerical_identity(rate)['hop_samples']
        recovered = tuple(round(t * rate / hop) * hop / rate for t in candidates)
        if tuple(round(t, 12) for t in recovered) != tuple(candidates):
            raise ValueError('onset candidates contradict declared analysis frame grid')
        expected_rhythm = rhythm_metric(onset_times, recovered,
                                        tolerance_sec=request.profile.tolerances['onset_tolerance_sec'],
                                        floor=request.profile.floors['rhythm_f'], required=required['rhythm'],
                                        epsilon=request.profile.tolerances['numeric_epsilon'])
        if canonical_bytes(expected_rhythm.to_dict()) != canonical_bytes(rhythm.to_dict()):
            raise ValueError('rhythm counts/matches/tolerances contradict target and candidate onsets')
        if index is None:
            note = _mix_evidence(stems, {n.source_track_index for n in notes}, request.profile)
        else:
            note = _verify_notes(metrics['notes'], selected, artifact.role, rate, frames, request.profile)
        expected_note = note.metric(required=required['notes'])
        expected = ArtifactResult(artifact.path, artifact.role, 'mix' if index is None else note.domain,
                                   (expected_rhythm, expected_note, tuning))
        if canonical_bytes(expected.to_dict()) != canonical_bytes(artifact.to_dict()):
            raise ValueError('artifact contradicts required domains, metrics or stem aggregation')
        analysis = _analysis(index, selected, frames, rate, channels, request.profile, expected.metrics,
                             stems if index is None else ())
        if canonical_bytes(analysis) != canonical_bytes(row):
            raise ValueError('analysis coverage/numerical/source identity or outcome contradiction')
        verified.append(expected)
        analyses[artifact.path] = analysis
        if index is not None and artifact.role != 'unknown':
            stems.append(_stem_binding(expected, analysis, request, target_sha, note))
    rebuilt = _assemble(request, target_sha, verified, analyses)
    if rebuilt.canonical_bytes() != payload:
        raise ValueError('root report/role aggregation contradicts independently checked evidence')
    if inputs is not None:
        _verify_inputs(request, target, targets, rebuilt, inputs)
    return rebuilt


def _verify_inputs(request: ScoringRequest, target: dict[str, Any], targets: bytes,
                   report: FidelityReport, inputs: Mapping[str, bytes]) -> None:
    from aimusic.audio.scoring.targets import BoundDocument, MidiReference, OriginalReference, Transformation, derive_targets

    def bound(identity: InputRef) -> bytes:
        payload = inputs.get(identity.path)
        if not isinstance(payload, bytes) or len(payload) != identity.size or hashlib.sha256(payload).hexdigest() != identity.sha256:
            raise ValueError(f'local input identity mismatch: {identity.path}')
        return payload

    def document(row: dict[str, Any]) -> BoundDocument:
        identity = InputRef.from_dict(row['identity'])
        result = BoundDocument(identity, bound(identity))
        if result.to_dict() != row:
            raise ValueError('embedded document contradicts exact original bytes')
        return result

    for identity in (request.reference, *request.candidates, request.render_manifest):
        bound(identity)
    original = target['original']
    midi_identity = InputRef.from_dict(original['midi'])
    # Beatstates are identified only by digest in the retained target schema.
    beatstates = b''
    if original['kind'] == 'render_package' and original['beatstates_sha256'] != hashlib.sha256(b'').hexdigest():
        matches = [value for value in inputs.values() if hashlib.sha256(value).hexdigest() == original['beatstates_sha256']]
        if not matches:
            raise ValueError('missing original beatstates identity')
        beatstates = matches[0]
    source = OriginalReference(original['kind'], MidiReference(midi_identity, bound(midi_identity)),
                               tuple(document(row) for row in original['documents']),
                               original['source_hash'], original['package_hash'], beatstates)
    transforms = tuple(Transformation(row['input_sha256'], row['output_sha256'],
                                      tuple(document(doc) for doc in row['documents'])) for row in target['transformations'])
    roles = {row['source_track_index']: row['role'] for row in target['tracks'] if row['role'] is not None}
    derived = derive_targets(MidiReference(request.reference, bound(request.reference)), original=source,
                             transformations=transforms, roles=roles)
    if derived.canonical_bytes() != targets:
        raise ValueError('canonical target semantics contradict renderer MIDI and original provenance')
    for artifact in report.artifacts:
        identity = next(c for c in request.candidates if c.path == artifact.path)
        pcm = inspect_pcm(bound(identity))
        metadata = {'frames': pcm.frames, 'sample_rate': pcm.sample_rate, 'channels': pcm.channels}
        if metadata != dict(report.graph['analyses'][artifact.path]['pcm']):
            raise ValueError('reported PCM metadata contradicts exact candidate bytes')
        tuning = next(m for m in artifact.metrics if m.name == 'tuning')
        intent = tuning.observations.get('intent')
        if intent:
            bound(InputRef.from_dict(intent['source']))
