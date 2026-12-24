"""Private M3 fidelity gates; no endpoint, cache, publication or path effects.

Callers supply already captured original/render bytes and admitted track mappings.
A passing report is bounded fidelity evidence, never an aesthetic objective.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field
import hashlib
import math
from typing import Any, TypeVar

from aimusic.audio.chunking import ChunkPlan
from aimusic.audio.endpoint_admission import EndpointAdmissionDecision, EndpointMaterial
from aimusic.audio.midi_events import MidiEvents
from aimusic.audio.render.tuning import required_tuning
from aimusic.audio.prompts import PromptRecord, project_prompt
from aimusic.audio.restyle_admission import SourceMaterialEvidence, source_chunk_identity
from aimusic.audio.restyle_config import SelectionConfig
from aimusic.audio.restyle_model import ProviderRequest
from aimusic.audio.restyle_selection import CANDIDATE_SCHEMA, CandidateEvidence, MetricValue, required_metric_order
from aimusic.audio.restyle_reconstruction import source_chunk_wav
from aimusic.audio.scoring import graph, serialized
from aimusic.audio.scoring.fidelity_model import (
    FidelityReport, InputRef, ScoringRequest, _json_object, _path, _sha, canonical_bytes,
)
from aimusic.audio.scoring.pcm import inspect_pcm
from aimusic.audio.scoring.targets import ReferenceTargets
from aimusic.audio.scoring.tuning import ControlledTuningIntent, load_tuning_report

SOURCE_SCHEMA = 'aimusic.audio.restyle-source-gate/1'
GRAPH_SCHEMA = 'aimusic.audio.restyle-candidate-graph/1'
ASSESSMENT_SCHEMA = 'aimusic.audio.restyle-assessment/1'
CLAIM = 'bounded_fidelity_admission_only'
CLAIM_SUMMARY = ('Bounded fidelity admission only; aesthetics, recognizability, mastering, '
                 'CLAP/FAD and production quality remain unmeasured.')
MAX_INPUTS = 66
MAX_INPUT_BYTES = 512 * 1024**2
MAX_RECORD_BYTES = 16 * 1024**2
MAX_PRIVATE_AUDIO_BYTES = 64 * 1024**2
MAX_CHUNKS = 256
_T = TypeVar('_T')


def _digest(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _identity(value: Any) -> str:
    return _digest(canonical_bytes(value))


def _bound(payload: bytes, limit: int) -> None:
    if not isinstance(payload, bytes) or not 0 < len(payload) <= limit:
        raise ValueError('private scoring payload outside byte bound')


def _capture(inputs: Mapping[str, bytes]) -> tuple[tuple[str, bytes], ...]:
    if not isinstance(inputs, Mapping) or not 1 <= len(inputs) <= MAX_INPUTS:
        raise ValueError('private scoring input count outside bound')
    total = 0
    for name, payload in inputs.items():
        _path(name)
        if len(name) > 256:
            raise ValueError('private scoring input name outside bound')
        _bound(payload, MAX_INPUT_BYTES)
        total += len(payload)
    if total > MAX_INPUT_BYTES:
        raise ValueError('private scoring aggregate bytes outside bound')
    return tuple(sorted(inputs.items()))


def _require_passed(report: FidelityReport) -> None:
    if report.aggregate.state != 'passed' or report.aggregate.ranking is not None:
        raise ValueError('source/candidate fidelity gate failed')
    for artifact in report.artifacts:
        required = [metric for metric in artifact.metrics if metric.required]
        if not required or any(metric.state != 'passed' or metric.value is None for metric in required):
            raise ValueError('required metric lacks complete measured passing evidence')
        row = report.graph['analyses'][artifact.path]
        if row['state'] != 'passed' or row['coverage']['state'] != 'passed':
            raise ValueError('required activity coverage failed')


def _validate_report(payload: bytes, request: ScoringRequest, targets: ReferenceTargets,
                     inputs: Mapping[str, bytes]) -> FidelityReport:
    _bound(payload, MAX_RECORD_BYTES)
    _bound(targets.canonical_bytes(), MAX_RECORD_BYTES)
    first = graph.validate_score_report(payload, targets.canonical_bytes(), request=request,
                                        inputs=inputs, expected_targets=targets)
    # Independent parser/target reconstruction/count checks; no producer DSP.
    second = serialized.validate_score_report(payload, targets.canonical_bytes(), request=request,
                                               inputs=inputs)
    if first.canonical_bytes() != second.canonical_bytes():
        raise ValueError('producer and independent scoring verifier disagree')
    return second


@dataclass(frozen=True)
class SourceScore:
    """Exact admitted dry evidence, retained privately before any scheduling.

    Construction validates both complete reports against retained bytes. Canonical
    serialization is a digest-only receipt; it never serializes private audio.
    """

    request: ScoringRequest
    targets: ReferenceTargets
    report_bytes: bytes = field(repr=False)
    inputs: tuple[tuple[str, bytes], ...] = field(repr=False)
    source_tracks: tuple[tuple[str, int | None], ...]
    tuning_intents: tuple[tuple[str, ControlledTuningIntent], ...] = ()

    def __post_init__(self) -> None:
        inputs = tuple(self.inputs)
        if len(dict(inputs)) != len(inputs):
            raise ValueError('duplicate private input')
        object.__setattr__(self, 'inputs', _capture(dict(inputs)))
        tracks = tuple(sorted(self.source_tracks))
        intents = tuple(sorted(self.tuning_intents))
        paths = {item.path for item in self.request.candidates}
        if (len(dict(tracks)) != len(tracks) or set(dict(tracks)) != paths
                or len(dict(intents)) != len(intents) or set(dict(intents)) - paths):
            raise ValueError('source track/intent inventory contradicts dry request')
        object.__setattr__(self, 'source_tracks', tracks)
        object.__setattr__(self, 'tuning_intents', intents)
        self.validate()
        _bound(self.canonical_bytes(), MAX_RECORD_BYTES)

    def validate(self) -> FidelityReport:
        report = _validate_report(self.report_bytes, self.request, self.targets, dict(self.inputs))
        intents = dict(self.tuning_intents)
        for path, index in self.source_tracks:
            if report.graph['analyses'][path]['source_track_index'] != index:
                raise ValueError('source report changed admitted track binding')
            metric = next(m for a in report.artifacts if a.path == path for m in a.metrics if m.name == 'tuning')
            expected = intents[path].to_dict() if path in intents else None
            if metric.to_dict()['observations']['intent'] != expected:
                raise ValueError('source report changed original tuning intent')
        _require_passed(report)
        return report

    def to_dict(self) -> dict[str, Any]:
        report = _json_object(self.report_bytes)
        return {'schema': SOURCE_SCHEMA, 'claim': CLAIM,
                'request_sha256': self.request.sha256, 'targets_sha256': self.targets.sha256,
                'report_sha256': _digest(self.report_bytes),
                'profile_sha256': _identity(self.request.profile.to_dict()),
                'scorer_sha256': _identity(report['scorer']), 'runtime_sha256': _identity(report['runtime']),
                'inputs': [{'path': name, 'sha256': _digest(data), 'size': len(data)} for name, data in self.inputs],
                'source_tracks': dict(self.source_tracks),
                'tuning_intents': {name: intent.to_dict() for name, intent in self.tuning_intents}}

    def canonical_bytes(self) -> bytes:
        return canonical_bytes(self.to_dict())

    @property
    def sha256(self) -> str:
        return _digest(self.canonical_bytes())


def score_source(request: ScoringRequest, targets: ReferenceTargets, *, inputs: Mapping[str, bytes],
                 source_tracks: Mapping[str, int | None],
                 tuning_intents: Mapping[str, ControlledTuningIntent] | None = None) -> SourceScore:
    """Run M2A privately and return only after compatible source admission."""
    captured = _capture(inputs)
    retained = dict(captured)
    candidates = {item.path: retained[item.path] for item in request.candidates}
    report = graph.produce_report(request, targets, candidates, source_tracks=source_tracks,
                                  tuning_intents=tuning_intents, inputs=retained)
    return SourceScore(request, targets, report.canonical_bytes(), captured,
                       tuple(source_tracks.items()), tuple((tuning_intents or {}).items()))


def continue_after_source_score(source: SourceScore, continuation: Callable[[SourceScore], _T]) -> _T:
    """No scheduling/effects callback can run on stale or failed source evidence."""
    source.validate()
    return continuation(source)


def source_material_evidence(source: SourceScore, source_path: str) -> SourceMaterialEvidence:
    """Project exact admitted dry tuning into task 6's per-role material record."""
    report = source.validate()
    ref = next((item for item in source.request.candidates if item.path == source_path), None)
    if ref is None or dict(source.source_tracks).get(source_path) is None:
        raise ValueError('material needs an admitted source stem')
    index = dict(source.source_tracks)[source_path]
    assert index is not None
    captured = dict(source.inputs)
    # Reuse the established strongest-requirement checker. Note-level direct
    # pitches cannot erase setup-only MPE/MTS/SysEx or original renderer facts.
    modes = {required_tuning(MidiEvents.from_bytes(data).isolate_tracks()[index], {},
                             source_track_index=index, drums=ref.role == 'drums')
             for data in (captured[source.request.reference.path], source.targets.original.midi.payload)}
    manifest = _json_object(captured[source.request.render_manifest.path])
    for renderer in manifest.get('renderers', ()):
        if renderer['source_track_index'] == index:
            modes.add(renderer['required_tuning'])
    if modes - {'direct_12', 'channel_pitch'}:
        raise ValueError('unsupported original/renderer tuning requirement')
    if 'channel_pitch' in modes and source_path not in dict(source.tuning_intents):
        raise ValueError('event-only source has no controlled original tuning evidence')
    pcm = report.graph['analyses'][source_path]['pcm']
    metric = next(m for a in report.artifacts if a.path == source_path for m in a.metrics if m.name == 'tuning')
    raw = metric.to_dict()['observations']['report']
    if source_path in dict(source.tuning_intents):
        if raw is None or metric.state != 'passed':
            raise ValueError('controlled source lacks complete tuning evidence')
        measured = load_tuning_report(raw)
        return SourceMaterialEvidence(ref.role or 'unknown', ref.sha256, pcm['sample_rate'], pcm['frames'],
                                      'channel_pitch', 'controlled_monophonic_audio',
                                      tuple(row.window for row in measured.windows), measured.config,
                                      measured, ref.sha256)
    index = dict(source.source_tracks)[source_path]
    notes = [note for note in source.targets.notes if note.source_track_index == index]
    if any(note.pitch_mode not in ('direct_12', 'percussion') for note in notes):
        raise ValueError('uncontrolled source is not established direct 12-EDO')
    return SourceMaterialEvidence(ref.role or 'unknown', ref.sha256, pcm['sample_rate'], pcm['frames'], 'direct_12')


def chunk_identity(source: SourceScore, source_path: str, plan: ChunkPlan, index: int) -> str:
    """Use the guarded admission module's exact per-role chunk identity."""
    return source_chunk_identity(source_material_evidence(source, source_path), plan, index)


@dataclass(frozen=True)
class CandidateGraph:
    """Pre-scoring identity; policy-only selection changes do not enter this DAG."""

    source: SourceScore = field(repr=False)
    source_path: str
    material: EndpointMaterial
    plan: ChunkPlan
    prompts: tuple[PromptRecord, ...]
    requests: tuple[ProviderRequest, ...]
    decisions: tuple[EndpointAdmissionDecision, ...]

    def __post_init__(self) -> None:
        for name in ('prompts', 'requests', 'decisions'):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        self.validate()

    @property
    def source_ref(self) -> InputRef:
        matches = [item for item in self.source.request.candidates if item.path == self.source_path]
        if len(matches) != 1 or dict(self.source.source_tracks).get(self.source_path) is None:
            raise ValueError('candidate must bind one admitted source stem, not a mix')
        return matches[0]

    def validate(self) -> None:
        report = self.source.validate()
        ref = self.source_ref
        self.material.__post_init__()
        self.plan.__post_init__()
        count = len(self.plan.chunks)
        if not 1 <= count <= MAX_CHUNKS or any(len(items) != count for items in (
                self.prompts, self.requests, self.decisions)):
            raise ValueError('candidate requires every planned chunk exactly once')
        pcm = report.graph['analyses'][ref.path]['pcm']
        if self.plan.total_frames != pcm['frames'] or self.plan.sample_rate != pcm['sample_rate']:
            raise ValueError('candidate plan differs from exact dry source horizon')
        tuning = next(m for a in report.artifacts if a.path == ref.path for m in a.metrics if m.name == 'tuning')
        if self.material.kind == 'controlled_microtonal':
            raw = tuning.to_dict()['observations']['report']
            if raw is None or tuning.state != 'passed':
                raise ValueError('controlled material needs complete passing source tuning')
            measured = load_tuning_report(raw)
            if (self.material.sample_rate != measured.sample_rate
                    or self.material.required_windows != tuple(row.window for row in measured.windows)):
                raise ValueError('material changed exact original tone windows')
            reason, kind = 'admitted_controlled_microtonal', 'controlled_monophonic_audio'
        elif self.material.kind == 'direct_12':
            index = dict(self.source.source_tracks)[ref.path]
            notes = [note for note in self.source.targets.notes if note.source_track_index == index]
            if any(note.pitch_mode not in ('direct_12', 'percussion') for note in notes):
                raise ValueError('direct material contradicts original pitch modes')
            if ref.path in dict(self.source.tuning_intents):
                raise ValueError('controlled original intent cannot be relabeled direct')
            reason, kind = 'admitted_12_edo', 'direct_12'
        else:
            raise ValueError('unsupported candidate material')
        material_evidence = source_material_evidence(self.source, self.source_path)
        for index, (prompt, request, decision) in enumerate(zip(self.prompts, self.requests, self.decisions)):
            request.__post_init__()
            decision.__post_init__()
            if (decision.admitted is not True or decision.reason != reason
                    or decision.evidence_kind != kind or decision.evidence_failures
                    or decision.request_sha256 != request.sha256
                    or decision.source_evidence_sha256 != material_evidence.sha256):
                raise ValueError('candidate has no compatible admitted material decision')
            chunk = self.plan.chunks[index]
            identity = source_chunk_identity(material_evidence, self.plan, index)
            if (request.chunk_sha256 != identity or request.prompt_sha256 != prompt.sha256
                    or prompt.facts.chunk_id != identity or prompt.facts.role != ref.role
                    or prompt.facts.source_sha256 != ref.sha256
                    or prompt.facts.tuning_class != self.material.kind
                    or request.prompt != prompt.positive):
                raise ValueError('prompt/request/source/chunk provenance mismatch')
            if project_prompt(prompt.facts, variant=prompt.variant, template=prompt.template) != prompt:
                raise ValueError('prompt differs from deterministic fact projection')
            if (request.sample_rate != pcm['sample_rate'] or request.channels != pcm['channels']
                    or request.expected_frames != chunk.source_end_frame - chunk.source_start_frame):
                raise ValueError('provider request contradicts exact planned PCM range')
            payload = source_chunk_wav(dict(self.source.inputs)[ref.path], self.plan, index, channels=pcm['channels'])
            if (request.source_sha256, request.source_size) != (_digest(payload), len(payload)):
                raise ValueError('provider source chunk differs from exact admitted dry bytes')
        _bound(self.canonical_bytes(), MAX_RECORD_BYTES)

    def to_dict(self) -> dict[str, Any]:
        source = self.source.to_dict()
        return {'schema': GRAPH_SCHEMA, 'claim': CLAIM, 'source_gate_sha256': self.source.sha256,
                'source': self.source_ref.to_dict(), 'targets_sha256': self.source.targets.sha256,
                'source_report_sha256': _digest(self.source.report_bytes),
                'profile_sha256': source['profile_sha256'], 'scorer_sha256': source['scorer_sha256'],
                'runtime_sha256': source['runtime_sha256'], 'material': asdict(self.material),
                'plan_sha256': self.plan.sha256,
                'chunks': [{'chunk_sha256': request.chunk_sha256,
                            'prompt_sha256': prompt.sha256, 'request_sha256': request.sha256,
                            'decision': asdict(decision)}
                           for index, (prompt, request, decision) in enumerate(zip(
                               self.prompts, self.requests, self.decisions))]}

    def canonical_bytes(self) -> bytes:
        return canonical_bytes(self.to_dict())

    @property
    def sha256(self) -> str:
        return _digest(self.canonical_bytes())


@dataclass(frozen=True)
class CandidateAssessment:
    """Sanitized digest-only outcome with optional bounded *private* failed bytes.

    Audio/report bytes never occur in the receipt or repr. Failed payloads have no
    public/success-cache projection; retention is an explicit bounded choice.
    """

    graph_sha256: str
    audio_sha256: str
    audio_size: int
    report_sha256: str | None
    state: str
    diagnostic: str
    metrics: tuple[tuple[str, float, bool], ...]
    private_audio: bytes | None = field(default=None, repr=False)
    private_report: bytes | None = field(default=None, repr=False)
    candidate_graph: CandidateGraph | None = field(default=None, repr=False, compare=False)

    def __post_init__(self) -> None:
        _sha(self.graph_sha256)
        _sha(self.audio_sha256)
        if self.report_sha256 is not None:
            _sha(self.report_sha256)
        if type(self.audio_size) is not int or not 1 <= self.audio_size <= MAX_INPUT_BYTES:
            raise ValueError('candidate audio size outside bound')
        reasons = {'passed': 'required_fidelity_passed', 'failed': 'required_fidelity_failed',
                   'invalid': 'invalid_candidate_evidence'}
        if self.state not in reasons or self.diagnostic != reasons[self.state]:
            raise ValueError('candidate outcome must use sanitized closed diagnostics')
        if not isinstance(self.metrics, (tuple, list)):
            raise ValueError('candidate metrics must be a sequence')
        for row in self.metrics:
            if (not isinstance(row, (tuple, list)) or len(row) != 3
                    or row[0] not in ('notes', 'rhythm', 'tuning')
                    or type(row[1]) not in (int, float) or not math.isfinite(row[1])
                    or type(row[2]) is not bool or row[2] != (row[0] != 'tuning')):
                raise ValueError('malformed candidate metric evidence')
        object.__setattr__(self, 'metrics', tuple(tuple(row) for row in self.metrics))
        if self.state != 'passed' and self.metrics:
            raise ValueError('failed candidate cannot export selectable metrics')
        if self.state == 'passed' and (not self.metrics or self.private_report is None or self.private_audio is None):
            raise ValueError('admitted candidate needs complete retained evidence')
        if self.private_audio is not None:
            _bound(self.private_audio, MAX_INPUT_BYTES if self.state == 'passed' else MAX_PRIVATE_AUDIO_BYTES)
            if len(self.private_audio) != self.audio_size or _digest(self.private_audio) != self.audio_sha256:
                raise ValueError('retained candidate audio identity mismatch')
        if self.private_report is not None:
            _bound(self.private_report, MAX_RECORD_BYTES)
            if _digest(self.private_report) != self.report_sha256:
                raise ValueError('retained candidate report identity mismatch')
        if self.state == 'passed':
            if self.candidate_graph is None or self.candidate_graph.sha256 != self.graph_sha256:
                raise ValueError('admitted candidate needs its bound source graph')
            self.candidate_graph.validate()
            audio = self.private_audio or b''
            pcm = inspect_pcm(audio)
            if (pcm.frames != self.candidate_graph.plan.total_frames
                    or pcm.sample_rate != self.candidate_graph.plan.sample_rate
                    or pcm.channels != self.candidate_graph.requests[0].channels):
                raise ValueError('admitted candidate horizon differs from graph')
            request, inputs = _candidate_request(self.candidate_graph, audio)
            verified = _validate_report(self.private_report or b'', request, self.candidate_graph.source.targets, inputs)
            _unchanged_tuning(self.candidate_graph, verified)
            _require_passed(verified)
            if verified.graph['analyses']['candidate.wav']['source_track_index'] != dict(
                    self.candidate_graph.source.source_tracks)[self.candidate_graph.source_path]:
                raise ValueError('admitted candidate source track changed')
            report = verified.to_dict()
            expected = tuple(sorted((m['name'], m['value'], m['higher_is_better'])
                                    for a in report['artifacts'] for m in a['metrics'] if m['required']))
            if expected != self.metrics:
                raise ValueError('candidate metrics contradict retained report')

    @property
    def admitted(self) -> bool:
        return self.state == 'passed'

    def to_dict(self) -> dict[str, Any]:
        return {'schema': ASSESSMENT_SCHEMA, 'claim': CLAIM, 'graph_sha256': self.graph_sha256,
                'audio_sha256': self.audio_sha256, 'audio_size': self.audio_size,
                'report_sha256': self.report_sha256, 'state': self.state, 'diagnostic': self.diagnostic,
                'metrics': [{'name': name, 'value': value, 'higher_is_better': direction}
                            for name, value, direction in self.metrics],
                'limitations': list(graph.LIMITATIONS)}

    def canonical_bytes(self) -> bytes:
        return canonical_bytes(self.to_dict())

    @property
    def sha256(self) -> str:
        return _digest(self.canonical_bytes())

    def success_payloads(self) -> tuple[tuple[str, bytes], ...]:
        """Same eligibility gate for later success cache and public inventory."""
        if not self.admitted or self.private_audio is None or self.private_report is None:
            raise ValueError('failed candidate has no success payload inventory')
        self.__post_init__()
        return (('candidate.wav', self.private_audio), ('candidate.report.json', self.private_report),
                ('candidate.admission.json', self.canonical_bytes()))


def _candidate_request(candidate: CandidateGraph, audio: bytes) -> tuple[ScoringRequest, dict[str, bytes]]:
    source = candidate.source
    ref = InputRef('candidate.wav', _digest(audio), len(audio), 'audio', candidate.source_ref.role)
    request = ScoringRequest(source.request.reference, (ref,), source.request.render_manifest,
                             source.request.profile, ('candidate.targets.json', 'candidate.report.json'))
    inputs = dict(source.inputs)
    if ref.path in inputs:
        raise ValueError('candidate path aliases retained source input')
    inputs[ref.path] = audio
    _capture(inputs)
    return request, inputs


def _unchanged_tuning(candidate: CandidateGraph, report: FidelityReport) -> None:
    if candidate.material.kind != 'controlled_microtonal':
        return
    dry = candidate.source.validate()
    before = next(m for a in dry.artifacts if a.path == candidate.source_path for m in a.metrics if m.name == 'tuning')
    after = next(m for m in report.artifacts[0].metrics if m.name == 'tuning')
    a, b = before.to_dict()['observations'], after.to_dict()['observations']
    if b['intent'] != a['intent'] or b['report'] is None or not after.required or before.floor != after.floor:
        raise ValueError('post-restyle tuning changed original intent or floor')
    old, new = load_tuning_report(a['report']), load_tuning_report(b['report'])
    if (old.sample_rate != new.sample_rate or old.config != new.config
            or tuple(row.window for row in old.windows) != tuple(row.window for row in new.windows)
            or tuple(row.window for row in new.windows) != candidate.material.required_windows):
        raise ValueError('post-restyle tuning changed original tone windows/settings')


def assess_candidate(candidate: CandidateGraph, audio: bytes, *, report_bytes: bytes | None = None,
                     retain_failed_audio_bytes: int = 0) -> CandidateAssessment:
    """Score one full reconstructed stem, then independently verify before admission.

    Supplied reports follow the identical validation path (cache restore). Invalid
    evidence returns only closed diagnostics, never exception/provider text. No
    caller can replace the original targets, intents, profile or tuning floor.
    """
    candidate.validate()  # Failed/stale source cannot become candidate diagnostics.
    _bound(audio, MAX_INPUT_BYTES)
    if type(retain_failed_audio_bytes) is not int or not 0 <= retain_failed_audio_bytes <= MAX_PRIVATE_AUDIO_BYTES:
        raise ValueError('failed candidate retention outside private byte bound')
    report: FidelityReport | None = None
    state, diagnostic = 'invalid', 'invalid_candidate_evidence'
    try:
        pcm = inspect_pcm(audio)
        if (pcm.frames != candidate.plan.total_frames or pcm.sample_rate != candidate.plan.sample_rate
                or pcm.channels != candidate.requests[0].channels):
            raise ValueError('candidate is not the complete reconstructed source horizon')
        request, inputs = _candidate_request(candidate, audio)
        index = dict(candidate.source.source_tracks)[candidate.source_path]
        intent = dict(candidate.source.tuning_intents).get(candidate.source_path)
        if report_bytes is None:
            produced = graph.produce_report(request, candidate.source.targets, {'candidate.wav': audio},
                                            source_tracks={'candidate.wav': index},
                                            tuning_intents={'candidate.wav': intent} if intent else {}, inputs=inputs)
            report_bytes = produced.canonical_bytes()
        report = _validate_report(report_bytes, request, candidate.source.targets, inputs)
        if report.graph['analyses']['candidate.wav']['source_track_index'] != index:
            raise ValueError('candidate report changed source track')
        _unchanged_tuning(candidate, report)
        state, diagnostic = 'failed', 'required_fidelity_failed'
        _require_passed(report)
        state, diagnostic = 'passed', 'required_fidelity_passed'
    except (ValueError, TypeError, KeyError, ArithmeticError):
        # Never persist arbitrary exception messages, paths, provider text or payloads.
        pass
    admitted = state == 'passed'
    metrics = tuple(sorted((m.name, m.value, m.higher_is_better) for a in report.artifacts for m in a.metrics
                           if m.required and m.value is not None)) if admitted and report else ()
    retained_report = report.canonical_bytes() if report is not None and state != 'invalid' else None
    retained_audio = audio if admitted or len(audio) <= retain_failed_audio_bytes else None
    return CandidateAssessment(candidate.sha256, _digest(audio), len(audio),
                               _digest(retained_report) if retained_report else None, state, diagnostic,
                               metrics, retained_audio, retained_report, candidate if admitted else None)


def selection_evidence(assessment: CandidateAssessment, *, reserved_usd: float,
                       config: SelectionConfig) -> CandidateEvidence:
    """Revalidate retained evidence and project only the domain's required metrics.

    This is an evidence boundary, not orchestration. No DSP is rerun and no absent
    tuning/notes values are invented. The receipt identity binds the graph, exact
    audio and independently validated report; cost remains selection-only input.
    """
    if not isinstance(assessment, CandidateAssessment) or not isinstance(config, SelectionConfig):
        raise ValueError('selection needs typed assessment and configuration')
    config.__post_init__()
    assessment.__post_init__()
    candidate = assessment.candidate_graph
    if not assessment.admitted or candidate is None:
        raise ValueError('only validated passing assessments are selectable')
    role = candidate.source_ref.role or 'unknown'
    required = required_metric_order(role, controlled_tuning=candidate.material.kind == 'controlled_microtonal')
    names = {'notes': 'notes_f1', 'rhythm': 'rhythm_f', 'tuning': 'tuning_cents_p95'}
    measured = {names[name]: (value, higher) for name, value, higher in assessment.metrics}
    if set(measured) != set(required) or len(measured) != len(assessment.metrics):
        raise ValueError('assessment required metrics contradict source role/tuning domain')
    metrics = tuple(MetricValue(name, direction, measured[name][0], 'pass')
                    for name, direction in zip(config.metric_order, config.directions) if name in measured)
    if (tuple(metric.name for metric in metrics) != required
            or any(measured[metric.name][1] != (metric.direction == 'higher') for metric in metrics)):
        raise ValueError('assessment metric order/directions contradict selection policy')
    return CandidateEvidence(CANDIDATE_SCHEMA, assessment.sha256, role, metrics, reserved_usd, True)


def candidate_summary(assessment: CandidateAssessment) -> str:
    """Bounded CLI-ready wording without activating orchestration or publication."""
    assessment.__post_init__()
    return f'Candidate {assessment.state}. {CLAIM_SUMMARY}'


def validate_private_record(payload: bytes, expected: SourceScore | CandidateGraph | CandidateAssessment) -> None:
    """Exact canonical receipt verification against separately retained evidence.

    Digests do not authenticate an arbitrary receipt by themselves. Reconstruct
    the expected record from captured source/graph/report bytes before calling.
    """
    _bound(payload, MAX_RECORD_BYTES)
    expected.__post_init__()
    if payload != expected.canonical_bytes():
        raise ValueError('private scoring record differs from validated canonical evidence')


__all__ = ['CandidateAssessment', 'CandidateGraph', 'SourceScore', 'assess_candidate',
           'chunk_identity', 'continue_after_source_score', 'score_source', 'source_material_evidence',
           'candidate_summary', 'selection_evidence', 'validate_private_record']
