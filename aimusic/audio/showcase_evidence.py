"""Showcase claim boundaries over the unchanged objective review admission rules."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Any, Literal

from aimusic.audio.review_admission import CandidateEvidence, CandidateRequest, read_candidate
from aimusic.audio.review_bundle import ALL_GATES, REQUIRED_METRICS, canonical_bytes
from aimusic.audio.showcase_model import EvidenceRecord, ShowcaseFile


Classification = Literal['admitted', 'rejected_control']


def classify_candidate(candidate: CandidateEvidence, *, flattened: bool) -> Classification:
    """Review admits a valid negative experiment, not a tuned showcase render."""
    candidate.render.require_admitted()
    metrics = {metric.name: metric for metric in candidate.render.metrics}
    for name in REQUIRED_METRICS:
        if metrics[name].state != 'unmeasured':
            raise ValueError(f'showcase {name} must remain unmeasured')
    control = metrics['negative_control'].state == 'passed'
    if control != flattened:
        raise ValueError('showcase negative control classification mismatch')
    return 'rejected_control' if control else 'admitted'


@dataclass(frozen=True)
class AdmissionEvidence:
    candidate: CandidateEvidence
    classification: Classification
    report: ShowcaseFile
    payload: bytes
    records: tuple[EvidenceRecord, ...]


def adapt_evidence(root: Path, request: CandidateRequest, *, report_path: str) -> AdmissionEvidence:
    """Recompute all review gates, then project only supported public evidence.

    The caller supplies the original manifest/cache/source pins, not newly learned
    hashes. Returned report bytes are not written or published. Their one declared
    member is sufficient for the public evidence records; the private review graph
    remains diagnostic only and is never copied into the archive by this adapter.
    """
    ShowcaseFile(report_path, '0' * 64, 0)
    candidate = read_candidate(root, request)
    classification = classify_candidate(candidate, flattened=request.flattened)
    metrics = {metric.name: metric for metric in candidate.render.metrics}
    rows: list[dict[str, Any]] = []
    for name in ALL_GATES:
        metric = metrics[name]
        observations = metric.observations
        if name == 'events':
            observations = {'stems': [
                {key: choice[key] for key in ('role', 'source_track_index', 'required_tuning', 'tuning_evidence')}
                for choice in candidate.render.renderers
            ]}
        rows.append({'name': name, 'state': 'event_only' if name == 'events' else metric.state,
                     'reason': ('Reconstructed MIDI events only; not audio frequency accuracy'
                                if name == 'events' else metric.reason),
                     'method': metric.method, 'observations': observations})
    expressive = candidate.render.effective_config['stages']['expressivization']
    rows.extend((
        {'name': 'expressive_midi_diff', 'state': 'passed' if expressive else 'not_applicable',
         'reason': 'Recomputed expressive MIDI and diff' if expressive else 'Expressivization disabled',
         'method': 'review-admission/1' if expressive else None, 'observations': {}},
        {'name': 'mix_attenuation', 'state': 'passed',
         'reason': 'Exact attenuation-only source-stem sum; click excluded',
         'method': 'review-admission/1', 'observations': {}},
    ))
    for name in ('polyphonic_f0', 'rhythm_scorer', 'note_scorer'):
        rows.append({'name': name, 'state': 'unmeasured',
                     'reason': 'Not measured by this admission reader',
                     'method': None, 'observations': {}})
    for name in ('clap', 'fad', 'role_recognizability', 'aesthetic_groove', 'mastering',
                 'restyle', 'paid_services', 'production_quality'):
        rows.append({'name': name, 'state': 'excluded', 'reason': 'Outside showcase claim scope',
                     'method': None, 'observations': {}})
    payload = canonical_bytes({
        'schema': 'aimusic.showcase-admission/1', 'classification': classification,
        'source_sha256': candidate.source.sha256, 'render_sha256': candidate.render.sha256,
        'intent_sha256': None if request.intent is None else request.intent.sha256,
        'original_midi_sha256': None if request.original_midi is None else request.original_midi.sha256,
        'evidence': rows,
    })
    reference = ShowcaseFile(report_path, hashlib.sha256(payload).hexdigest(), len(payload))
    records = tuple(EvidenceRecord(**row, files=(reference,) if row['state'] in
                                   ('passed', 'failed', 'event_only') else ()) for row in rows)
    return AdmissionEvidence(candidate, classification, reference, payload, records)


__all__ = ['AdmissionEvidence', 'Classification', 'adapt_evidence', 'classify_candidate']
