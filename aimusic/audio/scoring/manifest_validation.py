"""Explicit local render-document admission, shared by score and verification.

Anonymous JSON metadata is not renderer certification. Declared native documents
use the repository's closed validators; unknown wire schemas never get guessed.
"""
from __future__ import annotations

from typing import Any, Mapping

from aimusic.audio.render_manifest import RENDER_SCHEMA, validate_render_manifest
from aimusic.audio.scoring.fidelity_model import ScoringRequest, _json_object, canonical_bytes


_NATIVE_FIELDS = frozenset({'stem_layout_version', 'source', 'expressive_midi_sha256', 'analysis',
                            'effective_config', 'application_backend', 'renderers', 'duration_sec',
                            'release_tail_sec', 'code', 'runtime', 'stage_identity_version', 'transformation'})


def validate_scoring_manifest(payload: bytes, request: ScoringRequest, targets: Mapping[str, Any],
                              source_tracks: Mapping[str, int | None], *,
                              pcm: Mapping[str, Mapping[str, Any]] | None = None) -> None:
    """Validate declared fields and their bindings, without renderer/asset imports.

    Unversioned objects without native fields are caller annotations only. Empty
    objects remain valid for explicit synthetic/imported evidence; they establish
    no renderer identities. Exact bytes, not reserialized input, remain bound.
    """
    document = _json_object(payload)
    canonical_bytes(document)  # Reject nonfinite/unsupported JSON values too.
    if 'schema' not in document and not (_NATIVE_FIELDS & document.keys()):
        return
    if 'schema' in document and document['schema'] != RENDER_SCHEMA:
        raise ValueError('unsupported declared scoring render-manifest schema')
    try:
        validate_render_manifest(document)
    except OverflowError as exc:
        raise ValueError('render manifest contains an out-of-range number') from exc
    if document['expressive_midi_sha256'] != request.reference.sha256:
        raise ValueError('render manifest renderer MIDI identity contradicts reference')
    original = targets['original']
    source = document['source']
    expected = {'midi_sha256': original['midi']['sha256'], 'input_kind': original['kind'],
                'source_hash': original['source_hash'], 'package_hash': original['package_hash']}
    documents = {row['identity']['kind']: row['identity'] for row in original['documents']}
    expected.update({kind + '_sha256': documents.get(kind, {}).get('sha256') for kind in ('structure', 'tuning')})
    if any(value != expected[key] for key, value in source.items()):
        raise ValueError('render manifest original source contradicts bound provenance')
    renderers = {row['source_track_index']: row for row in document['renderers']}
    tracks = {row['source_track_index']: row for row in targets['tracks']}
    if len(renderers) != len(document['renderers']) or set(renderers) != set(tracks):
        raise ValueError('render manifest source-track inventory contradicts reference')
    for index, row in renderers.items():
        if tracks[index]['role'] is not None and row['role'] != tracks[index]['role']:
            raise ValueError('render manifest source-track role contradicts reference')
    for candidate in request.candidates:
        index = source_tracks[candidate.path]
        if index is not None and (index not in renderers or renderers[index]['role'] != candidate.role):
            raise ValueError('render manifest candidate/source-track role contradiction')

    if pcm is not None:
        rate = document['effective_config']['render']['sample_rate']
        if any(pcm[candidate.path]['sample_rate'] != rate for candidate in request.candidates):
            raise ValueError('render manifest sample rate contradicts candidate WAV metadata')
