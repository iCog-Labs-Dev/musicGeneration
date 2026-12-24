"""Admit native render provenance before constructing a scoring request.

The render cache envelope authenticates the role index, isolated MIDI and WAV
bytes. Source identities come from those records, never filenames or discovery.
"""
from __future__ import annotations

import hashlib
import io
from typing import Any

from aimusic.audio.cache import CACHE_VERSION, MANIFEST, fingerprint
from aimusic.audio.midi_events import MidiEvents
from aimusic.audio.publication import validate_names
from aimusic.audio.render_manifest import validate_render_manifest
from aimusic.audio.scoring.fidelity_model import InputRef, _json_object
from aimusic.audio.scoring.targets import ReferenceTargets
from aimusic.audio.scoring.tuning import ControlledTuningIntent
from aimusic.core.core_types import Score


def ref(name: str, payload: bytes, kind: str, role: str | None = None) -> InputRef:
    return InputRef(name, hashlib.sha256(payload).hexdigest(), len(payload), kind, role)


def admit_render(inputs: dict[str, bytes], renderer: bytes) -> tuple[dict[str, Any], dict[str, int | None], dict[int, str]]:
    manifest = _json_object(inputs['render.json'])
    validate_render_manifest(manifest, allow_legacy=False)
    if manifest['application_backend']['effective_backend'] != 'native':
        raise ValueError('scoring requires native render provenance')
    if hashlib.sha256(renderer).hexdigest() != manifest['expressive_midi_sha256']:
        raise ValueError('renderer MIDI identity differs from render manifest')
    envelope = _json_object(inputs['stems/' + MANIFEST])
    names = list(envelope['outputs'])
    validate_names(names)
    if (envelope['fingerprint'] != manifest or envelope['schema_version'] != CACHE_VERSION or
            envelope['complete'] is not True or envelope['key'] != fingerprint(manifest) or
            any(hashlib.sha256(inputs['stems/' + name]).hexdigest() != envelope['outputs'][name] for name in names) or
            inputs['stems/render.json'] != inputs['render.json']):
        raise ValueError('native render envelope is not current complete evidence')
    index = _json_object(inputs['stems/role_index.json'])
    if index['schema_version'] != manifest['stem_layout_version']:
        raise ValueError('role index layout differs from rendering')
    if set(index) != {'schema_version', 'stems', 'roles', 'generated'}:
        raise ValueError('unknown role-index fields')
    selected = {row['source_track_index']: row for row in manifest['renderers']}
    if len(selected) != len(manifest['renderers']):
        raise ValueError('duplicate renderer source track')
    events = MidiEvents.from_bytes(renderer)
    isolated = events.isolate_tracks()
    bindings: dict[str, int | None] = {}
    roles: dict[int, str] = {}
    expected_roles: dict[str, list[str]] = {}
    for row in index['stems']:
        if set(row) != {'id', 'source_track_index', 'name', 'role', 'role_source', 'channels', 'note_count', 'midi', 'wav'}:
            raise ValueError('missing or unknown source-track identity fields')
        track = row['source_track_index']
        if type(track) is not int or track in roles or track not in selected or track not in isolated:
            raise ValueError('role index source-track inventory mismatch')
        selection = selected[track]
        if row['role'] != selection['role'] or row['role_source'] != selection['role_source']:
            raise ValueError('role index contradicts renderer role provenance')
        validate_names([row['wav'], row['midi']])
        if row['wav'] not in names or row['midi'] not in names:
            raise ValueError('stem missing from render envelope')
        stem = isolated[track]
        track_names = {e.message.name for e in events.events if e.track == track and e.message.type == 'track_name'}
        channels = sorted({e.channel for e in events.events if e.track == track and e.channel is not None})
        if (track_names or {''}) != {row['name']} or channels != row['channels']:
            raise ValueError('stem name/channel provenance contradicts exact source track')
        # Exact isolated event bytes bind track identity even for same-role stems.
        encoded = io.BytesIO()
        stem.to_mido().save(file=encoded)
        if inputs['stems/' + row['midi']] != encoded.getvalue():
            raise ValueError('isolated MIDI contradicts exact renderer source track')
        sidecar_name = row['wav'] + '.json'
        if sidecar_name not in names:
            raise ValueError('stem renderer receipt missing from render envelope')
        sidecar = _json_object(inputs['stems/' + sidecar_name])
        if (sidecar['output_path'] != row['wav'] or
                sidecar['output_sha256'] != envelope['outputs'][row['wav']] or
                sidecar['midi_sha256'] != envelope['outputs'][row['midi']] or
                any(sidecar[key] != selection[key] for key in
                    ('requested_backend', 'effective_backend', 'fallback_reason', 'required_tuning', 'soundfont_sha256')) or
                sidecar['code_digest'] != selection['backend']['code_digest']):
            raise ValueError('stem renderer receipt contradicts source MIDI or candidate digest')
        if row['note_count'] != len(stem.notes):
            raise ValueError('stem note count contradicts renderer source track')
        name = 'stems/' + row['wav']
        if name in bindings:
            raise ValueError('duplicate candidate path')
        bindings[name] = track
        roles[track] = row['role']
        expected_roles.setdefault(row['role'], []).append(row['id'])
    if set(roles) != set(selected) or set(roles) != set(isolated) or index['roles'] != expected_roles:
        raise ValueError('incomplete role-index source inventory')
    mix = index['generated']['rough_mix']
    validate_names([mix])
    if mix not in names or 'stems/' + mix in bindings:
        raise ValueError('mix must be distinct and bound by render envelope')
    bindings['stems/' + mix] = None
    return manifest, bindings, roles


def original_intents(targets: ReferenceTargets, bindings: dict[str, int | None]) -> dict[str, ControlledTuningIntent]:
    """Map admitted original Score pitches, never renderer/candidate Hz, to IDs.

    Groove preserves note order within a source track. Cardinality, keys and
    channels must agree; unsupported reorder/pitch-curve evidence fails closed.
    Imported MIDI has no independent original Score tuning intent.
    """
    source = targets.original
    if source.kind != 'render_package':
        return {}
    documents = {doc.identity.kind: doc for doc in source.documents}
    score = Score.from_dict(documents['score'].value)
    tuning = documents['tuning'].value
    edo, base = tuning['edo'], tuning['base_tuning']
    original_events = source.midi.events()
    result = {}
    for path, index in bindings.items():
        if index is None:
            continue
        track = next(t for t in targets.tracks if t.source_track_index == index)
        notes = sorted((n for n in targets.notes if n.source_track_index == index), key=lambda n: (n.onset_tick, n.id))
        if track.role == 'drums' or (edo == 12 and not any(n.pitch_mode == 'channel_pitch' for n in notes)):
            continue
        names = {event.message.name for event in original_events.events
                 if event.track == index and event.message.type == 'track_name'}
        if len(names) != 1:
            raise ValueError('original controlled source-track name is ambiguous')
        score_notes = sorted((n for n in score.note_events if n.track == next(iter(names))), key=lambda n: (n.ton, n.h))
        original_notes = sorted((n for n in original_events.notes if n.track == index), key=lambda n: (n.start, n.id))
        if len(score_notes) != len(notes) or len(original_notes) != len(notes):
            raise ValueError('original controlled note cardinality mismatch')
        if any(n.pitch_curve for n in score_notes):
            raise ValueError('controlled scalar tuning cannot certify Score pitch curves')
        if any((a.pitch, a.channel) != (b.midi_key, b.channel) for a, b in zip(original_notes, notes)):
            raise ValueError('transformation reordered or substituted controlled source pitches')
        frequencies = tuple((n.id, 440 * 2 ** ((base + s.h * 12 / edo - 69) / 12)) for n, s in zip(notes, score_notes))
        result[path] = ControlledTuningIntent(targets.sha256, source.midi.identity.sha256,
                                             documents['score'].identity, frequencies)
    return result
