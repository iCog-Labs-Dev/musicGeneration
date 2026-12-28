"""Independent structural validation of the canonical reference sidecar.

Byte identities are not signatures. Callers verifying local source artifacts must
also check their bytes; an optional independently derived target binds semantics.
"""


from __future__ import annotations


from dataclasses import fields


import math


from typing import Any


from aimusic.audio.scoring.fidelity_model import InputRef, _finite, _json_object, _sha, canonical_bytes


from aimusic.audio.scoring._verify_targets import NoteTarget, OnsetGroup, ReferenceTargets, ROLES, TrackTarget


from aimusic.core.core_types import Score


TARGET_FIELDS = {'schema', 'renderer_input', 'original', 'transformations', 'midi_type',
                 'ticks_per_beat', 'notes', 'tracks', 'onset_groups', 'onset_grouping', 'limitations'}


LIMITATIONS = ('event_pitch_is_not_measured_audio_or_controlled_tuning',)


def integer(value: Any, minimum: int = 0, maximum: int = 2**31 - 1) -> int:
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError('invalid bounded integer in target evidence')
    return value


def fields_exact(row: Any, names: set[str]) -> None:
    if not isinstance(row, dict) or set(row) != names:
        raise ValueError('missing or unknown evidence fields')


def _document(row: Any) -> InputRef:
    fields_exact(row, {'identity', 'value'})
    identity = InputRef.from_dict(row['identity'])
    if not isinstance(row['value'], dict):
        raise ValueError('bound source document requires object value')
    return identity


def _provenance(data: dict[str, Any], renderer: InputRef) -> None:
    original = data['original']
    fields_exact(original, {'kind', 'midi', 'source_hash', 'package_hash', 'documents',
                            'beatstates_sha256', 'intended_lattice'})
    midi = InputRef.from_dict(original['midi'])
    if midi.kind != 'midi' or midi.role is not None:
        raise ValueError('original identity must be MIDI')
    if not isinstance(original['documents'], list):
        raise ValueError('original documents must be a sequence')
    docs = [_document(row) for row in original['documents']]
    if [d.kind for d in docs] != sorted(d.kind for d in docs):
        raise ValueError('original documents must have canonical kind order')
    if len({d.path for d in docs}) != len(docs):
        raise ValueError('duplicate original document path')
    if original['kind'] == 'imported_midi':
        if (docs or any(original[k] is not None for k in ('source_hash', 'package_hash', 'beatstates_sha256'))
                or original['intended_lattice'] != 'unknown'):
            raise ValueError('imported MIDI cannot claim package evidence')
    elif original['kind'] == 'render_package':
        for key in ('source_hash', 'package_hash', 'beatstates_sha256'):
            _sha(original[key])
        if ({d.kind for d in docs} != {'score', 'structure', 'tuning', 'manifest', 'reconciliation'}
                or len(docs) != 5 or original['intended_lattice'] != 'bound_tuning_metadata'):
            raise ValueError('incomplete original package evidence')
        values = {row['identity']['kind']: row['value'] for row in original['documents']}
        Score.from_dict(values['score'])
        structure, tuning = values['structure'], values['tuning']
        meta = values['manifest'].get('render_package', {})
        if (structure.get('source_hash') != 'sha256:' + original['source_hash']
                or structure.get('edo') != tuning.get('edo')
                or meta.get('source_hash') != original['source_hash']
                or meta.get('package_hash', meta.get('content_hash')) != original['package_hash']
                or values['reconciliation'].get('passed') is not True
                or values['reconciliation'].get('source') != 'original MIDI'):
            raise ValueError('contradictory original package evidence')
        checks = values['reconciliation'].get('checks')
        check_fields = {'track', 'field', 'expected', 'observed', 'tolerance', 'outcome'}
        if (not isinstance(checks, list) or not checks
                or any(not isinstance(row, dict) or set(row) != check_fields
                       or row['outcome'] not in ('pass', 'informational', 'unavailable') for row in checks)
                or not any(row['outcome'] == 'pass' for row in checks)):
            raise ValueError('missing or failed original reconciliation checks')
        tracks = values['reconciliation'].get('tracks')
        if not isinstance(tracks, list) or not tracks:
            raise ValueError('missing original reconciliation source tracks')
        required = {'source_track_index', 'name', 'role', 'channels', 'note_count'}
        if any(not isinstance(row, dict) or not required <= set(row) for row in tracks):
            raise ValueError('malformed original source-track evidence')
        declared = {row['name']: row for row in structure['tracks']}
        if len(declared) != len(structure['tracks']):
            raise ValueError('duplicate original structure track names')
        source_indices = []
        for row in tracks:
            source_indices.append(integer(row['source_track_index'], 0, 65535))
            integer(row['note_count'], 1, 10000)
            if not isinstance(row['channels'], list) or not row['channels']:
                raise ValueError('missing original source-track channels')
            for channel in row['channels']:
                integer(channel, 0, 15)
            if row['channels'] != sorted(set(row['channels'])):
                raise ValueError('duplicate/noncanonical original track channels')
            role = 'comping' if row['role'] == 'comp' else row['role']
            declared_role = declared.get(row['name'], {}).get('role')
            declared_role = 'comping' if declared_role == 'comp' else declared_role
            if role not in ROLES or role != declared_role:
                raise ValueError('original role contradicts structure metadata')
            rendered = [track for track in data['tracks'] if track['source_track_index'] == row['source_track_index']]
            if len(rendered) != 1 or rendered[0]['name'] != row['name'] or rendered[0]['role'] != role:
                raise ValueError('renderer track identity contradicts original reconciliation')
        if len(source_indices) != len(set(source_indices)) or set(source_indices) != {t['source_track_index'] for t in data['tracks']}:
            raise ValueError('original reconciliation source-track inventory mismatch')
    else:
        raise ValueError('unsupported original reference kind')
    previous = midi.sha256
    if not isinstance(data['transformations'], list):
        raise ValueError('transformation chain must be a sequence')
    for transform in data['transformations']:
        fields_exact(transform, {'input_sha256', 'output_sha256', 'documents'})
        _sha(transform['input_sha256'])
        _sha(transform['output_sha256'])
        if transform['input_sha256'] != previous or not isinstance(transform['documents'], list):
            raise ValueError('broken transformation chain')
        identities = [_document(row) for row in transform['documents']]
        if [d.path for d in identities] != sorted(d.path for d in identities):
            raise ValueError('transformation documents must have canonical path order')
        if not identities or len({d.path for d in identities}) != len(identities):
            raise ValueError('missing/duplicate transformation documents')
        for row in transform['documents']:
            for key in ('input_sha256', 'output_sha256'):
                if key in row['value'] and row['value'][key] != transform[key]:
                    raise ValueError('contradictory transformation endpoints')
        previous = transform['output_sha256']
    if previous != renderer.sha256:
        raise ValueError('renderer MIDI is not the transformation endpoint')


def validate_targets(payload: bytes, *, expected: ReferenceTargets | None = None) -> dict[str, Any]:
    """Reject stubs, duplicate keys, noncanonical bytes and contradictory targets."""
    try:
        return _validate(payload, expected)
    except (TypeError, KeyError, AttributeError, OverflowError) as exc:
        raise ValueError(f'malformed canonical targets: {exc}') from exc


def _validate(payload: bytes, expected: ReferenceTargets | None) -> dict[str, Any]:
    data = _json_object(payload)
    fields_exact(data, TARGET_FIELDS)
    if canonical_bytes(data) != payload:
        raise ValueError('targets must use exact canonical bytes')
    if expected is not None and expected.canonical_bytes() != payload:
        raise ValueError('targets contradict independently derived reference')
    if data['schema'] != 'aimusic.audio-fidelity-targets/1' or data['onset_grouping'] != 'exact_absolute_tick':
        raise ValueError('invalid target schema/grouping')
    renderer = InputRef.from_dict(data['renderer_input'])
    if renderer.kind != 'midi' or renderer.role is not None:
        raise ValueError('target renderer must be unlabelled MIDI identity')
    integer(data['midi_type'], 0, 1)
    integer(data['ticks_per_beat'], 1, 32767)
    _provenance(data, renderer)
    limits = LIMITATIONS + (('imported_midi_has_no_score_or_controlled_tuning_intent',)
                            if data['original']['kind'] == 'imported_midi' else ())
    if data['limitations'] != list(limits):
        raise ValueError('target limitations contradict source domain')
    for key in ('notes', 'tracks', 'onset_groups'):
        if not isinstance(data[key], list) or not 0 < len(data[key]) <= 10000:
            raise ValueError('target inventories must be nonempty and bounded')
    notes: dict[int, dict[str, Any]] = {}
    tick_times: dict[int, float] = {}
    for row in data['notes']:
        fields_exact(row, {f.name for f in fields(NoteTarget)})
        index = integer(row['id'], 0, 9999)
        if index in notes:
            raise ValueError('duplicate target note ID')
        notes[index] = row
        integer(row['source_track_index'], 0, 65535)
        if data['midi_type'] == 0 and row['source_track_index'] != 0:
            raise ValueError('type-0 MIDI targets must have source track zero')
        integer(row['channel'], 0, 15)
        integer(row['midi_key'], 0, 127)
        integer(row['velocity'], 1, 127)
        if row['role'] is not None and row['role'] not in ROLES:
            raise ValueError('unknown target role')
        ticks = [integer(row[k]) for k in ('onset_tick', 'release_tick', 'sounding_end_tick')]
        times = [_finite(row[k], k) for k in ('onset_sec', 'release_sec', 'sounding_end_sec')]
        if not (0 <= ticks[0] < ticks[1] <= ticks[2] and 0 <= times[0] < times[1] <= times[2] <= 600):
            raise ValueError('invalid target interval')
        for tick, time in zip(ticks, times):
            if tick in tick_times and tick_times[tick] != time:
                raise ValueError('same MIDI tick has contradictory seconds')
            tick_times[tick] = time
        if row['channel'] == 9:
            if (row['pitch_mode'] != 'percussion' or row['wheel'] is not None or row['expected_hz'] is not None
                    or row['role'] not in (None, 'drums')):
                raise ValueError('percussion cannot carry pitched frequency evidence')
        else:
            if row['role'] == 'drums' or row['pitch_mode'] not in ('direct_12', 'channel_pitch'):
                raise ValueError('invalid pitched target domain')
            wheel = integer(row['wheel'], -8192, 8191)
            hz = _finite(row['expected_hz'], 'expected_hz')
            pitch = row['midi_key'] - 69 + (wheel * 2 / 8192 if row['pitch_mode'] == 'channel_pitch' else 0)
            if (hz <= 0 or not math.isclose(hz, 440 * 2 ** (pitch / 12), rel_tol=1e-12)
                    or (row['pitch_mode'] == 'direct_12' and wheel != 0)):
                raise ValueError('invalid target frequency')
    if list(notes) != list(range(len(notes))):
        raise ValueError('target IDs must be canonical contiguous source order')
    ordered_times = [tick_times[t] for t in sorted(tick_times)]
    if any(b <= a for a, b in zip(ordered_times, ordered_times[1:])) or tick_times.get(0, 0) != 0:
        raise ValueError('target tick/seconds map must strictly increase from zero')
    indices = []
    for row in data['tracks']:
        fields_exact(row, {f.name for f in fields(TrackTarget)})
        index = integer(row['source_track_index'], 0, 65535)
        indices.append(index)
        if not isinstance(row['name'], str) or any(ord(c) < 32 for c in row['name']):
            raise ValueError('invalid track name')
        selected = [n for n in notes.values() if n['source_track_index'] == index]
        if not selected or row['note_ids'] != [n['id'] for n in selected] or any(n['role'] != row['role'] for n in selected):
            raise ValueError('track inventory or role contradicts notes')
        for note_id in row['note_ids']:
            integer(note_id, 0, 9999)
        expected_source = ('unavailable' if row['role'] is None else
                           'structure.json' if data['original']['kind'] == 'render_package' else 'explicit_import_mapping')
        if row['role_source'] != expected_source:
            raise ValueError('track role provenance contradicts source')
    if indices != sorted({n['source_track_index'] for n in notes.values()}):
        raise ValueError('track inventory must cover every source exactly once')
    groups = []
    for tick in sorted({n['onset_tick'] for n in notes.values()}):
        groups.append({'tick': tick, 'onset_sec': tick_times[tick],
                       'note_ids': [n['id'] for n in notes.values() if n['onset_tick'] == tick]})
    for row in data['onset_groups']:
        fields_exact(row, {f.name for f in fields(OnsetGroup)})
        integer(row['tick'])
        _finite(row['onset_sec'], 'onset group seconds')
        for note_id in row['note_ids']:
            integer(note_id, 0, 9999)
    if data['onset_groups'] != groups:
        raise ValueError('onset groups contradict exact target note boundaries')
    return data

