"""Candidate-independent targets from exact renderer MIDI bytes."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

from aimusic.audio.midi_events import MidiEvents
from aimusic.audio.render.tuning import channel_pitch_evidence, required_tuning
from aimusic.audio.scoring.fidelity_model import InputRef, _sha, canonical_bytes
from aimusic.core.core_types import Score


ROLES = frozenset(('drums', 'bass', 'lead', 'comping', 'pads', 'ornament', 'piano'))


def _digest(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _check_payload(identity: InputRef, payload: bytes) -> None:
    if not isinstance(payload, bytes):
        raise ValueError('reference payload must be immutable bytes')
    if len(payload) != identity.size or _digest(payload) != identity.sha256:
        raise ValueError(f'reference identity/digest mismatch: {identity.path}')


def _identity(path: str, payload: bytes, kind: str) -> InputRef:
    return InputRef(path, _digest(payload), len(payload), kind)


def _track_evidence(events: MidiEvents) -> dict[int, tuple[str, tuple[int, ...], int]]:
    result = {}
    for index in sorted({note.track for note in events.notes}):
        names = {event.message.name for event in events.events
                 if event.track == index and event.message.type == 'track_name'}
        if len(names) != 1:
            raise ValueError('note-bearing source track requires exactly one track name')
        notes = [note for note in events.notes if note.track == index]
        result[index] = (next(iter(names)), tuple(sorted({note.channel for note in notes})), len(notes))
    return result


def _object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f'duplicate document field: {key}')
        result[key] = value
    return result


@dataclass(frozen=True)
class BoundDocument:
    identity: InputRef
    payload: bytes

    def __post_init__(self) -> None:
        _check_payload(self.identity, self.payload)
        value = self.value
        if not isinstance(value, dict):
            raise ValueError('reference document must be a JSON object')
        canonical_bytes(value)

    @property
    def value(self) -> dict[str, Any]:
        return json.loads(self.payload, object_pairs_hook=_object)

    def to_dict(self) -> dict[str, Any]:
        return {'identity': self.identity.to_dict(), 'value': self.value}


@dataclass(frozen=True)
class MidiReference:
    identity: InputRef
    payload: bytes

    def __post_init__(self) -> None:
        _check_payload(self.identity, self.payload)
        self.events()

    def events(self) -> MidiEvents:
        try:
            events = MidiEvents.from_bytes(self.payload)
        except (EOFError, OSError, KeyError, IndexError) as exc:
            raise ValueError(f'malformed reference MIDI: {exc}') from exc
        if not events.notes:
            raise ValueError('reference MIDI must contain paired notes')
        # MidiEvents expands CC64 only; other lifetime controls cannot be
        # silently treated as ordinary note-off timing.
        for event in events.events:
            msg = event.message
            if msg.type == 'control_change' and msg.control in (66, 69, 120, 121, 123, 124, 125, 126, 127):
                raise ValueError(f'unsupported note-lifetime control: CC{msg.control}')
        events.isolate_tracks()
        return events


@dataclass(frozen=True)
class OriginalReference:
    kind: str
    midi: MidiReference
    documents: tuple[BoundDocument, ...] = ()
    source_hash: str | None = None
    package_hash: str | None = None
    beatstates: bytes = b''

    def __post_init__(self) -> None:
        object.__setattr__(self, 'documents', tuple(self.documents))
        if not isinstance(self.beatstates, bytes):
            raise ValueError('beatstates evidence must be immutable bytes')
        if self.kind == 'imported_midi':
            if self.documents or self.source_hash or self.package_hash or self.beatstates:
                raise ValueError('imported MIDI cannot claim package/Score/tuning evidence')
            return
        if self.kind != 'render_package':
            raise ValueError('unsupported original reference kind')
        _sha(self.source_hash)  # type: ignore[arg-type]
        _sha(self.package_hash)  # type: ignore[arg-type]
        docs = {d.identity.kind: d for d in self.documents}
        expected = {'score', 'structure', 'tuning', 'manifest', 'reconciliation'}
        if len(docs) != len(self.documents) or set(docs) != expected:
            raise ValueError('package reference requires Score/structure/tuning/manifest/reconciliation documents')
        score, structure, tuning, manifest, report = (docs[k].value for k in (
            'score', 'structure', 'tuning', 'manifest', 'reconciliation'))
        Score.from_dict(score)
        source_hash = _digest(json.dumps(score, sort_keys=True).encode()
                              + self.midi.payload + str(structure['edo']).encode())
        package_hash = _digest(source_hash.encode() + json.dumps(structure, indent=2, sort_keys=True).encode()
                               + json.dumps(tuning, indent=2, sort_keys=True).encode() + self.beatstates)
        meta = manifest.get('render_package', {})
        if (source_hash != self.source_hash or package_hash != self.package_hash
                or meta.get('source_hash') != source_hash
                or meta.get('package_hash', meta.get('content_hash')) != package_hash
                or structure.get('source_hash') != 'sha256:' + source_hash
                or structure.get('edo') != tuning.get('edo')):
            raise ValueError('contradictory original package identity/tuning evidence')
        checks = report.get('checks')
        check_fields = {'track', 'field', 'expected', 'observed', 'tolerance', 'outcome'}
        if (report.get('passed') is not True or report.get('source') != 'original MIDI'
                or not isinstance(checks, list) or not checks
                or any(not isinstance(c, dict) or set(c) != check_fields
                       or c['outcome'] not in {'pass', 'informational', 'unavailable'} for c in checks)
                or not any(c['outcome'] == 'pass' for c in checks)):
            raise ValueError('original reconciliation must pass')
        rows = report.get('tracks')
        if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
            raise ValueError('original reconciliation tracks are malformed')
        required = {'source_track_index', 'name', 'role', 'channels', 'note_count'}
        if any(not required <= set(row) for row in rows):
            raise ValueError('original reconciliation track evidence is incomplete')
        indices = [row['source_track_index'] for row in rows]
        observed = _track_evidence(self.midi.events())
        if len(indices) != len(set(indices)) or set(indices) != set(observed):
            raise ValueError('original reconciliation track identity mismatch')
        declared = {row['name']: row for row in structure['tracks']}
        if len(declared) != len(structure['tracks']):
            raise ValueError('original structure track names must be unique')
        for row in rows:
            index = row['source_track_index']
            name, channels, note_count = observed[index]
            if (row['name'] != name or tuple(row['channels']) != channels
                    or row['note_count'] != note_count):
                raise ValueError('original reconciliation track identity contradicts bound MIDI')
            if row['name'] not in declared or _role(row['role']) != _role(declared[row['name']]['role']):
                raise ValueError('original reconciliation role contradicts structure')

    @classmethod
    def from_package_snapshot(cls, root: Path | str) -> OriginalReference:
        # Adapt an admitted private snapshot once, not a live package during DSP.
        from aimusic.audio.from_score import from_score, validate_package
        ctx = from_score(root)
        report = validate_package(ctx).reconciliation.to_dict()
        package = ctx.package
        payload = package.midi_path.read_bytes()
        midi = MidiReference(_identity('original/score.mid', payload, 'midi'), payload)
        documents = []
        for kind, path in (('score', package.score_path), ('structure', package.structure_path),
                           ('tuning', package.tuning_path), ('manifest', package.manifest_path)):
            payload = path.read_bytes()
            documents.append(BoundDocument(_identity('original/' + path.name, payload, kind), payload))
        payload = canonical_bytes(report)
        documents.append(BoundDocument(_identity('original/reconciliation.json', payload, 'reconciliation'), payload))
        return cls('render_package', midi, tuple(documents), package.source_hash, package.content_hash,
                   package.beatstates_path.read_bytes() if package.beatstates_path else b'')

    def to_dict(self) -> dict[str, Any]:
        return {'kind': self.kind, 'midi': self.midi.identity.to_dict(),
                'source_hash': self.source_hash, 'package_hash': self.package_hash,
                'documents': [d.to_dict() for d in sorted(self.documents, key=lambda d: d.identity.kind)],
                'beatstates_sha256': _digest(self.beatstates) if self.kind == 'render_package' else None,
                'intended_lattice': 'bound_tuning_metadata' if self.kind == 'render_package' else 'unknown'}


@dataclass(frozen=True)
class Transformation:
    input_sha256: str
    output_sha256: str
    documents: tuple[BoundDocument, ...]

    def __post_init__(self) -> None:
        _sha(self.input_sha256)
        _sha(self.output_sha256)
        object.__setattr__(self, 'documents', tuple(self.documents))
        paths = [d.identity.path for d in self.documents]
        if not paths or len(paths) != len(set(paths)):
            raise ValueError('transformation requires unique provenance documents')
        for document in self.documents:
            for key in ('input_sha256', 'output_sha256'):
                if key in document.value and document.value[key] != getattr(self, key):
                    raise ValueError('transformation document contradicts endpoint identity')

    def to_dict(self) -> dict[str, Any]:
        return {'input_sha256': self.input_sha256, 'output_sha256': self.output_sha256,
                'documents': [d.to_dict() for d in sorted(self.documents, key=lambda d: d.identity.path)]}


@dataclass(frozen=True)
class NoteTarget:
    id: int
    source_track_index: int
    role: str | None
    channel: int
    midi_key: int
    velocity: int
    onset_tick: int
    release_tick: int
    sounding_end_tick: int
    onset_sec: float
    release_sec: float
    sounding_end_sec: float
    pitch_mode: str
    wheel: int | None
    expected_hz: float | None


@dataclass(frozen=True)
class TrackTarget:
    source_track_index: int
    name: str
    role: str | None
    role_source: str
    note_ids: tuple[int, ...]


@dataclass(frozen=True)
class OnsetGroup:
    tick: int
    onset_sec: float
    note_ids: tuple[int, ...]


@dataclass(frozen=True)
class ReferenceTargets:
    renderer_input: InputRef
    original: OriginalReference
    transformations: tuple[Transformation, ...]
    midi_type: int
    ticks_per_beat: int
    notes: tuple[NoteTarget, ...]
    tracks: tuple[TrackTarget, ...]
    onset_groups: tuple[OnsetGroup, ...]
    limitations: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {'schema': 'aimusic.audio-fidelity-targets/1', 'renderer_input': self.renderer_input.to_dict(),
                'original': self.original.to_dict(), 'transformations': [t.to_dict() for t in self.transformations],
                'midi_type': self.midi_type, 'ticks_per_beat': self.ticks_per_beat,
                'notes': [asdict(n) for n in self.notes],
                'tracks': [dict(asdict(t), note_ids=list(t.note_ids)) for t in self.tracks],
                'onset_groups': [dict(asdict(g), note_ids=list(g.note_ids)) for g in self.onset_groups],
                'onset_grouping': 'exact_absolute_tick', 'limitations': list(self.limitations)}

    def canonical_bytes(self) -> bytes:
        return canonical_bytes(self.to_dict())

    @property
    def sha256(self) -> str:
        return _digest(self.canonical_bytes())


def _role(value: str) -> str:
    value = 'comping' if value == 'comp' else value
    if value not in ROLES:
        raise ValueError(f'unsupported source role: {value!r}')
    return value


def _roles(source: MidiEvents, original: OriginalReference,
           roles: Mapping[int, str] | None) -> tuple[dict[int, str], str]:
    indices = {n.track for n in source.notes}
    mapping = dict(roles or {})
    if any(type(index) is not int or index not in indices for index in mapping):
        raise ValueError('role mapping must use note-bearing source-track indices')
    mapping = {index: _role(value) for index, value in mapping.items()}
    role_source = 'explicit_import_mapping'
    if original.kind == 'render_package':
        report = next(d.value for d in original.documents if d.identity.kind == 'reconciliation')
        authoritative = {row['source_track_index']: _role(row['role']) for row in report['tracks']}
        if set(authoritative) != indices or any(authoritative[i] != role for i, role in mapping.items()):
            raise ValueError('renderer source-track role identity contradicts original reconciliation')
        names = {row['source_track_index']: row['name'] for row in report['tracks']}
        rendered = _track_evidence(source)
        if any(rendered[index][0] != names[index] for index in indices):
            raise ValueError('renderer source-track name/identity contradicts original reconciliation')
        mapping, role_source = authoritative, 'structure.json'
    for index, role in mapping.items():
        channels = {n.channel for n in source.notes if n.track == index}
        if (role == 'drums' and channels != {9}) or (role != 'drums' and 9 in channels):
            raise ValueError('source role conflicts with percussion channel evidence')
    return mapping, role_source


def _pitches(source: MidiEvents, metadata: dict[str, Any],
             score: Score | None = None) -> dict[int, tuple[str, int | None, float | None]]:
    result: dict[int, tuple[str, int | None, float | None]] = {}
    for index, stem in source.isolate_tracks().items():
        names = {e.message.name for e in stem.events if e.track == index and e.message.type == 'track_name'}
        if len(names) > 1:
            raise ValueError('contradictory source track names')
        name = next(iter(names), '')
        mode = required_tuning(stem, metadata, score=score, track_name=name, source_track_index=index)
        evidence = {}
        if mode == 'channel_pitch':
            rows = channel_pitch_evidence(stem)['notes']
            evidence = {(r['track'], r['channel'], r['tick'], r['midi_note']): r for r in rows}
        elif mode != 'direct_12':
            raise ValueError(f'unsupported reference tuning: {mode}')
        for note in source.notes:
            if note.track != index:
                continue
            if note.channel == 9:
                result[note.id] = ('percussion', None, None)
            elif mode == 'channel_pitch':
                row = evidence[(note.track, note.channel, note.start, note.pitch)]
                result[note.id] = (mode, row['wheel'], row['hz'])
            else:
                result[note.id] = (mode, 0, 440 * 2 ** ((note.pitch - 69) / 12))
    return result


def derive_targets(renderer_input: MidiReference, *, original: OriginalReference | None = None,
                   transformations: tuple[Transformation, ...] = (),
                   roles: Mapping[int, str] | None = None) -> ReferenceTargets:
    # Imported labels are declarations, not inferred authority. Event Hz is not
    # controlled tuning intent or measured audio Hz. Bind transformations without
    # asserting algorithm correctness; original Score never supplies target time.
    source = renderer_input.events()
    original = original or OriginalReference('imported_midi', renderer_input)
    transformations = tuple(transformations)
    previous = original.midi.identity.sha256
    for transformation in transformations:
        if transformation.input_sha256 != previous:
            raise ValueError('broken original-to-renderer transformation chain')
        previous = transformation.output_sha256
    if previous != renderer_input.identity.sha256:
        raise ValueError('changed renderer MIDI requires bound transformation provenance')
    mapping, role_source = _roles(source, original, roles)
    docs = {d.identity.kind: d.value for d in original.documents}
    score = Score.from_dict(docs['score']) if 'score' in docs else None
    metadata = docs.get('tuning', {})
    # Original unsupported tuning must not disappear behind a transformed file.
    _pitches(original.midi.events(), metadata, score)
    pitches = _pitches(source, metadata, score)
    tempo = source.tempo_map
    notes = tuple(NoteTarget(n.id, n.track, mapping.get(n.track), n.channel, n.pitch, n.velocity,
                             n.start, n.end, n.sounding_end, float(tempo.seconds(n.start)),
                             float(tempo.seconds(n.end)), float(tempo.seconds(n.sounding_end)), *pitches[n.id])
                  for n in source.notes)
    tracks = tuple(TrackTarget(index, next((e.message.name for e in source.events
                                           if e.track == index and e.message.type == 'track_name'), ''),
                               mapping.get(index), role_source if index in mapping else 'unavailable',
                               tuple(n.id for n in notes if n.source_track_index == index))
                   for index in sorted({n.track for n in source.notes}))
    groups: dict[int, list[int]] = {}
    for note in notes:
        groups.setdefault(note.onset_tick, []).append(note.id)
    onsets = tuple(OnsetGroup(tick, float(tempo.seconds(tick)), tuple(ids)) for tick, ids in sorted(groups.items()))
    limitations: tuple[str, ...] = ('event_pitch_is_not_measured_audio_or_controlled_tuning',)
    if original.kind == 'imported_midi':
        limitations += ('imported_midi_has_no_score_or_controlled_tuning_intent',)
    return ReferenceTargets(renderer_input.identity, original, transformations, source.type, source.ticks_per_beat,
                            notes, tracks, onsets, limitations)
