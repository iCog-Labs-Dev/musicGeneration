"""Versioned, asset-free listening fixtures (not a replacement for Method A).

python -m aimusic.audio.demo_sources fixture-12 --seed 11 --out outputs/demo/fixture
The fourth source is freshly composed by the existing symbolic CLI; see
``docs/audio-demo-sources.md``. Source revisions change when musical intent does.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import io
import json
from pathlib import Path
import tempfile
from typing import Any

import mido

from aimusic.core.rng import RNGKey, randint

SOURCE_NAMES = ('fixture-12', 'reference-19', 'multitrack-19')
REVISION = 'aimusic.listening-sources/3'
PPQN = 480


# Track order and programs are common to both full-arrangement projections.
_TRACKS = (('drums', 0), ('bass', 33), ('comping', 0), ('lead', 81))
_ROLES = tuple(role for role, _ in _TRACKS)


@dataclass(frozen=True)
class _Note:
    logical_note_id: str
    role: str
    voice: int
    start_tick: int
    end_tick: int
    scale_degree: int | None  # Signed diatonic distance from C4; +7 is C5.
    velocity: int = 96
    drum_key: int | None = None


@dataclass(frozen=True)
class _Score:
    notes: tuple[_Note, ...]
    form: tuple[str, ...] = ('I', 'IV', 'V', 'I') * 2
    ticks_per_beat: int = PPQN
    tempo_us_per_beat: int = 500000
    meter: tuple[int, int] = (4, 4)

    @property
    def end_tick(self) -> int:
        return len(self.form) * self.meter[0] * self.ticks_per_beat


def _composition(key: RNGKey) -> tuple[_Score, RNGKey]:
    """Compose once in diatonic degrees, before selecting any temperament."""
    notes = []
    for bar, root in enumerate((0, 3, 4, 0) * 2):
        start = bar * 4 * PPQN
        for beat in range(4):
            at = start + beat * PPQN
            notes.append(_Note(f'b{bar + 1}:drums:beat{beat + 1}', 'drums', 0,
                               at, at + 120, None, 94,
                               drum_key=36 if beat % 2 == 0 else 38))
        for eighth, degree in enumerate((0, 2, 4, 2, 1, 3, 4, 1)):
            at = start + eighth * 240
            notes.append(_Note(f'b{bar + 1}:drums:hat{eighth + 1}', 'drums', 1,
                               at, at + 90, None, 68, 42))
            velocity, key = randint(key, 82, 105)
            notes.append(_Note(f'b{bar + 1}:lead:{eighth + 1}', 'lead', 0,
                               at, at + 180, root + 7 + degree, velocity))
        for half in range(2):
            at = start + half * 960
            notes.append(_Note(f'b{bar + 1}:bass:{half + 1}', 'bass', 0,
                               at, at + 840, root - 14, 92))
            for voice, degree in enumerate((0, 2, 4)):
                notes.append(_Note(f'b{bar + 1}:comping:{half + 1}:{voice + 1}',
                                    'comping', voice, at, at + 840, root + degree, 78))
    notes.sort(key=lambda n: (n.start_tick, _ROLES.index(n.role), n.voice))
    return _Score(tuple(notes)), key


def _step(note: _Note, edo: int, scale: tuple[int, ...]) -> int | None:
    if note.scale_degree is None:
        return None  # GM percussion is never a temperament coordinate.
    octave, degree = divmod(note.scale_degree, len(scale))
    return octave * edo + scale[degree] - scale[5]  # Anchor A4 at 440 Hz.


def _pitch(note: _Note, edo: int, scale: tuple[int, ...]) -> tuple[int, int]:
    step = _step(note, edo, scale)
    if step is None:
        assert note.drum_key is not None
        return note.drum_key, 0
    pitch = 69 + step * 12 / edo
    key = round(pitch)
    return key, round((pitch - key) / 2 * 8192)


def _channel(note: _Note, edo: int) -> int:
    if edo == 12:
        return (9, 0, 1, 2)[_ROLES.index(note.role)]
    # Independent comping voices share a logical track, never a melodic channel.
    return 2 + note.voice if note.role == 'comping' else {'drums': 9, 'bass': 1, 'lead': 5}[note.role]


def _track(events: list[tuple[int, Any]], end: int) -> Any:
    result = mido.MidiTrack()
    previous = 0
    # Stable same-tick order: setup, then per-note wheel, then note-on.
    for tick, message in sorted(events, key=lambda row: row[0]):
        result.append(message.copy(time=tick - previous))
        previous = tick
    result.append(mido.MetaMessage('end_of_track', time=end - previous))
    return result


def build_source(name: str, *, seed: int = 11) -> tuple[bytes, dict[str, Any]]:
    """Return deterministic SMF and original intent, without reading output.

    Every projection uses the same immutable score and explicitly threaded RNG.
    The seed varies only lead velocities, identically in both temperaments and
    the monophonic reference. Expected frequencies never depend on MIDI/audio.
    """
    if name not in SOURCE_NAMES:
        raise ValueError(f'Unknown demo source {name!r}; choose from {SOURCE_NAMES}')
    score, _ = _composition(RNGKey(seed))
    edo = 12 if name == 'fixture-12' else 19
    scale = (0, 2, 4, 5, 7, 9, 11) if edo == 12 else (0, 3, 6, 8, 11, 14, 17)
    tracks = (('lead', 81),) if name == 'reference-19' else _TRACKS
    roles = tuple(role for role, _ in tracks)
    notes = tuple(n for n in score.notes if n.role in roles)
    end = score.end_tick
    assert len(notes) >= 16 and all(0 <= n.start_tick < n.end_tick <= end for n in notes)
    midi = mido.MidiFile(type=1, ticks_per_beat=PPQN)
    midi.tracks.append(_track([(0, mido.MetaMessage('track_name', name=name)),
                              (0, mido.MetaMessage('set_tempo', tempo=score.tempo_us_per_beat)),
                              (0, mido.MetaMessage('time_signature', numerator=score.meter[0], denominator=score.meter[1]))], end))
    for label, program in tracks:
        own = [note for note in notes if note.role == label]
        events: list[tuple[int, Any]] = [(0, mido.MetaMessage('track_name', name=label))]
        for channel in sorted({_channel(n, edo) for n in own}):
            events.append((0, mido.Message('program_change', channel=channel, program=program)))
            if edo == 19 and channel != 9:
                for control, value in ((101, 0), (100, 0), (6, 2), (38, 0), (101, 127), (100, 127)):
                    events.append((0, mido.Message('control_change', channel=channel, control=control, value=value)))
        for note in own:
            channel = _channel(note, edo)
            pitch, wheel = _pitch(note, edo, scale)
            if edo == 19 and channel != 9:
                events.append((note.start_tick, mido.Message('pitchwheel', channel=channel, pitch=wheel)))
            events.append((note.start_tick, mido.Message('note_on', channel=channel, note=pitch,
                                                        velocity=note.velocity)))
            events.append((note.end_tick, mido.Message('note_off', channel=channel, note=pitch, velocity=0)))
        midi.tracks.append(_track(events, end))
    rows = []
    for note in notes:
        step = _step(note, edo, scale)
        rows.append({**asdict(note), 'track': 1 + roles.index(note.role),
                     'channel': _channel(note, edo), 'midi_note': _pitch(note, edo, scale)[0],
                     'edo_step_from_a4': step,
                     'expected_hz': None if step is None else 440 * 2 ** (step / edo)})
    windows = []
    if name == 'reference-19':
        samples_per_tick = 48000 * score.tempo_us_per_beat // (1_000_000 * PPQN)
        for row in rows:
            margin = (row['end_tick'] - row['start_tick']) // 3
            windows.append({'name': row['logical_note_id'],
                            'start_sample': (row['start_tick'] + margin) * samples_per_tick,
                            'stop_sample': (row['end_tick'] - margin) * samples_per_tick,
                            'expected_hz': row['expected_hz'], 'percussion': False})
    composition = {'bars': len(score.form), 'ticks_per_beat': score.ticks_per_beat,
                   'tempo_us_per_beat': score.tempo_us_per_beat, 'meter': list(score.meter),
                   'end_tick': end, 'form': list(score.form)}
    intent = {'schema': REVISION, 'source': name, 'edo': edo, 'reference_hz': 440,
              'composition_id': hashlib.sha256(_canonical(asdict(score))).hexdigest(),
              'composition': composition,
              'temperament_mapping': {'edo': edo, 'scale_steps': list(scale), 'tonic_step_from_a4': -scale[5]},
              'reference_midi_note': 69, 'sample_rate': 48000, 'notes': rows, 'windows': windows,
              'window_scope': 'original dry mono timing; no automatic retiming',
              'audio_pitch_accuracy': 'unmeasured', 'planner_reconciliation': 'not_applicable'}
    stream = io.BytesIO()
    midi.save(file=stream)
    return stream.getvalue(), intent


def _canonical(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=True,
                       allow_nan=False) + '\n').encode('ascii')


def write_source(name: str, output: Path, *, seed: int = 11) -> Path:
    """Exclusively publish source + intent + digest manifest; never overwrite.

    Reuse the renderer's pinned-directory/exclusive publication safety. Failure
    rolls back this call's files; a process crash can leave partial files, which
    a later call refuses rather than reusing. An empty output directory may remain.
    """
    midi, intent = build_source(name, seed=seed)
    from aimusic.audio.publication import pin_output
    payloads = {'source.mid': midi, 'expected.json': _canonical(intent)}
    payloads['source.json'] = _canonical({
        'schema': REVISION, 'source': name, 'seed': seed,
        'composition_id': intent['composition_id'],
        'generator': 'python -m aimusic.audio.demo_sources',
        'files': {filename: hashlib.sha256(data).hexdigest() for filename, data in payloads.items()},
        'tuning_requirement': 'direct_12' if name == 'fixture-12' else 'channel_pitch',
    })
    with pin_output(output) as pinned:
        pinned.check_new_files(list(payloads))
        with tempfile.TemporaryDirectory(prefix='aimusic-demo-') as tmp:
            staging = Path(tmp).resolve(strict=True)
            for filename, data in payloads.items():
                (staging / filename).write_bytes(data)
            pinned.publish(staging, list(payloads), replace=False)
    return output / 'source.mid'


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', choices=SOURCE_NAMES)
    parser.add_argument('--seed', type=int, default=11, help='shared lead velocities (default: 11)')
    parser.add_argument('--out', type=Path, required=True, help='exact output directory; no overwrites')
    args = parser.parse_args()
    try:
        path = write_source(args.source, args.out, seed=args.seed)
    except (OSError, ValueError, TypeError) as exc:
        parser.exit(1, f'Error: {exc}\n')
    print(path)


if __name__ == '__main__':
    main()
