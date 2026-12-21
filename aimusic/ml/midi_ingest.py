from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import mido


@dataclass(frozen=True)
class BeatWindow:
    """Notes active during one beat window."""

    beat_index: int
    meter_signature: str
    beat_in_bar: int
    bar_index: int
    harmonic_pitches: Tuple[int, ...]
    drum_onsets: int
    # Peak MIDI velocity per sixteenth, including zeros for empty slots.
    drum_accents: Tuple[int, ...] = ()


@dataclass(frozen=True)
class MidiBeatGrid:
    """Beat-quantized view of a MIDI file."""

    ticks_per_beat: int
    tempo_bpm: float
    beats: Tuple[BeatWindow, ...]


def _merge_tracks_to_messages(midi_file: mido.MidiFile) -> list[tuple[int, mido.Message]]:
    merged: list[tuple[int, mido.Message]] = []
    for track in midi_file.tracks:
        tick = 0
        for message in track:
            tick += message.time
            merged.append((tick, message))
    merged.sort(key=lambda item: item[0])
    return merged


METER_GRID = "denominator-v1"


def parse_midi_beats(path: str | Path) -> MidiBeatGrid:
    """Parse a MIDI file into beat-aligned harmonic and drum activity windows."""
    midi_path = Path(path)
    if not midi_path.is_file():
        raise FileNotFoundError(f"MIDI file not found: {midi_path}")

    midi_file = mido.MidiFile(str(midi_path))
    messages = _merge_tracks_to_messages(midi_file)
    ticks_per_beat = midi_file.ticks_per_beat

    if ticks_per_beat <= 0:
        raise ValueError("MIDI training requires a positive ticks-per-quarter resolution.")
    signatures = {0: (4, 4)}
    note_events = []
    last_onset = -1
    tempo = mido.bpm2tempo(120)
    for tick, message in messages:
        if message.type == "set_tempo":
            tempo = message.tempo
        elif message.type == "time_signature":
            if message.numerator <= 0:
                raise ValueError("MIDI time-signature numerator must be positive.")
            signatures[tick] = (message.numerator, message.denominator)
        elif message.type in {"note_on", "note_off"}:
            note_events.append((tick, message))
            if message.type == "note_on" and message.velocity > 0:
                last_onset = tick

    changes = sorted(signatures.items())
    end = last_onset + 1
    if end and changes[-1][1] == (7, 8) and changes[-1][0] < end:
        end = max(end, note_events[-1][0])
    beats: list[BeatWindow] = []
    active: dict[tuple[int, int], int] = {}
    bar_offset = cursor = 0
    for index, (origin, (numerator, denominator)) in enumerate(changes):
        if origin >= end:
            break
        stop = min(end, changes[index + 1][0]) if index + 1 < len(changes) else end
        unit = 4 * ticks_per_beat
        pulse_count = ((stop - origin) * denominator + unit - 1) // unit
        # Quantize relative to the signature change, so slightly early attacks
        # can land in the next pulse without moving harmony or raw hit counts.
        slots = 16 // denominator
        accents = [0] * (pulse_count * slots)
        for j in range(cursor, len(note_events)):
            tick, msg = note_events[j]
            if tick >= stop:
                break
            if msg.channel == 9 and msg.type == "note_on" and msg.velocity and slots:
                slot = (8 * (tick - origin) + ticks_per_beat) // (2 * ticks_per_beat)
                if slot < len(accents):
                    accents[slot] = max(accents[slot], msg.velocity)
        for pulse in range(pulse_count):
            start = origin + (pulse * unit + denominator - 1) // denominator
            right = min(stop, origin + ((pulse + 1) * unit + denominator - 1) // denominator)
            if start >= right:
                continue
            # Short 7/8 pulses need sustained harmony to keep the grid contiguous.
            held = set(active) if (numerator, denominator) == (7, 8) else set()
            onsets: set[int] = set()
            drums = 0
            while cursor < len(note_events) and note_events[cursor][0] < right:
                tick, message = note_events[cursor]
                cursor += 1
                sounding = message.type == "note_on" and message.velocity > 0
                if message.channel == 9:
                    drums += int(sounding)
                    continue
                key = (message.channel, message.note)
                if sounding:
                    onsets.add(message.note)
                    active[key] = active.get(key, 0) + 1
                elif active.get(key, 0) > 1:
                    active[key] -= 1
                else:
                    active.pop(key, None)
                    if tick == start:
                        held.discard(key)
            beats.append(BeatWindow(len(beats), f"{numerator}/{denominator}", pulse % numerator,
                                    bar_offset + pulse // numerator,
                                    tuple(sorted(onsets | {note for _, note in held})), drums,
                                    tuple(accents[pulse * slots:(pulse + 1) * slots])))
        bar_offset += (pulse_count + numerator - 1) // numerator

    return MidiBeatGrid(
        ticks_per_beat=ticks_per_beat,
        tempo_bpm=float(mido.tempo2bpm(tempo)),
        beats=tuple(beats),
    )
