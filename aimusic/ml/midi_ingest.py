from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, Tuple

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
    harmonic_midi_pitches: Tuple[float, ...] = ()


@dataclass(frozen=True)
class MidiBeatGrid:
    """Beat-quantized view of a MIDI file."""

    ticks_per_beat: int
    tempo_bpm: float
    beats: Tuple[BeatWindow, ...]


def _event_priority(message: mido.Message) -> int:
    msg_type = message.type
    if msg_type == "sysex":
        return 0
    if msg_type in {"set_tempo", "time_signature"}:
        return 1
    if msg_type == "control_change":
        return 2
    if msg_type == "note_off" or (msg_type == "note_on" and message.velocity == 0):
        return 3
    if msg_type == "pitchwheel":
        return 4
    if msg_type == "note_on":
        return 5
    return 6


def _merge_tracks_to_messages(midi_file: mido.MidiFile) -> list[tuple[int, int, mido.Message]]:
    merged: list[tuple[int, int, mido.Message]] = []
    order = 0
    for track in midi_file.tracks:
        tick = 0
        for message in track:
            tick += message.time
            merged.append((tick, order, message))
            order += 1
    merged.sort(key=lambda item: (item[0], _event_priority(item[2]), item[1]))
    return merged


def _parse_mts_bulk_tuning_dump(data: Tuple[int, ...]) -> list[float | None] | None:
    """Parse an MTS Bulk Tuning Dump SysEx payload (without F0/F7) into 128 MIDI pitches."""
    if len(data) < 406 or data[0] != 0x7E or data[2] != 0x08 or data[3] != 0x01:
        return None
    checksum = 0
    for value in data[:405]:
        checksum ^= value
    if (checksum & 0x7F) != (data[405] & 0x7F):
        return None
    table: list[float | None] = [None] * 128
    offset = 21  # 5-byte header + 16-byte tuning name
    for key in range(128):
        xx, yy, zz = data[offset : offset + 3]
        offset += 3
        if (xx, yy, zz) == (0x7F, 0x7F, 0x7F):
            table[key] = None
        else:
            fraction = ((yy & 0x7F) << 7) | (zz & 0x7F)
            table[key] = float(xx) + fraction / 16384.0
    return table


def _pitchwheel_to_fraction(pitch: int) -> float:
    return pitch / 8191.0 if pitch >= 0 else pitch / 8192.0


METER_GRID = "denominator-v1"


def parse_midi_beats(path: str | Path | BinaryIO) -> MidiBeatGrid:
    """Parse a MIDI file into beat-aligned harmonic and drum activity windows.

    Preserves microtonal tuning from both per-channel MPE pitch bends (with RPN 0,0
    pitch-bend sensitivity) and MTS Bulk Tuning Dump SysEx messages.
    """
    if isinstance(path, (Path, str)):
        midi_path = Path(path)
        if not midi_path.is_file():
            raise FileNotFoundError(f"MIDI file not found: {midi_path}")
        midi_file = mido.MidiFile(str(midi_path))
    else:
        midi_file = mido.MidiFile(file=path)
    messages = _merge_tracks_to_messages(midi_file)
    ticks_per_beat = midi_file.ticks_per_beat

    if ticks_per_beat <= 0:
        raise ValueError("MIDI training requires a positive ticks-per-quarter resolution.")
    signatures = {0: (4, 4)}
    timeline_events: list[tuple[int, mido.Message]] = []
    last_onset = -1
    last_note_tick = -1
    tempo = mido.bpm2tempo(120)
    for tick, _, message in messages:
        if message.type == "set_tempo":
            tempo = message.tempo
        elif message.type == "time_signature":
            if message.numerator <= 0:
                raise ValueError("MIDI time-signature numerator must be positive.")
            signatures[tick] = (message.numerator, message.denominator)
        elif message.type in {"note_on", "note_off", "pitchwheel", "control_change", "sysex"}:
            timeline_events.append((tick, message))
            if message.type in {"note_on", "note_off"}:
                last_note_tick = tick
                if message.type == "note_on" and message.velocity > 0:
                    last_onset = tick

    changes = sorted(signatures.items())
    end = last_onset + 1
    active_at_last_onset = (
        max((item for item in changes if item[0] <= last_onset), key=lambda item: item[0])
        if last_onset >= 0
        else None
    )
    if end and active_at_last_onset is not None and active_at_last_onset[1][1] >= 8 and last_note_tick >= 0:
        end = max(end, last_note_tick)
    beats: list[BeatWindow] = []
    active: dict[tuple[int, int], list[float]] = {}
    unmatched_offs_at_tick: dict[tuple[int, int], int] = {}
    last_event_tick = -1
    mts_table: list[float | None] = [None] * 128
    rpn_msb: dict[int, int] = {}
    rpn_lsb: dict[int, int] = {}
    bend_range_semitones: dict[int, float] = {}
    bend_fraction: dict[int, float] = {}
    bar_offset = cursor = 0
    for index, (origin, (numerator, denominator)) in enumerate(changes):
        if origin >= end:
            break
        stop = min(end, changes[index + 1][0]) if index + 1 < len(changes) else end
        unit = 4 * ticks_per_beat
        pulse_count = ((stop - origin) * denominator + unit - 1) // unit
        for pulse in range(pulse_count):
            start = origin + (pulse * unit + denominator - 1) // denominator
            right = min(stop, origin + ((pulse + 1) * unit + denominator - 1) // denominator)
            if start >= right:
                continue
            # Short eighth/sixteenth-note pulses need sustained harmony to keep the grid contiguous.
            held: dict[tuple[int, int], list[float]] = (
                {k: list(v) for k, v in active.items()} if denominator >= 8 else {}
            )
            onsets: set[int] = set()
            onset_pitches: list[float] = []
            drums = 0
            while cursor < len(timeline_events) and timeline_events[cursor][0] < right:
                tick, message = timeline_events[cursor]
                cursor += 1
                if tick != last_event_tick:
                    unmatched_offs_at_tick.clear()
                    last_event_tick = tick
                if message.type == "sysex":
                    parsed = _parse_mts_bulk_tuning_dump(tuple(message.data))
                    if parsed is not None:
                        mts_table = parsed
                    continue
                if message.type == "control_change":
                    ch = message.channel
                    if message.control == 101:
                        rpn_msb[ch] = message.value
                    elif message.control == 100:
                        rpn_lsb[ch] = message.value
                    elif message.control in (98, 99):
                        rpn_msb[ch] = 127
                        rpn_lsb[ch] = 127
                    elif rpn_msb.get(ch) == 0 and rpn_lsb.get(ch) == 0:
                        if message.control == 6:
                            bend_range_semitones[ch] = float(message.value)
                        elif message.control == 38:
                            base_semis = float(int(bend_range_semitones.get(ch, 2.0)))
                            bend_range_semitones[ch] = base_semis + message.value / 100.0
                    continue
                if message.type == "pitchwheel":
                    bend_fraction[message.channel] = _pitchwheel_to_fraction(message.pitch)
                    continue
                sounding = message.type == "note_on" and message.velocity > 0
                if message.channel == 9:
                    drums += int(sounding)
                    continue
                key = (message.channel, message.note)
                if sounding:
                    onsets.add(message.note)
                    base_pitch = mts_table[message.note]
                    if base_pitch is None:
                        base_pitch = float(message.note)
                    pitch_val = base_pitch + bend_fraction.get(message.channel, 0.0) * bend_range_semitones.get(
                        message.channel, 2.0
                    )
                    onset_pitches.append(pitch_val)
                    if unmatched_offs_at_tick.get(key, 0) > 0:
                        unmatched_offs_at_tick[key] -= 1
                    else:
                        active.setdefault(key, []).append(pitch_val)
                elif key in active:
                    stack = active[key]
                    if len(stack) > 1:
                        stack.pop()
                    else:
                        active.pop(key, None)
                        if tick == start:
                            held.pop(key, None)
                else:
                    unmatched_offs_at_tick[key] = unmatched_offs_at_tick.get(key, 0) + 1
            held_ints = {note for _, note in held}
            held_floats = [p for pitches in held.values() for p in pitches]
            all_floats = tuple(sorted(set(round(p, 6) for p in (*onset_pitches, *held_floats))))
            beats.append(BeatWindow(
                len(beats), f"{numerator}/{denominator}", pulse % numerator,
                bar_offset + pulse // numerator,
                tuple(sorted(onsets | held_ints)), drums,
                harmonic_midi_pitches=all_floats,
            ))
        bar_offset += (pulse_count + numerator - 1) // numerator

    return MidiBeatGrid(
        ticks_per_beat=ticks_per_beat,
        tempo_bpm=float(mido.tempo2bpm(tempo)),
        beats=tuple(beats),
    )
