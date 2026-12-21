"""Event-level MIDI ingestion that keeps what the beat-level parser discards.

``aimusic.ml.midi_ingest.parse_midi_beats`` reduces a file to pitch sets and an
integer drum count per pulse. This module keeps every note with its instrument
role, velocity, duration, sixteenth-slot position inside its bar and signed
timing offset from that slot. The beat-level parser is untouched and remains
the compatibility path.

Slot grid: one slot is a sixteenth note (``ticks_per_beat / 4`` ticks), the same
unit ``planning.joint_rhythm`` uses. A bar is ``numerator * stride`` slots where
``stride = 16 // denominator`` is the number of slots in one native pulse, so
4/4 is 16 slots, 5/4 is 20 and 7/8 is 14.
"""

from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import median
from typing import Dict, List, Optional, Tuple

import mido

from aimusic.rhythm.roles import (
    DRUM_CHANNEL,
    DRUM_KIT,
    RoleConfig,
    TrackProfile,
    drum_role_for_pitch,
    resolve_track_role,
)

SLOTS_PER_WHOLE = 16


@dataclass(frozen=True)
class MidiNoteEvent:
    track_index: int
    channel: int
    program: Optional[int]
    role: str
    pitch: int
    onset_tick: int
    offset_tick: int
    velocity: int
    bar_index: int
    slot: int                  # nearest sixteenth slot inside the bar
    pulse: int                 # native pulse inside the bar (slot // stride)
    subpulse: int              # slot offset inside that pulse
    timing_offset_ticks: int   # onset minus the slot's grid tick; negative is early


@dataclass(frozen=True)
class MeterSegment:
    origin_tick: int
    stop_tick: int
    numerator: int
    denominator: int
    first_bar: int
    bar_count: int
    width_slots: int
    stride: int

    @property
    def signature(self) -> str:
        return f"{self.numerator}/{self.denominator}"


@dataclass(frozen=True)
class BarWindow:
    bar_index: int
    segment_index: int
    meter: str
    start_tick: int
    width_slots: int
    stride: int
    complete: bool
    events: Tuple[MidiNoteEvent, ...]


@dataclass(frozen=True)
class TrackRole:
    track_index: int
    channel: int
    name: str
    program: Optional[int]
    role: str
    source: str
    note_count: int


@dataclass(frozen=True)
class MidiEventGrid:
    ticks_per_beat: int
    tempo_bpm: float
    segments: Tuple[MeterSegment, ...]
    bars: Tuple[BarWindow, ...]
    tracks: Tuple[TrackRole, ...]
    unmatched_notes: int

    @property
    def slot_ticks(self) -> float:
        return self.ticks_per_beat / 4

    def events(self) -> Tuple[MidiNoteEvent, ...]:
        return tuple(event for bar in self.bars for event in bar.events)

    def unknown_tracks(self) -> Tuple[TrackRole, ...]:
        return tuple(track for track in self.tracks if track.role == "unknown")


@dataclass(frozen=True)
class _RawNote:
    track: int
    channel: int
    pitch: int
    onset: int
    offset: int
    velocity: int


def _stride_for(denominator: int) -> int:
    if denominator <= 0 or SLOTS_PER_WHOLE % denominator:
        raise ValueError(f"Unsupported time-signature denominator: {denominator}")
    return SLOTS_PER_WHOLE // denominator


def _scan_tracks(midi: mido.MidiFile):
    signatures: Dict[int, Tuple[int, int]] = {0: (4, 4)}
    tempo = mido.bpm2tempo(120)
    tempo_seen = False
    names: Dict[int, str] = {}
    programs: Dict[int, List[Tuple[int, int]]] = defaultdict(list)
    notes: List[_RawNote] = []
    unmatched = 0
    for index, track in enumerate(midi.tracks):
        tick = 0
        open_notes: Dict[Tuple[int, int], List[Tuple[int, int]]] = defaultdict(list)
        for message in track:
            tick += message.time
            if message.type == "track_name":
                names.setdefault(index, message.name)
            elif message.type == "set_tempo" and not tempo_seen:
                tempo, tempo_seen = message.tempo, True
            elif message.type == "time_signature":
                if message.numerator <= 0:
                    raise ValueError("MIDI time-signature numerator must be positive.")
                signatures[tick] = (message.numerator, message.denominator)
            elif message.type == "program_change":
                programs[message.channel].append((tick, message.program))
            elif message.type == "note_on" and message.velocity > 0:
                open_notes[(message.channel, message.note)].append((tick, message.velocity))
            elif message.type in ("note_off", "note_on"):
                stack = open_notes.get((message.channel, message.note))
                if stack:
                    onset, velocity = stack.pop(0)
                    notes.append(_RawNote(index, message.channel, message.note, onset, max(tick, onset), velocity))
        for (channel, pitch), stack in open_notes.items():
            for onset, velocity in stack:
                unmatched += 1
                notes.append(_RawNote(index, channel, pitch, onset, max(tick, onset), velocity))
    for changes in programs.values():
        changes.sort()
    return signatures, tempo, names, programs, notes, unmatched


def _program_at(programs: Dict[int, List[Tuple[int, int]]], channel: int, tick: int) -> Optional[int]:
    changes = programs.get(channel)
    if not changes:
        return None
    position = bisect_right([when for when, _ in changes], tick)
    return changes[position - 1][1] if position else changes[0][1]


def _polyphony(notes: List[_RawNote]) -> float:
    if not notes:
        return 1.0
    boundaries = sorted({note.onset for note in notes})
    counts = []
    for onset in boundaries:
        counts.append(sum(1 for note in notes if note.onset <= onset < max(note.offset, note.onset + 1)))
    return sum(counts) / len(counts)


def _build_segments(signatures: Dict[int, Tuple[int, int]], ticks_per_beat: int, end: int):
    changes = sorted(signatures.items())
    segments: List[MeterSegment] = []
    first_bar = 0
    for position, (origin, (numerator, denominator)) in enumerate(changes):
        if origin >= end:
            break
        last = position + 1 >= len(changes) or changes[position + 1][0] >= end
        stop = end if last else changes[position + 1][0]
        stride = _stride_for(denominator)
        bar_ticks = numerator * stride * ticks_per_beat / 4
        count = max(1, int(-(-(stop - origin) // bar_ticks)))
        segments.append(MeterSegment(origin, stop, numerator, denominator, first_bar,
                                     count, numerator * stride, stride))
        first_bar += count
    return tuple(segments)


def parse_midi_events(
    path: str | Path, config: Optional[RoleConfig] = None,
) -> MidiEventGrid:
    """Parse a MIDI file into role-labelled note events grouped by bar."""
    midi_path = Path(path)
    if not midi_path.is_file():
        raise FileNotFoundError(f"MIDI file not found: {midi_path}")
    midi = mido.MidiFile(str(midi_path))
    ticks_per_beat = midi.ticks_per_beat
    if ticks_per_beat <= 0:
        raise ValueError("MIDI training requires a positive ticks-per-quarter resolution.")
    config = RoleConfig() if config is None else config
    signatures, tempo, names, programs, notes, unmatched = _scan_tracks(midi)
    slot_ticks = ticks_per_beat / 4

    by_track: Dict[Tuple[int, int], List[_RawNote]] = defaultdict(list)
    for note in notes:
        by_track[(note.track, note.channel)].append(note)

    track_roles: Dict[Tuple[int, int], Tuple[str, str]] = {}
    track_rows: List[TrackRole] = []
    for (index, channel), items in sorted(by_track.items()):
        ordered = sorted(items, key=lambda n: n.onset)
        program = None if channel == DRUM_CHANNEL else _program_at(programs, channel, ordered[0].onset)
        profile = TrackProfile(index, channel, names.get(index, ""), program,
                               float(median(n.pitch for n in items)), _polyphony(items))
        role, source = resolve_track_role(profile, config)
        track_roles[(index, channel)] = (role, source)
        track_rows.append(TrackRole(index, channel, profile.name, program, role, source, len(items)))

    onsets = [note.onset for note in notes]
    # Half a slot of slack lets an early hit round forward into the next bar.
    end = int(max(onsets) + slot_ticks / 2) + 1 if onsets else 1
    segments = _build_segments(signatures, ticks_per_beat, end)

    per_bar: Dict[int, List[MidiNoteEvent]] = defaultdict(list)
    for note in sorted(notes, key=lambda n: (n.onset, n.pitch, n.track)):
        key = (note.track, note.channel)
        role, _ = track_roles[key]
        if role == DRUM_KIT:
            role = drum_role_for_pitch(note.pitch)
        segment_index = max(i for i, s in enumerate(segments) if s.origin_tick <= note.onset)
        segment = segments[segment_index]
        grid = round((note.onset - segment.origin_tick) / slot_ticks)
        grid_tick = segment.origin_tick + grid * slot_ticks
        if grid_tick >= segment.stop_tick and segment_index + 1 < len(segments):
            segment_index += 1
            segment = segments[segment_index]
            grid, grid_tick = 0, float(segment.origin_tick)
        bar_in_segment = int(grid // segment.width_slots)
        if bar_in_segment >= segment.bar_count:
            raise ValueError("Internal error: note falls outside the bar layout.")
        slot = grid - bar_in_segment * segment.width_slots
        bar_index = segment.first_bar + bar_in_segment
        program = None if note.channel == DRUM_CHANNEL else _program_at(programs, note.channel, note.onset)
        per_bar[bar_index].append(MidiNoteEvent(
            track_index=note.track, channel=note.channel, program=program, role=role,
            pitch=note.pitch, onset_tick=note.onset, offset_tick=note.offset,
            velocity=note.velocity, bar_index=bar_index, slot=slot,
            pulse=slot // segment.stride, subpulse=slot % segment.stride,
            timing_offset_ticks=round(note.onset - grid_tick)))

    bars: List[BarWindow] = []
    for segment_index, segment in enumerate(segments):
        bar_ticks = segment.width_slots * slot_ticks
        for k in range(segment.bar_count):
            index = segment.first_bar + k
            start = round(segment.origin_tick + k * bar_ticks)
            is_last_segment = segment_index + 1 == len(segments)
            complete = is_last_segment or segment.origin_tick + (k + 1) * bar_ticks <= segment.stop_tick
            bars.append(BarWindow(index, segment_index, segment.signature, start,
                                  segment.width_slots, segment.stride, complete,
                                  tuple(per_bar.get(index, ()))))
    return MidiEventGrid(ticks_per_beat, float(mido.tempo2bpm(tempo)), segments,
                         tuple(bars), tuple(track_rows), unmatched)
