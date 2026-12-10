"""Opt-in, seeded 12-EDO fusion/prog arrangement over a Method A beat path."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from aimusic.core.config import DecodeConfig
from aimusic.core.core_types import BeatState, NoteEvent, Score
from aimusic.core.rng import RNGKey
from aimusic.core.vocab import Vocabularies
from aimusic.render.midi_render import TrackInstrumentConfig


@dataclass(frozen=True)
class Chord:
    root: int
    # Third, seventh, color, and supporting pitches, in that priority order.
    voices: tuple[int, ...]


CHORDS = {
    "Cm9": Chord(0, (51, 58, 62, 55)), "F13": Chord(5, (57, 51, 62, 55)),
    "Dbmaj7#11": Chord(1, (53, 60, 55, 56)), "G7b9": Chord(7, (59, 53, 56, 62)),
    "G7alt": Chord(7, (59, 53, 56, 63)), "Abmaj9": Chord(8, (60, 55, 58, 63)),
    "Dm7b5": Chord(2, (53, 60, 56, 50)), "Bb13": Chord(10, (50, 56, 55, 60)),
    "Ebmaj9": Chord(3, (55, 50, 65, 58)), "Am9": Chord(9, (60, 55, 59, 64)),
    "Fmaj7#11": Chord(5, (57, 52, 59, 60)), "D13": Chord(2, (54, 60, 59, 64)),
    "E7#9": Chord(4, (56, 50, 55, 59)), "Cm6/9": Chord(0, (51, 57, 62, 55)),
}
FORM = (
    "Cm9", "Cm9 F13", "Dbmaj7#11", "G7b9", "Cm9", "Abmaj9", "Dm7b5 G7alt", "Cm9",
    "Cm9", "F13", "Abmaj9 Bb13", "Ebmaj9", "Dbmaj7#11", "Cm9", "Dm7b5 G7alt", "Cm9 E7#9",
    "Am9", "Fmaj7#11", "D13", "E7#9", "Am9", "Fmaj7#11", "Dm7b5", "G7alt",
    "Cm9", "Cm9 F13", "Dbmaj7#11", "G7b9", "Cm9 Abmaj9", "Dm7b5 G7alt", "Cm9 G7b9", "Cm6/9",
)
VARIATIONS = {
    2: ("Dbmaj7#11", "Abmaj9 Dbmaj7#11"),
    9: ("F13", "Cm9 F13"),
    12: ("Dbmaj7#11", "Abmaj9 Dbmaj7#11"),
    18: ("D13", "Fmaj7#11 D13"),
    22: ("Dm7b5", "Dm7b5 G7alt"),
    28: ("Cm9 Abmaj9", "Abmaj9 F13"),
}
PITCH_NAMES = ("C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B")
KICKS = (((0,), (), (0, 2), ()), ((0, 3), (), (2,), ()))
COMPING = (((2,), (), (3,), (2,)), ((), (2,), (3,), (1,)))
CALL = ((2, 2, 0), (4, 3, 1), (8, 2, 2), (11, 3, 0))
ANSWER = ((0, 3, 1), (5, 2, 0), (8, 3, 2), (13, 2, 1))
BRIDGE = ((0, 2, 0), (3, 2, 2), (6, 2, 1), (10, 2, 2), (13, 2, 0))
CADENCE = ((2, 2, 2), (5, 2, 1), (8, 6, 0))


def _is_bridge(bar: int) -> bool:
    return 16 <= bar % len(FORM) < 24


def _nearest(pc: int, anchor: int, register: tuple[int, int]) -> int:
    low, high = register
    candidates = [p for p in range(low, high + 1) if p % 12 == pc % 12]
    return min(candidates, key=lambda p: (abs(p - anchor), p)) if candidates else min(high, max(low, anchor))


@dataclass(frozen=True)
class FusionArrangement:
    score: Score
    chords: tuple[str, ...]
    keys: tuple[str, ...]
    grooves: tuple[str, ...]


def arrange_fusion_prog(
    path: Sequence[BeatState], vocabularies: Vocabularies, *, key: RNGKey,
    tempo_bpm: float, decode_config: DecodeConfig,
) -> FusionArrangement:
    """Use the bridge's groove and boundaries with a seeded phrase-level chord form."""
    states = path[:-1]
    if not states or len(states) % 4 or any(
        vocabularies.meters.token_for_id(state.meter_id).label != "4/4" for state in states
    ):
        raise ValueError("The fusion-prog arrangement needs whole bars in 4/4.")
    harmony_rng = key.derive("fusion-prog.harmony").generator()
    melody_rng = key.derive("fusion-prog.melody").generator()
    rhythm_rng = key.derive("fusion-prog.rhythm").generator()
    shift = harmony_rng.choice((-3, -2, 0, 2, 3, 5))
    bars = len(states) // 4
    symbols: list[str] = []
    key_labels: list[str] = []
    groove_labels: list[str] = []
    for bar in range(bars):
        index = bar % len(FORM)
        phrase = harmony_rng.choice(VARIATIONS.get(index, (FORM[index],)))
        changes = ("Cm6/9" if bar == bars - 1 else phrase).split()
        symbols.extend((changes[0], changes[0], changes[-1], changes[-1]))
        center = 9 if _is_bridge(bar) and bar != bars - 1 else 0
        key_labels.extend((PITCH_NAMES[(center + shift) % 12] + " minor",) * 4)

    notes: list[NoteEvent] = []
    ticks = 480
    slot_ticks = ticks // 4
    density = {
        "bass": decode_config.bass_density, "comping": decode_config.comping_density,
        "lead": decode_config.lead_density, "drums": decode_config.drum_density,
    }

    def hit(track: str, pitch: int, slot: int, duration: float, velocity: int, delay: int = 0) -> None:
        if density[track] <= 0:
            return
        start = slot * slot_ticks + delay
        end = min(len(states) * ticks, start + round(duration * slot_ticks))
        notes.append(NoteEvent(start, end, pitch, min(120, max(22, velocity)) / 127, track=track))

    bass_anchor, lead_anchor = 40, 72
    for bar in range(bars):
        base = bar * 16
        phrase_end = bar % 4 == 3 and bar < bars - 1
        barsync = sum(
            vocabularies.grooves.token_for_id(state.groove_id).family == "syncopated"
            for state in states[bar * 4:bar * 4 + 4]
        ) >= 2
        sync = int(barsync or bar % 4 in (1, 2) or (_is_bridge(bar) and bar % 2 == 0))
        groove_labels.extend(("syncopated" if sync else "straight",) * 4)
        for beat in range(4):
            index = bar * 4 + beat
            slot = base + beat * 4
            chord = CHORDS[symbols[index]]
            following = CHORDS[symbols[min(index + 1, len(states) - 1)]]
            chord_changed = index == 0 or symbols[index] != symbols[index - 1]
            pickup = beat == 3 and bar < bars - 1 and (phrase_end or following.root != chord.root)
            kicks = set(KICKS[sync][beat])
            if chord_changed and beat != 3:
                kicks.add(0)
            if pickup:
                kicks.add(3)
            for onset in sorted(kicks):
                accent = onset == 0
                pitch_class = chord.root if accent or chord_changed else chord.root + 7
                if pickup and onset == 3 and following.root != chord.root:
                    pitch_class = following.root - 1
                bass_anchor = _nearest(pitch_class + shift, bass_anchor, decode_config.bass_register)
                hit("bass", bass_anchor, slot + onset, 1.72 if accent else .72,
                    (101 if accent else 77) + rhythm_rng.randint(-3, 3))
                hit("drums", 36, slot + onset, .48, (104 if accent else 94) + rhythm_rng.randint(-4, 4))

            if beat in (1, 3):
                hit("drums", 38, slot, .56, 108 if beat == 1 else 113, delay=5)
            if beat == 2 and sync:
                hit("drums", 38, slot + 3, .36, 38 + rhythm_rng.randint(-4, 4))
            if phrase_end and beat == 3:
                hit("drums", 47, slot + 1, .44, 80)
                hit("drums", 45, slot + 2, .44, 86)
            for onset in (0, 2):
                open_hat = onset == 2 and beat == 3 and bar < bars - 1 and not phrase_end
                hit("drums", 46 if open_hat else 42, slot + onset, .56 if open_hat else .28,
                    (72 if open_hat else 64 - 5 * onset) + rhythm_rng.randint(-4, 4))
            if beat == 0 and bar % 4 == 0:
                hit("drums", 49, slot, 1.4, 91)

            comp_slots = (0,) if beat == 0 and bar % 4 == 0 else COMPING[sync][beat]
            if phrase_end and beat == 3:
                comp_slots = ()
            if bar == bars - 1 and beat == 3:
                comp_slots = (0,)
            voices = sorted(chord.voices[:3 if sync else 4], reverse=True)
            for onset in comp_slots:
                for voice, pitch in enumerate(voices):
                    hit("comping", pitch + shift, slot + onset, 2.32 if onset == 0 else .8,
                        (96 if onset == 0 else 85) - 5 * voice, delay=4)

        phrase_bar = bar % 8
        lead_pattern: tuple[tuple[int, int, int], ...]
        if bar == bars - 1:
            lead_pattern = ((0, 3, 2), (5, 2, 1), (8, 7, -1))
        elif phrase_bar in (3, 7):
            lead_pattern = CADENCE
        elif _is_bridge(bar):
            lead_pattern = BRIDGE if phrase_bar % 2 == 0 else ANSWER
        else:
            lead_pattern = CALL if phrase_bar in (0, 2, 4) else ANSWER
        for note_index, (onset, length, tone) in enumerate(lead_pattern):
            chord = CHORDS[symbols[bar * 4 + onset // 4]]
            pitch_class = chord.root if tone < 0 else chord.voices[tone] % 12
            if note_index == 0 and phrase_bar == 0:
                lead_anchor = 76 if _is_bridge(bar) else 71
            pitch = _nearest(pitch_class + shift, lead_anchor, decode_config.lead_register)
            if phrase_bar in (3, 7) and note_index == len(lead_pattern) - 1:
                hit("lead", pitch + melody_rng.choice((-1, 1)), base + onset - 1, 1, 66)
            hit("lead", pitch, base + onset, length - .16,
                (96 if onset in (0, 8) else 86) + melody_rng.randint(-4, 4))
            lead_anchor = pitch

    names = []
    for symbol in symbols:
        root_len = 2 if symbol[1] == "b" else 1
        names.append(PITCH_NAMES[(CHORDS[symbol].root + shift) % 12] + symbol[root_len:])
    score = Score(tuple(sorted(notes, key=lambda n: (n.ton, n.track, n.h))), ticks, tempo_bpm)
    return FusionArrangement(score, tuple(names), tuple(key_labels), tuple(groove_labels))


def fusion_track_mix(bars: int) -> dict[str, TrackInstrumentConfig]:
    def settings(
        program: int | None, bridge_program: int | None, volume: int, pan: int,
        dynamics: tuple[int, ...], *, is_drum: bool = False,
    ) -> TrackInstrumentConfig:
        changes = tuple(
            (bar * 4, bridge_program if _is_bridge(bar) else program)
            for bar in range(1, bars) if _is_bridge(bar) != _is_bridge(bar - 1)
        ) if program is not None and bridge_program is not None else ()
        expression = tuple((bar * 4, dynamics[bar % 4] + (3 if _is_bridge(bar) else 0)) for bar in range(bars))
        return TrackInstrumentConfig(program=program, is_drum=is_drum, volume=volume, pan=pan,
                                     program_changes=changes, expression=expression)

    return {
        "bass": settings(35, None, 107, 64, (108, 110, 113, 110)),
        "comping": settings(5, 16, 89, 40, (101, 106, 111, 104)),
        "lead": settings(27, 29, 103, 86, (108, 111, 116, 110)),
        "drums": settings(None, None, 107, 64, (112, 115, 118, 115), is_drum=True),
    }
