"""Opt-in, seeded 12-EDO fusion/prog arrangement over a Method A beat path."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from aimusic.core.config import DecodeConfig
from aimusic.core.core_types import BeatState, NoteEvent, Score
from aimusic.core.rng import RNGKey
from aimusic.core.vocab import Vocabularies
from aimusic.decode import head_pitch_class
from aimusic.fusion_drums import contour_fusion_drums
from aimusic.harmony import HarmonyChord
from aimusic.render.midi_render import TrackInstrumentConfig


@dataclass(frozen=True)
class Chord:
    root: int
    # Third, seventh, color, and supporting pitches, in that priority order.
    voices: tuple[int, ...]


VOICINGS: dict[str, tuple[str, tuple[int, ...]]] = {
    "maj": ("maj9", (4, 11, 2, 7)), "min": ("m9", (3, 10, 2, 7)),
    "7": ("13", (4, 10, 9, 2)), "dim": ("dim7", (3, 6, 9, 0)),
}
PITCH_NAMES = ("C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B")
KICKS = (((0,), (), (0, 2), ()), ((0, 3), (), (2,), ()))
COMPING = (((2,), (), (3,), (2,)), ((), (2,), (3,), (1,)))
CALL = ((2, 2), (4, 3), (8, 2), (11, 3))
ANSWER = ((0, 3), (5, 2), (8, 3), (13, 2))
BRIDGE = ((0, 2), (3, 2), (6, 2), (10, 2), (13, 2))
CADENCE = ((2, 2), (5, 2), (8, 6))


def _is_bridge(bar: int) -> bool:
    return 16 <= bar % 32 < 24


def _nearest(pc: int, anchor: int, register: tuple[int, int], edo: int) -> int:
    low, high = register
    candidates = [p for p in range(low, high + 1) if p % edo == pc % edo]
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
    harmony: tuple[HarmonyChord, ...] = (),
    expressive_drums: bool = False,
    edo: int = 12,
) -> FusionArrangement:
    """Voice and phrase the bridge's harmony and lead targets in a fusion style."""
    states = path[:-1]
    if not states or len(states) % 4 or any(
        vocabularies.meters.token_for_id(state.meter_id).label != "4/4" for state in states
    ):
        raise ValueError("The fusion-prog arrangement needs whole bars in 4/4.")
    melody_rng = key.derive("fusion-prog.melody").generator()
    rhythm_rng = key.derive("fusion-prog.rhythm").generator()
    bars = len(states) // 4
    def scale(value: int) -> int:
        return round(value * edo / 12)

    bass_register = (scale(decode_config.bass_register[0]), scale(decode_config.bass_register[1]))
    comping_register = (scale(decode_config.comping_register[0]), scale(decode_config.comping_register[1]))
    lead_register = (scale(decode_config.lead_register[0]), scale(decode_config.lead_register[1]))
    chords = []
    chord_labels = []
    groove_labels: list[str] = []
    if harmony and len(harmony) != len(states):
        raise ValueError("Harmony must cover every fusion beat.")
    for index, state in enumerate(states):
        token = vocabularies.chords.token_for_id(state.chord_id)
        label, intervals = VOICINGS[token.quality]
        if harmony:
            intervals = harmony[index].intervals
        voices = tuple(
            _nearest(token.root_pc + scale(interval), scale(70 if len(intervals) == 5 and i >= 2 else 58),
                     comping_register, edo)
            for i, interval in enumerate(intervals)
        )
        chords.append(Chord(token.root_pc, voices))
        root_label = PITCH_NAMES[token.root_pc] if edo == 12 else vocabularies.keys.token_for_id(token.root_pc).label
        chord_labels.append(harmony[index].label if harmony else root_label + label)
    key_labels = tuple(vocabularies.keys.token_for_id(state.key_id).label for state in states)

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

    bass_anchor, lead_anchor = scale(40), scale(72)
    for bar in range(bars):
        base = bar * 16
        phrase_end = bar % 4 == 3 and bar < bars - 1
        for beat in range(4):
            index = bar * 4 + beat
            state = states[index]
            groove = vocabularies.grooves.token_for_id(state.groove_id)
            sync = int(groove.family == "syncopated")
            groove_labels.append(groove.label)
            slot = base + beat * 4
            chord = chords[index]
            following = chords[min(index + 1, len(states) - 1)]
            chord_changed = index == 0 or chord_labels[index] != chord_labels[index - 1]
            pickup = beat == 3 and bar < bars - 1 and (phrase_end or following.root != chord.root)
            kicks = set(KICKS[sync][beat])
            if chord_changed:
                kicks.add(0)
            if pickup:
                kicks.add(3)
            token = vocabularies.chords.token_for_id(state.chord_id)
            fifth = scale(harmony[index].fifth if harmony else 6 if token.quality == "dim" else 7)
            for onset in sorted(kicks):
                accent = onset == 0
                pitch_class = chord.root if accent or chord_changed else chord.root + fifth
                if pickup and onset == 3 and following.root != chord.root:
                    pitch_class = following.root - scale(1)
                bass_anchor = _nearest(pitch_class, bass_anchor, bass_register, edo)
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
            if chord_changed:
                if harmony:
                    comp_slots = tuple(sorted({0, *comp_slots}))
                elif not comp_slots:
                    comp_slots = (0,)
            if bar == bars - 1 and beat == 3:
                comp_slots = (0,)
            voice_count = len(chord.voices) if len(chord.voices) > 4 else 3 if sync else 4
            comp_voicing = sorted(chord.voices[:voice_count], reverse=True)
            for attack, onset in enumerate(comp_slots):
                duration = 2.32 if onset == 0 else .8
                if attack + 1 < len(comp_slots):
                    duration = min(duration, comp_slots[attack + 1] - onset)
                for voice, pitch in enumerate(comp_voicing):
                    hit("comping", pitch, slot + onset, duration,
                        (96 if onset == 0 else 85) - 5 * voice, delay=4)

        phrase_bar = bar % 8
        lead_pattern: tuple[tuple[int, int], ...]
        if bar == bars - 1:
            lead_pattern = ((0, 3), (5, 2), (8, 7))
        elif phrase_bar in (3, 7):
            lead_pattern = CADENCE
        elif _is_bridge(bar):
            lead_pattern = BRIDGE if phrase_bar % 2 == 0 else ANSWER
        else:
            lead_pattern = CALL if phrase_bar in (0, 2, 4) else ANSWER
        for note_index, (onset, length) in enumerate(lead_pattern):
            index = bar * 4 + onset // 4
            state = states[index]
            if vocabularies.heads.token_for_id(state.head_id).label == "rest":
                continue
            pitch_class = (harmony[index].lead_pitch_class(state, vocabularies, edo) if harmony
                           else head_pitch_class(state, vocabularies, edo))
            if note_index == 0 and phrase_bar == 0:
                lead_anchor = scale(76 if _is_bridge(bar) else 71)
            pitch = _nearest(pitch_class, lead_anchor, lead_register, edo)
            hit("lead", pitch, base + onset, length - .16,
                (96 if onset in (0, 8) else 86) + melody_rng.randint(-4, 4))
            lead_anchor = pitch

    score = Score(tuple(sorted(notes, key=lambda n: (n.ton, n.track, n.h))), ticks, tempo_bpm)
    if expressive_drums:
        score = contour_fusion_drums(score, states, vocabularies, key=key, edo=edo)
    return FusionArrangement(score, tuple(chord_labels), key_labels, tuple(groove_labels))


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
