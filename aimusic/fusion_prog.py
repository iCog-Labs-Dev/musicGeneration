"""Opt-in, seeded 12-EDO fusion/prog arrangement over a Method A beat path."""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import isfinite
from typing import Sequence

from aimusic.core.config import DecodeConfig
from aimusic.core.core_types import BeatState, NoteEvent, Score, ScoreSection
from aimusic.core.rng import RNGKey
from aimusic.core.vocab import Vocabularies
from aimusic.decode import head_pitch_class
from aimusic.fusion_drums import contour_fusion_drums
from aimusic.performance import realize_performance
from aimusic.planning.performance import Performance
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
FUSION_BASS_KICK_MODES = ("locked", "counterpoint")
COMPING = (((2,), (), (3,), (2,)), ((), (2,), (3,), (1,)))
FIVE_KICKS = (((0,), (), (2,), (0,), (2,)), ((0, 3), (2,), (), (0, 2), ()))
FIVE_COMPING = (((2,), (), (3,), (0,), (2,)), ((), (2,), (3,), (0,), (1,)))


@dataclass(frozen=True)
class FiveFourGroove:
    bass: tuple[tuple[int, ...], ...]
    comping: tuple[tuple[int, ...], ...]
    cymbals: tuple[int, ...]


FIVE_FOUR_GROOVES = {
    "straight_8ths": FiveFourGroove(
        FIVE_KICKS[0], FIVE_COMPING[0], (0, 2),
    ),
    "straight_16ths": FiveFourGroove(
        ((0,), (1,), (2,), (0,), (3,)), ((0,), (3,), (), (0,), (2,)), (0, 1, 2, 3),
    ),
    "syncopated_8ths": FiveFourGroove(
        ((0, 2), (), (2,), (0, 2), ()), ((), (2,), (2,), (0,), (2,)), (2,),
    ),
    "syncopated_16ths": FiveFourGroove(
        ((0, 3), (1,), (), (0, 3), (1,)), ((), (1,), (3,), (0,), (1,)), (1, 2, 3),
    ),
}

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


def _apply_bass_kick_pocket(
    score: Score, chords: Sequence[Chord], labels: Sequence[str], *,
    mode: str, pocket_ms: float, bass_register: tuple[int, int], edo: int, key: RNGKey,
    beats_per_bar: int = 4,
) -> Score:
    """Apply a shared pocket after drum orchestration, leaving the other voices intact."""
    beat = score.ticks_per_beat
    slot = beat // 4
    offset = round(pocket_ms * score.tempo_bpm * beat / 60_000)
    end = len(chords) * beat
    bass = {n.ton: n for n in score.note_events if n.track == "bass"}
    kicks = {n.ton: n for n in score.note_events if n.track == "drums" and n.h == 36}
    notes = [n for n in score.note_events if n.track != "bass" and not (n.track == "drums" and n.h == 36)]
    kick_times = set(kicks)
    if mode == "locked" and bass and kicks:
        kick_times = set(bass)
    if mode == "counterpoint":
        rng = key.derive("fusion-prog.counterpoint").generator()
        bar_ticks = beat * beats_per_bar
        chord_changes = {i * beat for i in range(1, len(labels)) if labels[i] != labels[i - 1]}
        kick_times = {tick for tick in kicks if tick % bar_ticks == 0 or tick in chord_changes}
        for bar, start in enumerate(range(0, end, bar_ticks)):
            if kicks:
                # Alternate a central anchor with an offbeat kick in a bass gap.
                candidates = ((12,) if beats_per_bar == 5 else
                              (8, 10, 11) if bar % 2 == 0 else (10, 11, 8))
                for cell in candidates:
                    tick = start + cell * slot
                    if beats_per_bar == 5 or bar % 2 == 0 or tick not in bass:
                        kick_times.add(tick)
                        break
            if not bass:
                continue
            for cells in ((5, 7), (17, 19) if beats_per_bar == 5 else (13, 15)):
                free = [start + cell * slot for cell in cells
                        if start + cell * slot not in bass and start + cell * slot not in kick_times]
                if not free:
                    continue
                tick = rng.choice(free)
                chord = chords[tick // beat]
                colors = [voice % edo for voice in chord.voices if voice % edo != chord.root]
                pitch = _nearest(rng.choice(colors) if colors else chord.root,
                                 bass_register[0] + edo, bass_register, edo)
                bass[tick] = NoteEvent(tick, tick + round(slot * .7), pitch,
                                       rng.randint(72, 84) / 127, track="bass")
        bass_times = sorted(bass)
        for left, right in zip(bass_times, bass_times[1:]):
            if bass[left].toff > right:
                bass[left] = replace(bass[left], toff=right)

    def shift(note: NoteEvent) -> NoteEvent:
        start = max(0, note.ton + offset)
        stop = min(end, start + note.toff - note.ton)
        return replace(note, ton=start, toff=stop)

    notes.extend(shift(note) for note in bass.values())
    for tick in sorted(kick_times):
        note = kicks.get(tick)
        if note is None:
            velocity = bass[tick].v if tick in bass else 79 / 127
            note = NoteEvent(tick, tick + slot // 2, 36, velocity, track="drums")
        notes.append(shift(note))
    return replace(score, note_events=tuple(sorted(notes, key=lambda n: (n.ton, n.track, n.h))))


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
    bass_kick_mode: str | None = None,
    pocket_ms: float = 0.0,
    beats_per_bar: int = 4,
    distinct_grooves: bool = False,
    performance: Performance | None = None,
    lead_bends: bool = False,
) -> FusionArrangement:
    """Voice and phrase the bridge's harmony and lead targets in a fusion style."""
    states = path[:-1]
    if beats_per_bar not in (4, 5) or not states or len(states) % beats_per_bar or any(
        vocabularies.meters.token_for_id(state.meter_id).label != f"{beats_per_bar}/4" for state in states
    ):
        raise ValueError("The fusion-prog arrangement needs whole bars in the selected 4/4 or 5/4 meter.")
    if bass_kick_mode is not None and bass_kick_mode not in FUSION_BASS_KICK_MODES:
        raise ValueError(f"Unknown fusion bass–kick mode {bass_kick_mode!r}.")
    if distinct_grooves and beats_per_bar != 5:
        raise ValueError("Distinct fusion groove patterns require 5/4.")
    if not isfinite(pocket_ms) or abs(pocket_ms) * tempo_bpm > 7_500:
        raise ValueError("Fusion pocket offset must be within half a sixteenth note at the current tempo.")
    melody_rng = key.derive("fusion-prog.melody").generator()
    rhythm_rng = key.derive("fusion-prog.rhythm").generator()
    bars = len(states) // beats_per_bar
    five = beats_per_bar == 5
    kick_patterns = FIVE_KICKS if five else KICKS
    comping_patterns = FIVE_COMPING if five else COMPING
    last_beat = beats_per_bar - 1
    def scale(value: int) -> int:
        return round(value * edo / 12)

    bass_register = (scale(decode_config.bass_register[0]), scale(decode_config.bass_register[1]))
    comping_register = (scale(decode_config.comping_register[0]), scale(decode_config.comping_register[1]))
    lead_register = (scale(decode_config.lead_register[0]), scale(decode_config.lead_register[1]))
    chords = []
    chord_labels = []
    groove_labels: list[str] = []
    cymbal_patterns: list[tuple[int, ...]] = []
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
        base = bar * beats_per_bar * 4
        phrase_end = bar % 4 == 3 and bar < bars - 1
        for beat in range(beats_per_bar):
            index = bar * beats_per_bar + beat
            state = states[index]
            groove = vocabularies.grooves.token_for_id(state.groove_id)
            sync = int(groove.family == "syncopated")
            groove_labels.append(groove.label)
            pattern = FIVE_FOUR_GROOVES[groove.label] if distinct_grooves else None
            if pattern:
                cymbal_patterns.append(pattern.cymbals)
            beat_rng = key.spawn(index).derive("fusion-prog.rhythm").generator() if pattern else rhythm_rng
            slot = base + beat * 4
            chord = chords[index]
            following = chords[min(index + 1, len(states) - 1)]
            chord_changed = index == 0 or chord_labels[index] != chord_labels[index - 1]
            pickup = beat == last_beat and bar < bars - 1 and (phrase_end or following.root != chord.root)
            kicks = set(pattern.bass[beat] if pattern else kick_patterns[sync][beat])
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
                    (101 if accent else 77) + beat_rng.randint(-3, 3))
                hit("drums", 36, slot + onset, .48, (104 if accent else 94) + beat_rng.randint(-4, 4))

            if beat in ((2, 4) if five else (1, 3)):
                hit("drums", 38, slot, .56, 113 if beat == last_beat else 108, delay=5)
            if beat == 2 and sync:
                hit("drums", 38, slot + 3, .36, 38 + rhythm_rng.randint(-4, 4))
            if phrase_end and beat == last_beat:
                hit("drums", 47, slot + 1, .44, 80)
                hit("drums", 45, slot + 2, .44, 86)
            for onset in pattern.cymbals if pattern else (0, 2):
                open_hat = onset == 2 and beat == last_beat and bar < bars - 1 and not phrase_end
                hit("drums", 46 if open_hat else 42, slot + onset, .56 if open_hat else .28,
                    (72 if open_hat else 64 - 5 * onset) + beat_rng.randint(-4, 4))
            if beat == 0 and bar % 4 == 0:
                hit("drums", 49, slot, 1.4, 91)

            comp_slots = pattern.comping[beat] if pattern else comping_patterns[sync][beat]
            if beat == 0 and bar % 4 == 0:
                comp_slots = (0,)
            if phrase_end and beat == last_beat:
                comp_slots = ()
            if chord_changed:
                if harmony:
                    comp_slots = tuple(sorted({0, *comp_slots}))
                elif not comp_slots:
                    comp_slots = (0,)
            if bar == bars - 1 and beat == last_beat:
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

        if performance:
            continue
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
            index = bar * beats_per_bar + onset // 4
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

    sections = (ScoreSection("Fusion 3+2", 5, 4, bars),) if five else ()
    score = Score(tuple(sorted(notes, key=lambda n: (n.ton, n.track, n.h))), ticks, tempo_bpm, sections)
    if expressive_drums:
        score = contour_fusion_drums(score, states, vocabularies, key=key, edo=edo,
                                    beats_per_bar=beats_per_bar, cymbal_patterns=tuple(cymbal_patterns),
                                    performance=performance)
    if bass_kick_mode is not None:
        score = _apply_bass_kick_pocket(score, chords, chord_labels, mode=bass_kick_mode,
                                        pocket_ms=pocket_ms, bass_register=bass_register, edo=edo, key=key,
                                        beats_per_bar=beats_per_bar)
    if performance:
        score = realize_performance(score, tuple(path), vocabularies, performance, harmony, edo, bends=lead_bends)
    return FusionArrangement(score, tuple(chord_labels), key_labels, tuple(groove_labels))


def fusion_track_mix(bars: int, beats_per_bar: int = 4) -> dict[str, TrackInstrumentConfig]:
    def settings(
        program: int | None, bridge_program: int | None, volume: int, pan: int,
        dynamics: tuple[int, ...], *, is_drum: bool = False,
    ) -> TrackInstrumentConfig:
        changes = tuple(
            (bar * beats_per_bar, bridge_program if _is_bridge(bar) else program)
            for bar in range(1, bars) if _is_bridge(bar) != _is_bridge(bar - 1)
        ) if program is not None and bridge_program is not None else ()
        expression = tuple((bar * beats_per_bar, dynamics[bar % 4] + (3 if _is_bridge(bar) else 0))
                           for bar in range(bars))
        return TrackInstrumentConfig(program=program, is_drum=is_drum, volume=volume, pan=pan,
                                     program_changes=changes, expression=expression)

    return {
        "bass": settings(35, None, 107, 64, (108, 110, 113, 110)),
        "comping": settings(5, 16, 89, 40, (101, 106, 111, 104)),
        "lead": settings(27, 29, 103, 86, (108, 111, 116, 110)),
        "drums": settings(None, None, 107, 64, (112, 115, 118, 115), is_drum=True),
    }
