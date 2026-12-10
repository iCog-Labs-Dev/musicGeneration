"""Seeded progressive-rock form with eighth-note-aware meter changes."""

from __future__ import annotations

from dataclasses import dataclass

from aimusic.core.config import SBConfig, StyleConfig
from aimusic.core.core_types import BeatState, NoteEvent, Score, ScoreSection
from aimusic.core.rng import RNGKey
from aimusic.core.vocab import SEVEN_EIGHT_ACCENTS, Vocabularies, build_default_vocabularies
from aimusic.decode import head_pitch_class
from aimusic.harmony import HarmonyChord, harmony_pulses
from aimusic.planning.plans import MethodAPlanResult, MethodARunConfig, run_method_a
from aimusic.planning.sb import SBSolution
from aimusic.render import TrackInstrumentConfig
from aimusic.scoring.priors import Prior


DEFAULT_TEMPO = 110.0
FORM_BEATS = 174
TICKS = 480
EIGHTH = TICKS // 2
SECTIONS = (
    ScoreSection("Intro", 7, 8, 4),
    ScoreSection("Main riff", 7, 8, 8),
    ScoreSection("Chorus", 4, 4, 8),
    ScoreSection("Bridge", 5, 4, 8),
    ScoreSection("Riff reprise", 7, 8, 8),
    ScoreSection("Final chorus", 4, 4, 8),
)
CHORD_INTERVALS: dict[str, tuple[int, ...]] = {
    "maj": (0, 4, 7, 11),
    "min": (0, 3, 7, 12),
    "7": (0, 4, 7, 10),
    "dim": (0, 3, 6, 9),
}
MIX = {
    "bass": TrackInstrumentConfig(program=34, volume=103, pan=64),
    "guitar": TrackInstrumentConfig(program=29, volume=95, pan=39),
    "comping": TrackInstrumentConfig(program=16, volume=85, pan=84),
    "lead": TrackInstrumentConfig(program=80, volume=88, pan=73),
    "drums": TrackInstrumentConfig(is_drum=True, volume=105, pan=64),
}


def _closest(pc: int, anchor: int, low: int, high: int) -> int:
    return min((p for p in range(low, high + 1) if p % 12 == pc % 12),
               key=lambda pitch: (abs(pitch - anchor), pitch))


METERS = ("4/4", "5/4", "7/8")


@dataclass(frozen=True)
class ProgressiveRockResult:
    score: Score
    path: tuple[BeatState, ...]
    solution: SBSolution
    vocabularies: Vocabularies
    harmony_labels: tuple[str, ...] = ()


def compose_progressive_rock(
    key: RNGKey, *, tempo_bpm: float = DEFAULT_TEMPO,
    muted: frozenset[str] = frozenset(),
    vocabularies: Vocabularies | None = None, prior: Prior | None = None,
    sample_path: bool = True,
    harmony_name: str | None = None,
) -> ProgressiveRockResult:
    dynamics = key.derive("progressive-rock.dynamics").generator()
    style = StyleConfig(allowed_meters=METERS, groove_families=("straight", "syncopated"))
    vocab = vocabularies or build_default_vocabularies(style, edo=12)
    form = tuple((f"{section.numerator}/{section.denominator}",
                  section.numerator * section.bars) for section in SECTIONS)
    pulses = sum(length for _, length in form)
    harmony = harmony_pulses(harmony_name, (section.numerator for section in SECTIONS
                                           for _ in range(section.bars)))
    plan, _ = run_method_a(
        MethodARunConfig(
            total_beats=pulses, use_sampling=sample_path, style_config=style,
            sb_config=SBConfig(horizon_t=pulses, k_max=24, proposal_budget=96),
        ),
        key=key.derive("progressive-rock.bridge"), prior=prior, vocabularies=vocab,
        meter_form=form,
        harmony_form=tuple(chord.bridge_chord for chord in harmony),
    )
    assert isinstance(plan, MethodAPlanResult)
    path = plan.path
    notes: list[NoteEvent] = []
    tick = pulse_offset = 0
    bass_anchor, lead_anchor = 39, 75

    for segment in SECTIONS:
        section, meter = segment.name, (segment.numerator, segment.denominator)
        pulse_slots = 8 // segment.denominator
        width = segment.numerator * pulse_slots
        chorus = section in {"Chorus", "Final chorus"}
        odd = meter == (7, 8)
        bridge = meter == (5, 4)

        for bar in range(segment.bars):
            last_bar = section == "Final chorus" and bar == segment.bars - 1
            straight = (0, 2, 4, 6) if odd else (0, 3, 6, 8) if bridge else (0, 3, 4, 6)
            sync = (0, 2, 4, 5) if odd else (0, 3, 6, 9) if bridge else (0, 3, 4, 7)

            def state_at(slot: int) -> BeatState:
                return path[pulse_offset + slot // pulse_slots]

            def is_syncopated(slot: int) -> bool:
                return vocab.grooves.token_for_id(state_at(slot).groove_id).family == "syncopated"

            def chart_chord_at(slot: int) -> HarmonyChord:
                return harmony[pulse_offset + slot // pulse_slots]

            chord_changes = {slot for slot in range(pulse_slots, width, pulse_slots)
                             if (chart_chord_at(slot - 1) != chart_chord_at(slot) if harmony else
                                 state_at(slot - 1).chord_id != state_at(slot).chord_id)}
            riff = sorted({slot for slot in set(straight + sync)
                           if slot in (sync if is_syncopated(slot) else straight)} | chord_changes)

            def hit(
                track: str, pitch: int, slot: int, length: float, velocity: int, delay: int = 0,
            ) -> None:
                if track in muted:
                    return
                start = tick + slot * EIGHTH + delay
                end = min(tick + width * EIGHTH, start + round(length * EIGHTH))
                notes.append(NoteEvent(start, end, pitch, min(120, max(22, velocity)) / 127, track=track))

            for index, slot in enumerate(riff):
                accent = slot == 0
                group_accent = odd and slot in SEVEN_EIGHT_ACCENTS and not accent
                chord = vocab.chords.token_for_id(state_at(slot).chord_id)
                intervals = CHORD_INTERVALS[chord.quality]
                interval = 0
                if slot not in chord_changes and slot == (4 if odd else 6):
                    interval = intervals[2]
                elif odd and slot not in chord_changes and slot in (5, 6) and bar % 4 != 3:
                    interval = intervals[1]
                space = (riff[index + 1] if index + 1 < len(riff) else width) - slot
                pitch_class = chord.root_pc + interval
                bass_anchor = _closest(pitch_class, bass_anchor, 28, 48)
                hit("bass", bass_anchor, slot, min(space, 1.32 if accent else .72),
                    (104 if accent else 96 if group_accent else 86) + dynamics.randint(-3, 3))
                hit("drums", 36, slot, .28, 112 if accent else 102 if group_accent else 90)
                guitar = _closest(pitch_class, 52, 43, 63)
                hit("guitar", guitar, slot, min(space, 1.50 if accent else .69),
                    101 if accent else 94 if group_accent else 86)
                if accent or (chorus and slot == 4):
                    fifth = _closest(chord.root_pc + intervals[2], guitar + 7, guitar + 1, guitar + 12)
                    hit("guitar", fifth, slot, min(space, 1.36 if accent else .68), 89)

            backbeat = (2, 5) if odd else (2, 7) if bridge else (2, 6)
            for slot in backbeat:
                hit("drums", 38, slot, .32, 110, delay=5)
            for slot in range(width):
                if slot % 2 == 1 and section == "Intro" and bar < 2:
                    continue
                cymbal = 51 if chorus else 46 if slot == width - 1 else 42
                hit("drums", cymbal, slot, .28, (73 if slot % 2 == 0 else 56) + dynamics.randint(-4, 4))
            if bar == 0 or last_bar:
                hit("drums", 49, 0, 1.5, 92)
            if bar % 4 == 3 and not last_bar:
                hit("drums", 47, width - 2, .33, 79)
                hit("drums", 45, width - 1, .33, 94, delay=18)

            organ_slots: tuple[int, ...]
            if chorus or bridge:
                organ_slots = (0, 4) if chorus else (0, 6)
            elif section == "Intro" and bar < 2:
                organ_slots = ()
            else:
                organ_slots = (1,)
            attacks = sorted(set(organ_slots) | chord_changes) if organ_slots else []
            for index, slot in enumerate(attacks):
                chord = vocab.chords.token_for_id(state_at(slot).chord_id)
                intervals = chart_chord_at(slot).intervals if harmony else CHORD_INTERVALS[chord.quality]
                voicing = sorted({_closest(chord.root_pc + interval, 64, 56, 75)
                                  for interval in intervals})
                space = (attacks[index + 1] if index + 1 < len(attacks) else width) - slot
                for voice, pitch in enumerate(voicing):
                    hit("comping", pitch, slot, min(space, 3.4 if chorus or bridge else 1.35),
                        78 - voice * 3, delay=4)

            lead_pattern: tuple[tuple[int, float], ...]
            if section == "Intro" and bar < 3:
                lead_pattern = ()
            elif last_bar:
                lead_pattern = ((0, 2), (3, 1), (4, 3.6))
            elif odd:
                lead_pattern = ((1, .85), (2, 1.55), (4, .7), (5, 1.5))
            elif bridge:
                lead_pattern = ((0, 2.6), (3, 1.4), (5, .85), (6, 2.7))
            else:
                lead_pattern = ((0, 2.5), (3, 1.6), (5, .8), (6, 1.7))
            for index, (slot, duration) in enumerate(lead_pattern):
                state = state_at(slot)
                if vocab.heads.token_for_id(state.head_id).label == "rest":
                    continue
                arc = 76 if chorus or bridge else 72
                pc = (chart_chord_at(slot).lead_pitch_class(state, vocab) if harmony
                      else head_pitch_class(state, vocab, 12))
                pitch = _closest(pc, arc if index == 0 and bar % 4 == 0 else lead_anchor, 66, 88)
                hit("lead", pitch, slot, duration, (94 if index == 0 else 84) + dynamics.randint(-4, 4))
                lead_anchor = pitch
            tick += width * EIGHTH
            pulse_offset += meter[0]

    score = Score(tuple(sorted(notes, key=lambda note: (note.ton, note.track, note.h))),
                  TICKS, tempo_bpm, SECTIONS)
    return ProgressiveRockResult(score, path, plan.sb_solution, vocab, tuple(chord.label for chord in harmony))
