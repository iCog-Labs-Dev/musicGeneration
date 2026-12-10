"""Seeded progressive-rock form with eighth-note-aware meter changes."""

from __future__ import annotations

from dataclasses import dataclass

from aimusic.core.config import StyleConfig
from aimusic.core.core_types import BeatState, NoteEvent, Score, ScoreSection
from aimusic.core.rng import RNGKey
from aimusic.core.vocab import SEVEN_EIGHT_ACCENTS, Vocabularies, build_default_vocabularies
from aimusic.planning.metered_form import FormBar, solve_metered_form
from aimusic.planning.sb import SBSolution
from aimusic.render import TrackInstrumentConfig
from aimusic.scoring.priors import NullPrior, Prior


DEFAULT_TEMPO = 110.0
FORM_BEATS = 174
TICKS = 480
EIGHTH = TICKS // 2
SECTIONS = (
    ("Intro", (7, 8), ("Em", "Em", "Cmaj7", "B7")),
    ("Main riff", (7, 8), ("Em", "Em", "Cmaj7", "D", "Em", "G", "F", "B7")),
    ("Chorus", (4, 4), ("G", "D", "Em", "Cmaj7", "G", "Am", "Cmaj7", "B7")),
    ("Bridge", (5, 4), ("Am", "Fmaj7", "Cmaj7", "E7", "Am", "D", "Fmaj7", "B7")),
    ("Riff reprise", (7, 8), ("Em", "G", "Cmaj7", "D", "Em", "F", "Am", "B7")),
    ("Final chorus", (4, 4), ("G", "D", "Em", "Cmaj7", "Am", "F", "B7", "Em")),
)
CHORDS = {
    "Em": (4, (0, 3, 7, 12)), "Cmaj7": (0, (0, 4, 7, 11)), "B7": (11, (0, 4, 7, 10)),
    "D": (2, (0, 4, 7, 12)), "G": (7, (0, 4, 7, 12)), "F": (5, (0, 4, 7, 12)),
    "Am": (9, (0, 3, 7, 12)), "Fmaj7": (5, (0, 4, 7, 11)), "E7": (4, (0, 4, 7, 10)),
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


PITCH_NAMES = ("C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B")
ALTERNATES = {"Cmaj7": "Am", "D": "Fmaj7", "F": "Cmaj7", "Fmaj7": "D"}
METERS = ("4/4", "5/4", "7/8")


def _chord_spec(symbol: str, shift: int) -> tuple[int, str]:
    root, intervals = CHORDS[symbol]
    quality = "7" if intervals[-1] == 10 else "min" if intervals[1] == 3 else "maj"
    return (root + shift) % 12, quality


def _chord_label(symbol: str, shift: int) -> str:
    root, _ = _chord_spec(symbol, shift)
    return PITCH_NAMES[root] + symbol[1:]


@dataclass(frozen=True)
class ProgressiveRockResult:
    score: Score
    chords: tuple[str, ...]
    chord_candidates: tuple[tuple[str, ...], ...]
    tonic: str
    path: tuple[BeatState, ...]
    solution: SBSolution
    vocabularies: Vocabularies


def compose_progressive_rock(
    key: RNGKey, *, tempo_bpm: float = DEFAULT_TEMPO,
    muted: frozenset[str] = frozenset(),
    vocabularies: Vocabularies | None = None, prior: Prior | None = None,
    sample_path: bool = True,
) -> ProgressiveRockResult:
    harmonic = key.derive("progressive-rock.harmony").generator()
    rhythm = key.derive("progressive-rock.rhythm").generator()
    dynamics = key.derive("progressive-rock.dynamics").generator()
    melody = key.derive("progressive-rock.melody").generator()
    shift = harmonic.choice((-3, -2, 0, 2, 3))
    tonic = (4 + shift) % 12
    vocab = vocabularies or build_default_vocabularies(
        StyleConfig(allowed_meters=METERS, groove_families=("straight", "syncopated")), edo=12,
    )
    candidate_chart = []
    form: list[FormBar] = []
    for name, meter, authored_chart in SECTIONS:
        section_candidates = []
        for bar, original in enumerate(authored_chart):
            # Keep entries, exits, dominants and their arrivals on the authored chart.
            flexible = 0 < bar < len(authored_chart) - 1 and bar % 4 == 2 and original in ALTERNATES
            symbols = (original, ALTERNATES[original]) if flexible else (original,)
            section_candidates.append(symbols)
            form.append(FormBar(f"{meter[0]}/{meter[1]}", tuple(_chord_spec(s, shift) for s in symbols), bar == 0))
        candidate_chart.append((name, meter, tuple(section_candidates)))
    path, solution = solve_metered_form(form, tonic=tonic, vocabularies=vocab,
                                        prior=prior if prior is not None else NullPrior(),
                                        key=key.derive("progressive-rock.bridge"), sample=sample_path)
    notes: list[NoteEvent] = []
    sections: list[ScoreSection] = []
    chord_labels: list[str] = []
    candidate_labels: list[tuple[str, ...]] = []
    tick = pulse_offset = 0
    bass_anchor, lead_anchor = 39, 75

    for section, meter, chart in candidate_chart:
        sections.append(ScoreSection(section, *meter, len(chart)))
        width = meter[0] * (8 // meter[1])
        chorus = section in {"Chorus", "Final chorus"}
        odd = meter == (7, 8)
        bridge = meter == (5, 4)

        for bar, symbols in enumerate(chart):
            planned = vocab.chords.token_for_id(path[pulse_offset].chord_id)
            symbol = next(s for s in symbols if _chord_spec(s, shift) == (planned.root_pc, planned.quality))
            root, intervals = CHORDS[symbol]
            root = (root + shift) % 12
            chord_labels.append(_chord_label(symbol, shift))
            candidate_labels.append(tuple(_chord_label(s, shift) for s in symbols))
            minor = intervals[1] == 3
            last_bar = section == "Final chorus" and bar == len(chart) - 1
            groove = vocab.grooves.token_for_id(path[pulse_offset].groove_id).family
            riff = (0, 2, 4, 6) if odd else (0, 3, 6, 8) if bridge else (0, 3, 4, 6)
            if groove == "syncopated":
                riff = (0, 2, 4, 5) if odd else (0, 3, 6, 9) if bridge else (0, 3, 4, 7)
            elif odd and bar % 4 == 1 and rhythm.random() < .5:
                riff = (0, 2, 4, 5)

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
                interval = (0, 0, 7, 3 if minor else 4)[index] if odd else (0, 0, 7, 0)[index]
                if bar % 4 == 3 and index == len(riff) - 1:
                    interval = 0
                bass_anchor = _closest(root + interval, bass_anchor, 28, 48)
                hit("bass", bass_anchor, slot, 1.32 if accent else .72,
                    (104 if accent else 96 if group_accent else 86) + dynamics.randint(-3, 3))
                hit("drums", 36, slot, .28, 112 if accent else 102 if group_accent else 90)
                guitar = _closest(root + interval, 52, 43, 63)
                hit("guitar", guitar, slot, 1.50 if accent else .69, 101 if accent else 94 if group_accent else 86)
                if accent or (chorus and slot == 4):
                    hit("guitar", guitar + 7, slot, 1.36 if accent else .68, 89)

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
            voicing = sorted({_closest(root + interval, 64, 56, 75) for interval in intervals})
            for slot in organ_slots:
                for voice, pitch in enumerate(voicing):
                    hit("comping", pitch, slot, 3.4 if chorus or bridge else 1.35, 78 - voice * 3, delay=4)

            lead_pattern: tuple[tuple[int, float, int], ...]
            if section == "Intro" and bar < 3:
                lead_pattern = ()
            elif last_bar:
                lead_pattern = ((0, 2, 2), (3, 1, 1), (4, 3.6, 0))
            elif odd:
                lead_pattern = ((1, .85, 0), (2, 1.55, 1), (4, .7, 2), (5, 1.5, 1))
            elif bridge:
                lead_pattern = ((0, 2.6, 1), (3, 1.4, 2), (5, .85, 1), (6, 2.7, 0))
            else:
                lead_pattern = ((0, 2.5, 2), (3, 1.6, 1), (5, .8, 2), (6, 1.7, 0))
            for index, (slot, duration, tone) in enumerate(lead_pattern):
                arc = 76 if chorus or bridge else 72
                if index == 2 and not last_bar:
                    state = path[pulse_offset + slot // (8 // meter[1])]
                    head = vocab.heads.token_for_id(state.head_id).label
                    tone = {"root": 0, "third": 1, "fifth": 2}[head]
                pc = (root + intervals[tone]) % 12
                pitch = _closest(pc, arc if index == 0 and bar % 4 == 0 else lead_anchor, 66, 88)
                if index == 0 and bar % 4 == 3 and slot > 0:
                    hit("lead", pitch + melody.choice((-1, 1)), slot - 1, .8, 67)
                hit("lead", pitch, slot, duration, (94 if index == 0 else 84) + dynamics.randint(-4, 4))
                lead_anchor = pitch
            tick += width * EIGHTH
            pulse_offset += meter[0]

    score = Score(tuple(sorted(notes, key=lambda note: (note.ton, note.track, note.h))),
                  TICKS, tempo_bpm, tuple(sections))
    return ProgressiveRockResult(score, tuple(chord_labels), tuple(candidate_labels),
                                 PITCH_NAMES[tonic] + " minor", path, solution, vocab)
