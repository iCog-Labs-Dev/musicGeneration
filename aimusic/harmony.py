"""Named progressions and their voicings over the bridge's chord vocabulary."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from aimusic.core.core_types import BeatState
from aimusic.core.vocab import Vocabularies
from aimusic.decode import head_pitch_class


# A slash between chart symbols splits the bar. Named variants are selectable
# independently so the same progression can be compared across seeds.
HARMONY_CHARTS = {
    "major-ii-v-i": "Dm7 G7 Cmaj7 Cmaj7",
    "minor-i-iv-v": "Cm9 Cm9 Fm9 Gm7",
    "minor-ii-v-i": "Bm7b5 E7 Am7 Am7",
    "turnaround": "Cmaj7 Am7 Dm7 G7",
    "turnaround-secondary": "Cmaj7 A7 Dm7 G7",
    "turnaround-iii": "Em7 Am7 Dm7 G7",
    "rhythm-changes": (
        "Cmaj7/Am7 Dm7/G7 Cmaj7/A7 Dm7/G7 "
        "Cmaj7/Am7 Dm7/G7 Cmaj7/A7 Dm7/G7 "
        "Cmaj7/A7 Dm7/G7 Em7/A7 Dm7/G7 "
        "Cmaj7/A7 Dm7/G7 Cmaj7 Cmaj7 "
        "E7 E7 A7 A7 D7 D7 G7 G7 "
        "Cmaj7/Am7 Dm7/G7 Cmaj7/A7 Dm7/G7 "
        "Cmaj7/A7 Dm7/G7 Cmaj7 Cmaj7"
    ),
    "autumn-leaves": "Dm7 G7 Cmaj7 Fmaj7 Bm7b5 E7 Am7 Am7",
    "backdoor-ii-v": "Fm7 Bb7 Cmaj7 Cmaj7",
    "tritone-sub-ii-v": "Dm7 Db7 Cmaj7 Cmaj7",
    "jazz-blues": "C7 F7 C7 Gm7/C7 F7 F7 C7 A7 Dm7 G7 C7/A7 Dm7/G7",
    "minor-line-cliche": "Am AmMaj7 Am7 Am6",
    "minor-line-bass": "Am7 G#dim7 Gm7 F#dim7",
    "modal-vamp": "Dm7 Eb7 Dm7 Eb7",
    "modal-vamp-iv": "Dm7 G7 Dm7 G7",
    "cm7-vamp": "Cm7",
    "fusion-scales": "C7#11 C7#11 C7#11 C7#11 G7alt G7alt Cm7 Cm7 "
                     "G7b9 G7b9 Cm7 Cm7 Cm7 Cm7 Cm7 Cm7 C7#5 C7#5 C7#5 C7#5",
    "fusion-development": "C7#11 " * 12 + "Fm9 Bb13 Ebmaj9#11 G7alt",
    "prog-e-minor": "Em Em C5 D5 Em G5 Am B5",
}

ROOTS = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}

# Intervals put thirds and color tones first for the fusion shell voicings.
QUALITIES = {
    "maj7": ("maj", (4, 11, 7, 0)),
    "maj9#11": ("maj", (4, 11, 6, 2)),
    "m": ("min", (3, 0, 7)),
    "m7": ("min", (3, 10, 7, 0)),
    "m9": ("min", (3, 10, 7, 2)),
    "mMaj7": ("min", (3, 11, 7, 0)),
    "m6": ("min", (3, 9, 7, 0)),
    "m7b5": ("dim", (3, 10, 6, 0)),
    "dim7": ("dim", (3, 9, 6, 0)),
    "7": ("7", (4, 10, 7, 0)),
    "7#11": ("7", (4, 10, 6, 2, 9)),
    "7alt": ("7", (4, 10, 8, 1)),
    "7b9": ("7", (4, 10, 1, 7)),
    "7#5": ("7", (4, 10, 8, 0)),
    "13": ("7", (4, 10, 9, 2)),
    "5": ("maj", (0, 7, 12)),
}


@dataclass(frozen=True)
class HarmonyChord:
    label: str
    root_pc: int
    quality: str
    intervals: tuple[int, ...]

    @property
    def fifth(self) -> int:
        if self.label.endswith(("7alt", "7#5")):
            return 8
        return 6 if self.quality == "dim" else 7

    @property
    def bridge_chord(self) -> tuple[int, str]:
        return self.root_pc, self.quality

    def bridge_chord_in(self, edo: int) -> tuple[int, str]:
        return round(self.root_pc * edo / 12), self.quality

    def lead_pitch_class(self, state: BeatState, vocabularies: Vocabularies, edo: int = 12) -> int:
        if vocabularies.heads.token_for_id(state.head_id).label == "fifth":
            root = vocabularies.chords.token_for_id(state.chord_id).root_pc
            return (root + round(self.fifth * edo / 12)) % edo
        return head_pitch_class(state, vocabularies, edo)


def _parse_chord(label: str) -> HarmonyChord:
    root = ROOTS[label[0]]
    quality = label[1:]
    if quality[0] in "b#":
        root += -1 if quality[0] == "b" else 1
        quality = quality[1:]
    base, intervals = QUALITIES[quality]
    return HarmonyChord(label, root % 12, base, intervals)


def harmony_pulses(
    name: str | None, bar_widths: Iterable[int], *, final_chord: str | None = None,
) -> tuple[HarmonyChord, ...]:
    """Repeat a chosen chart over the supplied bars on their native pulse grid."""
    if name is None:
        return ()
    bars = tuple(tuple(map(_parse_chord, bar.split("/"))) for bar in HARMONY_CHARTS[name].split())
    chords: list[HarmonyChord] = []
    widths = tuple(bar_widths)
    for index, width in enumerate(widths):
        bar = (_parse_chord(final_chord),) if final_chord and index == len(widths) - 1 else bars[index % len(bars)]
        chords.extend(bar[pulse * len(bar) // width] for pulse in range(width))
    return tuple(chords)
