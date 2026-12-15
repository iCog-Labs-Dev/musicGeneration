"""Motif-based lead realization for the 12-EDO Cm7 fusion vamp."""

from dataclasses import replace

from aimusic.core.core_types import NoteEvent, Score
from aimusic.core.rng import RNGKey


FUSION_PENTATONIC_MODES = ("home", "superimposed", "side-slip")
_MINOR_PENTATONIC = (0, 3, 5, 7, 10)
_MOTIFS = (
    (0, 2, 3, 1),
    (1, 4, 3, 2),
    (3, 1, 3, 0),
    (0, 1, 3, 4),
)
_RHYTHMS = ((0, 2, 4, 7), (0, 3, 5, 7), (1, 3, 4, 6))
_VELOCITIES = (97, 80, 102, 89)
_CADENCES = (
    ((2, 5, 8), (79, 75, 72)),
    ((0, 3, 7), (82, 77, 75)),
    ((1, 4, 9), (75, 77, 79)),
)


def apply_fusion_pentatonic(score: Score, *, bars: int, mode: str, key: RNGKey) -> Score:
    """Realize a shared phrase plan, varying only its pitch assignments."""
    if mode not in FUSION_PENTATONIC_MODES:
        raise ValueError(f"Unknown fusion pentatonic mode {mode!r}.")
    rng = key.derive("fusion-pentatonic").generator()
    bar_ticks = 4 * score.ticks_per_beat
    slot_ticks = score.ticks_per_beat // 4
    opening_heads: dict[int, int] = {}
    notes = []
    for note in score.note_events:
        if note.track == "lead":
            opening_heads.setdefault(note.ton // bar_ticks, note.h % 12)
        else:
            notes.append(note)

    def play(bar: int, onsets: tuple[int, ...], pitches: tuple[int, ...],
             lengths: tuple[float, ...], velocities: tuple[int, ...]) -> None:
        for onset, pitch, length, velocity in zip(onsets, pitches, lengths, velocities, strict=True):
            tick = bar * bar_ticks + onset * slot_ticks
            notes.append(NoteEvent(tick, tick + round(length * slot_ticks), pitch, velocity / 127, track="lead"))

    color_start = rng.randrange(2)
    for phrase, first_bar in enumerate(range(0, bars, 4)):
        anchor = opening_heads.get(first_bar)
        weights = [2 if _MINOR_PENTATONIC[cell[0]] == anchor else 1 for cell in _MOTIFS]
        motif = rng.choices(_MOTIFS, weights=weights)[0]
        rhythm = rng.choice(_RHYTHMS)
        lengths = (1.4, 0.8, 1.0, 0.65)
        pitches = tuple(72 + _MINOR_PENTATONIC[degree] for degree in motif)
        play(first_bar, rhythm, pitches, lengths, _VELOCITIES)

        if first_bar + 1 < bars:
            # Put the fifth of the superimposed shape in the accented slot:
            # A for D minor (13th of Cm7), D for G minor (9th of Cm7).
            color = (2, -5)[(color_start + phrase) % 2] if mode != "home" else 0
            response = tuple(pitch + color for pitch in pitches)
            play(first_bar + 1, tuple(onset + 2 for onset in rhythm), response, lengths, _VELOCITIES)

        if first_bar + 2 < bars:
            shift = int(mode == "side-slip" and phrase % 3 == 0)
            shifted = tuple(pitch + shift for pitch in pitches)
            play(first_bar + 2, rhythm, shifted, lengths, _VELOCITIES)
            # Return to the exact opening pitch on beat three, under the same chord.
            play(first_bar + 2, (8,), (pitches[0],), (2.7,), (93,))

        if first_bar + 3 < bars:
            onsets, cadence = _CADENCES[0] if first_bar + 4 == bars else rng.choice(_CADENCES)
            play(first_bar + 3, onsets, cadence, (1.7, 1.2, 4.5), (83, 87, 93))

    return replace(score, note_events=tuple(sorted(notes, key=lambda note: (note.ton, note.track, note.h))))
