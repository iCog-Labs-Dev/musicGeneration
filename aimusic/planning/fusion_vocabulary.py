"""Chord-scale and phrase vocabulary for the 12-EDO fusion scales chart."""

from dataclasses import replace
from math import pi, sin

from aimusic.core.core_types import NoteEvent, Score
from aimusic.core.rng import RNGKey
from aimusic.harmony import harmony_pulses


FUSION_VOCABULARY_MODES = ("scales", "intervallic", "expressive")
# Each chord maps to its scale and an extension to feature at the end of a lick.
_SCALES = {
    "C7#11": ((0, 2, 4, 6, 7, 9, 10), 6),
    "G7alt": ((0, 1, 3, 4, 6, 8, 10), 1),
    "G7b9": ((0, 1, 3, 4, 6, 7, 9, 10), 1),
    "Cm7": ((0, 2, 3, 6, 7, 9, 10), 6),
    "C7#5": ((0, 2, 4, 6, 8, 10), 8),
}
_TRIAD_PAIRS = (
    (0, 4, 7, 2, 6, 9),
    (4, 7, 12, 6, 9, 14),
    (7, 12, 16, 9, 14, 18),
)


def _scale_run(scale: tuple[int, ...], start: int, count: int, step: int) -> tuple[int, ...]:
    degrees = range(start, start + step * count, step)
    return tuple(scale[d % len(scale)] + 12 * (d // len(scale)) for d in degrees)


def _interval_cell(label: str, scale: tuple[int, ...], bar: int) -> tuple[int, ...]:
    if label == "C7#11" and bar % 2 == 0:
        return _TRIAD_PAIRS[bar // 2 % len(_TRIAD_PAIRS)]
    if label == "G7b9":
        return (1, 4, 7, 10) if bar % 2 == 0 else (10, 4, 7, 1)
    distance = 5 if bar % 4 in (0, 1) else 7
    for size in (4, 3):
        for start in scale:
            stack = tuple(start + distance * i for i in range(size))
            if all(pitch % 12 in scale for pitch in stack):
                return stack
    # The whole-tone scale has no perfect fourths or fifths.
    return (0, 6, 10, 4) if label == "C7#5" else tuple(scale[::2])


def _pitch_curve(bar: int, duration: int, bend_range: int) -> tuple[tuple[int, float], ...]:
    if bar % 4 == 3:
        # Hold the pitch, then sweep down at the phrase end.
        return tuple((round(duration * (0.55 + i * 0.025)), -min(12, bend_range) * i / 16)
                     for i in range(17))
    if bar % 4 == 1:
        return tuple((round(duration * (0.32 + i * 0.025)), 0.65 * sin(i * pi / 3))
                     for i in range(25))
    distance = min(bend_range, 1 if bar % 4 == 0 else 2)
    return tuple((round(duration * i * 0.06), -distance * (1 - i / 10)) for i in range(11))


def apply_fusion_vocabulary(
    score: Score, *, bars: int, mode: str, key: RNGKey, bend_range: int,
) -> Score:
    """Replace the lead while retaining the same planned backing and harmony."""
    if mode not in FUSION_VOCABULARY_MODES:
        raise ValueError(f"Unknown fusion vocabulary mode {mode!r}.")
    rng = key.derive("fusion-vocabulary").generator()
    chords = harmony_pulses("fusion-scales", (1,) * bars)
    beat = score.ticks_per_beat
    expressive = mode == "expressive"
    notes = [note for note in score.note_events if note.track != "lead"]
    for bar, chord in enumerate(chords):
        label = chord.label
        scale, color = _SCALES[label]
        start = rng.randrange(len(scale))
        cell = _interval_cell(label, scale, bar)
        root = 60 + chord.root_pc
        count = 6 if label == "C7#11" and bar % 2 == 0 else 8
        span = beat * 3
        delay = 0
        if expressive:
            if bar % 8 == 7:
                count, span = 12, 2 * beat  # two beats of sextuplets
            elif bar % 8 == 3:
                count = 12  # straight sixteenths
            else:
                count = (5, 7, 9)[bar % 3]
                delay = round(beat * score.tempo_bpm * 0.024 / 60)
        if mode == "scales":
            step = 1 if bar % 2 == 0 else -1
            pitches = _scale_run(scale, start + (len(scale) - 1 if step < 0 else 0), count, step)
        else:
            pitches = tuple(cell[i % len(cell)] for i in range(count))
        if bar > 0 and label == "Cm7" and chords[bar - 1].label.startswith("G7"):
            # B in the departing dominant leads into C in the next bar.
            pitches = (12, *pitches[1:])
        attacks = [bar * 4 * beat + delay + round(span * i / count) for i in range(count)]
        cadence_at = (bar * 4 + 3) * beat
        picked = expressive and bar % 4 == 3
        gate = 0.56 if picked else 1.0 if expressive else 0.81
        for i, (on, next_on, pitch) in enumerate(zip(attacks, [*attacks[1:], cadence_at], pitches, strict=True)):
            velocity = 96 if i == 0 else 79
            if expressive:
                accent_period = 2 if count == 5 else 3
                velocity += 10 if i % accent_period == 0 else 0
            notes.append(NoteEvent(on, on + max(1, round((next_on - on) * gate)), root + pitch,
                                   velocity / 127, track="lead"))
        resolves = label.startswith("G7") and bar + 1 < bars and chords[bar + 1].label == "Cm7"
        duration = round(beat * 0.83)
        # Keep the dominant guide tone unbent at the handoff to the tonic.
        curve = _pitch_curve(bar, duration, bend_range) if expressive and not resolves else ()
        notes.append(NoteEvent(cadence_at, cadence_at + duration, 71 if resolves else root + color + 12,
                               0.77, track="lead", pitch_curve=curve))
    return replace(score, note_events=tuple(sorted(notes, key=lambda n: (n.ton, n.track, n.h))))
