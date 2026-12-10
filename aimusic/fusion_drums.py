"""A drum-only performance pass for the 32-bar fusion form."""

from __future__ import annotations

from dataclasses import replace
from typing import Sequence

from aimusic.core.core_types import BeatState, NoteEvent, Score
from aimusic.core.rng import RNGKey
from aimusic.core.vocab import Vocabularies


def contour_fusion_drums(
    score: Score, states: Sequence[BeatState], vocabularies: Vocabularies, *, key: RNGKey, edo: int = 12,
) -> Score:
    """Revoice the kit around the existing bass attacks and harmonic arrivals."""
    drums = [note for note in score.note_events if note.track == "drums"]
    if not drums:
        return score
    notes = [note for note in score.note_events if note.track != "drums"]
    bass = {note.ton: note.h for note in notes if note.track == "bass"}
    kick_times = set(bass) if bass else {note.ton for note in drums if note.h == 36}
    rng = key.derive("fusion-prog.drum-contour").generator()
    slot_ticks = score.ticks_per_beat // 4
    bar_ticks = score.ticks_per_beat * 4
    pickup_interval = round(edo / 12)
    chords = [vocabularies.chords.token_for_id(state.chord_id) for state in states]
    syncopated = [vocabularies.grooves.token_for_id(state.groove_id).family == "syncopated" for state in states]

    for bar in range(len(states) // 4):
        section, phrase_bar = divmod(bar % 32, 8)
        solo = section == 2
        tail = section == 3
        phrase_end = bar % 4 == 3
        level = (0, 8, 18, 4)[section] + phrase_bar // 2
        start = bar * bar_ticks
        next_bar = start + bar_ticks
        hands: dict[int, tuple[int, int, int]] = {}

        def strike(slot: int, pitch: int, velocity: int, length: int = 1) -> None:
            tick = start + slot * slot_ticks
            velocity = min(120, max(25, velocity + rng.randint(-3, 3)))
            notes.append(NoteEvent(tick, min(next_bar, tick + length * slot_ticks),
                                   pitch, velocity / 127, track="drums"))

        kicks = {slot for slot in range(16) if start + slot * slot_ticks in kick_times}
        # Leave the last sixteenth open when it is a chromatic bass pickup.
        if 15 in kicks and next_bar in bass and start + 15 * slot_ticks in bass:
            if (bass[next_bar] - bass[start + 15 * slot_ticks]) % edo == pickup_interval:
                kicks.remove(15)
        for slot in sorted(kicks):
            strike(slot, 36, (92 if slot % 4 == 0 else 80) + level)

        backbeat = 37 if section == 0 or (tail and phrase_bar < 4) else 38
        for slot in (4, 12):
            hands[slot] = (backbeat, (80 if backbeat == 37 else 90) + level, 1)
        if syncopated[bar * 4 + 2] or phrase_bar % 2 == 1:
            ghost = 11 if 11 not in kicks else 9
            if ghost not in kicks:
                hands[ghost] = (38, 33 + level // 3, 1)
        fill = phrase_end and section in (1, 2)
        if fill:
            for slot, pitch in ((13, 50), (14, 47), (15, 45)):
                if slot not in kicks:
                    hands[slot] = (pitch, 69 + level + 3 * (slot - 13), 1)

        next_pulse = (bar + 1) * 4
        cadence = (next_pulse < len(chords) and chords[next_pulse - 1].quality == "7"
                   and chords[next_pulse].quality == "maj")
        if cadence and (phrase_end or (solo and phrase_bar % 2 == 1)):
            hands[14] = (38, 96 + level, 1)
            strike(14, 49, 88 + level, 2)
        if (solo and phrase_bar == 0) or (tail and phrase_bar == 0):
            hands[0] = (49, 96 + level, 3)

        cymbals = list(range(0, 16, 2))
        if section in (1, 2) and (phrase_bar % 2 == 1 or solo):
            cymbals.extend((5, 11) if not solo else (3, 7, 11, 15))
        for slot in sorted(cymbals):
            if (fill and slot >= 13) or (slot in hands and slot not in (4, 12)):
                continue
            pitch = 53 if solo and slot in (0, 6, 8, 14) else 51 if solo else 42
            if section in (1, 2) and slot == 14 and phrase_bar % 2 == 1:
                pitch = 46
            strike(slot, pitch, (59 if slot % 4 == 0 else 49 if slot % 2 == 0 else 42) + level,
                   2 if pitch in (46, 51, 53) else 1)
        for slot, (pitch, velocity, length) in sorted(hands.items()):
            strike(slot, pitch, velocity, length)

    return replace(score, note_events=tuple(sorted(notes, key=lambda note: (note.ton, note.track, note.h))))
