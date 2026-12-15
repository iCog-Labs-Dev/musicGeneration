"""Fusion kit contours from the performance plan or legacy 32-bar cycle."""

from __future__ import annotations

from dataclasses import replace
from typing import Sequence

from aimusic.core.core_types import BeatState, NoteEvent, Score
from aimusic.core.rng import RNGKey
from aimusic.planning.performance import Performance
from aimusic.core.vocab import Vocabularies


def contour_fusion_drums(
    score: Score, states: Sequence[BeatState], vocabularies: Vocabularies, *, key: RNGKey, edo: int = 12,
    beats_per_bar: int = 4,
    cymbal_patterns: tuple[tuple[int, ...], ...] = (),
    performance: Performance | None = None,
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
    bar_ticks = score.ticks_per_beat * beats_per_bar
    slots_per_bar = 4 * beats_per_bar
    backbeats = (8, 16) if beats_per_bar == 5 else (4, 12)
    pickup_interval = round(edo / 12)
    chords = [vocabularies.chords.token_for_id(state.chord_id) for state in states]
    syncopated = [vocabularies.grooves.token_for_id(state.groove_id).family == "syncopated" for state in states]

    phrase_bar = 0
    for bar in range(len(states) // beats_per_bar):
        if performance:
            index = bar * beats_per_bar
            pulse = performance.pulses[index]
            if not bar or pulse.entry:
                phrase_bar = 0
            else:
                phrase_bar += 1
            section = 2 if pulse.energy >= .72 else 1 if pulse.energy >= .42 else 0
            phrase_end = (performance.pulses[index + beats_per_bar - 1].ending
                          or (index + beats_per_bar < len(states) and states[index + beats_per_bar].boundary_lvl >= 2))
            level = round(16 * pulse.energy + 5 * pulse.tension)
        else:
            section, phrase_bar = divmod(bar % 32, 8)
            phrase_end = bar % 4 == 3
            level = (0, 8, 18, 4)[section] + phrase_bar // 2
        solo = section == 2
        tail = section == 3
        start = bar * bar_ticks
        next_bar = start + bar_ticks
        hands: dict[int, tuple[int, int, int]] = {}

        def strike(slot: int, pitch: int, velocity: int, length: int = 1) -> None:
            tick = start + slot * slot_ticks
            hit_rng = key.derive(f"fusion-prog.drum-contour.{tick}.{pitch}").generator() if cymbal_patterns else rng
            velocity = min(120, max(25, velocity + hit_rng.randint(-3, 3)))
            notes.append(NoteEvent(tick, min(next_bar, tick + length * slot_ticks),
                                   pitch, velocity / 127, track="drums"))

        kicks = {slot for slot in range(slots_per_bar) if start + slot * slot_ticks in kick_times}
        # Leave the last sixteenth open when it is a chromatic bass pickup.
        last_slot = slots_per_bar - 1
        pickup_tick = start + last_slot * slot_ticks
        if last_slot in kicks and next_bar in bass and pickup_tick in bass:
            if (bass[next_bar] - bass[pickup_tick]) % edo == pickup_interval:
                kicks.remove(last_slot)
        for slot in sorted(kicks):
            strike(slot, 36, (92 if slot % 4 == 0 else 80) + level)

        quiet_entry = performance is not None and pulse.entry and pulse.energy < .6
        backbeat = 37 if section == 0 or quiet_entry or (tail and phrase_bar < 4) else 38
        for slot in backbeats:
            hands[slot] = (backbeat, (80 if backbeat == 37 else 90) + level, 1)
        if syncopated[bar * beats_per_bar + 2] or phrase_bar % 2 == 1:
            ghost = 11 if 11 not in kicks else 9
            if ghost not in kicks:
                hands[ghost] = (38, 33 + level // 3, 1)
        fill = phrase_end and section in (1, 2)
        if fill:
            for slot, pitch in zip(range(slots_per_bar - 3, slots_per_bar), (50, 47, 45), strict=True):
                if slot not in kicks:
                    hands[slot] = (pitch, 69 + level + 3 * (slot - (slots_per_bar - 3)), 1)

        next_pulse = (bar + 1) * beats_per_bar
        cadence = (next_pulse < len(chords) and chords[next_pulse - 1].quality == "7"
                   and chords[next_pulse].quality == "maj")
        if cadence and (performance is not None or phrase_end or (solo and phrase_bar % 2 == 1)):
            hands[slots_per_bar - 2] = (38, 96 + level, 1)
            strike(slots_per_bar - 2, 49, 88 + level, 2)
        if (solo and phrase_bar == 0) or (tail and phrase_bar == 0):
            hands[0] = (49, 96 + level, 3)

        cymbals = list(range(0, slots_per_bar, 2))
        if cymbal_patterns:
            cymbals = [beat * 4 + onset for beat in range(beats_per_bar)
                       for onset in cymbal_patterns[bar * beats_per_bar + beat]]
        elif section in (1, 2) and (phrase_bar % 2 == 1 or solo):
            cymbals.extend((5, 11) if not solo else range(3, slots_per_bar, 4))
        for slot in sorted(set(cymbals)):
            if (fill and slot >= slots_per_bar - 3) or (slot in hands and slot not in backbeats):
                continue
            bell_slots = (0, 6, 12, 18) if beats_per_bar == 5 else (0, 6, 8, 14)
            pitch = 53 if solo and slot in bell_slots else 51 if solo else 42
            if section in (1, 2) and slot == slots_per_bar - 2 and phrase_bar % 2 == 1:
                pitch = 46
            strike(slot, pitch, (59 if slot % 4 == 0 else 49 if slot % 2 == 0 else 42) + level,
                   2 if pitch in (46, 51, 53) and slot + 1 not in cymbals else 1)
        for slot, (pitch, velocity, length) in sorted(hands.items()):
            strike(slot, pitch, velocity, length)

    return replace(score, note_events=tuple(sorted(notes, key=lambda note: (note.ton, note.track, note.h))))
