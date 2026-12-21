from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

from aimusic.core.core_types import BeatState
from aimusic.core.vocab import SEVEN_EIGHT_ACCENTS, ChordToken, Vocabularies
from aimusic.ml.midi_ingest import BeatWindow, MidiBeatGrid
from aimusic.theory.tonal import chord_pitch_classes, is_dominant, is_fifth_down


@dataclass(frozen=True)
class AnnotationDiagnostics:
    skipped_beats: int = 0
    reasons: Tuple[str, ...] = ()


def _pitch_classes_from_midi_notes(notes: Sequence[int], edo: int = 12) -> frozenset[int]:
    return frozenset(note % edo for note in notes)


def _best_chord_token(
    pitch_classes: frozenset[int],
    vocabularies: Vocabularies,
    edo: int = 12,
) -> Optional[ChordToken]:
    if not pitch_classes:
        return None

    best: Optional[ChordToken] = None
    best_score = -1
    for chord in vocabularies.chords:
        try:
            template = chord_pitch_classes(chord.root_pc, chord.quality, edo=edo)
        except ValueError:
            continue
        overlap = len(pitch_classes & template)
        if overlap > best_score:
            best_score = overlap
            best = chord
    if best_score <= 0:
        return None
    return best


def _key_id_for_root(root_pc: int, vocabularies: Vocabularies, *, edo: int = 12) -> int:
    target = root_pc % edo
    for key in vocabularies.keys:
        if key.root_pc == target:
            return key.id
    return vocabularies.keys.token_for_id(0).id


def _head_id_for_melody(
    pitch_classes: frozenset[int],
    chord: ChordToken,
    vocabularies: Vocabularies,
    edo: int = 12,
) -> int:
    if not pitch_classes:
        return vocabularies.heads.token_for_label("rest").id

    melody_pc = max(pitch_classes)
    if melody_pc == chord.root_pc % edo:
        return vocabularies.heads.token_for_label("root").id
    if (chord.root_pc + 4) % edo in pitch_classes and melody_pc == (chord.root_pc + 4) % edo:
        return vocabularies.heads.token_for_label("third").id
    if (chord.root_pc + 7) % edo in pitch_classes and melody_pc == (chord.root_pc + 7) % edo:
        return vocabularies.heads.token_for_label("fifth").id
    if (chord.root_pc + 10) % edo in pitch_classes and melody_pc == (chord.root_pc + 10) % edo:
        return vocabularies.heads.token_for_label("seventh").id
    return vocabularies.heads.token_for_label("extension").id


def _role_id(
    prev_chord: Optional[ChordToken],
    next_chord: ChordToken,
    vocabularies: Vocabularies,
    edo: int = 12,
) -> int:
    if prev_chord is None:
        return vocabularies.roles.token_for_label("hold").id
    if prev_chord.id == next_chord.id:
        return vocabularies.roles.token_for_label("hold").id
    if is_dominant(next_chord.quality):
        return vocabularies.roles.token_for_label("prep").id
    if is_fifth_down(prev_chord.root_pc, next_chord.root_pc, edo=edo):
        return vocabularies.roles.token_for_label("cad").id
    return vocabularies.roles.token_for_label("change").id


def _boundary_level(beat: BeatWindow) -> int:
    if beat.beat_in_bar != 0:
        return int(beat.meter_signature == "7/8" and beat.beat_in_bar in SEVEN_EIGHT_ACCENTS)
    if beat.bar_index > 0 and beat.bar_index % 8 == 0:
        return 3
    if beat.bar_index > 0 and beat.bar_index % 4 == 0:
        return 2
    if beat.bar_index > 0:
        return 1
    return 0


def _groove_label(accents: Sequence[int]) -> str:
    """Infer subdivision and displacement independently for one metric group."""
    subdivision = "16ths" if any(accents[1::2]) else "8ths"
    # Ignore quiet ghosts as accents. Compare weak eighths to the group
    # attack and intervening sixteenths to the eighth immediately before.
    for i, velocity in enumerate(accents):
        anchor = i - 1 if i % 2 else 0
        if velocity >= 55 and velocity >= accents[anchor] + 12:
            return "syncopated_" + subdivision
    return "straight_" + subdivision


def _groove_labels(beats: Sequence[BeatWindow]) -> list[str]:
    labels: list[str] = []
    start = 0
    while start < len(beats):
        first = beats[start]
        end = start + 1
        if first.meter_signature == "7/8":
            # Treat the 2+2+3 groups as units, including weak eighths.
            while end < len(beats):
                beat = beats[end]
                if (beat.meter_signature != first.meter_signature or beat.bar_index != first.bar_index
                        or beat.beat_in_bar in SEVEN_EIGHT_ACCENTS):
                    break
                end += 1
        accents = [v for beat in beats[start:end] for v in beat.drum_accents]
        labels.extend([_groove_label(accents)] * (end - start))
        start = end
    return labels


def annotate_beat_grid(
    grid: MidiBeatGrid,
    vocabularies: Vocabularies,
    *,
    edo: int = 12,
) -> Tuple[BeatState, ...]:
    """Convert a beat grid into BeatState annotations using vocabulary-aware heuristics."""
    return tuple(state for _, state in annotate_beat_grid_indexed(grid, vocabularies, edo=edo))


def annotate_beat_grid_indexed(
    grid: MidiBeatGrid, vocabularies: Vocabularies, *, edo: int = 12,
) -> tuple[tuple[int, BeatState], ...]:
    """Keep pulse indexes so training can distinguish skipped windows from adjacency."""
    states: list[tuple[int, BeatState]] = []
    prev_chord: Optional[ChordToken] = None

    meter_labels = {token.label: token.id for token in vocabularies.meters}

    for beat, groove in zip(grid.beats, _groove_labels(grid.beats), strict=True):
        meter_id = meter_labels.get(beat.meter_signature)
        if meter_id is None:
            continue

        pitch_classes = _pitch_classes_from_midi_notes(beat.harmonic_pitches, edo=edo)
        chord = _best_chord_token(pitch_classes, vocabularies, edo=edo)
        if chord is None:
            continue

        key_id = _key_id_for_root(chord.root_pc, vocabularies, edo=edo)
        boundary_label = ("none", "local", "phrase", "section")[_boundary_level(beat)]
        boundary_lvl = vocabularies.boundaries.token_for_label(boundary_label).id

        if groove not in vocabularies.grooves.label_map:
            # A restricted vocabulary may offer only one family. Preserve
            # the observed subdivision whenever that family supports it.
            subdivision = 16 if groove.endswith("_16ths") else 8
            groove = next((token.label for token in vocabularies.grooves
                           if token.subdivision == subdivision), vocabularies.grooves.tokens[0].label)

        state = BeatState(
            meter_id=meter_id,
            beat_in_bar=beat.beat_in_bar,
            boundary_lvl=boundary_lvl,
            key_id=key_id,
            chord_id=chord.id,
            role_id=_role_id(prev_chord, chord, vocabularies, edo=edo),
            head_id=_head_id_for_melody(pitch_classes, chord, vocabularies, edo=edo),
            groove_id=vocabularies.grooves.token_for_label(groove).id,
        )
        states.append((beat.beat_index, state))
        prev_chord = chord

    return tuple(states)
