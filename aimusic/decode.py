"""BeatState path -> multi-track Score; track generators (SDS 11, 13).

Public spec API:

* ``decode_path(path, ..., rng) -> (Score, rng)``: decode a structural trajectory.
* ``gen_drums / gen_bass / gen_comping / gen_lead(path, window, rng) -> (events, rng)``:
  pure per-track generators (SDS 11.2), implemented in ``aimusic.decoding.natural``.
* ``groove_grid`` / ``build_groove_grids``: sub-beat grids from groove tokens (notes 8.1).
* ``beat_tension`` / ``tension_curve``: tension scalar tau(t) (notes 8.4).

``decode_path_to_score`` is a convenience wrapper returning only the Score.
``decoder_style="basic"`` keeps the original one-event-per-beat rule decoder.
"""

from __future__ import annotations

from typing import Iterable, Optional, Sequence, Tuple

from aimusic.core.config import DecodeConfig
from aimusic.core.core_types import BeatState, DrumVoice, NoteEvent, Score
from aimusic.core.rng import RNGKey
from aimusic.core.vocab import ChordToken, GrooveToken, Vocabularies
from aimusic.decoding import (
    DecodeWindow,
    GrooveGrid,
    beat_tension,
    gen_bass,
    gen_comping,
    gen_drums,
    gen_lead,
    groove_grid,
    humanize_events,
    tension_curve,
)
from aimusic.theory.edo import register_to_steps
from aimusic.theory.tonal import LEAP_MIN_SEMITONES, chord_pitch_classes, get_fifth_steps, head_pitch_class, pc


__all__ = [
    "DEFAULT_TICKS_PER_BEAT",
    "DecodeWindow",
    "GrooveGrid",
    "beat_tension",
    "build_groove_grids",
    "build_subbeat_grid",
    "decode_path",
    "decode_path_to_score",
    "gen_bass",
    "gen_comping",
    "gen_drums",
    "gen_lead",
    "generate_bass_events",
    "generate_comping_events",
    "generate_drum_events",
    "generate_lead_events",
    "groove_grid",
    "tension_curve",
]

DEFAULT_TICKS_PER_BEAT = 480
# Renderer-independent percussion voices (the renderer maps them to MIDI keys).
DRUM_PITCHES = {
    "kick": int(DrumVoice.KICK),
    "snare": int(DrumVoice.SNARE),
    "hat_closed": int(DrumVoice.CLOSED_HAT),
    "hat_open": int(DrumVoice.OPEN_HAT),
}


def _require_non_empty_path(path: Sequence[BeatState]) -> Tuple[BeatState, ...]:
    items = tuple(path)
    if not items:
        raise ValueError("path must not be empty.")
    if any(not isinstance(state, BeatState) for state in items):
        raise TypeError("path must contain only BeatState instances.")
    return items


def _decode_states(
    path: Sequence[BeatState],
    *,
    include_terminal_state: bool,
) -> Tuple[BeatState, ...]:
    states = _require_non_empty_path(path)
    if include_terminal_state or len(states) == 1:
        return states
    return states[:-1]


def _groove_token(state: BeatState, vocabularies: Vocabularies) -> GrooveToken:
    return vocabularies.grooves.token_for_id(state.groove_id)


def _chord_token(state: BeatState, vocabularies: Vocabularies) -> ChordToken:
    return vocabularies.chords.token_for_id(state.chord_id)


def _role_label(state: BeatState, vocabularies: Vocabularies) -> str:
    return vocabularies.roles.token_for_id(state.role_id).label


def _head_label(state: BeatState, vocabularies: Vocabularies) -> str:
    """Head tone type (kappa)."""
    return vocabularies.heads.token_for_id(state.head_id).tone


def _head_motion(state: BeatState, vocabularies: Vocabularies) -> str:
    """Head motion type (rho)."""
    return vocabularies.heads.token_for_id(state.head_id).motion


def _meter_beats(state: BeatState, vocabularies: Vocabularies) -> int:
    return vocabularies.meters.token_for_id(state.meter_id).beats_per_bar


def _strong_beats(state: BeatState, vocabularies: Vocabularies) -> Tuple[int, ...]:
    return vocabularies.meters.token_for_id(state.meter_id).strong_beats


def _tension_levels(
    states: Sequence[BeatState], vocabularies: Vocabularies, edo: int
) -> Tuple[float, ...]:
    """Spec tension tau(t) (harmonic distance + role, notes 8.4) for each state."""
    return tension_curve(states, vocabularies, edo)


def _unit_to_velocity(tension: float, decode_config: DecodeConfig) -> float:
    low, high = decode_config.tension_velocity_range
    return low + ((high - low) * tension)


def _unit_to_expression(tension: float, decode_config: DecodeConfig) -> float:
    low, high = decode_config.tension_expression_range
    return low + ((high - low) * tension)


def _should_emit(
    track_density: float, beat_index: int, tension: float, *, strong: bool
) -> bool:
    if track_density <= 0.0:
        return False
    activation = track_density + (0.15 * tension) + (0.2 if strong else 0.0)
    cycle = ((beat_index * 37) % 100) / 100.0
    return cycle < min(1.0, activation)


def build_subbeat_grid(
    path: Sequence[BeatState],
    *,
    decode_config: Optional[DecodeConfig] = None,
    ticks_per_beat: int = DEFAULT_TICKS_PER_BEAT,
    include_terminal_state: bool = False,
) -> Tuple[Tuple[int, ...], ...]:
    states = _decode_states(path, include_terminal_state=include_terminal_state)
    resolved_decode = DecodeConfig() if decode_config is None else decode_config
    if ticks_per_beat % resolved_decode.subbeats_per_beat != 0:
        raise ValueError("ticks_per_beat must be divisible by subbeats_per_beat.")
    step = ticks_per_beat // resolved_decode.subbeats_per_beat
    grids = []
    for beat_index, _ in enumerate(states):
        start = beat_index * ticks_per_beat
        grids.append(
            tuple(
                start + (step * offset)
                for offset in range(resolved_decode.subbeats_per_beat)
            )
        )
    return tuple(grids)


def _family_offsets(groove: GrooveToken, subbeats_per_beat: int) -> Tuple[int, ...]:
    if groove.family == "straight":
        return (0, 2) if subbeats_per_beat >= 4 else (0,)
    if groove.family == "syncopated":
        return (0, 3) if subbeats_per_beat >= 4 else (0,)
    if groove.family == "swing":
        return (0, 2) if subbeats_per_beat >= 3 else (0,)
    return (0,)


def _fit_pitch_to_register(pitch_pc: int, register: tuple[int, int], edo: int) -> int:
    low, high = register
    candidate = low + ((pitch_pc - low) % edo)
    while candidate < low:
        candidate += edo
    while candidate > high:
        candidate -= edo
    if candidate < low:
        candidate += edo
    if candidate > high:
        candidate = high - ((high - pitch_pc) % edo)
    return min(max(candidate, low), high)


def _nearest_pitch(
    prev_pitch: Optional[int],
    pitch_classes: Iterable[int],
    register: tuple[int, int],
    edo: int,
) -> int:
    pcs = tuple(pitch_classes)
    candidates = []
    for pitch_pc in pcs:
        base = _fit_pitch_to_register(pitch_pc, register, edo)
        for octave_shift in (-edo, 0, edo):
            pitch = base + octave_shift
            if register[0] <= pitch <= register[1]:
                candidates.append(pitch)
    if not candidates:
        return _fit_pitch_to_register(pcs[0], register, edo)
    if prev_pitch is None:
        return min(candidates)
    return min(candidates, key=lambda pitch: (abs(pitch - prev_pitch), pitch))


def _head_pitch_class(state: BeatState, vocabularies: Vocabularies, edo: int) -> int:
    """pc(h*) = tonic(k) + delta (spec notes 8.3); delta comes from the head tone and chord."""
    chord = _chord_token(state, vocabularies)
    key_root = vocabularies.keys.token_for_id(state.key_id).root_pc
    return head_pitch_class(_head_label(state, vocabularies), chord.root_pc, chord.quality, key_root, edo)


def _clamp_leap(prev_pitch: Optional[int], next_pitch: int, max_leap: int) -> int:
    if prev_pitch is None:
        return next_pitch
    if abs(next_pitch - prev_pitch) <= max_leap:
        return next_pitch
    return prev_pitch + max_leap if next_pitch > prev_pitch else prev_pitch - max_leap


def _append_event(
    events: list[NoteEvent],
    *,
    ton: int,
    duration: int,
    pitch: int,
    velocity: float,
    expression: float,
    track: str,
) -> None:
    events.append(
        NoteEvent(
            ton=ton,
            toff=ton + duration,
            h=pitch,
            v=velocity,
            e=(expression,),
            track=track,
        )
    )


def _cleanup_events(events: Sequence[NoteEvent]) -> Tuple[NoteEvent, ...]:
    by_track = sorted(
        events, key=lambda event: (event.track, event.h, event.ton, event.toff)
    )
    cleaned: list[NoteEvent] = []
    last_by_voice: dict[tuple[str, int], NoteEvent] = {}
    for event in by_track:
        key = (event.track, event.h)
        previous = last_by_voice.get(key)
        if previous is not None and event.ton < previous.toff:
            if event.ton <= previous.ton:
                continue
            cleaned[-1] = NoteEvent(
                ton=previous.ton,
                toff=event.ton,
                h=previous.h,
                v=previous.v,
                e=previous.e,
                track=previous.track,
            )
            last_by_voice[key] = cleaned[-1]
        cleaned.append(event)
        last_by_voice[key] = event
    return tuple(
        sorted(cleaned, key=lambda event: (event.ton, event.track, event.h, event.toff))
    )


def generate_bass_events(
    path: Sequence[BeatState],
    *,
    decode_config: Optional[DecodeConfig] = None,
    vocabularies: Vocabularies,
    edo: int = 12,
    ticks_per_beat: int = DEFAULT_TICKS_PER_BEAT,
    include_terminal_state: bool = False,
) -> Tuple[NoteEvent, ...]:
    states = _decode_states(path, include_terminal_state=include_terminal_state)
    resolved_decode = DecodeConfig() if decode_config is None else decode_config
    events: list[NoteEvent] = []
    tensions = _tension_levels(states, vocabularies, edo)
    prev_pitch: Optional[int] = None
    for beat_index, state in enumerate(states):
        tension = tensions[beat_index]
        strong = state.beat_in_bar in _strong_beats(state, vocabularies)
        if not _should_emit(
            resolved_decode.bass_density, beat_index, tension, strong=strong
        ):
            continue
        chord = _chord_token(state, vocabularies)
        role = _role_label(state, vocabularies)
        pitch_pc = chord.root_pc if role != "prep" else pc(chord.root_pc - 1, edo)
        pitch = _nearest_pitch(
            prev_pitch,
            (pitch_pc, pc(chord.root_pc + get_fifth_steps(edo), edo)),
            register_to_steps(resolved_decode.bass_register, edo),
            edo,
        )
        if state.boundary_lvl > 0:
            pitch = _fit_pitch_to_register(
                chord.root_pc, register_to_steps(resolved_decode.bass_register, edo), edo
            )
        ton = beat_index * ticks_per_beat
        duration = ticks_per_beat if role != "change" else ticks_per_beat // 2
        _append_event(
            events,
            ton=ton,
            duration=duration,
            pitch=pitch,
            velocity=_unit_to_velocity(tension, resolved_decode),
            expression=_unit_to_expression(tension, resolved_decode),
            track="bass",
        )
        prev_pitch = pitch
    return _cleanup_events(events)


def generate_comping_events(
    path: Sequence[BeatState],
    *,
    decode_config: Optional[DecodeConfig] = None,
    vocabularies: Vocabularies,
    edo: int = 12,
    ticks_per_beat: int = DEFAULT_TICKS_PER_BEAT,
    include_terminal_state: bool = False,
) -> Tuple[NoteEvent, ...]:
    states = _decode_states(path, include_terminal_state=include_terminal_state)
    resolved_decode = DecodeConfig() if decode_config is None else decode_config
    events: list[NoteEvent] = []
    tensions = _tension_levels(states, vocabularies, edo)
    previous_voicing: Optional[Tuple[int, ...]] = None
    for beat_index, state in enumerate(states):
        if resolved_decode.comping_density <= 0.0:
            continue
        groove = _groove_token(state, vocabularies)
        offsets = _family_offsets(groove, resolved_decode.subbeats_per_beat)
        tension = tensions[beat_index]
        chord = _chord_token(state, vocabularies)
        pitch_classes = tuple(
            sorted(chord_pitch_classes(chord.root_pc, chord.quality, edo))
        )
        voice_count = max(
            resolved_decode.min_comping_voices,
            min(resolved_decode.max_comping_voices, len(pitch_classes)),
        )
        if state.boundary_lvl > 0:
            voice_count = resolved_decode.max_comping_voices
        voices: list[int] = []
        for voice_idx in range(voice_count):
            target_pc = pitch_classes[voice_idx % len(pitch_classes)]
            prev_pitch = (
                None
                if previous_voicing is None or voice_idx >= len(previous_voicing)
                else previous_voicing[voice_idx]
            )
            voices.append(
                _nearest_pitch(
                    prev_pitch, (target_pc,), register_to_steps(resolved_decode.comping_register, edo), edo
                )
            )
        previous_voicing = tuple(sorted(voices))
        for offset in offsets[
            : max(1, round(resolved_decode.comping_density * len(offsets)))
        ]:
            ton = (beat_index * ticks_per_beat) + (
                (ticks_per_beat // resolved_decode.subbeats_per_beat) * offset
            )
            for pitch in previous_voicing:
                _append_event(
                    events,
                    ton=ton,
                    duration=ticks_per_beat // 2,
                    pitch=pitch,
                    velocity=_unit_to_velocity(tension, resolved_decode),
                    expression=_unit_to_expression(tension, resolved_decode),
                    track="comping",
                )
    return _cleanup_events(events)


def generate_lead_events(
    path: Sequence[BeatState],
    *,
    decode_config: Optional[DecodeConfig] = None,
    vocabularies: Vocabularies,
    edo: int = 12,
    ticks_per_beat: int = DEFAULT_TICKS_PER_BEAT,
    include_terminal_state: bool = False,
) -> Tuple[NoteEvent, ...]:
    states = _decode_states(path, include_terminal_state=include_terminal_state)
    resolved_decode = DecodeConfig() if decode_config is None else decode_config
    events: list[NoteEvent] = []
    tensions = _tension_levels(states, vocabularies, edo)
    prev_pitch: Optional[int] = None
    for beat_index, state in enumerate(states):
        tension = tensions[beat_index]
        strong = state.beat_in_bar in _strong_beats(state, vocabularies)
        if not _should_emit(
            resolved_decode.lead_density, beat_index, tension, strong=strong
        ):
            continue
        head = _head_label(state, vocabularies)
        if head == "rest" and state.boundary_lvl == 0:
            continue
        head_pc = _head_pitch_class(state, vocabularies, edo)
        register = register_to_steps(resolved_decode.lead_register, edo)
        pitch = _nearest_pitch(prev_pitch, (head_pc,), register, edo)
        if _head_motion(state, vocabularies) == "leap" and prev_pitch is not None:
            # rho = leap: take the other octave if that is a real leap within range.
            leap_min = round(LEAP_MIN_SEMITONES * edo / 12)
            if abs(pitch - prev_pitch) < leap_min:
                for other in (pitch + edo, pitch - edo):
                    if (
                        register[0] <= other <= register[1]
                        and leap_min <= abs(other - prev_pitch) <= resolved_decode.max_lead_leap_steps
                    ):
                        pitch = other
                        break
        pitch = _clamp_leap(prev_pitch, pitch, resolved_decode.max_lead_leap_steps)
        ton = beat_index * ticks_per_beat
        duration = ticks_per_beat if state.boundary_lvl > 0 else ticks_per_beat // 2
        _append_event(
            events,
            ton=ton,
            duration=duration,
            pitch=pitch,
            velocity=_unit_to_velocity(tension, resolved_decode),
            expression=_unit_to_expression(tension, resolved_decode),
            track="lead",
        )
        prev_pitch = pitch
    return _cleanup_events(events)


def generate_drum_events(
    path: Sequence[BeatState],
    *,
    decode_config: Optional[DecodeConfig] = None,
    vocabularies: Vocabularies,
    edo: int = 12,
    ticks_per_beat: int = DEFAULT_TICKS_PER_BEAT,
    include_terminal_state: bool = False,
) -> Tuple[NoteEvent, ...]:
    states = _decode_states(path, include_terminal_state=include_terminal_state)
    resolved_decode = DecodeConfig() if decode_config is None else decode_config
    events: list[NoteEvent] = []
    tensions = _tension_levels(states, vocabularies, edo)
    step_ticks = ticks_per_beat // resolved_decode.subbeats_per_beat
    for beat_index, state in enumerate(states):
        tension = tensions[beat_index]
        strong = state.beat_in_bar in _strong_beats(state, vocabularies)
        if not _should_emit(
            resolved_decode.drum_density, beat_index, tension, strong=strong
        ):
            continue
        groove = _groove_token(state, vocabularies)
        offsets = _family_offsets(groove, resolved_decode.subbeats_per_beat)
        offset_count = max(1, round(resolved_decode.drum_density * len(offsets)))
        for offset in offsets[:offset_count]:
            ton = (beat_index * ticks_per_beat) + (offset * step_ticks)
            pitch = (
                DRUM_PITCHES["kick"]
                if strong and offset == 0
                else DRUM_PITCHES["hat_closed"]
            )
            if offset == 0 and not strong:
                pitch = DRUM_PITCHES["snare"]
            if state.boundary_lvl > 1 and offset == 0:
                pitch = DRUM_PITCHES["kick"]
            _append_event(
                events,
                ton=ton,
                duration=max(step_ticks // 2, 1),
                pitch=pitch,
                velocity=_unit_to_velocity(tension, resolved_decode),
                expression=_unit_to_expression(tension, resolved_decode),
                track="drums",
            )
    return _cleanup_events(events)


def build_groove_grids(
    path: Sequence[BeatState],
    *,
    vocabularies: Vocabularies,
    decode_config: Optional[DecodeConfig] = None,
    include_terminal_state: bool = False,
) -> Tuple[GrooveGrid, ...]:
    """Per-beat sub-beat grids (Q_t, onset mask, accent curve) from groove tokens (notes 8.1)."""
    states = _decode_states(path, include_terminal_state=include_terminal_state)
    resolved = DecodeConfig() if decode_config is None else decode_config
    return tuple(
        groove_grid(vocabularies.grooves.token_for_id(state.groove_id), resolved.swing_ratio)
        for state in states
    )


def decode_path(
    path: Sequence[BeatState],
    *,
    decode_config: Optional[DecodeConfig] = None,
    vocabularies: Vocabularies,
    edo: int = 12,
    ticks_per_beat: int = DEFAULT_TICKS_PER_BEAT,
    tempo_bpm: float = 120.0,
    include_terminal_state: bool = False,
    rng: RNGKey,
    section_starts: Optional[Sequence[int]] = None,
) -> Tuple[Score, RNGKey]:
    """Decode a BeatState path into a multi-track Score, threading the RNG key (SDS 2.1).

    The natural decoder combines the pure track generators ``gen_drums``,
    ``gen_bass``, ``gen_comping`` and ``gen_lead`` (SDS 11.2), each given its own
    key, then (optionally) applies humanization.  Returns the score and the
    advanced key.

    ``section_starts`` (beat indices) names the plan's real section starts, e.g.
    the section-wise plan's sections or Method B's midpoint; without it, sections
    are inferred from the boundary tokens (see ``aimusic.decoding.natural._form``).
    """
    states = _decode_states(path, include_terminal_state=include_terminal_state)
    resolved_decode = DecodeConfig() if decode_config is None else decode_config
    if resolved_decode.decoder_style == "basic":
        return _decode_basic(states, resolved_decode, vocabularies, edo, ticks_per_beat, tempo_bpm), rng

    window = DecodeWindow(0, len(states))
    track_keys = rng.split(5)
    events: list[NoteEvent] = []
    for generator, key in zip((gen_comping, gen_bass, gen_lead, gen_drums), track_keys):
        track_events, _ = generator(
            states,
            window,
            key,
            decode_config=resolved_decode,
            vocabularies=vocabularies,
            edo=edo,
            ticks_per_beat=ticks_per_beat,
            section_starts=section_starts,
        )
        events.extend(track_events)
    final_events: Tuple[NoteEvent, ...] = tuple(events)
    if resolved_decode.humanize:
        final_events, _ = humanize_events(
            final_events,
            decode_config=resolved_decode,
            ticks_per_beat=ticks_per_beat,
            tempo_bpm=tempo_bpm,
            rng=track_keys[4],
        )
    score = Score(
        note_events=_cleanup_events(final_events),
        ticks_per_beat=ticks_per_beat,
        tempo_bpm=tempo_bpm,
    )
    return score, rng.next_key(6)


def decode_path_to_score(
    path: Sequence[BeatState],
    *,
    decode_config: Optional[DecodeConfig] = None,
    vocabularies: Vocabularies,
    edo: int = 12,
    ticks_per_beat: int = DEFAULT_TICKS_PER_BEAT,
    tempo_bpm: float = 120.0,
    include_terminal_state: bool = False,
    rng: Optional[RNGKey] = None,
    section_starts: Optional[Sequence[int]] = None,
) -> Score:
    """Convenience wrapper around :func:`decode_path` returning only the Score.

    ``rng`` defaults to ``RNGKey(0)``; use :func:`decode_path` to keep threading the key.
    """
    score, _ = decode_path(
        path,
        decode_config=decode_config,
        vocabularies=vocabularies,
        edo=edo,
        ticks_per_beat=ticks_per_beat,
        tempo_bpm=tempo_bpm,
        include_terminal_state=include_terminal_state,
        rng=RNGKey(seed=0) if rng is None else rng,
        section_starts=section_starts,
    )
    return score


def _decode_basic(
    states: Sequence[BeatState],
    resolved_decode: DecodeConfig,
    vocabularies: Vocabularies,
    edo: int,
    ticks_per_beat: int,
    tempo_bpm: float,
) -> Score:
    """Original deterministic one-event-per-beat decoder (``decoder_style="basic"``)."""
    events = (
        list(
            generate_comping_events(
                states,
                decode_config=resolved_decode,
                vocabularies=vocabularies,
                edo=edo,
                ticks_per_beat=ticks_per_beat,
                include_terminal_state=True,
            )
        )
        + list(
            generate_bass_events(
                states,
                decode_config=resolved_decode,
                vocabularies=vocabularies,
                edo=edo,
                ticks_per_beat=ticks_per_beat,
                include_terminal_state=True,
            )
        )
        + list(
            generate_lead_events(
                states,
                decode_config=resolved_decode,
                vocabularies=vocabularies,
                edo=edo,
                ticks_per_beat=ticks_per_beat,
                include_terminal_state=True,
            )
        )
        + list(
            generate_drum_events(
                states,
                decode_config=resolved_decode,
                vocabularies=vocabularies,
                edo=edo,
                ticks_per_beat=ticks_per_beat,
                include_terminal_state=True,
            )
        )
    )
    return Score(
        note_events=_cleanup_events(events),
        ticks_per_beat=ticks_per_beat,
        tempo_bpm=tempo_bpm,
    )
