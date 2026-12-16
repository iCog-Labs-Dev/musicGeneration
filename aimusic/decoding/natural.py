"""Track generators of the default ("natural") decoder.

Spec mapping (GTTM+SB notes section 8, SDS section 11):

* Every generator is a pure function ``gen_<track>(path, window, rng) -> (events, rng)``
  (SDS 11.2, 2.1): randomness comes only from the passed ``RNGKey`` and the advanced
  key is returned.
* Rhythm is placed on the groove grid indexed by each beat's groove token: onset
  mask and accent curve (notes 8.1).
* Harmony uses the chord token's pitch-class set PC(c) = Core(c) u Ten(c) (notes 8.2).
* Drums place kick/snare/hat/ride from the mask and accents, with fills at phrase
  boundaries (b >= 2) and near cadences (notes 8.3).
* Bass takes Core tones on strong positions and approach tones on weak positions
  that resolve to the next strong position; heights minimize voice-leading within
  the bass register (notes 8.3).
* Comping voices cover the guide tones plus optional tensions; heights minimize
  C = b1 * voice-leading + b2 * spacing + b3 * register; rhythm is a thinned version
  of the onset mask driven by section energy and boundaries (notes 8.3).
* Lead places the head note at the preferred subdivision q* (highest accent) and
  fills remaining subdivisions with a constrained Markov sampler over
  chord/key-conditioned allowed sets with resolution constraints (notes 8.3).
* Tension tau(t) (harmonic distance + role) maps to velocity, articulation,
  per-note expression and microtiming (notes 8.4).

Additions on top of the spec are marked "(addition)": phrase-level pattern reuse,
motif memory, melodic contour, drum ghost notes / pushes, walking bass, chord
anticipation, and the phrase energy arc used for dynamics.
"""

from __future__ import annotations

import itertools
import math
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

from aimusic.core.config import DecodeConfig
from enum import IntEnum
from aimusic.core.core_types import BeatState, NoteEvent
from aimusic.core.rng import RNGKey
from aimusic.core.vocab import ChordToken, Vocabularies
from aimusic.decoding.structure import (
    DecodeWindow,
    GrooveGrid,
    grid_template,
    groove_grid,
    tension_curve,
)
from aimusic.theory.edo import register_to_steps
from aimusic.theory.tonal import (
    LEAP_MIN_SEMITONES,
    STEP_MAX_SEMITONES,
    chord_core_and_tensions,
    head_pitch_class,
)


TrackResult = Tuple[Tuple[NoteEvent, ...], RNGKey]

# Chord-scales (12-EDO semitones) for passing motion, by core chord quality.
_CHORD_SCALES: Dict[str, Tuple[int, ...]] = {
    "maj": (0, 2, 4, 5, 7, 9, 11),
    "min": (0, 2, 3, 5, 7, 9, 10),
    "7": (0, 2, 4, 5, 7, 9, 10),
    "dim": (0, 2, 3, 5, 6, 8, 9, 11),
}
# Region scales (12-EDO semitones above the tonic); minor includes the raised 7th.
_KEY_SCALES: Dict[str, Tuple[int, ...]] = {
    "major": (0, 2, 4, 5, 7, 9, 11),
    "minor": (0, 2, 3, 5, 7, 8, 10, 11),
}


# ---------------------------------------------------------------------------
# Small pure helpers
# ---------------------------------------------------------------------------


class DrumVoice(IntEnum):
    """GM percussion pitches used by the existing score renderer."""
    KICK = 36
    SNARE = 38
    SIDE_STICK = 37
    CLOSED_HAT = 42
    PEDAL_HAT = 44
    OPEN_HAT = 46
    RIDE = 51
    RIDE_BELL = 53
    CRASH = 49
    HIGH_TOM = 50
    MID_TOM = 47
    LOW_TOM = 45
    FLOOR_TOM = 43


def _steps(semitones: float, edo: int) -> int:
    return int(round(semitones * edo / 12))


def _semis(steps: float, edo: int) -> float:
    return steps * 12.0 / edo


def _pcs(root: int, intervals: Sequence[int], edo: int) -> Tuple[int, ...]:
    return tuple(sorted({(root + _steps(iv, edo)) % edo for iv in intervals}))


def _heights_for_pc(pitch_pc: int, register: Tuple[int, int], edo: int) -> List[int]:
    low, high = register
    first = low + ((pitch_pc - low) % edo)
    return list(range(first, high + 1, edo))


def _nearest_height(pitch_pc: int, target: float, register: Tuple[int, int], edo: int) -> int:
    options = _heights_for_pc(pitch_pc, register, edo)
    if not options:
        first = register[0] + ((pitch_pc - register[0]) % edo)
        return first if first <= register[1] else first - edo
    return min(options, key=lambda height: (abs(height - target), height))


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _weighted_choice(rng: random.Random, options: Sequence[Tuple[object, float]]) -> object:
    total = sum(max(0.0, weight) for _, weight in options)
    if total <= 0.0:
        return options[0][0]
    pick = rng.random() * total
    acc = 0.0
    for value, weight in options:
        acc += max(0.0, weight)
        if pick <= acc:
            return value
    return options[-1][0]


# ---------------------------------------------------------------------------
# Tension-to-expression maps (spec notes 8.4)
# ---------------------------------------------------------------------------


def _velocity(cfg: DecodeConfig, energy: float, accent: float) -> float:
    low, high = cfg.tension_velocity_range
    return _clamp((low + (high - low) * energy) * accent, 0.02, 1.0)


def _expression(cfg: DecodeConfig, tension: float) -> float:
    low, high = cfg.tension_expression_range
    return low + (high - low) * tension


def _articulation(tension: float) -> float:
    """Duration factor: relaxed beats legato, tense beats more detached."""
    return 1.0 - 0.2 * tension


def _microtiming(cfg: DecodeConfig, tension: float, scale: float = 1.0) -> float:
    """Onset shift in beats: relaxed -> behind the grid, tense -> ahead of it."""
    return (0.5 - tension) * 2.0 * cfg.tension_microtiming * scale


def _note(
    events: List[NoteEvent],
    *,
    start: float,
    duration: float,
    pitch: int,
    velocity: float,
    expression: float,
    track: str,
    ticks_per_beat: int,
) -> None:
    ton = max(0, int(round(start * ticks_per_beat)))
    toff = max(ton + 1, int(round((start + duration) * ticks_per_beat)))
    events.append(
        NoteEvent(
            ton=ton,
            toff=toff,
            h=int(pitch),
            v=_clamp(velocity, 0.02, 1.0),
            e=(_clamp(expression, 0.0, 1.0),),
            track=track,
        )
    )


# ---------------------------------------------------------------------------
# Structural context (deterministic: no randomness)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _Beat:
    index: int
    beats_per_bar: int
    beat_in_bar: int
    strong_beats: Tuple[int, ...]
    boundary: int
    chord: ChordToken
    core: Tuple[int, ...]
    tensions: Tuple[int, ...]
    chord_scale: Tuple[int, ...]
    key_scale: Tuple[int, ...]
    role: str
    head: str  # kappa: head tone type
    family: str
    grid: GrooveGrid
    tension: float
    energy: float
    head_motion: str = "step"  # rho: how the head is reached from the previous head
    key_root: int = 0  # region tonic, for delta = pc(h*) - tonic

    @property
    def strong(self) -> bool:
        return self.beat_in_bar in self.strong_beats


@dataclass(frozen=True)
class DecodeContext:
    beats: Tuple[_Beat, ...]
    phrases: Tuple[Tuple[int, int], ...]
    segments: Tuple[Tuple[int, int], ...]
    segment_of: Tuple[int, ...]
    bar_starts: Tuple[int, ...] = (0,)
    section_starts: Tuple[int, ...] = (0,)


def _smooth(values: Sequence[float], alpha: float = 0.3) -> List[float]:
    if not values:
        return []
    forward: List[float] = []
    acc = values[0]
    for value in values:
        acc = alpha * value + (1 - alpha) * acc
        forward.append(acc)
    backward: List[float] = [0.0] * len(values)
    acc = values[-1]
    for idx in range(len(values) - 1, -1, -1):
        acc = alpha * values[idx] + (1 - alpha) * acc
        backward[idx] = acc
    return [(a + b) / 2 for a, b in zip(forward, backward)]


def _form(
    boundaries: Sequence[int],
    keys: Sequence[int],
    families: Sequence[str],
    bar_starts: Sequence[int],
    cfg: DecodeConfig,
    explicit_sections: Optional[Sequence[int]],
) -> Tuple[Tuple[int, ...], Tuple[int, ...]]:
    """Reduce beat-level boundary tokens to a phrase / section hierarchy (notes 6.3).

    The bridge may emit a phrase or section token on nearly every downbeat, since
    the Markov BeatState cannot see how long ago the last boundary was.  Taken
    literally, that puts a crash and a fill in every bar.  This reduction keeps a
    boundary token only as *evidence*: phrases start at evidenced downbeats at
    least ``min_phrase_bars`` apart (forced after ``max_phrase_bars``), and
    sections start at section-level evidence (section token or groove-family
    change) at least ``min_section_bars`` apart.  ``explicit_sections`` (e.g. the
    section-wise plan's section starts, or Method B's midpoint) replaces the
    token-based section evidence.  Spacings shrink for excerpts of a few bars so
    a short path still honours its tokens.  Returns (phrase starts, section starts).
    """
    bars = list(bar_starts)
    n_bars = len(bars)
    min_phrase = max(1, min(cfg.min_phrase_bars, n_bars // 2))
    max_phrase = max(min_phrase, cfg.max_phrase_bars)
    min_section = max(1, min(cfg.min_section_bars, n_bars // 2))
    bar_pos = {start: pos for pos, start in enumerate(bars)}
    forced: Optional[set[int]] = None
    if explicit_sections is not None:
        total = len(boundaries)
        forced = {
            min(bars, key=lambda b: (abs(b - idx), b)) for idx in explicit_sections if 0 <= idx < total
        }
    forced_pos = sorted(bar_pos[b] for b in forced) if forced else []

    phrase_starts = [bars[0]]
    section_starts = [bars[0]]
    last_phrase = last_section = 0
    for pos in range(1, n_bars):
        idx = bars[pos]
        if forced is not None and idx in forced:
            phrase_starts.append(idx)
            section_starts.append(idx)
            last_phrase = last_section = pos
            continue
        family_change = families[idx] != families[idx - 1]
        evidence = boundaries[idx] >= 2 or keys[idx] != keys[idx - 1] or family_change
        since = pos - last_phrase
        if not ((evidence and since >= min_phrase) or since >= max_phrase):
            continue
        # do not open a phrase that a forced section start would cut short
        if any(0 < f - pos < min_phrase for f in forced_pos):
            continue
        phrase_starts.append(idx)
        last_phrase = pos
        if forced is None and (boundaries[idx] >= 3 or family_change) and pos - last_section >= min_section:
            section_starts.append(idx)
            last_section = pos
    return tuple(phrase_starts), tuple(section_starts)


def _segments(chord_ids: Sequence[int]) -> Tuple[Tuple[int, int], ...]:
    segments: List[Tuple[int, int]] = []
    start = 0
    for idx in range(1, len(chord_ids) + 1):
        if idx == len(chord_ids) or chord_ids[idx] != chord_ids[start]:
            segments.append((start, idx))
            start = idx
    return tuple(segments)


def _key_modes(states: Sequence[BeatState], vocabularies: Vocabularies) -> Dict[int, str]:
    """Infer each region's mode from the tonic-rooted chords that occur in it.

    The key vocabulary carries only the tonic, so the mode/template id of the
    region label (notes 7.1) is inferred: minor if minor-family tonic chords dominate.
    """
    votes: Dict[int, int] = {}
    for state in states:
        key_root = vocabularies.keys.token_for_id(state.key_id).root_pc
        chord = vocabularies.chords.token_for_id(state.chord_id)
        if chord.root_pc == key_root:
            delta = -1 if chord.quality in ("min", "dim") else 1
            votes[state.key_id] = votes.get(state.key_id, 0) + delta
    return {key_id: ("minor" if vote < 0 else "major") for key_id, vote in votes.items()}


def build_decode_context(
    states: Sequence[BeatState],
    vocabularies: Vocabularies,
    decode_config: DecodeConfig,
    edo: int,
    section_starts: Optional[Sequence[int]] = None,
) -> DecodeContext:
    """Derive phrases, sections, chord segments, grids, chord/key pitch sets and tension per beat."""
    tensions = tension_curve(states, vocabularies, edo)
    modes = _key_modes(states, vocabularies)
    motions: list[str] = []
    previous_pc: Optional[int] = None
    rows = []
    for state in states:
        meter = vocabularies.meters.token_for_id(state.meter_id)
        chord = vocabularies.chords.token_for_id(state.chord_id)
        groove = vocabularies.grooves.token_for_id(state.groove_id)
        key_root = vocabularies.keys.token_for_id(state.key_id).root_pc
        core, tens = chord_core_and_tensions(chord.root_pc, chord.quality, edo)
        head = vocabularies.heads.token_for_id(state.head_id)
        pc = None if head.label == "rest" else head_pitch_class(
            head.label, chord.root_pc, chord.quality, key_root, edo
        )
        motion = "none"
        if previous_pc is not None and pc is not None:
            distance = min((pc - previous_pc) % edo, (previous_pc - pc) % edo)
            if distance == 0:
                motion = "repeat"
            elif distance <= max(1, _steps(STEP_MAX_SEMITONES, edo)):
                motion = "step"
            else:
                motion = "leap"
        motions.append(motion)
        previous_pc = pc
        rows.append(
            (
                meter.beats_per_bar,
                state.beat_in_bar % meter.beats_per_bar,
                meter.strong_beats or (0,),
                vocabularies.boundaries.token_for_id(state.boundary_lvl).level,
                chord,
                core,
                tens,
                _pcs(chord.root_pc, _CHORD_SCALES.get(chord.quality, _CHORD_SCALES["maj"]), edo),
                _pcs(key_root, _KEY_SCALES[modes.get(state.key_id, "major")], edo),
                vocabularies.roles.token_for_id(state.role_id).label,
                head,
                groove.family,
                groove_grid(groove, decode_config.swing_ratio),
            )
        )
    bar_starts = tuple(sorted({0} | {idx for idx, row in enumerate(rows) if row[1] == 0}))
    phrase_starts, sections = _form(
        [row[3] for row in rows],
        [state.key_id for state in states],
        [row[11] for row in rows],
        bar_starts,
        decode_config,
        section_starts,
    )
    phrases = tuple(
        (start, phrase_starts[pos + 1] if pos + 1 < len(phrase_starts) else len(rows))
        for pos, start in enumerate(phrase_starts)
    )
    smooth = _smooth(list(tensions))
    energy = [0.0] * len(rows)
    for start, end in phrases:
        length = max(1, end - start)
        for idx in range(start, end):
            # (addition) phrase arc on top of the smoothed tension curve
            arc = math.sin(math.pi * (idx - start + 0.5) / length)
            energy[idx] = _clamp(smooth[idx] * (0.85 + 0.3 * arc) + 0.1 * arc, 0.0, 1.0)
    beats = tuple(
        _Beat(
            index=idx,
            beats_per_bar=row[0],
            beat_in_bar=row[1],
            strong_beats=row[2],
            boundary=row[3],
            chord=row[4],
            core=row[5],
            tensions=row[6],
            chord_scale=row[7],
            key_scale=row[8],
            role=row[9],
            head=row[10].label,
            family=row[11],
            grid=row[12],
            tension=tensions[idx],
            energy=energy[idx],
            head_motion=motions[idx],
            key_root=vocabularies.keys.token_for_id(states[idx].key_id).root_pc,
        )
        for idx, row in enumerate(rows)
    )
    segments = _segments([state.chord_id for state in states])
    segment_of = [0] * len(beats)
    for seg_idx, (start, end) in enumerate(segments):
        for idx in range(start, end):
            segment_of[idx] = seg_idx
    return DecodeContext(
        beats=beats,
        phrases=phrases,
        segments=segments,
        segment_of=tuple(segment_of),
        bar_starts=bar_starts,
        section_starts=sections,
    )


def _groups(beats_per_bar: int, strong_beats: Sequence[int]) -> List[Tuple[int, int]]:
    """Split a bar into beat groups of 2 or 3 starting at the strong beats."""
    starts = sorted({beat for beat in strong_beats if beat < beats_per_bar} | {0})
    groups: List[Tuple[int, int]] = []
    for pos, start in enumerate(starts):
        end = starts[pos + 1] if pos + 1 < len(starts) else beats_per_bar
        length = end - start
        while length > 3:
            groups.append((start, 2))
            start += 2
            length -= 2
        groups.append((start, length))
    return groups


def _onset(beat: _Beat, slot: int) -> float:
    return beat.index + beat.grid.positions[slot]


def _head_pc(beat: _Beat, edo: int) -> int:
    """pc(h*) = tonic(k) + delta (spec notes 8.3), delta from the head tone (kappa) and chord."""
    return head_pitch_class(beat.head, beat.chord.root_pc, beat.chord.quality, beat.key_root, edo)


def _place_head(
    pc_value: int,
    motion: str,
    prev_head: Optional[int],
    desired: float,
    register: Tuple[int, int],
    edo: int,
    max_leap: int,
) -> int:
    """Pick the head's height so it realises motion type rho from the previous head.

    repeat: same pitch; step: within a step (<= 2 semitones); leap: a leap
    (>= 3 semitones) no larger than ``max_leap``, nearest the phrase contour.
    Falls back to the nearest height when the register or ``max_leap`` makes the
    requested motion impossible.
    """
    heights = _heights_for_pc(pc_value, register, edo)
    if prev_head is None or motion == "none" or not heights:
        return _nearest_height(pc_value, desired, register, edo)
    step_max = max(1, _steps(STEP_MAX_SEMITONES, edo))
    leap_min = max(step_max + 1, _steps(LEAP_MIN_SEMITONES, edo))
    if motion == "repeat":
        pool = [h for h in heights if h == prev_head]
    elif motion == "leap":
        pool = [h for h in heights if leap_min <= abs(h - prev_head) <= max(max_leap, leap_min)]
    else:
        pool = [h for h in heights if 0 < abs(h - prev_head) <= step_max]
    if pool:
        return min(pool, key=lambda h: (abs(h - desired), h))
    return min(heights, key=lambda h: (abs(h - prev_head), abs(h - desired), h))


# ---------------------------------------------------------------------------
# Drums
# ---------------------------------------------------------------------------

_DrumHit = Tuple[int, int, DrumVoice, float, float]  # (beat in bar, slot, voice, accent, duration)


def _drum_bar_pattern(beat: _Beat, density: float, rng: random.Random) -> List[_DrumHit]:
    grid = beat.grid
    bpb = beat.beats_per_bar
    groups = _groups(bpb, beat.strong_beats)
    backbeats = [start + length - 1 for start, length in groups if length >= 2]
    last = grid.active_slots[-1]
    hits: List[_DrumHit] = []

    if beat.family == "swing":
        feather = rng.random() < 0.6
        for b in range(bpb):
            hits.append((b, 0, DrumVoice.RIDE, 0.85 + (0.1 if b in backbeats else 0.0), 0.5))
            if feather:
                hits.append((b, 0, DrumVoice.KICK, 0.3, 0.25))
        for b in backbeats:
            hits.append((b, last, DrumVoice.RIDE, 0.7, 0.4))
            hits.append((b, 0, DrumVoice.PEDAL_HAT, 0.65, 0.25))
        for b in range(bpb):
            if rng.random() < 0.12 + 0.15 * density:  # (addition) snare comping
                hits.append((b, last, DrumVoice.SNARE, rng.uniform(0.35, 0.55), 0.25))
        return hits

    sixteenths = grid.subdivisions >= 4 and density >= 0.35
    hat_slots = [q for q in grid.active_slots if sixteenths or grid.positions[q] in (0.0, 0.5)]
    # Closed hat keeps time; the open hat is a signal and is placed by _drum_events.
    for b in range(bpb):
        for q in hat_slots:
            hits.append((b, q, DrumVoice.CLOSED_HAT, 0.5 + 0.45 * grid.accents[q], 0.2))
    for start, _ in groups:
        hits.append((start, 0, DrumVoice.KICK, 1.0 if start == 0 else 0.92, 0.25))
    for b in backbeats:
        hits.append((b, 0, DrumVoice.SNARE, 1.0, 0.25))
    push_prob = 0.35 * (0.5 + density)
    for start, _ in groups:
        if rng.random() < push_prob:  # (addition) kick push into the next group
            hits.append(((start - 1) % bpb, last, DrumVoice.KICK, 0.8, 0.25))
        if beat.family == "syncopated":
            strong_off = [q for q in grid.active_slots if q != 0 and grid.accents[q] >= 0.75]
            if strong_off and rng.random() < 0.3:
                hits.append((start, strong_off[0], DrumVoice.KICK, 0.75, 0.2))
    if grid.subdivisions >= 4:
        ghost_prob = (0.12 + 0.2 * density) * (1.5 if beat.family == "syncopated" else 1.0)
        for b in range(bpb):
            for q in grid.active_slots:
                if grid.accents[q] < 0.5 and rng.random() < ghost_prob:  # (addition) ghost notes
                    hits.append((b, q, DrumVoice.SNARE, 0.3, 0.15))
    return hits


def _fill_positions(beat: _Beat) -> Tuple[float, ...]:
    grid = beat.grid
    if grid.subdivisions >= 3:
        return tuple(grid.positions[q] for q in grid.active_slots)
    return grid_template(beat.family, 4).positions


def _drum_fill(start: int, length: int, beat: _Beat, rng: random.Random) -> List[Tuple[float, DrumVoice, float]]:
    times = [start + k + p for k in range(length) for p in _fill_positions(beat)]
    voices = (
        DrumVoice.SNARE, DrumVoice.SNARE, DrumVoice.HIGH_TOM, DrumVoice.HIGH_TOM,
        DrumVoice.MID_TOM, DrumVoice.MID_TOM, DrumVoice.LOW_TOM, DrumVoice.FLOOR_TOM,
    )
    notes: List[Tuple[float, DrumVoice, float]] = [(float(start), DrumVoice.KICK, 0.85)]
    count = len(times)
    for k, time in enumerate(times):
        if 0 < k < count - 1 and rng.random() < 0.2:
            continue
        voice = voices[min(len(voices) - 1, int(k * len(voices) / count))]
        notes.append((time, voice, 0.6 + 0.45 * (k + 1) / count))
    return notes


def _crash_points(ctx: DecodeContext, cfg: DecodeConfig, rng: random.Random) -> List[int]:
    """Where the crash cymbal signals form: piece start, section starts, sometimes the
    middle of a long section, and the final downbeat."""
    total = len(ctx.beats)
    points = set(ctx.section_starts)
    phrase_starts = [start for start, _ in ctx.phrases]
    bounds = list(ctx.section_starts) + [total]
    for a, b in zip(bounds, bounds[1:]):
        bars = sum(1 for start in ctx.bar_starts if a <= start < b)
        inner = [p for p in phrase_starts if a < p < b]
        if inner and bars >= 2 * cfg.min_section_bars and rng.random() < cfg.mid_section_crash_prob:
            middle = (a + b) / 2.0
            points.add(min(inner, key=lambda p: (abs(p - middle), p)))
    if len(ctx.bar_starts) > 1:
        points.add(ctx.bar_starts[-1])  # ending
    return sorted(points)


def _lift_slot(beat: _Beat) -> Optional[int]:
    """Off-beat eighth slot of a beat, where an open-hat lift goes."""
    return next((q for q in beat.grid.active_slots if beat.grid.positions[q] == 0.5), None)


def _drum_events(ctx: DecodeContext, cfg: DecodeConfig, ticks_per_beat: int, rng: random.Random) -> List[NoteEvent]:
    """Timekeeping groove plus *signal* sounds placed by form, the way drummers use them.

    Closed hat (or ride in swing) keeps time in every bar.  Crash cymbals and long
    fills are signals: they mark the piece start, section starts, occasionally the
    middle of a long section, and the ending, never every bar.  Inside a section,
    phrase ends (b >= 2) get an occasional short fill, likelier near a cadence
    (notes 8.3), or an open-hat lift into the next phrase.
    """
    density = cfg.drum_density
    events: List[NoteEvent] = []
    if density <= 0.0:
        return events
    beats = ctx.beats
    total = len(beats)
    crashes = _crash_points(ctx, cfg, rng)
    crash_set = set(crashes)
    ending = ctx.bar_starts[-1] if len(ctx.bar_starts) > 1 else None

    fills: Dict[int, int] = {}
    covered: set[int] = set()
    lifts: Dict[int, int] = {}  # beat index -> slot of the open hat

    def add_fill(target: int, length: int) -> None:
        length = min(length, target)
        if length <= 0 or any(i in covered for i in range(target - length, target)):
            return
        fills[target - length] = length
        covered.update(range(target - length, target))

    # Long fills into every crash point except the downbeat of the piece.
    for point in crashes:
        if point > 0:
            add_fill(point, 2 if beats[point - 1].beats_per_bar >= 4 else 1)
    # Phrase ends inside a section: sometimes a short fill, else sometimes an open-hat lift.
    for start, _ in ctx.phrases[1:]:
        if start in crash_set:
            continue
        near_cad = any(beats[i].role == "cad" for i in range(max(0, start - 2), min(total, start + 1)))
        if rng.random() < (0.25 + (0.25 if near_cad else 0.0)) * min(1.0, density + 0.3):
            add_fill(start, 1)
        elif rng.random() < 0.4 and beats[start - 1].family != "swing":
            slot = _lift_slot(beats[start - 1])
            if slot is not None:
                lifts[start - 1] = slot

    for start, end in ctx.phrases:
        patterns: Dict[Tuple[int, str, int], List[_DrumHit]] = {}  # (addition) reuse per phrase
        for idx in range(start, end):
            beat = beats[idx]
            shift = _microtiming(cfg, beat.tension, 0.35)
            expression = _expression(cfg, beat.tension)

            def hit(time: float, voice: DrumVoice, accent: float, duration: float) -> None:
                _note(events, start=time + shift, duration=duration, pitch=voice,
                      velocity=_velocity(cfg, beat.energy, accent), expression=expression,
                      track="drums", ticks_per_beat=ticks_per_beat)

            if idx in fills:
                for time, voice, accent in _drum_fill(idx, fills[idx], beat, rng):
                    hit(time, voice, accent, 0.2)
            if idx in covered:
                continue
            if idx in crash_set:
                ring = float(total - idx) if idx == ending else 1.5
                hit(float(idx), DrumVoice.CRASH, 1.1, max(1.5, ring))
            if idx == ending:
                hit(float(idx), DrumVoice.KICK, 1.0, 0.25)
                break  # button ending: crash + kick on the last downbeat, then let it ring
            key = (beat.beats_per_bar, beat.family, beat.grid.subdivisions)
            if key not in patterns:
                patterns[key] = _drum_bar_pattern(beat, density, rng)
            for b, slot, voice, accent, duration in patterns[key]:
                if b != beat.beat_in_bar:
                    continue
                if idx in crash_set and slot == 0 and voice in (DrumVoice.CLOSED_HAT, DrumVoice.RIDE):
                    continue  # the crash replaces the time cymbal on its downbeat
                if voice == DrumVoice.CLOSED_HAT and lifts.get(idx) == slot:
                    voice, accent, duration = DrumVoice.OPEN_HAT, 0.8, 0.5
                hit(_onset(beat, slot), voice, accent, duration)
    return events


# ---------------------------------------------------------------------------
# Bass
# ---------------------------------------------------------------------------


def _bass_pattern(beat: _Beat, density: float, rng: random.Random) -> List[Tuple[int, int, float]]:
    grid = beat.grid
    starts = {start for start, _ in _groups(beat.beats_per_bar, beat.strong_beats)}
    hits: List[Tuple[int, int, float]] = []
    for b in range(beat.beats_per_bar):
        if b in starts:
            hits.append((b, 0, 1.0))
        elif rng.random() < 0.25 + 0.4 * density:
            hits.append((b, 0, 0.8))
        for q in grid.active_slots:
            if q == 0:
                continue
            prob = (0.15 + 0.45 * density) * grid.accents[q] * (1.3 if beat.family == "syncopated" else 1.0)
            if rng.random() < prob:
                hits.append((b, q, 0.65))
    return hits


def _bass_events(
    ctx: DecodeContext, cfg: DecodeConfig, edo: int, ticks_per_beat: int, rng: random.Random
) -> List[NoteEvent]:
    density = cfg.bass_density
    events: List[NoteEvent] = []
    if density <= 0.0:
        return events
    beats = ctx.beats
    register = register_to_steps(cfg.bass_register, edo)
    center = register[0] + 0.35 * (register[1] - register[0])
    semitone = max(1, _steps(1, edo))

    # 1) onsets on the groove grid: (time, beat index, accent, strong position)
    onsets: List[Tuple[float, int, float, bool]] = []
    for start, end in ctx.phrases:
        patterns: Dict[Tuple[int, str, int], List[Tuple[int, int, float]]] = {}
        for idx in range(start, end):
            beat = beats[idx]
            seg_start = ctx.segments[ctx.segment_of[idx]][0] == idx
            if beat.family == "swing":
                walking = density >= 0.45  # (addition) walking bass vs two-feel
                if walking or seg_start or beat.strong:
                    onsets.append((float(idx), idx, 1.0 if beat.strong else 0.85, beat.strong or seg_start))
                continue
            key = (beat.beats_per_bar, beat.family, beat.grid.subdivisions)
            if key not in patterns:
                patterns[key] = _bass_pattern(beat, density, rng)
            hits = [(slot, accent) for b, slot, accent in patterns[key] if b == beat.beat_in_bar]
            if seg_start and all(slot != 0 for slot, _ in hits):
                hits.insert(0, (0, 1.0))
            for slot, accent in sorted(hits):
                strong_pos = slot == 0 and (beat.strong or seg_start)
                onsets.append((_onset(beat, slot), idx, accent, strong_pos))

    # 2) pitches: Core on strong positions, approach tones resolving to the next strong position
    prev: Optional[int] = None
    realized: List[Tuple[float, int, float, int]] = []
    for pos, (time, idx, accent, strong_pos) in enumerate(onsets):
        beat = beats[idx]
        segment_first = ctx.segments[ctx.segment_of[idx]][0]
        root = beat.core[0]
        anchor = prev if prev is not None else center
        next_strong = next((onsets[j] for j in range(pos + 1, len(onsets)) if onsets[j][3]), None)
        # an approach tone sits immediately before the strong position it resolves to
        resolves_to_next = pos + 1 < len(onsets) and onsets[pos + 1][3]
        if strong_pos and abs(time - segment_first) < 1e-9:
            pitch = _nearest_height(root, anchor, register, edo)
        elif strong_pos:
            choice = rng.random()
            fifth = beat.core[2] if len(beat.core) > 2 else root
            pc_value = root if choice < 0.7 else (fifth if choice < 0.9 else rng.choice(beat.core))
            pitch = _nearest_height(pc_value, anchor, register, edo)
        elif next_strong is not None and resolves_to_next and (
            beats[next_strong[1]].family == "swing" or rng.random() < 0.5
        ):
            target_beat = beats[next_strong[1]]
            target = _nearest_height(target_beat.core[0], anchor, register, edo)
            if target_beat.family == "swing" and rng.random() < 0.25:
                fifth = target_beat.core[2] if len(target_beat.core) > 2 else target_beat.core[0]
                pitch = _nearest_height(fifth, target, register, edo)  # dominant approach
            else:
                pitch = target - semitone if anchor <= target else target + semitone  # chromatic approach
            if not register[0] <= pitch <= register[1]:
                pitch = target + semitone if pitch < target else target - semitone
        else:
            # passing tone: scale step toward the next strong target (walking/riff motion)
            goal = (
                _nearest_height(beats[next_strong[1]].core[0], anchor, register, edo)
                if next_strong is not None else _nearest_height(root, center, register, edo)
            )
            direction = 1 if goal > anchor else (-1 if goal < anchor else (1 if anchor < center else -1))
            pool = beat.chord_scale
            candidates = [
                h for pc_value in pool for h in _heights_for_pc(pc_value, register, edo)
                if 0 < (h - anchor) * direction <= _steps(5, edo)
            ]
            pitch = (
                min(candidates, key=lambda h: abs(h - anchor)) if candidates
                else _nearest_height(rng.choice(beat.core), anchor, register, edo)
            )
        pitch = int(_clamp(pitch, register[0], register[1]))
        realized.append((time, pitch, accent, idx))
        prev = pitch

    total = float(len(beats))
    for pos, (time, pitch, accent, idx) in enumerate(realized):
        beat = beats[idx]
        nxt = realized[pos + 1][0] if pos + 1 < len(realized) else total
        legato = {"swing": 0.92, "syncopated": 0.55}.get(beat.family, 0.88)
        duration = max(0.1, min(2.0, nxt - time) * legato * _articulation(beat.tension))
        _note(events, start=time + _microtiming(cfg, beat.tension, 0.7), duration=duration, pitch=pitch,
              velocity=_velocity(cfg, beat.energy, 0.85 + 0.15 * accent),
              expression=_expression(cfg, beat.tension), track="bass", ticks_per_beat=ticks_per_beat)
    return events


# ---------------------------------------------------------------------------
# Comping
# ---------------------------------------------------------------------------


def _voicing_pitch_classes(beat: _Beat, cfg: DecodeConfig, rootless_allowed: bool, rng: random.Random) -> List[int]:
    """Guide tones (3rd, 7th) + optional tensions Ten(c), filled from Core(c) (notes 8.3)."""
    core, tens = beat.core, beat.tensions
    root = core[0]
    guide = [core[idx] for idx in (1, 3) if idx < len(core)]
    others = [value for value in core if value != root and value not in guide]
    chosen: List[int] = []
    if cfg.harmonic_extensions:
        chosen = [value for value in tens if rng.random() < 0.45 + 0.4 * beat.tension]
    pcs = guide + chosen
    for value in others:
        if len(pcs) < cfg.max_comping_voices:
            pcs.append(value)
    if not (rootless_allowed and len(pcs) >= cfg.min_comping_voices):
        pcs.insert(0, root)
    while len(pcs) > cfg.max_comping_voices:
        removable = [v for v in pcs if v in others] or [v for v in pcs if v in chosen] or [v for v in pcs if v == root]
        if not removable:
            break
        pcs.remove(removable[-1])
    base = list(pcs)
    while len(pcs) < cfg.min_comping_voices and base:
        pcs.append(base[(len(pcs) - len(base)) % len(base)])
    return pcs


def _voicing_cost(
    voicing: Sequence[int],
    prev: Optional[Sequence[int]],
    register: Tuple[int, int],
    edo: int,
    weights: Tuple[float, float, float],
) -> float:
    """C = b1 * sum_j |h_t^j - h_t-1^j| + b2 * spacing + b3 * register (notes 8.3)."""
    b1, b2, b3 = weights
    voice_leading = 0.0
    if prev:
        if len(prev) == len(voicing):
            moved = sum(abs(a - b) for a, b in zip(voicing, prev))
        else:
            moved = sum(min(abs(note - p) for p in prev) for note in voicing)
        voice_leading = _semis(moved, edo) + 0.3 * _semis(abs(voicing[-1] - prev[-1]), edo)
    spacing = 0.0
    span = _semis(voicing[-1] - voicing[0], edo)
    spacing += max(0.0, span - 14.0) * 0.8 + max(0.0, 6.0 - span) * 0.5
    for low, high in zip(voicing, voicing[1:]):
        gap = _semis(high - low, edo)
        if gap < 1.0:
            spacing += 3.0
        if gap < 3.0 and _semis(low, edo) < 52.0:
            spacing += 3.0
        if gap > 9.0:
            spacing += (gap - 9.0) * 0.5
    center = (register[0] + register[1]) / 2.0
    register_cost = abs(_semis(sum(voicing) / len(voicing) - center, edo))
    return b1 * voice_leading + b2 * spacing + b3 * register_cost


def _choose_voicing(
    pcs: Sequence[int],
    prev: Optional[Sequence[int]],
    register: Tuple[int, int],
    edo: int,
    weights: Tuple[float, float, float],
    rng: random.Random,
) -> Tuple[int, ...]:
    options = [_heights_for_pc(value, register, edo) for value in pcs]
    center = (register[0] + register[1]) / 2.0
    fallback = tuple(sorted({_nearest_height(value, center, register, edo) for value in pcs}))
    if any(not opts for opts in options):
        return fallback
    best: Optional[Tuple[int, ...]] = None
    best_cost = math.inf
    for combo in itertools.product(*options):
        if len(set(combo)) < len(combo):
            continue
        voicing = tuple(sorted(combo))
        cost = _voicing_cost(voicing, prev, register, edo, weights) + rng.random() * 0.3
        if cost < best_cost:
            best, best_cost = voicing, cost
    return best if best is not None else fallback


def _comp_pattern(beat: _Beat, density: float, rng: random.Random) -> List[Tuple[int, int, float]]:
    """Thinned onset mask (notes 8.3), weighted by groove family idiom."""
    grid = beat.grid
    last = grid.active_slots[-1]
    hits: List[Tuple[int, int, float]] = []
    for b in range(beat.beats_per_bar):
        strong = b in beat.strong_beats
        for q in grid.active_slots:
            accent = grid.accents[q]
            if beat.family == "swing":
                weight = (0.9 if strong else 0.6) if q == 0 else (0.8 if q == last else 0.1)
            elif beat.family == "syncopated":
                weight = (0.8 if strong else 0.6) if q == 0 else 0.4 + 0.6 * accent
            else:
                weight = (1.6 if strong else 0.8) if q == 0 else 0.5 * accent
            if rng.random() < _clamp(density * weight, 0.0, 0.95):
                hits.append((b, q, 1.0 if q == 0 else 0.85))
    return hits or [(0, 0, 1.0)]


def _comping_events(
    ctx: DecodeContext, cfg: DecodeConfig, edo: int, ticks_per_beat: int, rng: random.Random
) -> List[NoteEvent]:
    density = cfg.comping_density
    events: List[NoteEvent] = []
    if density <= 0.0:
        return events
    beats = ctx.beats
    register = register_to_steps(cfg.comping_register, edo)
    rootless = cfg.bass_density > 0.0
    voicings: List[Tuple[int, ...]] = []
    prev: Optional[Tuple[int, ...]] = None
    for start, _ in ctx.segments:
        pcs = _voicing_pitch_classes(beats[start], cfg, rootless, rng)
        prev = _choose_voicing(pcs, prev, register, edo, cfg.voicing_cost_weights, rng)
        voicings.append(prev)

    hits: List[Tuple[float, int, float, int]] = []  # time, segment, accent, beat index
    sections = set(ctx.section_starts)
    for start, end in ctx.phrases:
        # density driven by section energy and boundaries (notes 8.3)
        section_energy = sum(beats[i].energy for i in range(start, end)) / max(1, end - start)
        effective = density * (0.8 + 0.6 * section_energy) + (0.1 if start in sections else 0.0)
        patterns: Dict[Tuple[int, str, int], List[Tuple[int, int, float]]] = {}
        for idx in range(start, end):
            beat = beats[idx]
            key = (beat.beats_per_bar, beat.family, beat.grid.subdivisions)
            if key not in patterns:
                patterns[key] = _comp_pattern(beat, effective, rng)
            seg = ctx.segment_of[idx]
            beat_hits = [(slot, accent) for b, slot, accent in patterns[key] if b == beat.beat_in_bar]
            segment_start = ctx.segments[seg][0] == idx
            anticipated = bool(hits) and hits[-1][1] == seg and hits[-1][0] > idx - 1
            if segment_start and not anticipated and all(slot != 0 for slot, _ in beat_hits):
                beat_hits.insert(0, (0, 1.0))
            last = beat.grid.active_slots[-1]
            for slot, accent in sorted(beat_hits):
                use_seg = seg
                next_is_change = idx + 1 < len(beats) and ctx.segment_of[idx + 1] != seg
                if (
                    next_is_change and slot == last and slot != 0
                    and beat.family in ("swing", "syncopated") and rng.random() < 0.5
                ):
                    use_seg = ctx.segment_of[idx + 1]  # (addition) anticipate the next chord
                hits.append((_onset(beat, slot), use_seg, accent, idx))

    hits.sort()
    total = float(len(beats))
    for pos, (time, seg, accent, idx) in enumerate(hits):
        beat = beats[idx]
        nxt = hits[pos + 1][0] if pos + 1 < len(hits) else total
        span = max(0.15, min(nxt, float(ctx.segments[seg][1])) - time)
        legato = {"swing": 0.55, "syncopated": 0.35}.get(beat.family, 0.95)
        duration = max(0.15, min(4.0, span) * legato * _articulation(beat.tension))
        voicing = voicings[seg]
        for v_idx, pitch in enumerate(voicing):
            top = 0.06 if v_idx == len(voicing) - 1 else 0.0
            _note(events, start=time + _microtiming(cfg, beat.tension), duration=duration, pitch=pitch,
                  velocity=_velocity(cfg, beat.energy, 0.8 + 0.12 * accent + top),
                  expression=_expression(cfg, beat.tension), track="comping", ticks_per_beat=ticks_per_beat)
    return events


# ---------------------------------------------------------------------------
# Lead melody
# ---------------------------------------------------------------------------

# Rhythm cells per grid size Q: subsets of slot indices, with a density-dependent weight.
_CELLS: Dict[int, Tuple[Tuple[Tuple[int, ...], str], ...]] = {
    2: (((), "rest"), ((0,), "one"), ((0, 1), "pair"), ((1,), "off")),
    3: (((), "rest"), ((0,), "one"), ((0, 2), "pair"), ((2,), "off"), ((0, 1, 2), "triplet")),
    4: (
        ((), "rest"), ((0,), "one"), ((0, 2), "pair"), ((2,), "off"), ((0, 1, 2, 3), "run"),
        ((0, 2, 3), "three"), ((0, 1, 2), "three"), ((0, 3), "dotted"),
    ),
}


def _cell_weight(kind: str, d: float) -> float:
    return {
        "rest": max(0.02, 0.35 - 0.3 * d),
        "one": 0.45 - 0.25 * d,
        "pair": 0.2 + 0.3 * d,
        "off": 0.08,
        "triplet": 0.15 * d,
        "run": 0.35 * d * d,
        "three": 0.15 * d,
        "dotted": 0.1,
    }[kind]


def _sample_cell(grid: GrooveGrid, density: float, rng: random.Random) -> Tuple[int, ...]:
    cells = _CELLS.get(grid.subdivisions, _CELLS[2])
    options = [
        (cell, _cell_weight(kind, density)) for cell, kind in cells
        if all(slot < grid.subdivisions and grid.onset_mask[slot] for slot in cell)
    ]
    return tuple(_weighted_choice(rng, options))  # type: ignore[arg-type]


def _allowed_pcs(beat: _Beat) -> Tuple[int, ...]:
    """Chord/key-conditioned allowed set: Core u Ten u (chord scale n key scale)."""
    return tuple(sorted(set(beat.core) | set(beat.tensions) | (set(beat.chord_scale) & set(beat.key_scale))))


def _sample_fill_pitch(
    *,
    prev: int,
    prev_was_nct: bool,
    goal: Optional[int],
    target: float,
    last_interval: int,
    beat: _Beat,
    register: Tuple[int, int],
    edo: int,
    max_leap: int,
    last_before_head: bool,
    rng: random.Random,
) -> Tuple[int, bool]:
    """One step of the constrained Markov fill sampler. Returns (pitch, is non-chord tone)."""
    chord_pcs = set(beat.core) | set(beat.tensions)
    semitone = max(1, _steps(1, edo))
    if last_before_head and goal is not None and not prev_was_nct and rng.random() < 0.35:
        approach = goal - semitone if prev < goal else goal + semitone  # approach set
        if register[0] <= approach <= register[1]:
            return approach, True
    heights = [h for value in _allowed_pcs(beat) for h in _heights_for_pc(value, register, edo)]
    candidates = [h for h in heights if 0 < abs(h - prev) <= max_leap]
    if prev_was_nct:  # resolution constraint: a non-chord tone resolves by step
        stepwise = [h for h in candidates if abs(h - prev) <= _steps(2, edo) and h % edo in chord_pcs]
        candidates = stepwise or [h for h in candidates if abs(h - prev) <= _steps(2, edo)] or candidates
    if not candidates:
        return prev, prev % edo not in chord_pcs
    if abs(_semis(last_interval, edo)) > 4:
        direction = -1 if last_interval > 0 else 1  # (addition) gap-fill after a leap
    elif goal is not None and goal != prev:
        direction = 1 if goal > prev else -1
    else:
        direction = 1 if target > prev else -1
    weighted = [
        (
            h,
            math.exp(-_semis(abs(h - prev), edo) / 1.2)
            * (1.8 if (h - prev) * direction > 0 else 0.6)
            * (1.2 if h % edo in chord_pcs else 1.0),
        )
        for h in candidates
    ]
    pitch = int(_weighted_choice(rng, weighted))  # type: ignore[call-overload]
    return pitch, pitch % edo not in chord_pcs


def _lead_events(
    ctx: DecodeContext, cfg: DecodeConfig, edo: int, ticks_per_beat: int, rng: random.Random
) -> List[NoteEvent]:
    density = cfg.lead_density
    events: List[NoteEvent] = []
    if density <= 0.0:
        return events
    beats = ctx.beats
    register = register_to_steps(cfg.lead_register, edo)
    span = register[1] - register[0]
    max_leap = cfg.max_lead_leap_steps  # EDO steps
    motifs: Dict[Tuple[int, int], List[Tuple[int, ...]]] = {}
    prev: Optional[int] = None
    prev_head: Optional[int] = None  # last head pitch, for the motion type rho
    prev_was_nct = False
    last_interval = 0

    sections = set(ctx.section_starts)
    for start, end in ctx.phrases:
        length = end - start
        if start in sections:
            motifs = {}  # (addition) new section -> new motif
        # (addition) breath: leave the end of longer phrases silent
        play_end = end if length < 4 else start + max(1, int(round(length * rng.uniform(0.7, 0.88))))
        peak_at = rng.uniform(0.55, 0.75)
        low = register[0] + 0.3 * span
        high = register[0] + rng.uniform(0.62, 0.82) * span

        def contour(time: float) -> float:  # (addition) arch-shaped phrase contour
            progress = (time - start) / max(1.0, float(length))
            tent = 1.0 - abs(progress - peak_at) / max(peak_at, 1.0 - peak_at)
            return low + (high - low) * _clamp(tent, 0.0, 1.0)

        onsets: List[Tuple[float, int, int, bool]] = []  # time, beat index, slot, is head
        for idx in range(start, play_end):
            beat = beats[idx]
            if beat.head == "rest" and idx != start:
                continue
            grid = beat.grid
            q_star = grid.head_slot()
            key = (beat.beats_per_bar, grid.subdivisions)
            if key not in motifs or (idx == start and rng.random() > 0.6):  # (addition) motif memory
                motifs[key] = [_sample_cell(grid, density, rng) for _ in range(beat.beats_per_bar)]
            cell = motifs[key][beat.beat_in_bar % len(motifs[key])]
            if rng.random() < 0.15:  # (addition) motif variation
                cell = _sample_cell(grid, density, rng)
            if idx == start or (idx == play_end - 1 and play_end - start > 1):
                cell = (q_star,)  # phrase starts / ends on a sustained head note
            if cell and q_star not in cell:
                cell = tuple(sorted(set(cell) | {q_star}))  # head note at q* (notes 8.3)
            for slot in cell:
                onsets.append((_onset(beat, slot), idx, slot, slot == q_star))

        for pos, (time, idx, slot, is_head) in enumerate(onsets):
            beat = beats[idx]
            target = contour(time)
            if is_head or prev is None:
                pc_value = _head_pc(beat, edo) if beat.head != "rest" else beat.core[0]
                if is_head and beat.head != "rest":
                    pitch = _place_head(pc_value, beat.head_motion, prev_head, target, register, edo, max_leap)
                    prev_head = pitch
                else:
                    desired = target if prev is None else prev + _clamp(target - prev, -_steps(2, edo), _steps(2, edo))
                    pitch = _nearest_height(pc_value, desired, register, edo)
                    if prev is not None and abs(pitch - prev) > max_leap:
                        pitch = _nearest_height(pc_value, prev, register, edo)
                is_nct = pitch % edo not in (set(beat.core) | set(beat.tensions))
            else:
                nxt_head = next((onsets[j] for j in range(pos + 1, len(onsets)) if onsets[j][3]), None)
                goal = (
                    _nearest_height(_head_pc(beats[nxt_head[1]], edo), prev, register, edo)
                    if nxt_head is not None else None
                )
                pitch, is_nct = _sample_fill_pitch(
                    prev=prev, prev_was_nct=prev_was_nct, goal=goal, target=target,
                    last_interval=last_interval, beat=beat, register=register, edo=edo,
                    max_leap=max_leap, last_before_head=pos + 1 < len(onsets) and onsets[pos + 1][3], rng=rng,
                )
            last_interval = 0 if prev is None else pitch - prev
            prev, prev_was_nct = pitch, is_nct

            final = pos == len(onsets) - 1
            nxt_time = onsets[pos + 1][0] if not final else min(float(end), time + 2.5)
            duration = max(0.12, (nxt_time - time) * (0.95 if final else 0.88) * _articulation(beat.tension))
            if not final:
                duration = min(duration, 1.5)
            height = (pitch - register[0]) / max(1, span)
            accent = 0.8 + 0.15 * beat.grid.accents[slot] + (0.1 if is_head else 0.0) + 0.12 * height
            _note(events, start=time + _microtiming(cfg, beat.tension), duration=duration, pitch=pitch,
                  velocity=_velocity(cfg, beat.energy, accent), expression=_expression(cfg, beat.tension),
                  track="lead", ticks_per_beat=ticks_per_beat)
    return events


# ---------------------------------------------------------------------------
# Public track generators: gen_<track>(path, window, rng) -> (events, rng)
# ---------------------------------------------------------------------------


def _prepare(
    path: Sequence[BeatState],
    window: DecodeWindow,
    vocabularies: Vocabularies,
    cfg: DecodeConfig,
    edo: int,
    section_starts: Optional[Sequence[int]] = None,
) -> DecodeContext:
    states = tuple(path)
    if not states:
        raise ValueError("path must not be empty.")
    if window.end > len(states):
        raise ValueError("window must lie within the path.")
    return build_decode_context(states, vocabularies, cfg, edo, section_starts)


_RETURN_KEY_TAG = 0x7E4D  # tag for keys returned by the track generators


def _finish(events: Sequence[NoteEvent], window: DecodeWindow, ticks_per_beat: int, rng: RNGKey) -> TrackResult:
    kept = tuple(event for event in events if window.contains_tick(event.ton, ticks_per_beat))
    # ``next_key()`` would land on the sibling stream that ``RNGKey.split`` hands the
    # next track, so a caller reusing the returned key would replay that track's
    # randomness.  A tagged spawn derives a stream outside the split sequence.
    return kept, rng.spawn(_RETURN_KEY_TAG)


def gen_drums(
    path: Sequence[BeatState],
    window: DecodeWindow,
    rng: RNGKey,
    *,
    decode_config: DecodeConfig,
    vocabularies: Vocabularies,
    edo: int = 12,
    ticks_per_beat: int = 480,
    section_starts: Optional[Sequence[int]] = None,
) -> TrackResult:
    """Drum events for ``window``; percussion pitches are ``DrumVoice`` values."""
    ctx = _prepare(path, window, vocabularies, decode_config, edo, section_starts)
    return _finish(_drum_events(ctx, decode_config, ticks_per_beat, rng.generator()), window, ticks_per_beat, rng)


def gen_bass(
    path: Sequence[BeatState],
    window: DecodeWindow,
    rng: RNGKey,
    *,
    decode_config: DecodeConfig,
    vocabularies: Vocabularies,
    edo: int = 12,
    ticks_per_beat: int = 480,
    section_starts: Optional[Sequence[int]] = None,
) -> TrackResult:
    ctx = _prepare(path, window, vocabularies, decode_config, edo, section_starts)
    return _finish(_bass_events(ctx, decode_config, edo, ticks_per_beat, rng.generator()), window, ticks_per_beat, rng)


def gen_comping(
    path: Sequence[BeatState],
    window: DecodeWindow,
    rng: RNGKey,
    *,
    decode_config: DecodeConfig,
    vocabularies: Vocabularies,
    edo: int = 12,
    ticks_per_beat: int = 480,
    section_starts: Optional[Sequence[int]] = None,
) -> TrackResult:
    ctx = _prepare(path, window, vocabularies, decode_config, edo, section_starts)
    events = _comping_events(ctx, decode_config, edo, ticks_per_beat, rng.generator())
    return _finish(events, window, ticks_per_beat, rng)


def gen_lead(
    path: Sequence[BeatState],
    window: DecodeWindow,
    rng: RNGKey,
    *,
    decode_config: DecodeConfig,
    vocabularies: Vocabularies,
    edo: int = 12,
    ticks_per_beat: int = 480,
    section_starts: Optional[Sequence[int]] = None,
) -> TrackResult:
    ctx = _prepare(path, window, vocabularies, decode_config, edo, section_starts)
    return _finish(_lead_events(ctx, decode_config, edo, ticks_per_beat, rng.generator()), window, ticks_per_beat, rng)
