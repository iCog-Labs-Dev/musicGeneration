"""Spec-level decoding structures shared by every track generator.

* ``GrooveGrid`` / ``groove_grid``: notes 8.1. Each groove token indexes a per-beat
  subdivision count Q_t, an onset mask M in {0,1}^Q and an accent curve A in [0,1]^Q.
* ``beat_tension`` / ``tension_curve``: notes 8.4. Per-beat tension scalar tau(t)
  derived from harmonic distance and role (chord distance, cadence indicator).
* ``DecodeWindow``: SDS 11.2. The beat range a track generator is asked to realize.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, Optional, Sequence, Tuple

from aimusic.core.core_types import BeatState
from aimusic.core.vocab import GrooveToken, Vocabularies
from aimusic.theory.tonal import basic_space_distance


@dataclass(frozen=True)
class DecodeWindow:
    """Half-open beat range ``[start, end)`` of a path to decode."""

    start: int
    end: int

    def __post_init__(self) -> None:
        if not isinstance(self.start, int) or not isinstance(self.end, int):
            raise TypeError("DecodeWindow bounds must be ints.")
        if self.start < 0 or self.end <= self.start:
            raise ValueError("DecodeWindow requires 0 <= start < end.")

    def contains_tick(self, tick: int, ticks_per_beat: int) -> bool:
        return self.start * ticks_per_beat <= tick < self.end * ticks_per_beat


@dataclass(frozen=True)
class GrooveGrid:
    """Sub-beat grid indexed by a groove token (spec notes 8.1)."""

    subdivisions: int
    positions: Tuple[float, ...]
    onset_mask: Tuple[int, ...]
    accents: Tuple[float, ...]

    def __post_init__(self) -> None:
        q = self.subdivisions
        if q < 1:
            raise ValueError("subdivisions must be >= 1.")
        if not (len(self.positions) == len(self.onset_mask) == len(self.accents) == q):
            raise ValueError("positions, onset_mask and accents must all have length Q.")
        if any(m not in (0, 1) for m in self.onset_mask):
            raise ValueError("onset_mask must be binary.")
        if any(not 0.0 <= a <= 1.0 for a in self.accents):
            raise ValueError("accents must lie in [0, 1].")
        if any(not 0.0 <= p < 1.0 for p in self.positions) or list(self.positions) != sorted(self.positions):
            raise ValueError("positions must be increasing fractions of the beat in [0, 1).")

    @property
    def active_slots(self) -> Tuple[int, ...]:
        return tuple(q for q in range(self.subdivisions) if self.onset_mask[q])

    def head_slot(self) -> int:
        """Preferred subdivision q* for a melodic head: highest accent, earliest on ties."""
        return max(self.active_slots, key=lambda q: (self.accents[q], -q))


_SWING_SLOT = -1.0  # placeholder replaced by the configured swing ratio

# (family, Q) -> (positions, onset mask, accent curve)
_GRID_TEMPLATES: Dict[Tuple[str, int], Tuple[Tuple[float, ...], Tuple[int, ...], Tuple[float, ...]]] = {
    ("straight", 2): ((0.0, 0.5), (1, 1), (1.0, 0.55)),
    ("straight", 4): ((0.0, 0.25, 0.5, 0.75), (1, 1, 1, 1), (1.0, 0.3, 0.6, 0.35)),
    ("syncopated", 2): ((0.0, 0.5), (1, 1), (0.85, 0.8)),
    ("syncopated", 4): ((0.0, 0.25, 0.5, 0.75), (1, 1, 1, 1), (0.9, 0.35, 0.55, 0.8)),
    ("swing", 3): ((0.0, 1.0 / 3.0, _SWING_SLOT), (1, 1, 1), (1.0, 0.2, 0.65)),
}


def grid_template(family: str, subdivisions: int, swing_ratio: float = 0.64) -> GrooveGrid:
    """Grid for a groove family at a given subdivision count (falls back to straight)."""
    if family == "swing":
        key = ("swing", 3)
    else:
        q = 4 if subdivisions >= 4 else 2
        key = (family if (family, q) in _GRID_TEMPLATES else "straight", q)
    positions, mask, accents = _GRID_TEMPLATES[key]
    resolved = tuple(swing_ratio if p == _SWING_SLOT else p for p in positions)
    return GrooveGrid(subdivisions=len(resolved), positions=resolved, onset_mask=mask, accents=accents)


def groove_grid(groove: GrooveToken, swing_ratio: float = 0.64) -> GrooveGrid:
    """Grid indexed by a groove token: 16ths tokens -> Q=4, 8ths -> Q=2, swing -> swung triplet grid."""
    return grid_template(groove.family, 4 if groove.subdivision >= 16 else 2, swing_ratio)


# ---------------------------------------------------------------------------
# Tension (spec notes 8.4)
# ---------------------------------------------------------------------------

# Role contribution: prolongational role / cadence indicator.
ROLE_TENSION: Dict[str, float] = {"hold": 0.0, "prep": 0.12, "change": 0.18, "cad": 0.25}


@lru_cache(maxsize=8192)
def _distance(a_root: int, a_quality: str, b_root: int, b_quality: str, edo: int) -> float:
    return basic_space_distance(a_root, a_quality, b_root, b_quality, edo)


def _normalize(distance: float) -> float:
    """Map a TPS distance (0 .. ~20, EDO-dependent) into [0, 1)."""
    return distance / (distance + 6.0)


def beat_tension(
    prev_state: Optional[BeatState],
    state: BeatState,
    vocabularies: Vocabularies,
    edo: int,
) -> float:
    """Tension tau(t) in [0, 1] from harmonic distance and role.

    tau = 0.1 + 0.45 * d(chord, tonic) + 0.25 * d(prev chord, chord) + role term,
    with TPS basic-space distances normalized to [0, 1).  The tonic reference is
    the nearer of the key's major/minor tonic triads, so it is mode-agnostic.
    """
    chord = vocabularies.chords.token_for_id(state.chord_id)
    key_root = vocabularies.keys.token_for_id(state.key_id).root_pc
    d_key = min(_distance(key_root, q, chord.root_pc, chord.quality, edo) for q in ("maj", "min"))
    d_prev = 0.0
    if prev_state is not None and prev_state.chord_id != state.chord_id:
        prev_chord = vocabularies.chords.token_for_id(prev_state.chord_id)
        d_prev = _distance(prev_chord.root_pc, prev_chord.quality, chord.root_pc, chord.quality, edo)
    role = vocabularies.roles.token_for_id(state.role_id).label
    value = 0.1 + 0.45 * _normalize(d_key) + 0.25 * _normalize(d_prev) + ROLE_TENSION.get(role, 0.0)
    return max(0.0, min(1.0, value))


def tension_curve(states: Sequence[BeatState], vocabularies: Vocabularies, edo: int) -> Tuple[float, ...]:
    """Per-beat tension scalars for a whole path."""
    return tuple(
        beat_tension(states[idx - 1] if idx > 0 else None, state, vocabularies, edo)
        for idx, state in enumerate(states)
    )
