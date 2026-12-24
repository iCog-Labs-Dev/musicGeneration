"""Turn a parsed MIDI event grid into per-bar rhythm annotations.

Every bar of the file stays in the sequence, including silent ones, so a
training transition never joins two bars that were not neighbours. Bars cut
short by a mid-bar meter change are marked incomplete and are left out of
training by the corpus code.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping, Optional, Sequence, Tuple

from aimusic.rhythm.features import (
    ACCENT_ROLES,
    DEFAULT_PATTERN_DISTANCE,
    TIMEKEEPING_ROLES,
    BarFeatures,
    BarRhythm,
    PatternLike,
    RoleOnset,
    compute_features,
    default_grouping,
    validate_grouping,
)
from aimusic.rhythm.midi_events import BarWindow, MidiEventGrid

PatternSource = Callable[[str, int], Optional[Mapping[str, PatternLike]]]

_SCORED_ROLES = frozenset(ACCENT_ROLES) | frozenset(TIMEKEEPING_ROLES)


@dataclass(frozen=True)
class RhythmBar:
    bar_index: int
    meter: str
    complete: bool
    features: BarFeatures
    unknown_events: int


def bar_rhythm_from_window(
    bar: BarWindow, slot_ticks: float, grouping: Optional[Sequence[int]] = None,
) -> BarRhythm:
    numerator, denominator = (int(part) for part in bar.meter.split("/"))
    grouping = default_grouping(numerator, denominator) if grouping is None else grouping
    per_role: dict = {}
    for event in bar.events:
        if event.role in _SCORED_ROLES:
            per_role.setdefault(event.role, []).append(
                RoleOnset(event.slot, event.velocity, event.timing_offset_ticks))
    rows = tuple((role, tuple(sorted(items, key=lambda item: item.slot)))
                 for role, items in sorted(per_role.items()))
    return BarRhythm(bar.meter, bar.width_slots, bar.stride,
                     validate_grouping(grouping, numerator), rows, slot_ticks)


def annotate_rhythm(
    grid: MidiEventGrid, *,
    groupings: Optional[Mapping[str, Sequence[int]]] = None,
    grouping_by_bar: Optional[Mapping[int, Sequence[int]]] = None,
    patterns_for: Optional[PatternSource] = None,
    max_pattern_distance: float = DEFAULT_PATTERN_DISTANCE,
) -> Tuple[RhythmBar, ...]:
    """Annotate every bar.

    ``groupings`` maps a meter to its written grouping, for example
    ``{"7/8": (3, 2, 2)}``. ``grouping_by_bar`` overrides one bar, so a file can
    alternate 2+2+3 and 3+2+2. Without either, each meter uses its default.
    """
    groupings = groupings or {}
    grouping_by_bar = grouping_by_bar or {}
    rows = []
    for bar in grid.bars:
        grouping = grouping_by_bar.get(bar.bar_index, groupings.get(bar.meter))
        rhythm = bar_rhythm_from_window(bar, grid.slot_ticks, grouping)
        patterns = patterns_for(bar.meter, bar.width_slots) if patterns_for else None
        features = compute_features(rhythm, patterns, max_pattern_distance=max_pattern_distance)
        unknown = sum(1 for event in bar.events if event.role == "unknown")
        rows.append(RhythmBar(bar.bar_index, bar.meter, bar.complete, features, unknown))
    return tuple(rows)
