"""Bar-level rhythm features shared by training and by candidate scoring.

The MIDI annotator builds a ``BarRhythm`` from real notes; the arranger builds
one from a candidate bass/kit figure. Both call ``compute_features``, so the
model is trained and queried on exactly the same definitions.

Written meter and performed accent are kept apart:

* ``grouping`` is how the bar is written, for example 5/4 as 3+2.
* ``accent_slots`` and ``head_levels`` are what the players actually accent.
* ``performed_grouping`` is the grouping those accents imply, and
  ``grouping_match`` says whether it agrees with the written one.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from statistics import median
from typing import Dict, Iterable, Mapping, Optional, Protocol, Sequence, Tuple

ACCENT_ROLES: Tuple[str, ...] = ("kick", "snare", "bass", "guitar", "comping", "cymbal")
TIMEKEEPING_ROLES: Tuple[str, ...] = ("hats", "ride")
ACCOMPANIMENT_ROLES: Tuple[str, ...] = ("guitar", "comping")
ANTICIPATING_ROLES: Tuple[str, ...] = ("kick", "bass", "comping", "guitar")

DEFAULT_ONSET_VELOCITY = 80
ACCENT_VELOCITY_MARGIN = 12
DEFAULT_PATTERN_DISTANCE = 0.55
SILENT = "silent"
UNCLASSIFIED = "unclassified"
OTHER = "other"

_DEFAULT_GROUPINGS: Mapping[Tuple[int, int], Tuple[int, ...]] = {
    (4, 4): (2, 2), (3, 4): (3,), (5, 4): (3, 2), (7, 4): (4, 3),
    (7, 8): (2, 2, 3), (6, 8): (3, 3),
}


def default_grouping(numerator: int, denominator: int) -> Tuple[int, ...]:
    return _DEFAULT_GROUPINGS.get((numerator, denominator), (numerator,))


def validate_grouping(grouping: Sequence[int], numerator: int) -> Tuple[int, ...]:
    result = tuple(int(part) for part in grouping)
    if not result or any(part <= 0 for part in result) or sum(result) != numerator:
        raise ValueError(f"Grouping {result} must be positive parts summing to {numerator}.")
    return result


def group_heads(grouping: Sequence[int], stride: int) -> Tuple[int, ...]:
    heads, position = [], 0
    for part in grouping:
        heads.append(position * stride)
        position += part
    return tuple(heads)


@dataclass(frozen=True)
class RoleOnset:
    slot: int
    velocity: int = DEFAULT_ONSET_VELOCITY
    offset_ticks: int = 0


@dataclass(frozen=True)
class BarRhythm:
    """Onsets per role inside one bar on the sixteenth-slot grid."""

    meter: str
    width: int
    stride: int
    grouping: Tuple[int, ...]
    roles: Tuple[Tuple[str, Tuple[RoleOnset, ...]], ...] = ()
    slot_ticks: float = 120.0

    def __post_init__(self) -> None:
        numerator = int(self.meter.split("/")[0])
        object.__setattr__(self, "grouping", validate_grouping(self.grouping, numerator))
        if numerator * self.stride != self.width:
            raise ValueError("Bar width must equal numerator times stride.")

    def onsets(self, role: str) -> Tuple[RoleOnset, ...]:
        for name, items in self.roles:
            if name == role:
                return items
        return ()

    def slots(self, role: str) -> frozenset:
        return frozenset(item.slot for item in self.onsets(role))

    @property
    def heads(self) -> Tuple[int, ...]:
        return group_heads(self.grouping, self.stride)

    @classmethod
    def from_slots(
        cls, meter: str, role_slots: Mapping[str, Iterable[int]], *,
        grouping: Optional[Sequence[int]] = None,
        velocities: Optional[Mapping[str, Mapping[int, int]]] = None,
    ) -> "BarRhythm":
        numerator, denominator = (int(part) for part in meter.split("/"))
        stride = 16 // denominator
        grouping = default_grouping(numerator, denominator) if grouping is None else grouping
        velocities = velocities or {}
        rows = []
        for role in sorted(role_slots):
            per_slot = velocities.get(role, {})
            rows.append((role, tuple(
                RoleOnset(slot, per_slot.get(slot, DEFAULT_ONSET_VELOCITY))
                for slot in sorted(set(role_slots[role])))))
        return cls(meter, numerator * stride, stride, tuple(grouping), tuple(rows))


@dataclass(frozen=True)
class BarFeatures:
    meter: str
    grouping: Tuple[int, ...]
    performed_grouping: Optional[Tuple[int, ...]]
    grouping_match: int            # 0 unclear, 1 agrees with written, 2 differs
    head_levels: Tuple[int, ...]   # per group head: 0 silent, 1 single attack, 2 accent
    accent_slots: Tuple[int, ...]
    displaced_bin: int             # accents off the group heads: 0, 1, 2+
    groove: str                    # nearest arranger pattern, "other", "silent" or "unclassified"
    lock_bin: int                  # bass/kick overlap: 0 none, 1..4 rising
    shared_bin: int                # bass and kick hit the same slot: 0..3+
    accompaniment_shared_bin: int  # kick/bass sharing slots with guitar or keys: 0..3+
    anticipation_bin: int          # attacks just before a group head or bar line: 0, 1, 2+
    offbeat_comping_bin: int       # 0 none, 1 on-beat, 2 mixed, 3 mostly offbeat
    riff_present: bool
    riff_lock_bin: int             # 0 no riff, 1..3 share of kick/bass attacks on riff attacks
    gap_response: int              # 0 no riff, 1 riff without response, 2 bass/kick answer a gap
    pocket_bin: int                # snare timing: 0 early, 1 on the grid, 2 late, 3 no snare
    silent: bool
    onset_counts: Tuple[Tuple[str, int], ...]


class PatternLike(Protocol):
    """Read-only view of an arranger pattern (``planning.groove_form.Pattern``)."""

    @property
    def kick(self) -> Tuple[int, ...]: ...

    @property
    def bass(self) -> Tuple[int, ...]: ...

    @property
    def snare(self) -> Tuple[int, ...]: ...

    @property
    def hats(self) -> Tuple[int, ...]: ...


def _part(a: Iterable[int], b: Iterable[int]) -> float:
    left, right = set(a), set(b)
    return len(left ^ right) / max(1, len(left | right))


def groove_distance(a: PatternLike, b: PatternLike) -> float:
    """Weighted Jaccard distance on the four instrument grids (same weights as
    ``planning.groove_form.distance``; a test keeps the two in step)."""
    return (.3 * _part(a.kick, b.kick) + .25 * _part(a.bass, b.bass)
            + .25 * _part(a.snare, b.snare) + .2 * _part(a.hats, b.hats))


@dataclass(frozen=True)
class _Observed:
    kick: Tuple[int, ...]
    bass: Tuple[int, ...]
    snare: Tuple[int, ...]
    hats: Tuple[int, ...]


def _bin_jaccard(a: frozenset, b: frozenset) -> int:
    if not a or not b:
        return 0
    value = len(a & b) / len(a | b)
    return 1 if value < .25 else 2 if value < .5 else 3 if value < .75 else 4


def _accent_levels(rhythm: BarRhythm, margin: int) -> Dict[int, int]:
    at_slot: Dict[int, list] = defaultdict(list)
    for role in ACCENT_ROLES:
        for item in rhythm.onsets(role):
            at_slot[item.slot].append((role, item.velocity))
    velocities = [velocity for items in at_slot.values() for _, velocity in items]
    mean = sum(velocities) / len(velocities) if velocities else 0.0
    levels: Dict[int, int] = {}
    for slot, items in at_slot.items():
        roles = {role for role, _ in items}
        peak = max(velocity for _, velocity in items)
        levels[slot] = 2 if len(roles) >= 2 or peak >= mean + margin else 1
    return levels


def _performed_grouping(accents: Sequence[int], rhythm: BarRhythm) -> Optional[Tuple[int, ...]]:
    numerator = rhythm.width // rhythm.stride
    pulses = sorted({slot // rhythm.stride for slot in accents if slot % rhythm.stride == 0})
    if not pulses or pulses[0] != 0:
        return None
    parts = [b - a for a, b in zip(pulses, pulses[1:])] + [numerator - pulses[-1]]
    if len(parts) < 2 or any(part not in (2, 3, 4) for part in parts):
        return None
    return tuple(parts)


def _anticipations(rhythm: BarRhythm) -> int:
    targets = list(rhythm.heads) + [rhythm.width]
    early = (1, 2) if rhythm.stride >= 4 else (1,)
    total = 0
    for role in ANTICIPATING_ROLES:
        slots = rhythm.slots(role)
        for target in targets:
            if target in slots:
                continue
            if any(target - step in slots for step in early):
                total += 1
    return min(total, 2)


def _offbeat_comping(rhythm: BarRhythm) -> int:
    slots = rhythm.slots("comping")
    if not slots:
        return 0
    offbeat = sum(1 for slot in slots if slot % rhythm.stride == rhythm.stride // 2)
    share = offbeat / len(slots)
    return 1 if share == 0 else 3 if share >= .5 else 2


def _riff_gap_response(rhythm: BarRhythm, riff: frozenset) -> int:
    answers = rhythm.slots("bass") | rhythm.slots("kick")
    bounds = [-1] + sorted(riff) + [rhythm.width]
    for left, right in zip(bounds, bounds[1:]):
        if right - left - 1 >= rhythm.stride and any(left < slot < right for slot in answers):
            return 2
    return 1


def _pocket(rhythm: BarRhythm) -> int:
    offsets = [item.offset_ticks / rhythm.slot_ticks for item in rhythm.onsets("snare")]
    if not offsets:
        return 3
    value = median(offsets)
    return 0 if value < -.08 else 2 if value > .08 else 1


def _classify_groove(
    rhythm: BarRhythm, patterns: Optional[Mapping[str, PatternLike]], max_distance: float,
) -> str:
    if patterns is None:
        return UNCLASSIFIED
    heads = set(rhythm.heads)
    observed = _Observed(
        kick=tuple(sorted(rhythm.slots("kick") - heads)),
        bass=tuple(sorted(rhythm.slots("bass") - heads)),
        snare=tuple(sorted(rhythm.slots("snare"))),
        hats=tuple(sorted(rhythm.slots("hats") | rhythm.slots("ride"))),
    )
    best_name, best = OTHER, max_distance
    for name in sorted(patterns):
        value = groove_distance(observed, patterns[name])
        if value < best or (value == best and best_name == OTHER):
            best_name, best = name, value
    return best_name


def compute_features(
    rhythm: BarRhythm, patterns: Optional[Mapping[str, PatternLike]] = None, *,
    max_pattern_distance: float = DEFAULT_PATTERN_DISTANCE,
    velocity_margin: int = ACCENT_VELOCITY_MARGIN,
) -> BarFeatures:
    counts = tuple((role, len(items)) for role, items in rhythm.roles if items)
    played = {role for role, _ in counts}
    silent = not (played & (set(ACCENT_ROLES) | set(TIMEKEEPING_ROLES)))
    levels = _accent_levels(rhythm, velocity_margin)
    accents = tuple(sorted(slot for slot, level in levels.items() if level == 2))
    heads = rhythm.heads
    head_levels = tuple(levels.get(head, 0) for head in heads)
    displaced = min(2, len([slot for slot in accents if slot not in heads]))
    performed = _performed_grouping(accents, rhythm)
    match = 0 if performed is None else 1 if performed == rhythm.grouping else 2

    kick, bass = rhythm.slots("kick"), rhythm.slots("bass")
    accompaniment = rhythm.slots("guitar") | rhythm.slots("comping")
    riff = rhythm.slots("guitar")
    riff_present = len(riff) >= 2
    rhythm_section = kick | bass
    if not riff_present:
        riff_lock, response = 0, 0
    else:
        share = len(rhythm_section & riff) / len(rhythm_section) if rhythm_section else 0.0
        riff_lock = 1 if share < 1 / 3 else 2 if share < 2 / 3 else 3
        response = _riff_gap_response(rhythm, riff)

    return BarFeatures(
        meter=rhythm.meter, grouping=rhythm.grouping, performed_grouping=performed,
        grouping_match=match, head_levels=head_levels, accent_slots=accents,
        displaced_bin=displaced,
        groove=SILENT if silent else _classify_groove(rhythm, patterns, max_pattern_distance),
        lock_bin=_bin_jaccard(bass, kick), shared_bin=min(3, len(bass & kick)),
        accompaniment_shared_bin=min(3, len(rhythm_section & accompaniment)),
        anticipation_bin=_anticipations(rhythm), offbeat_comping_bin=_offbeat_comping(rhythm),
        riff_present=riff_present, riff_lock_bin=riff_lock, gap_response=response,
        pocket_bin=_pocket(rhythm), silent=silent, onset_counts=counts)
