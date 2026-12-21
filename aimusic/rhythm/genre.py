"""Genre configuration for the two rhythm priors, and training-data coverage checks."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Callable, Dict, Mapping, Optional, Sequence, Tuple

from aimusic.rhythm.annotate import RhythmBar
from aimusic.rhythm.features import SILENT, PatternLike
from aimusic.rhythm.roles import RoleConfig

FEATURE_VERSION = "rhythm-features-v1"


class CoverageError(ValueError):
    """Training data does not cover what the genre prior requires."""


@dataclass(frozen=True)
class GenrePriorConfig:
    genre: str
    allowed_meters: Tuple[str, ...]
    # Each entry lists acceptable roles, so ("hats", "ride") means either one.
    required_roles: Tuple[Tuple[str, ...], ...]
    progressive: bool
    min_bars_per_meter: int = 8
    min_role_coverage: float = 0.15
    require_meter_transitions: bool = False
    max_pattern_distance: float = 0.55
    split_fractions: Tuple[float, float, float] = (0.7, 0.15, 0.15)
    split_seed: int = 0

    def role_config(self) -> RoleConfig:
        return RoleConfig.for_genre(self.genre)


FUSION_JAZZ = GenrePriorConfig(
    genre="fusion_jazz",
    allowed_meters=("4/4", "5/4"),
    required_roles=(("kick",), ("snare",), ("hats", "ride"), ("bass",), ("comping",)),
    progressive=False,
)

PROGRESSIVE_ROCK = GenrePriorConfig(
    genre="progressive_rock",
    allowed_meters=("7/8", "5/4", "4/4"),
    required_roles=(("kick",), ("snare",), ("hats", "ride"), ("bass",), ("guitar",)),
    progressive=True,
    require_meter_transitions=True,
)

GENRES: Mapping[str, GenrePriorConfig] = {
    FUSION_JAZZ.genre: FUSION_JAZZ, PROGRESSIVE_ROCK.genre: PROGRESSIVE_ROCK,
}


def genre_config(name: str) -> GenrePriorConfig:
    try:
        return GENRES[name]
    except KeyError:
        raise ValueError(f"Unknown genre {name!r}; expected one of {sorted(GENRES)}.") from None


def arranger_patterns(config: GenrePriorConfig) -> Callable[[str, int], Optional[Mapping[str, PatternLike]]]:
    """Playable arranger patterns per bar width, imported lazily to avoid a cycle."""
    def patterns_for(meter: str, width: int) -> Optional[Mapping[str, PatternLike]]:
        from aimusic.planning.groove_form import vocabulary
        try:
            return {p.name: p for p in vocabulary(width, config.progressive)}
        except (KeyError, ValueError):
            return None
    return patterns_for


def coverage_report(
    files: Sequence[Sequence[RhythmBar]], config: GenrePriorConfig,
) -> Dict[str, object]:
    bars_per_meter: Counter = Counter()
    role_bars: Counter = Counter()
    grooves: Counter = Counter()
    groupings: Counter = Counter()
    transitions: Counter = Counter()
    scored = 0
    for sequence in files:
        previous: Optional[RhythmBar] = None
        for bar in sequence:
            if not bar.complete:
                previous = None
                continue
            bars_per_meter[bar.meter] += 1
            if previous is not None and previous.meter != bar.meter:
                transitions[f"{previous.meter}->{bar.meter}"] += 1
            previous = bar
            features = bar.features
            if features.silent:
                continue
            scored += 1
            grooves[f"{bar.meter}:{features.groove}"] += 1
            groupings[f"{bar.meter}:{'+'.join(map(str, features.grouping))}"] += 1
            for role, count in features.onset_counts:
                if count:
                    role_bars[role] += 1
    return {
        "bars_per_meter": dict(bars_per_meter),
        "scored_bars": scored,
        "role_bar_share": {role: n / scored for role, n in sorted(role_bars.items())} if scored else {},
        "groove_counts": dict(grooves),
        "grouping_counts": dict(groupings),
        "meter_transitions": dict(transitions),
    }


def validate_coverage(report: Mapping[str, object], config: GenrePriorConfig) -> None:
    problems = []
    per_meter = report["bars_per_meter"]
    assert isinstance(per_meter, dict)
    for meter in config.allowed_meters:
        have = per_meter.get(meter, 0)
        if have < config.min_bars_per_meter:
            problems.append(f"{meter}: {have} bars, need at least {config.min_bars_per_meter}")
    share = report["role_bar_share"]
    assert isinstance(share, dict)
    for options in config.required_roles:
        best = max((share.get(role, 0.0) for role in options), default=0.0)
        if best < config.min_role_coverage:
            problems.append(f"role {'/'.join(options)}: present in {best:.0%} of bars, "
                            f"need {config.min_role_coverage:.0%}")
    if config.require_meter_transitions and not report["meter_transitions"]:
        problems.append("no meter changes found; this genre requires meter transitions")
    if problems:
        raise CoverageError("Training data coverage is too thin for "
                            f"{config.genre}:\n  - " + "\n  - ".join(problems))


def silent_share(files: Sequence[Sequence[RhythmBar]]) -> float:
    total = sum(1 for sequence in files for bar in sequence if bar.complete)
    silent = sum(1 for sequence in files for bar in sequence if bar.complete and bar.features.groove == SILENT)
    return silent / total if total else 0.0
