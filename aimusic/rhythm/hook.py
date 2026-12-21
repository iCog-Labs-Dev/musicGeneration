"""Adapter that lets the arranger's bridges query a trained rhythm prior.

The hook only adds a log-weight to edges the planner already built. It never
adds, removes or reorders candidates, so authored charts, meter maps and
anchor constraints are untouched.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

from aimusic.rhythm.bundle import RhythmBundle, load_rhythm_bundle
from aimusic.rhythm.features import BarFeatures, BarRhythm, compute_features, default_grouping
from aimusic.rhythm.genre import arranger_patterns, genre_config
from aimusic.rhythm.model import START, PrevBar, RhythmPriorModel, RhythmScore

# Arranger arrangement name to the genre whose prior it may use.
ARRANGEMENT_GENRES: Mapping[str, str] = {
    "progressive-rock": "progressive_rock", "fusion-prog": "fusion_jazz",
}


@dataclass(frozen=True)
class RhythmHook:
    model: RhythmPriorModel
    genre: str
    weight: float = 1.0
    context_levels: Optional[int] = None
    source: str = ""

    @classmethod
    def from_bundle(cls, bundle: RhythmBundle | str | Path, weight: float = 1.0,
                    context_levels: Optional[int] = None) -> "RhythmHook":
        loaded = bundle if isinstance(bundle, RhythmBundle) else load_rhythm_bundle(bundle)
        return cls(loaded.model, loaded.genre, weight, context_levels, str(loaded.path))

    def require_genre(self, arrangement: str) -> None:
        expected = ARRANGEMENT_GENRES.get(arrangement)
        if expected is not None and expected != self.genre:
            raise ValueError(f"A {self.genre} rhythm prior cannot steer the {arrangement} arrangement.")

    # -- bar scoring -----------------------------------------------------------------

    def features(
        self, meter: str, grouping: Sequence[int], *, kick: Sequence[int], bass: Sequence[int],
        snare: Sequence[int], hats: Sequence[int], guitar: Sequence[int] = (),
        comping: Sequence[int] = (), velocities: Optional[Mapping[str, Mapping[int, int]]] = None,
    ) -> BarFeatures:
        slots = {"kick": kick, "bass": bass, "snare": snare, "hats": hats,
                 "guitar": guitar, "comping": comping}
        rhythm = BarRhythm.from_slots(meter, {k: v for k, v in slots.items() if v},
                                      grouping=grouping or default_grouping(
                                          *(int(p) for p in meter.split("/"))),
                                      velocities=velocities)
        width = rhythm.width
        return compute_features(rhythm, self._patterns(meter, width),
                                max_pattern_distance=float(
                                    self.model.spec.get("max_pattern_distance", 0.55)))

    def _patterns(self, meter: str, width: int) -> Any:
        return arranger_patterns(genre_config(self.genre))(meter, width)

    def raw_score(self, features: BarFeatures, previous: Optional[BarFeatures]) -> RhythmScore:
        """Unweighted log-probability of a bar given the previous bar."""
        return self.model.score(features, None if previous is None else PrevBar.from_features(previous),
                                context_levels=self.context_levels)

    def score(self, features: BarFeatures, previous: Optional[BarFeatures]) -> RhythmScore:
        """Weighted log-probability, the amount added to a bridge edge."""
        raw = self.raw_score(features, previous)
        return RhythmScore(self.weight * raw.total, tuple(
            (name, self.weight * value, depth) for name, value, depth in raw.parts))

    def groove_weight(self, meter: str, previous: Optional[str], groove: str) -> float:
        return self.weight * self.model.groove_logp(
            meter, previous or START, groove, context_levels=self.context_levels)

    def describe(self) -> Dict[str, Any]:
        return {"genre": self.genre, "weight": self.weight, "bundle": self.source,
                "context_levels": self.context_levels,
                "feature_version": self.model.spec.get("feature_version")}


def feature_summary(features: BarFeatures) -> Tuple[Tuple[str, Any], ...]:
    return (("groove", features.groove), ("head_levels", features.head_levels),
            ("lock_bin", features.lock_bin), ("shared_bin", features.shared_bin),
            ("anticipation_bin", features.anticipation_bin),
            ("grouping", features.grouping), ("performed_grouping", features.performed_grouping))
