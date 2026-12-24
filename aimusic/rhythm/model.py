"""Conditional rhythm model: counts, interpolated backoff and scoring.

A bar is scored as a chain of small conditional distributions, so accent and
groove are scored jointly without one huge outcome table:

    accent   | meter, grouping, previous accent / meter change
    groove   | meter, accent, previous groove
    align    | meter, groove, accent         (bass-kick lock, shared hits, anticipation)
    comp     | meter, groove                 (offbeat comping, sharing with kick and bass)
    riff     | meter, groove                 (only when a riff is present)

Each factor has a chain of contexts from most to least specific. The estimate
interpolates down the chain (Witten-Bell): a context with ``n`` observations of
``t`` distinct outcomes passes ``t / (n + t)`` of its mass to the next, more
general, estimate. The chain ends in a uniform distribution over the factor's
outcome space, so unseen events are never impossible.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from aimusic.rhythm.annotate import RhythmBar
from aimusic.rhythm.features import OTHER, SILENT, BarFeatures

FACTORS: Tuple[str, ...] = ("accent", "groove", "align", "comp", "riff", "groove_marginal")
START = "start"

_ALIGN_SPACE = 5 * 4 * 3
_COMP_SPACE = 4 * 4
_RIFF_SPACE = 3 * 2

Context = Tuple[Any, ...]
Table = Dict[Context, Dict[Any, int]]


@dataclass(frozen=True)
class PrevBar:
    """What the model needs to know about the preceding bar."""

    meter: str
    head_levels: Tuple[int, ...]
    displaced_bin: int
    groove: str

    @classmethod
    def from_features(cls, features: BarFeatures) -> "PrevBar":
        return cls(features.meter, features.head_levels, features.displaced_bin, features.groove)


@dataclass(frozen=True)
class RhythmScore:
    total: float
    parts: Tuple[Tuple[str, float, int], ...]  # factor, log-probability, context depth used

    def by_factor(self) -> Dict[str, float]:
        return {name: value for name, value, _ in self.parts}


def _prev_groove(prev: Optional[PrevBar]) -> str:
    return START if prev is None else prev.groove


def _prev_accent(meter: str, prev: Optional[PrevBar]) -> Tuple[Any, ...]:
    if prev is None:
        return (START,)
    if prev.groove == SILENT:
        return (SILENT,)
    if prev.meter != meter:
        return ("from", prev.meter)
    return prev.head_levels + (prev.displaced_bin,)


def _chains(features: BarFeatures, prev: Optional[PrevBar]) -> Dict[str, Tuple[List[Context], Any]]:
    meter, grouping = features.meter, features.grouping
    accent = (features.head_levels, features.displaced_bin)
    previous_groove = _prev_groove(prev)
    chains: Dict[str, Tuple[List[Context], Any]] = {
        "accent": ([(meter, grouping, _prev_accent(meter, prev)), (meter, grouping, previous_groove),
                    (meter, grouping), (meter,), ()], accent),
        "groove": ([(meter, accent, previous_groove), (meter, previous_groove), (meter,), ()],
                   features.groove),
        "align": ([(meter, features.groove, features.head_levels), (meter, features.groove),
                   (meter,), ()],
                  (features.lock_bin, features.shared_bin, features.anticipation_bin)),
        "comp": ([(meter, features.groove), (meter,), ()],
                 (features.offbeat_comping_bin, features.accompaniment_shared_bin)),
        "groove_marginal": ([(meter, previous_groove), (meter,), ()], features.groove),
    }
    if features.riff_present:
        chains["riff"] = ([(meter, features.groove), (meter,), ()],
                          (features.riff_lock_bin, features.gap_response))
    return chains


class RhythmPriorModel:
    def __init__(self, spec: Mapping[str, Any],
                 counts: Optional[Dict[str, List[Table]]] = None) -> None:
        self.spec: Dict[str, Any] = dict(spec)
        self.counts: Dict[str, List[Table]] = counts if counts is not None else {}
        self._totals: Dict[Tuple[str, int, Context], Tuple[int, int]] = {}

    # -- training ------------------------------------------------------------------

    def add(self, features: BarFeatures, prev: Optional[PrevBar]) -> None:
        for factor, (chain, outcome) in _chains(features, prev).items():
            levels = self.counts.setdefault(factor, [defaultdict(dict) for _ in chain])
            for level, context in enumerate(chain):
                row = levels[level].setdefault(context, {})
                row[outcome] = row.get(outcome, 0) + 1
        self._totals.clear()

    # -- scoring -------------------------------------------------------------------

    def _space(self, factor: str, features: BarFeatures) -> int:
        if factor == "accent":
            return 3 ** len(features.head_levels) * 3
        if factor in ("groove", "groove_marginal"):
            return max(2, len(self.spec.get("groove_labels", {}).get(features.meter, ())))
        return {"align": _ALIGN_SPACE, "comp": _COMP_SPACE, "riff": _RIFF_SPACE}[factor]

    def _probability(self, factor: str, chain: Sequence[Context], outcome: Any, space: int,
                     context_levels: Optional[int]) -> Tuple[float, int]:
        levels = self.counts.get(factor)
        probability, depth = 1.0 / space, len(chain)
        if levels is None:
            return probability, depth
        floor = 0 if context_levels is None else max(0, len(chain) - 1 - context_levels)
        for level in range(len(chain) - 1, floor - 1, -1):
            row = levels[level].get(chain[level])
            if not row:
                continue
            key = (factor, level, chain[level])
            totals = self._totals.get(key)
            if totals is None:
                totals = (sum(row.values()), len(row))
                self._totals[key] = totals
            n, t = totals
            probability = (row.get(outcome, 0) + t * probability) / (n + t)
            depth = level
        return probability, depth

    def score(self, features: BarFeatures, prev: Optional[PrevBar] = None, *,
              context_levels: Optional[int] = None) -> RhythmScore:
        """Log-probability of a bar given the previous one. ``context_levels=0``
        ignores all context (a global-frequency baseline)."""
        if features.silent:
            return RhythmScore(0.0, ())
        parts = []
        for factor, (chain, outcome) in _chains(features, prev).items():
            if factor == "groove_marginal":
                continue
            probability, depth = self._probability(
                factor, chain, outcome, self._space(factor, features), context_levels)
            parts.append((factor, math.log(probability), depth))
        return RhythmScore(sum(value for _, value, _ in parts), tuple(parts))

    def groove_logp(self, meter: str, previous: str, groove: str, *,
                    context_levels: Optional[int] = None) -> float:
        """log P(groove | meter, previous groove), accent marginalised out."""
        labels = self.spec.get("groove_labels", {}).get(meter, ())
        chain: List[Context] = [(meter, previous), (meter,), ()]
        probability, _ = self._probability("groove_marginal", chain, groove,
                                           max(2, len(labels)), context_levels)
        return math.log(probability)

    def example_count(self) -> int:
        levels = self.counts.get("accent")
        return sum(sum(row.values()) for row in levels[-1].values()) if levels else 0

    # -- serialisation -------------------------------------------------------------

    def counts_to_json(self) -> Dict[str, Any]:
        def listify(value: Any) -> Any:
            return [listify(item) for item in value] if isinstance(value, tuple) else value
        return {
            factor: [[[listify(context), [[listify(outcome), n] for outcome, n in row.items()]]
                      for context, row in table.items()] for table in levels]
            for factor, levels in self.counts.items()}

    @classmethod
    def from_json(cls, spec: Mapping[str, Any], data: Mapping[str, Any]) -> "RhythmPriorModel":
        def tuplify(value: Any) -> Any:
            return tuple(tuplify(item) for item in value) if isinstance(value, list) else value
        counts: Dict[str, List[Table]] = {}
        for factor, levels in data.items():
            counts[factor] = [
                {tuplify(context): {tuplify(outcome): int(n) for outcome, n in row}
                 for context, row in table} for table in levels]
        return cls(spec, counts)


def groove_labels_for(patterns_for: Any, meters: Iterable[str]) -> Dict[str, List[str]]:
    labels: Dict[str, List[str]] = {}
    for meter in meters:
        numerator, denominator = (int(part) for part in meter.split("/"))
        patterns = patterns_for(meter, numerator * (16 // denominator))
        labels[meter] = (sorted(patterns) if patterns else []) + [OTHER]
    return labels


def train_rhythm_prior(
    files: Sequence[Sequence[RhythmBar]], spec: Mapping[str, Any],
) -> RhythmPriorModel:
    """Count every complete, non-silent bar in every file. A silent bar is kept
    as context for the next one but never counted as an outcome."""
    model = RhythmPriorModel(spec)
    allowed = set(spec.get("allowed_meters", ()))
    for sequence in files:
        previous: Optional[RhythmBar] = None
        for bar in sequence:
            if not bar.complete:
                previous = None
                continue
            if bar.meter in allowed and not bar.features.silent:
                model.add(bar.features, PrevBar.from_features(previous.features) if previous else None)
            previous = bar
    return model
