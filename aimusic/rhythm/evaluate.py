"""Held-out comparison of the new rhythm prior against the current count prior.

Two measurements, reported per genre and per meter:

* **Likelihood.** Mean negative log-likelihood per held-out bar for each factor
  of the new model, with and without conditioning on context.
* **Minimal pairs.** For each held-out bar, build a copy with the same number of
  onsets but one thing wrong, and ask each prior which version it prefers:

  - ``accent``: every instrument moved half a pulse, so accents miss the written grouping
  - ``groove``: the bar replaced by a differently-grooved bar from the same song
  - ``alignment``: only the bass moved half a pulse, so bass and kick no longer lock

  A prior scores a win when it prefers the real bar, half a point for a tie.

The current prior sees only pitch sets and drum counts per pulse. It is scored
by the same beat-level route the planner uses, on a beat view built from the
same events, so a tie means it genuinely cannot tell the two bars apart.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from aimusic.rhythm.corpus import CorpusEntry
from aimusic.rhythm.features import (
    ACCENT_ROLES, TIMEKEEPING_ROLES, BarFeatures, BarRhythm, RoleOnset, compute_features,
    default_grouping,
)
from aimusic.rhythm.genre import GenrePriorConfig, arranger_patterns
from aimusic.rhythm.midi_events import BarWindow, MidiEventGrid, parse_midi_events
from aimusic.rhythm.model import PrevBar, RhythmPriorModel
from aimusic.rhythm.roles import DRUM_ROLES

TASKS: Tuple[str, ...] = ("accent", "groove", "alignment")
_SCORED = frozenset(ACCENT_ROLES) | frozenset(TIMEKEEPING_ROLES)
_TIE = 1e-9


@dataclass(frozen=True)
class Ev:
    role: str
    slot: int
    pitch: int
    velocity: int
    offset: int


def _events(bar: BarWindow) -> Tuple[Ev, ...]:
    return tuple(Ev(e.role, e.slot, e.pitch, e.velocity, e.timing_offset_ticks) for e in bar.events)


def _shift(events: Sequence[Ev], width: int, amount: int, roles: Optional[frozenset] = None) -> Tuple[Ev, ...]:
    return tuple(Ev(e.role, (e.slot + amount) % width, e.pitch, e.velocity, e.offset)
                 if roles is None or e.role in roles else e for e in events)


def _rhythm(bar: BarWindow, events: Sequence[Ev], grouping: Sequence[int], slot_ticks: float) -> BarRhythm:
    per: Dict[str, List[RoleOnset]] = defaultdict(list)
    for e in events:
        if e.role in _SCORED:
            per[e.role].append(RoleOnset(e.slot, e.velocity, e.offset))
    rows = tuple((r, tuple(sorted(v, key=lambda o: o.slot))) for r, v in sorted(per.items()))
    return BarRhythm(bar.meter, bar.width_slots, bar.stride, tuple(grouping), rows, slot_ticks)


# -- legacy (current) prior ---------------------------------------------------------


class LegacyScorer:
    """The current factorized count prior, trained on the same training files and
    queried through the beat-level route. Needs the optional JAX dependency."""

    def __init__(self, root: Path, train_entries: Sequence[CorpusEntry], config: GenrePriorConfig) -> None:
        from aimusic.core.config import PriorFactorization, StyleConfig
        from aimusic.core.vocab import build_default_vocabularies
        from aimusic.ml.count_prior import CountPriorConfig, CountPriorModel, train_counts
        from aimusic.ml.dataset import corpus_file_examples, examples_to_tokenized

        self._factorization = PriorFactorization.FACTORIZED
        self.vocab = build_default_vocabularies(StyleConfig(
            allowed_meters=config.allowed_meters, groove_families=("straight", "syncopated")))
        queries: List[Any] = []
        for entry in train_entries:
            queries.extend(corpus_file_examples(root / entry.path, self.vocab)[1])
        state = train_counts(examples_to_tokenized(queries, self._factorization), self.vocab, alpha=1.0)
        self.model = CountPriorModel(state, self.vocab, CountPriorConfig())
        self.transitions = len(queries)

    def _states(self, prev: Tuple[BarWindow, Sequence[Ev]], this: Tuple[BarWindow, Sequence[Ev]], tpb: int):
        from aimusic.ml.annotate import annotate_beat_grid_indexed
        from aimusic.ml.midi_ingest import BeatWindow, MidiBeatGrid

        beats: List[Any] = []
        for bar, events in (prev, this):
            for pulse in range(bar.width_slots // bar.stride):
                here = [e for e in events if e.slot // bar.stride == pulse]
                pitches = tuple(sorted({e.pitch for e in here if e.role not in DRUM_ROLES}))
                drums = sum(1 for e in here if e.role in DRUM_ROLES)
                beats.append(BeatWindow(len(beats), bar.meter, pulse, bar.bar_index, pitches, drums))
        grid = MidiBeatGrid(tpb, 120.0, tuple(beats))
        return annotate_beat_grid_indexed(grid, self.vocab), prev[0].width_slots // prev[0].stride

    def score(self, prev: Tuple[BarWindow, Sequence[Ev]], this: Tuple[BarWindow, Sequence[Ev]],
              tpb: int) -> Optional[float]:
        """Mean log-probability of the transitions into this bar, or ``None`` if the
        beat view has none (nothing to score)."""
        from aimusic.scoring.priors import PriorContext, PriorQuery

        indexed, boundary = self._states(prev, this, tpb)
        by_index = dict(indexed)
        queries: List[Any] = []
        for index, state in indexed:
            before = by_index.get(index - 1)
            if index >= boundary and before is not None:
                queries.append(PriorQuery(before, state, index, PriorContext(
                    history=(before,), future_hints=(state,))).tokenize(self._factorization))
        if not queries:
            return None
        return sum(self.model.score_transition_batch(queries)) / len(queries)


# -- evaluation ---------------------------------------------------------------------


@dataclass
class _Tally:
    n: int = 0
    new: float = 0.0
    flat: float = 0.0
    new_ties: int = 0
    legacy: float = 0.0
    legacy_n: int = 0
    legacy_ties: int = 0


def _pair_points(a: float, b: float) -> float:
    return 1.0 if a - b > _TIE else 0.5 if abs(a - b) <= _TIE else 0.0


def evaluate_heldout(
    model: RhythmPriorModel, config: GenrePriorConfig, root: Path,
    entries: Sequence[CorpusEntry], legacy: Optional[LegacyScorer] = None, *,
    max_bars_per_meter: int = 400,
) -> Dict[str, Any]:
    patterns_for = arranger_patterns(config)
    max_distance = config.max_pattern_distance
    nll: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    flat_nll: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    tallies: Dict[Tuple[str, str], _Tally] = defaultdict(_Tally)
    bars_seen: Dict[str, int] = defaultdict(int)
    legacy_used: Dict[str, int] = defaultdict(int)

    def features_of(bar: BarWindow, events: Sequence[Ev], grouping, slot_ticks) -> BarFeatures:
        return compute_features(_rhythm(bar, events, grouping, slot_ticks),
                                patterns_for(bar.meter, bar.width_slots), max_pattern_distance=max_distance)

    for entry in entries:
        grid: MidiEventGrid = parse_midi_events(root / entry.path, config.role_config())
        groupings, by_bar = entry.grouping_map(), entry.bar_grouping_map()
        windows = [b for b in grid.bars]
        feats: List[Optional[BarFeatures]] = []
        for bar in windows:
            num, den = (int(p) for p in bar.meter.split("/"))
            grouping = by_bar.get(bar.bar_index, groupings.get(bar.meter, default_grouping(num, den)))
            feats.append(features_of(bar, _events(bar), grouping, grid.slot_ticks) if bar.complete else None)
        for i, bar in enumerate(windows):
            f = feats[i]
            if f is None or f.silent or bar.meter not in config.allowed_meters:
                continue
            if bars_seen[bar.meter] >= max_bars_per_meter:
                continue
            bars_seen[bar.meter] += 1
            previous = feats[i - 1] if i and windows[i - 1].complete else None
            prev = PrevBar.from_features(previous) if previous else None
            full = model.score(f, prev)
            flat = model.score(f, prev, context_levels=0)
            for name, value, _ in full.parts:
                nll[bar.meter][name].append(-value)
            for name, value, _ in flat.parts:
                flat_nll[bar.meter][name].append(-value)

            grouping = f.grouping
            real_events = _events(bar)
            variants: Dict[str, Optional[Tuple[Ev, ...]]] = {
                "accent": _shift(real_events, bar.width_slots, max(1, bar.stride // 2)),
                "alignment": _shift(real_events, bar.width_slots, max(1, bar.stride // 2),
                                    frozenset({"bass"})) if any(e.role == "bass" for e in real_events) else None,
                "groove": None,
            }
            for j in range(1, len(windows)):
                k = (i + j) % len(windows)
                other = feats[k]
                if other is not None and not other.silent and windows[k].meter == bar.meter \
                        and other.groove != f.groove:
                    variants["groove"] = _events(windows[k])
                    break
            for task, events in variants.items():
                if events is None:
                    continue
                g = features_of(bar, events, grouping, grid.slot_ticks)
                if task == "groove" and g.silent:
                    continue
                if (g.accent_slots, g.head_levels, g.lock_bin, g.shared_bin, g.groove) == (
                        f.accent_slots, f.head_levels, f.lock_bin, f.shared_bin, f.groove):
                    continue  # the change left no trace in the features; not a usable pair
                t = tallies[(bar.meter, task)]
                t.n += 1
                a, b = full.total, model.score(g, prev).total
                t.new += _pair_points(a, b)
                t.new_ties += abs(a - b) <= _TIE
                fa, fb = flat.total, model.score(g, prev, context_levels=0).total
                t.flat += _pair_points(fa, fb)
                if legacy is not None and previous is not None and legacy_used[bar.meter] < max_bars_per_meter * 3:
                    legacy_used[bar.meter] += 1
                    ra = legacy.score((windows[i - 1], _events(windows[i - 1])), (bar, real_events),
                                      grid.ticks_per_beat)
                    rb = legacy.score((windows[i - 1], _events(windows[i - 1])), (bar, events),
                                      grid.ticks_per_beat)
                    if ra is not None and rb is not None:
                        t.legacy_n += 1
                        t.legacy += _pair_points(ra, rb)
                        t.legacy_ties += abs(ra - rb) <= _TIE
                    else:
                        t.legacy_n += 1
                        t.legacy += 0.5
                        t.legacy_ties += 1

    def mean(values: Sequence[float]) -> Optional[float]:
        return round(sum(values) / len(values), 4) if values else None

    by_meter: Dict[str, Any] = {}
    for meter in config.allowed_meters:
        tasks = {}
        for task in TASKS:
            found = tallies.get((meter, task))
            if found is None or not found.n:
                continue
            t = found
            tasks[task] = {
                "pairs": t.n,
                "new_accuracy": round(t.new / t.n, 4),
                "new_tie_rate": round(t.new_ties / t.n, 4),
                "new_no_context_accuracy": round(t.flat / t.n, 4),
                "current_accuracy": round(t.legacy / t.legacy_n, 4) if t.legacy_n else None,
                "current_tie_rate": round(t.legacy_ties / t.legacy_n, 4) if t.legacy_n else None,
            }
        by_meter[meter] = {
            "bars": bars_seen.get(meter, 0),
            "nll_per_bar": {name: {"with_context": mean(nll[meter][name]),
                                   "without_context": mean(flat_nll[meter][name])}
                            for name in sorted(nll[meter])},
            "minimal_pairs": tasks,
        }
    return {"genre": config.genre, "by_meter": by_meter,
            "current_prior_evaluated": legacy is not None,
            "protocol": {"accent": "all instruments moved half a pulse",
                         "alignment": "bass only moved half a pulse",
                         "groove": "bar replaced by a differently-grooved bar of the same song",
                         "scoring": "win 1, tie 0.5, loss 0; current prior = mean log-prob of "
                                    "transitions into the bar on a beat view of the same events"}}


def render_markdown(results: Mapping[str, Mapping[str, Any]]) -> str:
    lines = ["# Rhythm prior: held-out comparison", ""]
    for split, result in results.items():
        lines += [f"## {result['genre']} ({split} split)", ""]
        lines += ["| meter | task | pairs | new | new, no context | current prior | new ties | current ties |",
                  "|---|---|---|---|---|---|---|---|"]
        for meter, data in result["by_meter"].items():
            for task, row in data["minimal_pairs"].items():
                cur = "n/a" if row["current_accuracy"] is None else f"{row['current_accuracy']:.2f}"
                cur_t = "n/a" if row["current_tie_rate"] is None else f"{row['current_tie_rate']:.2f}"
                lines.append(f"| {meter} | {task} | {row['pairs']} | {row['new_accuracy']:.2f} | "
                             f"{row['new_no_context_accuracy']:.2f} | {cur} | {row['new_tie_rate']:.2f} | {cur_t} |")
        lines += ["", "Mean negative log-likelihood per held-out bar (lower is better):", "",
                  "| meter | bars | factor | with context | without context |", "|---|---|---|---|---|"]
        for meter, data in result["by_meter"].items():
            for name, row in data["nll_per_bar"].items():
                lines.append(f"| {meter} | {data['bars']} | {name} | {row['with_context']} | {row['without_context']} |")
        lines += ["", "Protocol: " + "; ".join(f"{k}: {v}" for k, v in result["protocol"].items()), ""]
    return "\n".join(lines)
