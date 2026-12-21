"""Meter-aware groove phrases conditioned on the realized ensemble."""
from dataclasses import dataclass
from math import log

from aimusic.core.config import SBConfig
from aimusic.core.core_types import BeatState, Edge, EndpointDistribution, Layer
from aimusic.planning.graph import GraphDiagnostics, SparseGraph
from aimusic.planning.sb import build_sb_problem, sample_bridge_path, solve_sb


@dataclass(frozen=True)
class Pattern:
    name: str
    energy: float
    bass: tuple[int, ...]
    kick: tuple[int, ...]
    snare: tuple[int, ...]
    hats: tuple[int, ...]


def vocabulary(width, prog):
    """Sixteenth slots in addition to the meter and harmonic anchors."""
    eighths = tuple(range(0, width, 2))
    quarters = eighths[::2]
    grid = tuple(range(width))
    if prog:
        back = {14: (4, 10), 16: (4, 12), 20: (4, 14)}[width]
        return (
            Pattern("half-time pedal", .32, (), (), (8,), quarters),
            Pattern("riff pulse", .61, (width-2,), (width-2,), back, eighths),
            Pattern("displaced accents", .74, (3, width-3), (3, width-3), (5, width-2), eighths),
            Pattern("driving sixteenths", .94, (2, 6), (2, 6), back, grid),
        )
    if width not in (16, 20):
        raise ValueError("Fusion groove phrases require 4/4 or 5/4.")
    return (
        Pattern("half-time", .35, (), (width-2,), (8,), eighths),
        Pattern("deep pocket", .55, (6,), (width-2,), (4, 12), eighths),
        Pattern("broken funk", .71, (3, width-3), (6, width-2), (4, 11), tuple(i for i in grid if i % 4 in (0, 3))),
        Pattern("sixteenth funk", .9, (6, width-2), (3, width-2), (4, 12), grid),
    )


def distance(a, b):
    """Weighted Jaccard distance on the four instrument grids."""
    def part(x, y):
        union = set(x) | set(y)
        return len(set(x) ^ set(y)) / max(1, len(union))
    return (.3 * part(a.kick, b.kick) + .25 * part(a.bass, b.bass)
            + .25 * part(a.snare, b.snare) + .2 * part(a.hats, b.hats))


@dataclass(frozen=True)
class Groove(BeatState):
    pattern: Pattern
    remaining: int


def _weight(bar, prev, pattern, start):
    target = .72 * bar.energy + .18 * bar.busy + .1 * bar.tension - .17 * bar.lead
    value = -5 * (pattern.energy - target)**2
    if bar.riff:
        value += .35 * len(set(bar.riff).intersection(pattern.kick))
    if start and isinstance(prev, Groove):
        contrast = .7 if bar.entry else .32 + .2 * bar.tension
        value -= 3 * (distance(prev.pattern, pattern) - contrast)**2
        value -= 1.3 * (prev.pattern == pattern)
    return value


def plan_grooves(bars, key, rhythm=None):
    """Hold each choice to its phrase end. Reopen at section and meter joins.

    ``rhythm`` is an optional learned prior (``aimusic.rhythm.hook.RhythmHook``). It adds
    a weight to the edges below and never changes which patterns are legal.
    """
    if not bars:
        raise ValueError("Groove planning needs a complete bar.")
    origin = BeatState(0, 0, 0, 0, 0, 0, 0, 0)
    layers = [Layer(0, (origin,))]
    edges = []
    last = len(bars) - 1
    stop = last
    room = [0] * len(bars)
    for i in reversed(range(last)):
        if bars[i+1].entry or bars[i+1].width != bars[i].width:
            stop = i + 1
        room[i] = stop - i
    for i, bar in enumerate(bars):
        if i == last:
            starts = (Groove(0, 0, 0, 0, 0, 0, 0, 0, Pattern("landing", 0., (), (), (), ()), 0),)
        else:
            spans = [n for n in (2, 4, 8) if n <= room[i] and room[i]-n != 1] or [room[i]]
            starts = tuple(Groove(0, 0, 0, 0, 0, 0, 0, 0, pat, n-1)
                           for pat in vocabulary(bar.width, bar.prog) for n in spans)
        row = []
        for left in layers[-1]:
            start = not isinstance(left, Groove) or left.remaining == 0
            options = starts if start else (Groove(0, 0, 0, 0, 0, 0, 0, 0, left.pattern, left.remaining-1),)
            for right in options:
                score = 0. if i == last else _weight(bar, left, right.pattern, start)
                if rhythm is not None and i != last:
                    before = left.pattern.name if isinstance(left, Groove) else None
                    score += rhythm.groove_weight(bar.meter, before, right.pattern.name)
                row.append(Edge(i, left, right, score - log(len(options))))
        edges.append(tuple(row))
        layers.append(Layer(i+1, tuple(dict.fromkeys(e.target for e in row))))
    graph = SparseGraph(tuple(layers), tuple(edges), GraphDiagnostics(tuple(map(len, layers)), ()))
    problem = build_sb_problem(graph, EndpointDistribution(layers[0], (1.,)),
                               EndpointDistribution(layers[-1], (1.,)), SBConfig(horizon_t=len(edges)))
    solution = solve_sb(problem)
    if not solution.trace.converged:
        raise RuntimeError("Groove bridge failed to converge.")
    sample, _ = sample_bridge_path(solution.to_bridge(), key.derive("groove.form"))
    states = sample.path[1:]
    phrases = [dict(bar=i+1, bars=s.remaining+1, pattern=s.pattern.name, slots=bars[i].width)
               for i, s in enumerate(states) if i == 0 or not states[i-1].remaining]
    return [s.pattern for s in states[:-1]] + [None], dict(
        iterations=solution.trace.iterations, phrases=phrases)
