"""Conditional drum endings over a frozen joint bass and kit trajectory."""
from bisect import bisect_right
from dataclasses import dataclass, replace
from math import log

from aimusic.core.config import SBConfig
from aimusic.core.core_types import BeatState, Edge, EndpointDistribution, Layer, NoteEvent
from aimusic.drum_humanizer import humanize_drums
from aimusic.planning.graph import GraphDiagnostics, SparseGraph
from aimusic.planning.sb import build_sb_problem, sample_bridge_path, solve_sb


@dataclass(frozen=True)
class Figure:
    name: str
    slots: int  # window length in sixteenths
    strokes: tuple[int, ...]  # evenly spaced GM pitches, zero means silence
    energy: float


KEEP = Figure("keep", 0, (), 0.)


def candidates(bar):
    """Fit longer endings to the final group of 2+2+3, 4/4 or 5/4."""
    span = {14: 6, 16: 8, 20: 8}[bar.width]
    yield Figure("snare pickup", 2, (38, 38), .42)
    yield Figure("triplet descent", 4, (50, 47, 45), .56)
    yield Figure("tom climb", 4, (45, 47, 50, 38), .7)
    yield Figure("linear", span, (38, 36, 50, 38, 36, 45, 47, 36)[:span], .76)
    yield Figure("dropout", 4, (), .38)
    yield Figure("stop and pickup", span, (49, 0, 0, 0, 0, 38), .62)
    if bar.prog:
        yield Figure("double kick", span, (38, 36, 36, 47, 36, 36, 45, 38)[:span], .88)
        riff = tuple(38 if i in bar.riff else 0 for i in range(bar.width-span, bar.width))
        if any(riff):
            yield Figure("riff accents", span, riff, .7)
    else:
        yield Figure("sextuplet", 4, (38, 50, 36, 47, 38, 45), .9)
        yield Figure("ghost pickup", 4, (38, 0, 38, 38), .48)


@dataclass(frozen=True)
class Choice(BeatState):
    figure: Figure
    recent: str
    gap: int


def _log_weight(left, figure, bar, following):
    if figure == KEEP:
        return 0.
    transition = bar.pattern != following.pattern or bar.width != following.width
    boundary = bar.ending or following.entry
    value = -2.5 + 3.1 * transition + 1.7 * boundary + .65 * bar.change
    value += .65 * bar.tension - 1.6 * bar.lead * figure.slots / 4
    value -= 6 * (figure.energy - bar.energy)**2
    value -= (5., 1.6, .35, 0.)[left.gap]
    value -= 2.7 * (left.recent == figure.name)
    if figure.name in ("dropout", "stop and pickup"):
        value += 1.15 if transition or boundary else -1.7
    if figure.slots > 4 and not (transition or boundary):
        value -= 1.4
    return value


def plan_fills(bars, key):
    """Use a capped gap and last figure as memory, clearing both at the landing."""
    origin = Choice(0, 0, 0, 0, 0, 0, 0, 0, KEEP, "", 3)
    layers = [Layer(0, (origin,))]
    edges = []
    for i, bar in enumerate(bars):
        final = i == len(bars)-1
        options = () if final else tuple(candidates(bar))
        row = []
        for left in layers[-1]:
            if final:
                row.append(Edge(i, left, origin, 0.))
                continue
            hold = replace(left, figure=KEEP, gap=min(3, left.gap+1))
            row.append(Edge(i, left, hold, 0.))
            for f in options:
                target = replace(origin, figure=f, recent=f.name, gap=0)
                weight = _log_weight(left, f, bar, bars[i+1]) - log(len(options))
                row.append(Edge(i, left, target, weight))
        edges.append(tuple(row))
        layers.append(Layer(i+1, tuple(dict.fromkeys(e.target for e in row))))
    graph = SparseGraph(tuple(layers), tuple(edges), GraphDiagnostics(tuple(map(len, layers)), ()))
    problem = build_sb_problem(graph, EndpointDistribution(layers[0], (1.,)),
                               EndpointDistribution(layers[-1], (1.,)), SBConfig(horizon_t=len(edges)))
    solution = solve_sb(problem)
    if not solution.trace.converged:
        raise RuntimeError("Drum fill bridge failed to converge.")
    sample, _ = sample_bridge_path(solution.to_bridge(), key.derive("drums.fills"))
    return [s.figure for s in sample.path[1:]], solution.trace.iterations


def apply_fills(score, bars, key, amount, kick_offset=0):
    """Replace only selected drum windows. Keep the original humanizer stream intact."""
    figures, iterations = plan_fills(bars, key)
    slot = score.ticks_per_beat // 4
    windows, strokes = [], []
    for i, (bar, f) in enumerate(zip(bars, figures, strict=True), 1):
        if f == KEEP:
            continue
        end = bar.tick + bar.width * slot
        start = end - f.slots * slot
        windows.append(dict(bar=i, figure=f.name, start=start, end=end, strokes=f.strokes))
        for j, pitch in enumerate(f.strokes):
            if not pitch:
                continue
            tick = start + round(j * (end-start) / len(f.strokes))
            velocity = 68 + round(23*bar.energy) + (15 if j == 0 else 3*j)
            if f.name == "ghost pickup" and j < 3:
                velocity = 42
            strokes.append(NoteEvent(tick, tick+slot//2, pitch, min(122, velocity)/127, track="drums"))

    # Humanize the full original groove before removing any strokes.
    base, human = humanize_drums(score, key, amount)
    inserts, touch = humanize_drums(replace(score, note_events=tuple(strokes)),
                                    key.derive("fills.touch"), amount)
    keep = [n for n in base if n.track != "drums"]
    # Each window ends at a bar line. Undo the pocket delay for kick classification.
    ends = [w["end"] for w in windows]
    for note in base:
        if note.track != "drums":
            continue
        tick = round((note.ton - kick_offset) / slot) * slot if note.h == 36 else note.ton
        i = bisect_right(ends, tick)
        if i == len(ends) or tick < windows[i]["start"] - slot//2:
            keep.append(note)
    for note in inserts:
        start = windows[bisect_right(ends, note.ton)]["start"]
        keep.append(replace(note, ton=max(start, note.ton)))
    events = tuple(sorted(keep, key=lambda n: (n.ton, n.track, n.h)))
    return replace(score, note_events=events), dict(iterations=iterations, windows=windows,
                                                   humanize=human, fill_touch=touch)
