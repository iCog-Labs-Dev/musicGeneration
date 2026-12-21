"""Conditional phrase bridge over the structural path, in native bars."""
from dataclasses import dataclass, replace
from math import log
from statistics import mean

from aimusic.core.config import SBConfig
from aimusic.core.core_types import BeatState, Edge, EndpointDistribution, Layer
from aimusic.core.rng import RNGKey
from aimusic.core.vocab import Vocabularies
from aimusic.planning.graph import GraphDiagnostics, SparseGraph
from aimusic.planning.performance import CELLS, Cell, Performance, motif_for
from aimusic.planning.sb import build_sb_problem, sample_bridge_path, solve_sb


@dataclass(frozen=True)
class Idea:
    motif: str
    transform: str
    function: str
    riff: str = ""


# Guitar entries are eighth-note positions and indices into the current triad.
RIFFS = {
    "pedal": ((0, 0), (2, 0), (4, 2), (6, 1)),
    "climb": ((0, 0), (1, 1), (3, 2), (4, 0), (5, 1)),
    "answer": ((0, 0), (2, 2), (3, 1), (5, 0)),
}
FUSION = (
    Idea("lift", "repeat", "call"), Idea("scoop", "repeat", "call"),
    Idea("fourths", "compress", "build"), Idea("lift", "invert", "answer"),
    Idea("enclosure", "repeat", "build"), Idea("scoop", "delay", "answer"),
    Idea("fourths", "fragment", "resolve"),
)
PROG = (
    Idea("pedal", "repeat", "call", "pedal"), Idea("sequence", "repeat", "call", "climb"),
    Idea("sequence", "compress", "build", "climb"), Idea("answer", "delay", "answer", "answer"),
    Idea("pedal", "invert", "answer", "pedal"), Idea("answer", "fragment", "resolve", "pedal"),
)


def transform(cell: Cell, operation: str, limit: int) -> Cell:
    """Keep the structural head at zero, with all ornaments inside one pulse."""
    times, pitches = cell.onsets, cell.intervals
    if operation == "invert":
        pitches = tuple(-n for n in pitches)
    elif operation == "compress":
        times = tuple(t * .75 for t in times)
    elif operation == "delay":
        times = tuple(t + (1 - t) / 2 if t else 0. for t in times)
    elif operation == "fragment":
        limit = min(limit, max(1, len(times) - 1))
    elif operation != "repeat":
        raise ValueError(f"Unknown motif transformation: {operation}")
    return Cell(times[:limit], pitches[:limit])


def riff_notes(name: str, operation: str, width: int) -> dict[int, int]:
    """Adapt a seven-eighth figure to the current meter, retaining its downbeat."""
    notes = RIFFS[name]
    if operation == "fragment":
        notes = notes[:-1]
    result: dict[int, int] = {}
    for slot, degree in notes:
        pos = round(slot * width / 7)
        if operation == "delay" and slot:
            pos += 1
        elif operation == "compress":
            pos = round(pos * .75)
        if operation == "invert" and degree:
            degree = 3 - degree
        result.setdefault(min(width - 1, pos), degree)
    return result


@dataclass(frozen=True)
class Phrase(BeatState):
    idea: Idea
    remaining: int


def _weight(left, idea, length, energy, tension, sync, entry, closes):
    value = -.45 * abs(length - (2 if energy > .65 else 4))
    value += 1.6 * (idea.function == "call" and entry)
    value += 2.4 * (idea.function == "resolve" and closes)
    value += (energy + tension - 1) * 2 * (idea.function == "build")
    value += (2 * sync - .5) * (idea.transform == "delay")
    if isinstance(left, Phrase) and not entry:
        prev = left.idea
        value += 1.6 * (prev.function == "call" and idea.function == "answer")
        value += 1.1 * (prev.motif == idea.motif and prev.transform != idea.transform)
        value -= 1.8 * (prev == idea)
    return value


def plan_phrases(path: tuple[BeatState, ...], form: Performance, vocab: Vocabularies,
                 key: RNGKey) -> Performance:
    """Solve variable-length ideas, then realize them only on admitted lead attacks."""
    count = len(form.pulses)
    if not count or len(path) != count + 1:
        raise ValueError("Phrase planning requires one structural state per pulse and a terminal.")
    cuts = [0] + [i for i in range(1, count) if path[i].beat_in_bar == 0 or form.pulses[i].entry
                  or path[i].meter_id != path[i-1].meter_id] + [count]
    bars = list(zip(cuts, cuts[1:]))
    room = [1] * len(bars)
    for b in reversed(range(len(bars)-1)):
        i, j = bars[b]
        if not form.pulses[j].entry and path[i].meter_id == path[j].meter_id:
            room[b] += room[b+1]
    ideas = PROG if form.genre == "progressive-rock" else FUSION
    origin = BeatState(0, 0, 0, 0, 0, 0, 0, 0)
    layers = [Layer(0, (origin,))]
    edges = []
    for b, (i, j) in enumerate(bars):
        pulses = form.pulses[i:j]
        energy = mean(p.energy for p in pulses)
        tension = mean(p.tension for p in pulses)
        sync = mean(vocab.grooves.token_for_id(s.groove_id).family == "syncopated" for s in path[i:j])
        lengths = [n for n in (2, 4) if n <= room[b] and room[b]-n != 1] or [room[b]]
        options = [Phrase(**vars(origin), idea=idea, remaining=n-1) for idea in ideas for n in lengths]
        row = []
        for left in layers[-1]:
            if isinstance(left, Phrase) and left.remaining:
                row.append(Edge(b, left, replace(left, remaining=left.remaining-1), 0.))
                continue
            for right in options:
                n = right.remaining + 1
                value = _weight(left, right.idea, n, energy, tension, sync, pulses[0].entry, n == room[b])
                row.append(Edge(b, left, right, value - log(len(options))))
        edges.append(tuple(row))
        layers.append(Layer(b+1, tuple(dict.fromkeys(e.target for e in row))))
    # A single sink lets all legal last ideas compete for the cadence.
    edges.append(tuple(Edge(len(bars), s, origin, 0.) for s in layers[-1]))
    layers.append(Layer(len(edges), (origin,)))
    graph = SparseGraph(tuple(layers), tuple(edges), GraphDiagnostics(tuple(map(len, layers)), ()))
    problem = build_sb_problem(graph, EndpointDistribution(layers[0], (1.,)),
                               EndpointDistribution(layers[-1], (1.,)), SBConfig(horizon_t=len(edges)))
    solution = solve_sb(problem)
    if not solution.trace.converged:
        raise RuntimeError("Phrase bridge failed to converge.")
    sample, _ = sample_bridge_path(solution.to_bridge(), key.derive("ensemble.phrases"))
    result = list(form.pulses)
    remaining = 0
    for b, ((i, j), state) in enumerate(zip(bars, sample.path[1:-1], strict=True)):
        assert isinstance(state, Phrase)
        idea = state.idea
        start = not remaining
        remaining = state.remaining
        for k in range(i, j):
            p = result[k]
            base = motif_for(path[k], p, vocab)
            cad = vocab.roles.token_for_id(path[k].role_id).label == "cad"
            name = base
            if base != "space":
                if cad or p.ending or (idea.function == "resolve" and not remaining):
                    name = "anchor"
                elif p.limit > 1 and (base != "anchor" or idea.function == "build"):
                    name = idea.motif
            cell = transform(CELLS[name], idea.transform, p.limit)
            result[k] = replace(p, cell=cell, realized_motif=name, phrase_function=idea.function,
                                phrase_motif=idea.motif, transformation=idea.transform, riff=idea.riff,
                                phrase_bars=remaining+1 if start and k == i else 0)
    return replace(form, pulses=tuple(result), phrase_iterations=solution.trace.iterations)
