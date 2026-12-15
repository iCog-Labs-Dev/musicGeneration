"""Section-aware progression bridge preceding Method A's native-pulse bridge."""
from dataclasses import dataclass
from itertools import accumulate
from math import log
from typing import Iterable, cast

from aimusic.core.config import SBConfig
from aimusic.core.core_types import BeatState, Edge, EndpointDistribution, Layer
from aimusic.core.rng import RNGKey
from aimusic.harmony import HarmonyChord, _parse_chord
from aimusic.planning.graph import GraphDiagnostics, SparseGraph
from aimusic.planning.performance import Performance
from aimusic.planning.sb import build_sb_problem, sample_bridge_path, solve_sb


@dataclass(frozen=True)
class Phrase:
    family: str
    tonic: str
    symbols: str
    # Relative tension at each harmonic change.
    tension: tuple[float, ...]


FUSION = (
    Phrase("ii-V-I", "C", "Dm9 G13 Cmaj9#11", (.45, .78, .18)),
    Phrase("ii-V-I", "Eb", "Fm9 Bb13 Ebmaj9#11", (.52, .82, .28)),
    Phrase("I-IV-V", "C", "Cmaj9#11 Fmaj7 G7alt", (.2, .48, .95)),
    Phrase("I-VI7-ii-V", "C", "Cmaj9#11 A7b9 Dm9 G13", (.2, .83, .48, .7)),
    Phrase("backdoor", "C", "Fm9 Bb13 Cmaj9#11", (.55, .67, .23)),
    Phrase("tritone substitute", "C", "Dm9 Db7#11 Cmaj9#11", (.48, .94, .2)),
    Phrase("Dorian i-IV", "D", "Dm9 G13", (.35, .57)),
    Phrase("Lydian dominant", "C", "C7#11", (.4,)),
)
PROG = (
    Phrase("i-bVII-bVI-V", "E", "Em D5 C5 B5", (.18, .43, .62, .82)),
    Phrase("i-bVI-bIII-bVII", "E", "Em C5 G5 D5", (.2, .54, .34, .55)),
    Phrase("i-iv-V", "E", "Em Am B7", (.18, .5, .89)),
    Phrase("Phrygian bII", "E", "E5 F5 E5", (.48, .95, .36)),
    Phrase("Dorian lift", "E", "Em A5 D5", (.27, .6, .48)),
    Phrase("relative major", "G", "G5 D5 C5", (.28, .54, .44)),
    Phrase("minor pedal", "E", "E5", (.35,)),
    Phrase("i-bVII", "A", "Am G5", (.53, .4)),
)


@dataclass(frozen=True)
class Bar(BeatState):
    """A phrase in progress. Only its last bar can branch to another phrase."""
    phrase: Phrase
    span: int
    step: int
    chord: HarmonyChord
    tension: float


def _bar(phrase: Phrase, span: int, step: int = 0) -> Bar:
    labels = phrase.symbols.split()
    # Stretch complete harmonic cells, giving extra time to the arrival.
    i = len(labels) - 1 - (span - 1 - step) * len(labels) // span
    return Bar(0, 0, 0, 0, 0, 0, 0, 0, phrase, span, step, _parse_chord(labels[i]), phrase.tension[i])


def _starts(library, remaining):
    lengths = (remaining,) if remaining < 4 else (4, 8, remaining)
    for span in dict.fromkeys(lengths):
        if span > min(8, remaining) or remaining - span == 1:
            continue
        for phrase in library:
            if len(phrase.tension) <= span and (len(phrase.tension) > 1 or span <= 4):
                yield _bar(phrase, span)


def _score(left, right, tension, energy):
    score = -2.4 * abs(right.tension - tension)
    if isinstance(left, Bar):
        motion = (right.chord.root_pc - left.chord.root_pc) % 12
        change = right.chord != left.chord
        score -= .65 * abs(float(change) - energy)
        score += .48 * (motion == 5) + .25 * (motion in (1, 11))
        if right.step == 0:
            score -= 1.85 * (left.phrase.family == right.phrase.family)
            score -= .7 * (not change)
            score -= .9 * (left.chord.quality == "7" and motion not in (5, 11))
    return score


def plan_harmony(form: Performance, bar_widths: Iterable[int], key: RNGKey):
    """Sample complete phrases within each section and reserve a tonic landing."""
    widths = tuple(bar_widths)
    if not widths or min(widths) < 1 or sum(widths) != len(form.pulses):
        raise ValueError("The harmonic bar map must cover the performance exactly.")
    if form.genre == "fusion-prog":
        library, home, tonic = FUSION, "C", "Cmaj9#11"
    elif form.genre == "progressive-rock":
        library, home, tonic = PROG, "E", "Em"
    else:
        raise ValueError("Unknown harmonic vocabulary.")
    offsets = tuple(accumulate(widths, initial=0))
    entries = {i for i, pulse in enumerate(form.pulses) if pulse.entry}
    if not entries.issubset(offsets):
        raise ValueError("Section boundaries must fall on bar lines.")
    cuts = {i for i, pos in enumerate(offsets) if pos in entries} | {len(widths)-1, len(widths)}
    layers = [Layer(0, (BeatState(0, 0, 0, 0, 0, 0, 0, 0),))]
    edges = []
    for i, width in enumerate(widths):
        pulses = form.pulses[offsets[i]:offsets[i+1]]
        tension = sum(p.tension for p in pulses) / width
        energy = sum(p.energy for p in pulses) / width
        remaining = min(stop for stop in cuts if stop > i) - i
        starts = ((_bar(Phrase("resolution", home, tonic, (.1,)), 1),)
                  if i == len(widths)-1 else tuple(_starts(library, remaining)))
        transitions = []
        for left in layers[-1].states:
            if isinstance(left, Bar) and left.step + 1 < left.span:
                options = (_bar(left.phrase, left.span, left.step + 1),)
            else:
                options = starts
            # Compensate for branching so short cells don't win by path count.
            for right in options:
                transitions.append(Edge(i, left, right, _score(left, right, tension, energy) - log(len(options))))
        edges.append(tuple(transitions))
        layers.append(Layer(i+1, tuple(dict.fromkeys(e.target for e in transitions))))
    graph = SparseGraph(tuple(layers), tuple(edges), GraphDiagnostics(tuple(map(len, layers)), ()))
    problem = build_sb_problem(graph, EndpointDistribution(layers[0], (1.,)),
                               EndpointDistribution(layers[-1], (1.,)), SBConfig(horizon_t=len(edges)))
    solution = solve_sb(problem)
    if not solution.trace.converged:
        raise RuntimeError("Harmonic bridge failed to converge.")
    sample, _ = sample_bridge_path(solution.to_bridge(), key.derive("harmonic.form"))
    bars = cast(tuple[Bar, ...], sample.path[1:])
    phrases = [
        {"bar": i+1, "bars": b.span, "section": form.pulses[offsets[i]].section,
         "family": b.phrase.family, "tonic": b.phrase.tonic,
         "chords": [s.chord.label for s in bars[i:i+b.span]]}
        for i, b in enumerate(bars) if b.step == 0
    ]
    return tuple(b.chord for b, width in zip(bars, widths, strict=True) for _ in range(width)), {
        "genre": form.genre, "bars": len(bars), "phrases": phrases,
        "iterations": solution.trace.iterations, "edges": sum(map(len, edges)),
    }
