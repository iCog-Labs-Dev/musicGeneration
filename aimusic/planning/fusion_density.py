"""Conditional lead-density bridge over a fixed fusion structural trajectory."""
from dataclasses import asdict, dataclass, replace
from math import sqrt
from typing import cast

from aimusic.core.config import SBConfig
from aimusic.core.core_types import BeatState, Edge, EndpointDistribution, Layer, NoteEvent, Score
from aimusic.core.rng import RNGKey
from aimusic.core.vocab import Vocabularies
from aimusic.harmony import HarmonyChord
from aimusic.planning.fusion_development import develop_fusion_lead
from aimusic.planning.fusion_lead_form import FusionLeadSection, apply_fusion_lead_form
from aimusic.planning.graph import GraphDiagnostics, SparseGraph
from aimusic.planning.sb import build_sb_problem, sample_bridge_path, solve_sb, solved_bridge_from_solution


@dataclass(frozen=True)
class DensityState(BeatState):
    attacks: int


def plan_lead_density(
    path: tuple[BeatState, ...], vocab: Vocabularies, active: dict[int, FusionLeadSection],
    beats_per_bar: int, target: int, key: RNGKey,
) -> dict[int, int]:
    """Sample a cumulative attack path. Each active bar has a run and a held note."""
    bars = sorted(active)
    horizon = len(bars)
    if not bars or not 2 * horizon <= target <= 13 * horizon:
        raise ValueError(f"Lead target must be between {2 * horizon} and {13 * horizon} for this form.")
    weights = []
    for bar in bars:
        states = path[bar * beats_per_bar:(bar + 1) * beats_per_bar]
        grooves = [vocab.grooves.token_for_id(s.groove_id) for s in states]
        sync = sum(g.family == "syncopated" for g in grooves)
        # Straight eighths and sixteenths can dominate an entire fixed path.
        subdivisions = sum(1 if g.label.endswith("_16ths") else -1 if g.label.endswith("_8ths") else 0
                           for g in grooves)
        rests = sum(vocab.heads.token_for_id(s.head_id).label == "rest" for s in states)
        # Note limits become soft section references. Leave space at phrase ends.
        reference = active[bar].max_notes_per_bar or 10
        motion = 1 + ((sync - rests) * .20 + subdivisions * .15) / beats_per_bar
        weights.append(reference * motion * (.87 if bar + 1 not in active else 1.0))

    # The endpoints constrain the total. Narrow intermediate layers around the
    # section arc while retaining every feasible total inside the corridor.
    layers = []
    expected: list[float] = []
    total_weight = sum(weights)
    center = 0.0
    for i in range(horizon + 1):
        remaining = horizon - i
        low = max(2 * i, target - 13 * remaining)
        high = min(13 * i, target - 2 * remaining)
        if i:
            center += weights[i - 1] * target / total_weight
        # Project to a feasible increment even for extreme user-supplied targets.
        if i:
            center = max(expected[-1] + 2, min(expected[-1] + 13, center))
        center = min(high, max(low, center))
        expected.append(center)
        anchor = path[bars[i] * beats_per_bar] if i < horizon else path[-1]
        counts = range(max(low, round(center) - 12), min(high, round(center) + 12) + 1)
        layers.append(Layer(i, tuple(DensityState(**asdict(anchor), attacks=n) for n in counts)))

    edges = []
    for i in range(horizon):
        mean = expected[i + 1] - expected[i]
        spread = .65 * sqrt(mean)
        transitions = []
        for source in cast(tuple[DensityState, ...], layers[i].states):
            for destination in cast(tuple[DensityState, ...], layers[i + 1].states):
                count = destination.attacks - source.attacks
                if 2 <= count <= 13:
                    deviation = (count - mean) / spread
                    drift = (destination.attacks - expected[i + 1]) / 4
                    transitions.append(Edge(i, source, destination, -.5 * (deviation**2 + drift**2)))
        edges.append(tuple(transitions))

    sizes = tuple(len(layer.states) for layer in layers)
    graph = SparseGraph(tuple(layers), tuple(edges), GraphDiagnostics(sizes, ()))
    problem = build_sb_problem(graph, EndpointDistribution(layers[0], (1.0,)),
                               EndpointDistribution(layers[-1], (1.0,)), SBConfig(horizon_t=horizon))
    solution = solve_sb(problem)
    if not solution.trace.converged:
        raise RuntimeError("Fusion lead density bridge failed to converge.")
    sampled, _ = sample_bridge_path(solved_bridge_from_solution(solution), key.derive("fusion.density"))
    counts_path = cast(tuple[DensityState, ...], sampled.path)
    return {bar: counts_path[i + 1].attacks - counts_path[i].attacks for i, bar in enumerate(bars)}


def realize_density_lead(
    score: Score, chords: tuple[HarmonyChord, ...], path: tuple[BeatState, ...],
    vocab: Vocabularies, active: dict[int, FusionLeadSection],
    beats_per_bar: int, target: int, key: RNGKey,
) -> tuple[Score, dict[int, int]]:
    """Keep the seeded phrase outlines and backing, revoice only the runs."""
    counts = plan_lead_density(path, vocab, active, beats_per_bar, target, key)
    outlines = develop_fusion_lead(score, chords, key, beats_per_bar=beats_per_bar)
    bar_ticks = beats_per_bar * score.ticks_per_beat
    phrases: dict[int, list[NoteEvent]] = {bar: [] for bar in active}
    notes = []
    for note in outlines.note_events:
        bar = note.ton // bar_ticks
        if note.track != "lead":
            notes.append(note)
        elif bar in active:
            phrases[bar].append(note)
    for bar, count in counts.items():
        *run, hold = phrases[bar]
        size = count - 1
        if size <= len(run):
            notes.extend(run[:size])
        else:
            # Continue the run by turning back through its scale degrees.
            # Fit it to the original landing, keeping the bend on the same beat.
            start = run[0].ton
            span = hold.ton - start
            ticks = [start + round(i * span / size) for i in range(size + 1)]
            contour = run + run[-2::-1] + run[1:]
            for i in range(size):
                duration = round(.85 * (ticks[i + 1] - ticks[i]))
                notes.append(replace(contour[i], ton=ticks[i], toff=ticks[i] + duration))
        notes.append(hold)
    budgets = {bar: replace(section, max_notes_per_bar=None) for bar, section in active.items()}
    result = apply_fusion_lead_form(replace(score, note_events=tuple(notes)), budgets,
                                    beats_per_bar=beats_per_bar)
    if sum(n.track == "lead" for n in result.note_events) != target:
        raise ValueError("Lead sounding budget is too short for the requested density.")
    return result, counts
