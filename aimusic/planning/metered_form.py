"""Schrödinger Bridge over the legal pulses of a prescribed meter form."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from aimusic.core.config import SBConfig
from aimusic.core.core_types import BeatState, Edge, EndpointDistribution, Layer
from aimusic.core.rng import RNGKey
from aimusic.core.vocab import Vocabularies
from aimusic.planning.graph import GraphDiagnostics, SparseGraph
from aimusic.planning.sb import SBSolution, build_sb_problem, map_bridge_path, sample_bridge_path, solve_sb
from aimusic.scoring.gttm_features import TransitionWindow
from aimusic.scoring.priors import Prior, PriorContext, PriorQuery, calculate_transition_log_weights


@dataclass(frozen=True)
class FormBar:
    meter: str
    chords: tuple[tuple[int, str], ...]
    section_start: bool = False


def solve_metered_form(
    bars: Sequence[FormBar], *, tonic: int, vocabularies: Vocabularies,
    prior: Prior, key: RNGKey, sample: bool = True,
) -> tuple[tuple[BeatState, ...], SBSolution]:
    """Keep the written bar sequence fixed and choose harmony, grooves and heads."""
    if not bars:
        raise ValueError("A metered form requires at least one bar.")
    key_id = next(token.id for token in vocabularies.keys if token.root_pc == tonic)
    chords = {(token.root_pc, token.quality): token.id for token in vocabularies.chords}
    grooves = tuple(vocabularies.grooves.token_for_label(label).id
                    for label in ("straight_8ths", "syncopated_8ths"))
    heads = tuple(vocabularies.heads.token_for_label(label).id for label in ("root", "third", "fifth"))
    hold = vocabularies.roles.token_for_label("hold").id
    change = vocabularies.roles.token_for_label("change").id
    layers: list[Layer] = []
    previous_chords: tuple[int, ...] = ()
    for bar in bars:
        meter = vocabularies.meters.token_for_label(bar.meter)
        chord_ids = tuple(dict.fromkeys(chords[choice] for choice in bar.chords))
        if not chord_ids:
            raise ValueError("Each bar requires at least one chord candidate.")
        if (not layers or bar.section_start) and len(chord_ids) != 1:
            raise ValueError("Opening and section-entry bars require a fixed chord.")
        for pulse in range(meter.beats_per_bar):
            boundary = 3 if pulse == 0 and bar.section_start else int(pulse in meter.strong_beats)
            candidates: list[BeatState] = []
            for chord_id in chord_ids:
                roles: tuple[int, ...]
                if pulse:
                    roles = (hold,)
                elif bar.section_start or not previous_chords:
                    roles = (change,)
                else:
                    roles = tuple(dict.fromkeys(hold if prev == chord_id else change for prev in previous_chords))
                candidates.extend(BeatState(meter.id, pulse, boundary, key_id, chord_id, role, head, groove)
                                  for role in roles for groove in grooves for head in heads)
            layers.append(Layer(len(layers), tuple(candidates if layers else candidates[:1])))
        previous_chords = chord_ids
    if len(previous_chords) != 1:
        raise ValueError("The closing bar requires a fixed chord.")

    last = layers[-1].states[0]
    terminal = BeatState(last.meter_id, 0, 2, key_id, last.chord_id, change, heads[0], grooves[0])
    layers.append(Layer(len(layers), (terminal,)))
    queries = []
    windows = []
    for i, (source, target) in enumerate(zip(layers, layers[1:])):
        right = layers[i + 2].states[0] if i + 2 < len(layers) else None
        closing_edge = i == len(layers) - 2
        for prev in source.states:
            for nxt in target.states:
                # Harmony and groove may change only at written bar boundaries.
                if nxt.beat_in_bar and (prev.chord_id, prev.groove_id) != (nxt.chord_id, nxt.groove_id):
                    continue
                if (not nxt.beat_in_bar and not closing_edge and nxt.boundary_lvl < 3
                        and nxt.role_id != (hold if prev.chord_id == nxt.chord_id else change)):
                    continue
                queries.append(PriorQuery(prev, nxt, i, PriorContext(history=(prev,), future_hints=(terminal,))))
                windows.append(TransitionWindow(left_state=prev, right_state=right))
    weights = calculate_transition_log_weights(queries, prior=prior, windows=windows,
                                               meters=vocabularies.meters.id_map, vocabularies=vocabularies, edo=12)
    grouped_edges: list[list[Edge]] = [[] for _ in layers[:-1]]
    for query, weight in zip(queries, weights):
        grouped_edges[query.time_index].append(Edge(query.time_index, query.prev_state, query.next_state, weight))
    graph = SparseGraph(tuple(layers), tuple(tuple(group) for group in grouped_edges),
                        GraphDiagnostics(tuple(len(layer) for layer in layers), ()))
    problem = build_sb_problem(graph, EndpointDistribution(layers[0], (1.0,)),
                               EndpointDistribution(layers[-1], (1.0,)), SBConfig(horizon_t=len(layers) - 1))
    solution = solve_sb(problem)
    if not solution.trace.converged:
        raise RuntimeError("The bridge for the metered arrangement did not converge.")
    bridge = solution.to_bridge()
    if sample:
        sampled, _ = sample_bridge_path(bridge, key)
        return sampled.path, solution
    path, _ = map_bridge_path(bridge)
    return path, solution
