"""Chart-specific melodic fragments solved over a fixed backing arrangement."""

from __future__ import annotations

from dataclasses import dataclass, replace
from itertools import accumulate

from aimusic.core.core_types import BeatState, Edge, EndpointDistribution, Layer, NoteEvent, Score
from aimusic.core.rng import RNGKey
from aimusic.core.vocab import Vocabularies
from aimusic.harmony import harmony_pulses
from aimusic.planning.graph import GraphDiagnostics, SparseGraph
from aimusic.planning.sb import build_sb_problem, sample_bridge_path, solve_sb, solved_bridge_from_solution

MELODIC_RULE_CHARTS = ("major-ii-v-i", "minor-line-cliche", "modal-vamp", "modal-vamp-iv")


@dataclass(frozen=True)
class Fragment:
    # Onsets are in sixteenth-note units. Pitches are in concert MIDI register.
    onsets: tuple[int, ...]
    pitches: tuple[int, ...]


def _major_fragments(bar: int, width: int) -> tuple[Fragment, ...]:
    phase = bar % 4
    if phase == 0:
        return (
            Fragment((0, 2, 4, width - 2), (77, 81, 76, 72)),
            Fragment((0, 4, 6, width - 2), (77, 76, 74, 72)),
            Fragment((2, 6, width - 2), (77, 74, 72)),
        )
    if phase == 1:
        return (
            Fragment((0, 2, 4, 8), (71, 74, 77, 80)),
            Fragment((0, 4, 7, 10), (71, 69, 77, 74)),
            Fragment((0, 5, 8), (71, 80, 77)),
        )
    if phase == 2:
        return (
            Fragment((0, 3, 6, 10), (76, 79, 83, 81)),
            Fragment((0, 4, 8), (71, 72, 76)),
            Fragment((0, 6), (76, 74)),
        )
    return (
        Fragment((0, 5), (76, 72)),
        Fragment((2, 6, 10), (79, 76, 72)),
        Fragment((0, 4, 8), (72, 71, 76)),
    )


def _line_fragments(bar: int) -> tuple[Fragment, ...]:
    guide = (81, 80, 79, 78)[bar % 4]
    return (
        Fragment((0, 4, 7), (guide, 76, 72)),
        Fragment((0, 5, 8, 10), (guide, 76, 72, 76)),
        Fragment((0, 6, 10), (guide, 76, 72)),
    )


def _modal_fragments(bar: int, width: int, chart: str) -> tuple[Fragment, ...]:
    # Three distinct cells, including a pair of stacked fourths (G–C–F).
    cells = (
        ((74, 77, 79), (76, 79, 81)),
        ((67, 72, 77), (69, 74, 79)),
        ((76, 79, 81), (77, 81, 83)),
    )
    # Dm raises the response by a step within D Dorian. Eb7 shifts the
    # whole shape up a semitone, while G7 keeps the pitches in D Dorian.
    shift = int(bar % 2 == 1 and chart == "modal-vamp")
    return tuple(
        Fragment(shape + tuple(width // 2 + onset for onset in shape),
                 tuple(pitch + shift for pitch in opening + response))
        for opening, response in cells
        for shape in ((0, 2, 4), (0, 3, 5), (1, 3, 5))
    )


def _transition_allowed(chart: str, bar: int, source: Fragment, target: Fragment) -> bool:
    if chart == "major-ii-v-i" and bar % 4 == 1:
        return source.pitches[-1] - target.pitches[0] == 1
    if chart == "minor-line-cliche" and bar % 4 != 0:
        return source.pitches[0] - target.pitches[0] == 1
    if chart.startswith("modal-vamp") and bar % 2 == 1:
        shift = int(chart == "modal-vamp")
        return (source.onsets[:3] == target.onsets[:3]
                and tuple(p + shift for p in source.pitches[:3]) == target.pitches[:3])
    return True


def apply_melodic_rules(
    score: Score, path: tuple[BeatState, ...], vocabularies: Vocabularies, *,
    chart: str, key: RNGKey,
) -> Score:
    """Sample a lead-only bridge over playable fragments on the preset note grid."""
    if chart not in MELODIC_RULE_CHARTS:
        raise ValueError(f"No structured melodic rules for {chart!r}.")
    tick_width = score.ticks_per_beat // 4
    if score.sections:
        bars = tuple((section.numerator, section.bar_ticks(score.ticks_per_beat) // tick_width)
                     for section in score.sections for _ in range(section.bars))
        first_lead_bar = 3  # Same opening space as the progressive-rock lead.
    else:
        bars = ((4, 16),) * ((len(path) - 1) // 4)
        first_lead_bar = 0

    harmony = harmony_pulses(chart, (pulses for pulses, _ in bars))
    bar_pulses = tuple(accumulate((pulses for pulses, _ in bars), initial=0))
    bar_slots = tuple(accumulate((width for _, width in bars), initial=0))
    notes = [note for note in score.note_events if note.track != "lead"]
    rest_head = vocabularies.heads.token_for_label("rest").id

    # These BeatStates are private solver node keys. Their head field stores
    # a unique fragment ID and never enters the trained vocabulary or export.
    start = BeatState(0, 0, 0, 0, 0, 0, 0, 0)
    layers = [Layer(0, (start,))]
    fragments: dict[BeatState, Fragment] = {}
    transitions: list[tuple[Edge, ...]] = []
    for bar in range(first_lead_bar, len(bars)):
        pulses, width = bars[bar]
        if chart == "major-ii-v-i":
            candidates = _major_fragments(bar, width)
        elif chart == "minor-line-cliche":
            candidates = _line_fragments(bar)
        else:
            candidates = _modal_fragments(bar, width, chart)
        states = tuple(replace(start, head_id=len(fragments) + i + 1) for i in range(len(candidates)))
        fragments.update(zip(states, candidates))
        time = len(layers) - 1
        edges = []
        for target, candidate in zip(states, candidates):
            pulse_indices = (bar_pulses[bar] + onset * pulses // width for onset in candidate.onsets)
            matches = sum(
                path[i].head_id != rest_head
                and pitch % 12 == harmony[i].lead_pitch_class(path[i], vocabularies)
                for i, pitch in zip(pulse_indices, candidate.pitches)
            )
            internal_leaps = sum(max(0, abs(a - b) - 5) for a, b in zip(candidate.pitches, candidate.pitches[1:]))
            local_score = 0.38 * matches - 0.14 * internal_leaps
            for source in layers[-1].states:
                previous = fragments.get(source)
                if previous is not None and not _transition_allowed(chart, bar, previous, candidate):
                    continue
                leap = 0 if previous is None else abs(previous.pitches[-1] - candidate.pitches[0])
                repeat_penalty = 0.35 if previous == candidate else 0.0
                edges.append(Edge(time, source, target, local_score - 0.11 * leap - repeat_penalty))
        layers.append(Layer(time + 1, states))
        transitions.append(tuple(edges))

    end = replace(start, head_id=len(fragments) + 1)
    time = len(layers) - 1
    transitions.append(tuple(Edge(time, state, end, 0.0) for state in layers[-1].states))
    layers.append(Layer(time + 1, (end,)))
    graph = SparseGraph(tuple(layers), tuple(transitions), GraphDiagnostics(tuple(map(len, layers)), ()))
    problem = build_sb_problem(graph, EndpointDistribution(layers[0], (1.0,)),
                               EndpointDistribution(layers[-1], (1.0,)))
    bridge = solved_bridge_from_solution(solve_sb(problem))
    result, _ = sample_bridge_path(bridge, key.derive("structured-melody"))
    for bar, state in enumerate(result.path[1:-1], first_lead_bar):
        fragment = fragments[state]
        width = bars[bar][1]
        ends = fragment.onsets[1:] + (width,)
        for i, (onset, next_onset, pitch) in enumerate(zip(fragment.onsets, ends, fragment.pitches)):
            start_tick = (bar_slots[bar] + onset) * tick_width
            duration = min(3.75 if i == 0 else 2.5, next_onset - onset - 0.12)
            notes.append(NoteEvent(start_tick, start_tick + round(duration * tick_width), pitch,
                                   (96 if i == 0 else 85) / 127, track="lead"))
    return replace(score, note_events=tuple(sorted(notes, key=lambda note: (note.ton, note.track, note.h))))
