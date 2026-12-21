"""Lead and ensemble decisions in structural bridges.

Expand only retained structural candidates, after prior scoring. The model still
sees its original eight tokens. Endpoints stay unchanged for marginal checks.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from math import log

from aimusic.core.core_types import BeatState, Edge, Layer, ScoreSection
from aimusic.core.rng import RNGKey
from aimusic.core.vocab import Vocabularies
from aimusic.planning.fusion_lead_form import FusionLeadSection, schedule_lead_form
from aimusic.planning.graph import SparseGraph
from aimusic.planning.sections import PlanningSection, interpolate_arc


@dataclass(frozen=True)
class Cell:
    # Fractional pulse onsets and semitone offsets from the structural head.
    onsets: tuple[float, ...]
    intervals: tuple[int, ...]


CELLS = {
    "space": Cell((), ()),
    "anchor": Cell((0,), (0,)),
    "lift": Cell((0, .5), (0, 5)),
    "scoop": Cell((0, .75), (0, -2)),
    "fourths": Cell((0, .25, .5), (0, 5, 10)),
    "enclosure": Cell((0, 1/3, 2/3), (0, 1, -1)),
    "pedal": Cell((0, .5), (0, 7)),
    "answer": Cell((0, .5), (0, -5)),
    "sequence": Cell((0, .5, .75), (0, 3, 7)),
}
MOTIFS = {"fusion-prog": ("scoop", "fourths", "enclosure"),
          "progressive-rock": ("pedal", "answer", "sequence")}


@dataclass(frozen=True)
class Pulse:
    section: str
    ticks: int
    tension: float
    energy: float
    density: float
    entry: bool
    ending: bool
    limit: int = 3
    gate: float = 1.0
    accent: float = 0.
    phrasing: str = "hold"
    hook: str = ""
    lead_level: float = 1.
    keys_level: float = 1.
    cell: Cell | None = None
    realized_motif: str = ""
    phrase_function: str = ""
    phrase_motif: str = ""
    transformation: str = ""
    riff: str = ""
    phrase_bars: int = 0


@dataclass(frozen=True)
class Performance:
    genre: str
    pulses: tuple[Pulse, ...]
    ensemble_groove: bool = False
    phrase_iterations: int = 0

    def sections(self) -> tuple[PlanningSection, ...]:
        """Expose default performance curves to the structural scoring terms too."""
        starts = [i for i, pulse in enumerate(self.pulses) if pulse.entry]
        result = []
        for left, right in zip(starts, starts[1:] + [len(self.pulses)]):
            part = self.pulses[left:right]
            result.append(PlanningSection(
                part[0].section, left, right, 3,
                target_tension_arc=tuple(p.tension for p in part) if len(part) > 1 else (part[0].tension,) * 2,
                target_groove_energy_arc=(part[0].energy, part[-1].energy),
            ))
        return tuple(result)


@dataclass(frozen=True)
class PlayingState(BeatState):
    motif: str

    def to_dict(self, vocabularies=None):
        return {**super().to_dict(vocabularies), "motif": self.motif}


def _fusion_flow(pulses, segments, key):
    """Offer short calls across section lines, leaving room for keyboard replies."""
    rng = key.derive("fusion.flow").generator()
    body = segments[:-1] if segments and segments[-1].name == "Final chord" else segments
    widths = [s.numerator for s in body for _ in range(s.bars)]
    count = len(widths)
    ramp = min(12, count // 5)
    # Keys arrive first and linger after the synth. Keep the tonic tag separate.
    offset = remaining = rest = 0
    hook = rng.choice(("lift", "scoop"))
    for bar, width in enumerate(widths):
        edge = min(bar, count - 1 - bar)
        keys = min(1., (edge + 1) / max(1, ramp))
        level = min(1., max(0., (edge + 1 - ramp // 3) / max(1, ramp)))
        energy = pulses[offset].energy
        if level and not rest and not remaining:
            remaining = 1 + int(rng.random() < energy * level)
            if rng.random() < .3:
                hook = "scoop" if hook == "lift" else "lift"
        # Shift the answer one beat later on the last bar of each call.
        start = 1 if remaining == 1 else 0
        for beat in range(width):
            p = pulses[offset]
            active = remaining > 0 and beat in (start, start + 1)
            pulses[offset] = replace(
                p, density=min(.85, p.density * (1.45 + .45 * energy) * level) if active else 0.,
                lead_level=level, keys_level=keys, hook=hook if active else "",
                limit=min(p.limit, 2 if beat == start else 1), accent=.85 if beat == start else .5,
                gate=min(.9, p.gate))
            offset += 1
        if remaining:
            remaining -= 1
            if not remaining:
                rest = rng.choice((1, 1, 2, 3)) + int(energy < .4)
        elif rest:
            rest -= 1
    for i in range(offset, len(pulses)):
        pulses[i] = replace(pulses[i], density=0., lead_level=0.)


def performance_form(
    genre: str, segments: tuple[ScoreSection, ...], density: float, *,
    targets: tuple[PlanningSection, ...] | None = None,
    lead_form: tuple[FusionLeadSection, ...] = (), ticks: int = 480, ensemble_groove: bool = False,
    key: RNGKey = RNGKey(0),
) -> Performance:
    """Use native denominator pulses, including the 7/8 to 4/4 joins."""
    if genre not in MOTIFS or not 0 <= density <= 1:
        raise ValueError("Invalid genre or lead density.")
    if lead_form and tuple(s.bars for s in lead_form) != tuple(s.bars for s in segments):
        raise ValueError("Lead sections must align with the meter map.")
    eligible = schedule_lead_form(lead_form)
    first_bar = 0
    pulses = []
    for index, segment in enumerate(segments):
        length = segment.numerator * segment.bars
        lead = lead_form[index] if lead_form else None
        name = segment.name
        activity = lead.lead_activity if lead else {
            "Intro": .1, "Main riff": .55, "Chorus": .9, "Bridge": .8,
            "Riff reprise": .65, "Final chorus": 1.,
        }.get(name, .8)
        peak = {"Intro": .35, "Bass and keys": .64, "Head": .58, "Solo build": .85,
                "Solo climax": 1., "Final chord": .3}.get(name, .4 + activity * .55)
        for i in range(length):
            bar, beat = divmod(i, segment.numerator)
            phase = i / max(1, length - 1)
            tension = interpolate_arc((.25, peak, .2), i, length) if length > 1 else .2
            energy = peak * (.65 + .35 * phase)
            rate = min(1., density * (1. + .45 * activity if lead else activity))
            # The odd-meter guitar owns 0, 2, 4. Prefer its gaps for lead answers.
            if segment.denominator == 8:
                accent = 1.4 if beat in (1, 5) else -.6
            else:
                accent = 1.65 if beat == 0 else .35 if beat == 2 else -.5
            if genre == "progressive-rock" and name == "Intro" and bar < 3:
                rate = 0.
            limit, gate = 3, 1.
            if lead:
                # Leave room for breathing and distribute hard ceilings before solving.
                if first_bar + bar not in eligible:
                    rate = 0.
                if lead.max_notes_per_bar is not None:
                    base, extra = divmod(lead.max_notes_per_bar, segment.numerator)
                    limit = min(3, base + int((beat * extra) % segment.numerator < extra))
                gate = min(1., lead.max_sounding_beats_per_bar / segment.numerator)
            pulses.append(Pulse(name, ticks * 4 // segment.denominator, tension, energy,
                                rate, i == 0, i == length - 1, limit, gate, accent))
        first_bar += segment.bars
    if targets:
        cursor = 0
        for section in targets:
            if section.start_time != cursor or section.end_time > len(pulses):
                raise ValueError("Section targets must cover the performance in native pulses.")
            length = section.end_time - cursor
            for i in range(length):
                p = pulses[cursor + i]
                energy = (interpolate_arc(section.target_groove_energy_arc, i, length)
                          if section.target_groove_energy_arc else p.energy)
                rate = section.target_density if section.target_density is not None and p.density else p.density
                pulses[cursor + i] = replace(
                    p, section=section.name, entry=i == 0, ending=i == length - 1,
                    tension=interpolate_arc(section.target_tension_arc, i, length), energy=energy, density=rate,
                )
            cursor = section.end_time
        if cursor != len(pulses):
            raise ValueError("Section targets must cover every performance pulse.")
    if ensemble_groove and genre == "fusion-prog" and not lead_form:
        _fusion_flow(pulses, segments, key)
    if ensemble_groove and genre == "progressive-rock":
        # Leave riff downbeats and each fourth bar clear. Give the bridge
        # two recurring opportunities to answer, with an optional ornament.
        offset = 0
        for segment in segments:
            replies = (1, 5) if segment.denominator == 8 else (1, 3)
            for bar in range(segment.bars):
                for beat in range(segment.numerator):
                    pulse = pulses[offset]
                    active = bar % 4 != 3 and beat in replies
                    pulses[offset] = replace(pulse, density=min(.65, pulse.density * 1.35) if active else 0.,
                                             limit=2 if beat == replies[0] else 1, gate=.88,
                                             accent=max(.65, pulse.accent) if active else pulse.accent)
                    offset += 1
    return Performance(genre, tuple(pulses), ensemble_groove)


def motif_for(state: BeatState, pulse: Pulse, vocab: Vocabularies) -> str:
    if isinstance(state, PlayingState):
        return state.motif
    if not pulse.density or not pulse.limit or not pulse.gate or vocab.heads.token_for_id(state.head_id).label == "rest":
        return "space"
    return "anchor"


def _choices(state: BeatState, p: Pulse, genre: str, vocab: Vocabularies):
    """Return a small set of alternatives and their local log potentials."""
    if motif_for(state, p, vocab) == "space":
        return (("space", 0.),)
    groove = vocab.grooves.token_for_id(state.groove_id)
    busy = groove.label.endswith("_16ths") or groove.family == "syncopated"
    cad = vocab.roles.token_for_id(state.role_id).label == "cad"
    gate = min(.97, p.density * (.72 + .45 * p.energy + .18 * busy))
    attack = log(gate) + p.accent
    choices = [("space", log(1 - gate))]
    if p.limit == 1 or p.ending or cad:
        return (*choices, ("anchor", attack))
    motion = min(.9, .08 + .32 * p.energy + .32 * p.tension + .12 * busy)
    if p.phrasing == "build":
        motion = min(.95, motion + .15)
    elif p.phrasing == "resolve":
        motion *= .55
    choices.append(("anchor", attack + log(1 - motion)))
    # Keep the graph sparse: choose a compatible ornament per structural
    # alternative, retaining the anchor and silence as independent choices.
    short, open_cell, fast = MOTIFS[genre]
    if p.hook:
        motif = p.hook
    elif p.limit == 2:
        motif = short if genre == "fusion-prog" or not busy else open_cell
    elif genre == "fusion-prog":
        motif = fast if busy and p.tension > .55 else open_cell if busy or p.energy > .72 else short
    else:
        motif = fast if p.tension > .65 and busy else open_cell if busy or state.boundary_lvl else short
    choices.append((motif, attack + log(motion)))
    return tuple(choices)


def _transition(left: str, right: str, p: Pulse, changed: bool) -> float:
    if p.hook and left in ("lift", "scoop"):
        return .95 if right == "anchor" else -.25
    if p.entry:
        return .45 if right == "anchor" else 0.
    if "space" in (left, right):
        return .15 if left == right else -.12
    if changed:
        return .55 if right == "anchor" else -.15
    if left == right:
        return -.35 if left == "anchor" else .18
    if (left, right) in (("fourths", "enclosure"), ("pedal", "answer"), ("sequence", "answer")):
        return .7
    return .25 if right == "anchor" else 0.


def expand_performance(
    graph: SparseGraph, form: Performance, vocab: Vocabularies, *, offset: int | None = None,
) -> SparseGraph:
    """Lift a whole graph or one Method B leg into the global performance form.

    Structural endpoints retain their exact marginal support. Both legs read the
    shared state's anchor or silence from the same pulse via motif_for. The
    arriving edge owns that choice's score. Only the final endpoint is silent
    by construction, since it lies beyond the last sounding pulse.
    """
    horizon = len(graph.layers) - 1
    if offset is None:
        if len(form.pulses) != horizon:
            raise ValueError("Performance form and bridge horizon disagree.")
        offset = 0
    if offset < 0 or offset + horizon > len(form.pulses):
        raise ValueError("Bridge leg lies outside the performance form.")
    layers = [graph.layers[0]]
    edges, diagnostics = [], []
    previous: dict[BeatState, tuple[tuple[BeatState, float], ...]] = {s: ((s, 0.),) for s in layers[0]}
    for t, (base_edges, rows) in enumerate(zip(graph.edges_by_time, graph.edge_diagnostics_by_time, strict=True)):
        index = offset + t
        p = form.pulses[index + 1] if index + 1 < len(form.pulses) else None
        layer = graph.layers[t + 1]
        current: dict[BeatState, tuple[tuple[BeatState, float], ...]]
        if p is None:
            current = {s: ((s, 0.),) for s in layer}
        elif t + 1 == horizon:
            current = {s: ((s, dict(_choices(s, p, form.genre, vocab))[motif_for(s, p, vocab)]),)
                       for s in layer}
        else:
            current = {s: tuple((PlayingState(**vars(s), motif=m), cost)
                                for m, cost in _choices(s, p, form.genre, vocab)) for s in layer}
        layers.append(Layer(t + 1, tuple(s for choices in current.values() for s, _ in choices)))
        lifted, details = [], []
        for edge, row in zip(base_edges, rows, strict=True):
            for source, _ in previous[edge.source]:
                left = motif_for(source, form.pulses[index], vocab)
                for target, cost in current[edge.target]:
                    delta = 0. if p is None else cost + _transition(
                        left, motif_for(target, p, vocab), p, source.chord_id != target.chord_id)
                    weight = edge.log_weight + delta
                    lifted.append(Edge(t, source, target, weight))
                    details.append(replace(row, source=source, target=target, final_log_weight=weight,
                                           performance_contribution=delta))
        edges.append(tuple(lifted))
        diagnostics.append(tuple(details))
        previous = current
    return SparseGraph(tuple(layers), tuple(edges), replace(graph.diagnostics,
                       layer_sizes=tuple(map(len, layers))), tuple(diagnostics))
