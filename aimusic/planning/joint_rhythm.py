"""Conditional bass and kit bridge on a frozen structural and lead path."""
from dataclasses import dataclass, replace
from statistics import mean

from aimusic.core.config import SBConfig
from aimusic.core.core_types import BeatState, Edge, EndpointDistribution, Layer, NoteEvent, Score
from aimusic.core.rng import RNGKey
from aimusic.core.vocab import Vocabularies
from aimusic.harmony import HarmonyChord
from aimusic.planning.graph import GraphDiagnostics, SparseGraph
from aimusic.planning.performance import Performance
from aimusic.planning.groove_form import Pattern, plan_grooves
from aimusic.planning.sb import build_sb_problem, sample_bridge_path, solve_sb


@dataclass(frozen=True)
class Pair(BeatState):
    bass: str
    kit: str
    notes: tuple[int, ...]
    kicks: tuple[int, ...]


@dataclass(frozen=True)
class Bar:
    pulse: int
    tick: int
    width: int                 # sixteenth slots
    stride: int                # slots per native pulse
    anchors: tuple[int, ...]
    riff: tuple[int, ...]
    energy: float
    tension: float
    busy: float
    lead: float
    entry: bool
    ending: bool
    prog: bool
    change: bool
    tonic_tag: bool
    funk: bool = False
    pattern: Pattern | None = None
    meter: str = ""
    grouping: tuple[int, ...] = ()
    comp: tuple[int, ...] = ()


def _bars(score, path, vocab, form, harmony, *, funk=False):
    if len(path) != len(form.pulses) + 1 or (harmony and len(harmony) != len(path) - 1):
        raise ValueError("Joint rhythm needs one state per pulse plus the terminal state.")
    tick = i = 0
    slot = score.ticks_per_beat // 4
    prog = form.genre == "progressive-rock"
    if funk and prog:
        raise ValueError("The funk backbeat requires fusion in 4/4 or 5/4.")
    guitar = {n.ton for n in score.note_events if n.track == "guitar"}
    comping = {n.ton for n in score.note_events if n.track == "comping"}
    lead = [n for n in score.note_events if n.track == "lead"]
    while i < len(form.pulses):
        meter = vocab.meters.token_for_id(path[i].meter_id).label
        if meter not in {"4/4", "5/4", "7/8"}:
            raise ValueError(f"Unsupported joint rhythm meter: {meter}")
        groups = {"7/8": (0, 4, 8), "5/4": (0, 12), "4/4": (0, 8)}[meter]
        if funk:
            if meter == "7/8":
                raise ValueError("The funk backbeat requires fusion in 4/4 or 5/4.")
            groups = (0, 8)
        count = int(meter.split("/")[0])
        stop = i + count
        pulses = form.pulses[i:stop]
        if (len(pulses) != count or any(s.beat_in_bar != j or s.meter_id != path[i].meter_id
                                        for j, s in enumerate(path[i:stop]))):
            raise ValueError("Joint rhythm requires complete bars on the preset meter map.")
        stride = pulses[0].ticks // slot
        width = count * stride
        changes = {(j-i)*stride for j in range(i+1, stop)
                   if (harmony[j] != harmony[j-1] if harmony else path[j].chord_id != path[j-1].chord_id)}
        riff = tuple(j for j in range(width) if tick + j*slot in guitar)
        heads = sorted(groups)
        grouping = tuple((b - a) // stride for a, b in zip(heads, heads[1:] + [width]))
        comp = tuple(j for j in range(width) if tick + j*slot in comping)
        grooves = [vocab.grooves.token_for_id(s.groove_id) for s in path[i:stop]]
        occupancy = sum(max(0, min(tick + width*slot, n.toff) - max(tick, n.ton)) for n in lead)
        yield Bar(i, tick, width, stride, tuple(sorted(set(groups) | changes)), riff,
                  mean(p.energy for p in pulses), mean(p.tension for p in pulses),
                  mean(min(1., g.subdivision / 20 + .2 * (g.family == "syncopated")) for g in grooves),
                  min(1., occupancy / (width*slot)), pulses[0].entry,
                  pulses[-1].ending or (path[stop].boundary_lvl >= 2 and
                  vocab.roles.token_for_id(path[stop].role_id).label == "cad"), prog,
                  stop < len(form.pulses) and path[stop-1].chord_id != path[stop].chord_id,
                  pulses[0].section == "Final chord" and not prog, funk,
                  meter=meter, grouping=grouping, comp=comp)
        tick += width*slot
        i = stop


def _candidates(bar: Bar, state: BeatState, final: bool):
    # Cross bass and kit figures before solving. Every pair keeps group heads
    # and harmonic changes. The guitar may place attacks outside the groups.
    w = bar.width
    anchors = set(bar.anchors)
    riff = set(bar.riff) or anchors
    sync = {3, w-3} if not bar.prog else {2, w-4}
    bass = {"sustain": set(), "lock": riff - anchors if bar.prog else {6, w-2},
            "reply": sync, "climb": {5, 7, w-2}, "approach": {6, w-1}}
    if not bar.change:
        del bass["approach"]
    kits = {"pocket": set(), "push": {3, w-3}, "drive": riff - anchors if bar.prog else {6, w-2}}
    if not kits["drive"]:
        kits["drive"] = {w-2}
    if bar.ending and not final:
        kits["fill"] = {w-5}
    if bar.funk:
        # Keep 1 and 3 grounded. In five, push back into the next downbeat.
        kits["pocket"] = {18} if w == 20 else {10}
        if "fill" in kits:
            kits["fill"] = {16} if w == 20 else {10}
    if final:
        bass, kits = {"resolve": set()}, {"land": set()}
        if bar.tonic_tag:
            anchors = {0}
    if bar.pattern:
        bass = {name: slots | set(bar.pattern.bass) for name, slots in bass.items()}
        kits = {name: slots | set(bar.pattern.kick) for name, slots in kits.items()}
    for b, extra in bass.items():
        for k, hits in kits.items():
            yield Pair(state.meter_id, state.beat_in_bar, state.boundary_lvl, state.key_id,
                       state.chord_id, state.role_id, state.head_id, state.groove_id,
                       b, k, tuple(sorted(anchors | extra)), tuple(sorted(anchors | hits)))


def _score(bar: Bar, pair: Pair, prev: BeatState) -> float:
    bass, kick = set(pair.notes), set(pair.kicks)
    together = len(bass & kick) / len(bass | kick)
    lock = .88 if bar.prog else .55 + .22 * bar.lead
    target = 1 + 2.5 * bar.energy + bar.busy - 1.5 * bar.lead
    extras = len(bass) + len(kick) - 2 * len(bar.anchors)
    value = -5 * (together - lock)**2 - .33 * (extras - target)**2
    if bar.riff:
        value += .65 * len((bass & kick) & (set(bar.riff) - set(bar.anchors)))
    if pair.bass == "climb":
        value += .8 - 4 * bar.lead - int(bar.prog)
    if pair.bass == "approach":
        value += bar.tension + .8 * bar.ending
    if pair.kit == "fill":
        value += 1.2 + bar.energy - 2 * bar.lead
    if pair.kit == "drive":
        value += bar.busy + bar.energy - 1
    if bar.entry:
        value += together
    if isinstance(prev, Pair) and not bar.entry:
        value += (.45 if pair.kit != "fill" else -4) * (prev.kit == pair.kit) - 1.5 * (prev.bass == pair.bass)
        if prev.kit == "fill":
            value += 1.2 * (pair.kit == "pocket")
        if prev.bass == "climb":
            value += .7 * (pair.bass == "sustain")
    return value


def _backbeats(bar: Bar) -> tuple[int, ...]:
    """Snare slots exactly as the renderer places them (a test keeps the two in step)."""
    if bar.pattern:
        return bar.pattern.snare
    if bar.funk:
        return (4, 12)
    return {14: (4, 10), 16: (4, 12), 20: (4, 14) if bar.prog else (8, 16)}[bar.width]


def _planned_hats(bar: Bar) -> tuple[int, ...]:
    return bar.pattern.hats if bar.pattern else tuple(range(0, bar.width, 2))


def _rhythm_view(bar: Bar, pair: Pair, rhythm):
    """The bar a candidate would play, in the learned prior's feature space."""
    anchors = set(bar.anchors)
    kick = {s: ((104 if s in anchors else 89) if bar.funk else (96 if s in anchors else 78))
            for s in pair.kicks}
    bass = {s: 93 if s in anchors else 74 for s in pair.notes}
    return rhythm.features(
        bar.meter, bar.grouping, kick=pair.kicks, bass=pair.notes, snare=_backbeats(bar),
        hats=_planned_hats(bar), guitar=bar.riff, comping=bar.comp,
        velocities={"kick": kick, "bass": bass})


def _plan(bars, path, key, rhythm=None):
    layers = [Layer(0, (path[0],))]
    edges = []
    for i, bar in enumerate(bars):
        pairs = tuple(_candidates(bar, path[bar.pulse], i == len(bars)-1))
        if rhythm is None:
            edges.append(tuple(Edge(i, a, b, _score(bar, b, a)) for a in layers[-1] for b in pairs))
        else:
            # The learned term only re-weights edges that already exist.
            now = {b: _rhythm_view(bar, b, rhythm) for b in pairs}
            before = {a: _rhythm_view(bars[i-1], a, rhythm) if i and isinstance(a, Pair) else None
                      for a in layers[-1].states}
            edges.append(tuple(
                Edge(i, a, b, _score(bar, b, a)
                     + (0. if b.kit == "land" else rhythm.score(now[b], before[a]).total))
                for a in layers[-1] for b in pairs))
        layers.append(Layer(i+1, pairs))
    graph = SparseGraph(tuple(layers), tuple(edges), GraphDiagnostics(tuple(map(len, layers)), ()))
    problem = build_sb_problem(graph, EndpointDistribution(layers[0], (1.,)),
                               EndpointDistribution(layers[-1], (1.,)), SBConfig(horizon_t=len(bars)))
    solution = solve_sb(problem)
    if not solution.trace.converged:
        raise RuntimeError("Joint rhythm bridge failed to converge.")
    sample, _ = sample_bridge_path(solution.to_bridge(), key.derive("joint-rhythm"))
    return sample.path[1:], solution.trace.iterations


def joint_rhythm(
    score: Score, path: tuple[BeatState, ...], vocab: Vocabularies, form: Performance,
    harmony: tuple[HarmonyChord, ...], key: RNGKey, *, pocket_ms: float = 0., edo: int = 12,
    funk: bool = False, groove_mode: str = "current",
    fill_mode: str = "current", fill_humanize: float = 0., rhythm_prior=None,
) -> tuple[Score, dict]:
    """Generate both rhythm tracks together without resampling the lead or harmony."""
    bars = list(_bars(score, path, vocab, form, harmony, funk=funk))
    if groove_mode not in ("current", "autonomous"):
        raise ValueError("Unknown groove mode.")
    progression = {}
    if groove_mode == "autonomous":
        patterns, progression = plan_grooves(bars, key, rhythm_prior)
        bars = [replace(bar, pattern=p) for bar, p in zip(bars, patterns, strict=True)]
    pairs, iterations = _plan(bars, path, key, rhythm_prior)
    slot = score.ticks_per_beat // 4
    offset = round(pocket_ms * score.tempo_bpm * score.ticks_per_beat / 60000)
    tracks = {n.track for n in score.note_events}
    notes = [n for n in score.note_events if n.track not in ("bass", "drums")]
    rng = key.derive("joint-rhythm.velocity").generator()
    rows = []
    if abs(offset) > slot / 2:
        raise ValueError("Bass and kick offset must stay within half a sixteenth.")

    def step(interval):
        return round(interval * edo / 12)

    def chord_at(i):
        return vocab.chords.token_for_id(path[i].chord_id)

    for number, (bar, pair) in enumerate(zip(bars, pairs, strict=True), 1):
        w = bar.width
        closing = pair.kit == "land"
        tag = closing and bar.tonic_tag
        level = round(18 * bar.energy)
        def hit(track, pitch, pos, slots, velocity, delay=0, curve=False):
            if track not in tracks:
                return
            start = max(0, bar.tick + pos * slot + delay)
            stop = min(start + round(slots * slot), bar.tick + w * slot + min(0, offset))
            bend = ()
            if curve and stop - start >= 240:
                bend = ((0, -.32), ((stop-start)//4, 0.), ((stop-start)*3//4, .12), (stop-start-1, 0.))
            v = max(28, min(122, velocity + rng.randint(-3, 3)))
            notes.append(NoteEvent(start, stop, pitch, v/127, track=track, pitch_curve=bend))

        for j, pos in enumerate(pair.notes):
            index = bar.pulse + pos // bar.stride
            chord = chord_at(index)
            fifth = harmony[index].fifth if harmony else 6 if chord.quality == "dim" else 7
            accent = pos in bar.anchors
            pc = chord.root_pc
            high = pair.bass == "climb" and not accent
            if pair.bass == "approach" and pos == w-1:
                pc = chord_at(bar.pulse + w//bar.stride).root_pc - step(1)
            elif high:
                third = 3 if chord.quality in ("min", "dim") else 4
                pc += step(third if pos == 5 else fifth)
            elif not accent or (bar.prog and pos == 8 and w == 14 and index > 0
                                and path[index].chord_id == path[index-1].chord_id):
                pc += step(fifth)
            center = step(50 if high else 37)
            pitch = center + (pc - center + edo//2) % edo - edo//2
            space = (pair.notes[j+1] if j+1 < len(pair.notes) else w) - pos
            duration = space * (.96 if pair.bass in ("sustain", "resolve") or high else
                                .76 if accent else .52)
            hit("bass", pitch, pos, duration, (93 if accent else 74) + level, offset,
                high and not bar.prog and edo == 12)
        for pos in pair.kicks:
            strength = (104 if pos in bar.anchors else 89) if funk else (96 if pos in bar.anchors else 78)
            hit("drums", 36, pos, .48, strength + level, offset)
        if bar.entry or closing or (number > 1 and pairs[number-2].kit == "fill"):
            hit("drums", 49, 0, 3, 90 + level)
        if not tag:
            backbeats = {14: (4, 10), 16: (4, 12), 20: (4, 14) if bar.prog else (8, 16)}[w]
            if funk:
                backbeats = (4, 12)
            if bar.pattern:
                backbeats = bar.pattern.snare
            fill_at = w-3 if pair.kit == "fill" else w
            for pos in backbeats:
                if pos < fill_at:
                    rim = not funk and not bar.prog and bar.energy < .43
                    hit("drums", 37 if rim else 38, pos, .6, 91+level, 5)
            if pair.kit in ("push", "drive"):
                ghost = next((x for x in (7, 9, 3) if x not in pair.kicks and x < fill_at), None)
                if ghost is not None:
                    hit("drums", 38, ghost, .35, 32 + level//2)
            if bar.pattern:
                for pos in bar.pattern.hats:
                    if pos < fill_at:
                        strength = 72 if pos in bar.anchors else 55 if pos % 2 == 0 else 38
                        hit("drums", 51 if bar.prog and bar.energy > .7 else 42, pos, .85, strength + level)
            elif funk:
                for pos in range(0, w, 2):
                    strength = 72 if pos % 4 == 0 else 61 if pos == w-2 else 52
                    hit("drums", 42, pos, .85, strength + level)
            for pos in range(0 if funk or bar.pattern else fill_at):
                index = bar.pulse + pos // bar.stride
                groove = vocab.grooves.token_for_id(path[index].groove_id)
                if pos % 2 and (pair.kit != "drive" or groove.subdivision < 16):
                    continue
                if pos == 0 and (bar.entry or closing):
                    continue
                pitch = 51 if bar.energy > .68 else 42
                if pos == w-2 and pair.kit == "push":
                    pitch = 46
                hit("drums", pitch, pos, .85, (62 if pos in bar.anchors else 49 if pos % 2 == 0 else 37) + level)
            if pair.kit == "fill":
                for j, pitch in enumerate((50, 47, 45)):
                    hit("drums", pitch, w-3+j, .75, 67 + level + 6*j)
        rows.append(dict(bar=number, bass=pair.bass, kit=pair.kit, bass_slots=pair.notes,
                         kick_slots=pair.kicks, shared=sorted(set(pair.notes) & set(pair.kicks))))
        if rhythm_prior is not None and not closing:
            now = _rhythm_view(bar, pair, rhythm_prior)
            before = _rhythm_view(bars[number-2], pairs[number-2], rhythm_prior) if number > 1 else None
            scored = rhythm_prior.raw_score(now, before)  # unweighted, for audit
            rows[-1]["rhythm"] = dict(
                groove=now.groove, logp=round(scored.total, 4), head_levels=now.head_levels,
                lock_bin=now.lock_bin, shared_bin=now.shared_bin, anticipation_bin=now.anticipation_bin,
                factors={name: round(v, 4) for name, v, _ in scored.parts},
                depth={name: d for name, _, d in scored.parts})
    result = replace(score, note_events=tuple(sorted(notes, key=lambda n: (n.ton, n.track, n.h))))
    if fill_mode not in ("current", "autonomous"):
        raise ValueError("Unknown fill mode.")
    fills = {}
    if fill_mode == "autonomous" and "drums" in tracks:
        from aimusic.planning.drum_fills import apply_fills
        result, fills = apply_fills(result, bars, key, fill_humanize, offset)
    return result, dict(
        **({"fill_plan": fills} if fills else {}),
        mode="conditional", iterations=iterations, bars=rows,
        **({"groove_plan": progression} if progression else {}), **({"funk": True} if funk else {}),
        **({"rhythm_prior": rhythm_prior.describe()} if rhythm_prior is not None else {}))
