"""Conditional keyboard bridge over the frozen chart, lead and rhythm section."""
from dataclasses import dataclass, replace
from statistics import mean

from aimusic.core.config import SBConfig
from aimusic.core.core_types import BeatState, Edge, EndpointDistribution, Layer, NoteEvent, Score
from aimusic.core.rng import RNGKey
from aimusic.core.vocab import Vocabularies
from aimusic.harmony import HarmonyChord
from aimusic.planning.graph import GraphDiagnostics, SparseGraph
from aimusic.planning.performance import Performance
from aimusic.planning.sb import build_sb_problem, sample_bridge_path, solve_sb


@dataclass(frozen=True)
class Comp(BeatState):
    voicing: str
    pitches: tuple[int, ...]
    rhythm: str
    attacks: tuple[tuple[int, int], ...]  # offset and gate in sixteenths


def _voicings(root, intervals, prog, edo):
    """Rotate chord tones in a bounded keyboard register. Retain power-chord fifths."""
    def step(n):
        return round(n * edo / 12)

    def place(shape, floor):
        low = step(floor)
        pitches = []
        for n in shape:
            pitch = low + (root + step(n) - low) % edo
            pitches.append(pitch)
            low = pitch + 1
        return tuple(pitches)

    # Treat repeated octaves as one pitch class before inverting.
    tones = sorted({n % 12 for n in intervals})
    if prog:
        if len(tones) == 2:
            yield "power", place((0, 7, 0), 53)
            yield "fifth below", place((7, 0, 7), 51)
            yield "open fifth", place((0, 7), 58)
            return
        yield "root position", place(tones, 54)
        yield "inversion", place(tones[1:] + tones[:1], 53)
        yield "spread", place([tones[0], tones[-1], *tones[1:-1]], 49)
    else:
        third, seventh, color = intervals[:3]
        yield "shell", place((third, seventh, color), 48)
        yield "inverted shell", place((seventh, third, color), 50)
        yield "extended", place(tones, 49)
        yield "upper structure", place(tones[2:] + tones[:2], 51)


def _figures(width, prog, entry, last):
    if last:
        return {"resolution": ((0, width),)}
    if width < 5:
        return {"hold": ((0, width),), "stab": ((0, 2),)}
    if prog:
        pivot = {14: 8, 16: 8, 20: 12}.get(width, width//2)
        options = {"pad": ((0, width-1),), "accents": ((0, 3), (pivot, width-pivot-1)),
                   "answer": ((2, pivot-2), (pivot+1, width-pivot-1))}
    else:
        options = {"hold": ((0, min(8, width-1)),),
                   "push": ((0, 2), (width//2+1, 2)),
                   "offbeats": ((2, 2), (width-3, 2)),
                   "answer": ((width//2-1, min(6, width//2)),)}
        if width >= 12:
            options["syncopation"] = ((2, 2), (7, 1), (width-2, 1))
    return {k: v for k, v in options.items() if (not entry or v[0][0] == 0)
            and all(0 < length <= width-pos for pos, length in v)}


def _groove_figure(width, prog, pattern, sync, entry):
    """One complementary attack figure, local to this chord span."""
    if width < 6:
        return {}
    if pattern in ("half-time", "half-time pedal"):
        pos = 0 if entry else width // 2
        return {"late pad": ((pos, width - pos),)}
    displaced = sync or pattern in ("broken funk", "displaced accents")
    first = 0 if entry else 1 if displaced else 2
    last = width - (3 if displaced else 2)
    if last <= first + 1:
        return {}
    return {"riff reply" if prog else "pocket reply": ((first, 2), (last, 2))}


def _groove_score(cell, function, sync, pattern):
    reply = cell.rhythm in ("riff reply", "pocket reply", "late pad")
    offbeat = any(pos % 2 for pos, _ in cell.attacks)
    sparse = len(cell.pitches) <= 3
    busy = sync or pattern in ("driving sixteenths", "sixteenth funk", "broken funk", "displaced accents")
    return (1.1 * reply + .75 * (offbeat == sync) + .8 * (sparse == busy)
            + .9 * (function == "call" and cell.rhythm == "answer")
            + .85 * (function == "resolve" and len(cell.attacks) == 1))


def _motion(a, b, edo):
    """Symmetric closest-voice distance handles changes in chord size."""
    def distance(x, y):
        return mean(min(abs(p-q) for q in y) for p in x)
    return (distance(a, b) + distance(b, a)) * 6 / edo


def _transition(left, right, edo):
    if not isinstance(left, Comp):
        return 0.
    return (-.44 * _motion(left.pitches, right.pitches, edo)
            - 1.45 * (left.pitches == right.pitches)
            - .95 * (left.rhythm == right.rhythm)
            - .35 * (left.voicing == right.voicing))


def _local(cell, ensemble, energy, tension, prog, slot, edo):
    # Compare each attack with the *sounding* lead and the real pocket-delayed bass/kick.
    value = 0.
    for pos, length in cell.attacks:
        start, end = pos*slot, (pos+length)*slot
        lead = [n for n in ensemble if n.track == "lead" and n.ton < end and n.toff > start]
        clash = any(abs(n.h-p) <= edo/12 for n in lead for p in cell.pitches)
        overlap = sum(min(end, n.toff)-max(start, n.ton) for n in lead)/(length*slot)
        rhythm = {n.track for n in ensemble if abs(n.ton-start) <= slot/2}
        lock = "bass" in rhythm and "drums" in rhythm
        value += (.55 if prog else -.38) * lock + .42 * (prog and "guitar" in rhythm)
        value -= 1.3 * clash + overlap * (.7 + .4*(len(cell.pitches)-3))
        if not lead and cell.rhythm == "answer":
            value += .55
    target = 1 + energy * (1 if prog else 2)
    value -= .55 * (len(cell.attacks)-target)**2
    value -= .45 * abs(len(cell.pitches) - (2.7 if prog else 3 + 2*tension))
    return value


def _sustain(cell, ensemble, edo):
    """Hold safe low tones only, keeping at least one voice for the rhythm."""
    if cell.rhythm == "resolution":
        return ()
    lead = [n.h for n in ensemble if n.track == "lead"]
    return tuple(p for p in cell.pitches[:min(2, len(cell.pitches)-1)]
                 if all(abs(p-h) > edo/12 for h in lead))


def bridge_comping(score: Score, path: tuple[BeatState, ...], vocab: Vocabularies,
                   form: Performance, harmony: tuple[HarmonyChord, ...], key: RNGKey,
                   *, edo: int = 12, groove_plan: dict | None = None) -> tuple[Score, dict]:
    """One layer per sounding chord span, splitting bars at every chart change."""
    count = len(form.pulses)
    if not count or len(path) != count+1 or (harmony and len(harmony) != count):
        raise ValueError("Comping requires a complete performance and chord path.")
    original = [n for n in score.note_events if n.track == "comping"]
    if not original:
        return score, {"muted": True, "spans": []}
    backing = [n for n in score.note_events if n.track != "comping"]
    prog = form.genre == "progressive-rock"
    slot = score.ticks_per_beat // 4
    starts = [0]
    for p in form.pulses:
        starts.append(starts[-1] + p.ticks)
    cuts = [0] + [i for i in range(1, count) if path[i].beat_in_bar == 0
                  or (harmony[i] != harmony[i-1] if harmony else path[i].chord_id != path[i-1].chord_id)] + [count]
    layers = [Layer(0, (path[0],))]
    edges: list[tuple[Edge, ...]] = []
    spans: list[tuple[int, int, int, str, float]] = []
    sustained = []
    patterns = [row["pattern"] for row in (groove_plan or {}).get("phrases", ()) for _ in range(row["bars"])]
    bar = -1
    contexts = []
    fallback = {"maj": (4, 11, 2, 7), "min": (3, 10, 2, 7), "7": (4, 10, 9, 2), "dim": (3, 9, 6, 0)}
    for i, j in zip(cuts, cuts[1:]):
        if i == 0 or path[i].beat_in_bar == 0:
            bar += 1
        start, stop = starts[i], starts[j]
        if stop <= original[0].ton:
            continue  # retain the opening keyboard rest
        state = path[i]
        chord = vocab.chords.token_for_id(state.chord_id)
        intervals = harmony[i].intervals if harmony else fallback[chord.quality]
        if not harmony and prog:
            intervals = (0, *intervals[:2], 6 if chord.quality == "dim" else 7)
        label = harmony[i].label if harmony else chord.label
        voices = list(_voicings(chord.root_pc, intervals, prog, edo))
        final = j == count
        if final:
            voices = [voices[0 if prog else 2]]
        entry = form.pulses[i].entry or not spans
        width = (stop-start)//slot
        figures = _figures(width, prog, entry, final)
        function = form.pulses[i].phrase_function
        pattern = patterns[bar] if patterns else ""
        sync = any(vocab.grooves.token_for_id(s.groove_id).family == "syncopated" for s in path[i:j])
        if function and not final:
            figures.update(_groove_figure(width, prog, pattern, sync, entry))
        contexts.append(dict(pattern=pattern, syncopated=sync, function=function) if function else {})
        options = tuple(Comp(state.meter_id, state.beat_in_bar, state.boundary_lvl, state.key_id,
                             state.chord_id, state.role_id, state.head_id, state.groove_id, name, pitches, rhythm, hits)
                        for name, pitches in voices for rhythm, hits in figures.items())
        group = [replace(n, ton=max(0, n.ton-start), toff=n.toff-start, pitch_curve=()) for n in backing
                 if n.ton < stop and n.toff > start and (n.track != "drums" or n.h == 36)]
        energy = mean(p.energy for p in form.pulses[i:j])
        tension = mean(p.tension for p in form.pulses[i:j])
        scores = {c: _local(c, group, energy, tension, prog, slot, edo) for c in options}
        if function and not final:
            for c in options:
                scores[c] += _groove_score(c, function, sync, pattern)
        held = {}
        if form.ensemble_groove:
            for c in options:
                held[c] = _sustain(c, group, edo)
                scores[c] += .65 * len(held[c]) + .6 * (len(c.attacks) > 1)
        sustained.append(held)
        t = len(edges)
        edges.append(tuple(Edge(t, a, b, scores[b]+_transition(a, b, edo))
                           for a in layers[-1] for b in options))
        layers.append(Layer(t+1, options))
        spans.append((i, start, stop, label, energy))
    graph = SparseGraph(tuple(layers), tuple(edges), GraphDiagnostics(tuple(map(len, layers)), ()))
    problem = build_sb_problem(graph, EndpointDistribution(layers[0], (1.,)),
                               EndpointDistribution(layers[-1], (1.,)), SBConfig(horizon_t=len(edges)))
    solution = solve_sb(problem)
    if not solution.trace.converged:
        raise RuntimeError("Comping bridge failed to converge.")
    sample, _ = sample_bridge_path(solution.to_bridge(), key.derive("keyboard.bridge"))
    rows: list[dict] = []
    for (i, start, stop, label, energy), cell, held in zip(spans, sample.path[1:], sustained, strict=True):
        if not isinstance(cell, Comp):
            raise TypeError("Expected a comping state after the initial layer.")
        lower = held.get(cell, ())
        level = form.pulses[i].keys_level
        gain = .38 + .62 * level
        for pitch in lower:
            backing.append(NoteEvent(start+4, stop-12, pitch, (55+17*energy)*gain/127, track="comping"))
        for pos, length in cell.attacks:
            for v, pitch in enumerate(cell.pitches):
                if pitch in lower or (lower and level < .35):
                    continue
                roll = 16*v if cell.rhythm == "resolution" else 0
                tick = start + pos*slot + 4 + roll
                end = min(stop, start + (pos+length)*slot - 3)
                velocity = round((65 if prog else 71) + 19*energy + 5*(pos == 0) - 3*v)
                backing.append(NoteEvent(tick, end, pitch, velocity*gain/127, track="comping"))
        rows.append(dict(pulse=i, chord=label, voicing=cell.voicing, pitches=cell.pitches,
                         rhythm=cell.rhythm, attacks=cell.attacks, **contexts[len(rows)],
                         **({"keys_level": level, "sustained": lower} if form.ensemble_groove else {})))
    return replace(score, note_events=tuple(sorted(backing, key=lambda n: (n.ton, n.track, n.h)))), {
        "iterations": solution.trace.iterations, "spans": rows,
    }
