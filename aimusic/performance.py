"""Decode and audit a joint bridge path in native musical time."""
from bisect import bisect_right
from collections import Counter
from dataclasses import replace
from itertools import accumulate

from aimusic.core.core_types import BeatState, NoteEvent, Score
from aimusic.core.vocab import Vocabularies
from aimusic.decode import head_pitch_class
from aimusic.harmony import HarmonyChord
from aimusic.planning.performance import CELLS, Performance, motif_for


def _head(state, vocab, harmony, i, edo):
    if harmony:
        return harmony[i].lead_pitch_class(state, vocab, edo)
    return head_pitch_class(state, vocab, edo)


def realize_performance(
    score: Score, path: tuple[BeatState, ...], vocab: Vocabularies, form: Performance,
    harmony: tuple[HarmonyChord, ...], edo: int = 12, *, bends: bool = False,
) -> Score:
    """Realize one head per sounding pulse, with all ornaments inside that pulse."""
    pulses = form.pulses
    ends = list(accumulate(p.ticks for p in pulses))
    notes = []
    for note in score.note_events:
        if note.track == "lead":
            continue
        p = pulses[bisect_right(ends, note.ton)]
        intensity = (p.energy - .5) * (20 if note.track == "drums" else 12)
        notes.append(replace(note, v=max(1/127, min(1., note.v + intensity / 127))))

    low, high = 5 * edo, round(88 * edo / 12)
    last = 6 * edo
    tick = 0
    for i, (state, p) in enumerate(zip(path[:-1], pulses, strict=True)):
        name = motif_for(state, p, vocab)
        cell = p.cell or CELLS[name]
        pc = _head(state, vocab, harmony, i, edo)
        center = round((68 + 12 * p.tension) * edo / 12)
        anchor = min(range(low + (pc - low) % edo, high + 1, edo),
                     key=lambda h: abs(h - (.55 * last + .45 * center)))
        for j, (offset, interval) in enumerate(zip(cell.onsets, cell.intervals, strict=True)):
            start = tick + round(offset * p.ticks)
            stop = cell.onsets[j + 1] if j + 1 < len(cell.onsets) else 1.
            articulation = {"build": .68, "hold": .95 - .18 * p.tension, "resolve": .99}[p.phrasing]
            length = max(1, int((stop - offset) * p.ticks * p.gate * articulation))
            pitch = anchor + round(interval * edo / 12)
            pitch += edo if pitch < low else -edo if pitch > high else 0
            velocity = round(66 + 24 * p.energy + 17 * p.tension + (9 if j == 0 else -4))
            velocity += {"build": j * 3, "hold": 0, "resolve": -j * 5}[p.phrasing]
            velocity = round(velocity * (.5 + .5 * p.lead_level))
            curve: tuple[tuple[int, float], ...] = ()
            if bends and name == "anchor" and length >= 120:
                curve = ((0, -.28), (length // 5, 0.), (length * 3 // 4, .12),
                         (length * 7 // 8, -.08), (length - 1, 0.))
            notes.append(NoteEvent(start, start + length, pitch, velocity / 127, track="lead", pitch_curve=curve))
            last = pitch
        tick += p.ticks
    return replace(score, note_events=tuple(sorted(notes, key=lambda n: (n.ton, n.track, n.h))))


def audit_performance(score, path, vocab, form, harmony, edo=12):
    """Compare the finished score against the plan, including unexpected lead activity."""
    rows = []
    heads = rests = matches = spaces = exact = 0
    notes = sorted((n for n in score.note_events if n.track == "lead"), key=lambda n: n.ton)
    ends = list(accumulate(p.ticks for p in form.pulses))
    drums = [[] for _ in ends]
    backing = [set() for _ in ends]
    for n in score.note_events:
        index = bisect_right(ends, n.ton)
        if index >= len(ends):
            continue
        if n.track == "drums":
            drums[index].append(round(n.v * 127))
        elif n.track != "lead":
            backing[index].add(n.h % edo)
    tick = cursor = 0
    previous_end = 0
    for i, (state, pulse) in enumerate(zip(path[:-1], form.pulses, strict=True)):
        motif = pulse.realized_motif or motif_for(state, pulse, vocab)
        cell = pulse.cell or CELLS[motif]
        stop = tick + pulse.ticks
        begin = cursor
        while cursor < len(notes) and notes[cursor].ton < stop:
            cursor += 1
        actual = notes[begin:cursor]
        target = _head(state, vocab, harmony, i, edo) if cell.onsets else None
        if target is None:
            rests += 1
            spaces += int(not actual and previous_end <= tick)
        else:
            heads += 1
            matches += int(bool(actual) and actual[0].ton == tick and actual[0].h % edo == target)
        fits = len(actual) == len(cell.onsets) and previous_end <= tick and all(
            n.ton == tick + round(offset * pulse.ticks) and n.toff <= stop
            and n.h % edo == (target + round(interval * edo / 12)) % edo
            for n, offset, interval in zip(actual, cell.onsets, cell.intervals))
        exact += int(fits)
        previous_end = max([previous_end] + [n.toff for n in actual])
        chord = vocab.chords.token_for_id(state.chord_id)
        rows.append(dict(pulse=i, section=pulse.section, motif=motif, head_pc=target,
                         hook=pulse.hook, lead_level=pulse.lead_level, keys_level=pulse.keys_level,
                         phrasing=pulse.phrasing, entry=pulse.entry, boundary=state.boundary_lvl,
                         head=vocab.heads.token_for_id(state.head_id).label,
                         groove=vocab.grooves.token_for_id(state.groove_id).label,
                         chord=chord.label, root_attacked=chord.root_pc in backing[i],
                         drum_attacks=len(drums[i]), peak_drum_velocity=max(drums[i], default=0),
                         tension=pulse.tension, energy=pulse.energy, density=pulse.density,
                         planned=len(cell.onsets), actual=len(actual), matched=fits))
        tick = stop
    phrases = [dict(pulse=i, bars=p.phrase_bars, function=p.phrase_function, motif=p.phrase_motif,
                    transform=p.transformation, riff=p.riff)
               for i, p in enumerate(form.pulses) if p.phrase_bars]
    return dict(genre=form.genre, **({"phrases": phrases, "phrase_iterations": form.phrase_iterations}
                                  if phrases else {}), planned_attacks=sum(r["planned"] for r in rows), actual_attacks=len(notes),
                heads=heads, matched_heads=matches, rests=rests, preserved_rests=spaces,
                exact_pulses=exact, total_pulses=len(rows), extra_attacks=len(notes)-cursor,
                motifs=dict(Counter(r["motif"] for r in rows)), pulses=rows)
