"""Seeded drum performance deviations in score ticks, after rhythm planning."""
from bisect import bisect_right
from collections import defaultdict
from dataclasses import replace
from itertools import accumulate
from statistics import mean

from aimusic.core.core_types import Score
from aimusic.core.rng import RNGKey
from aimusic.core.vocab import SEVEN_EIGHT_ACCENTS


def _voice(pitch, velocity):
    if pitch in (35, 36):
        return "kick"
    if pitch in (37, 38, 40):
        return "ghost" if velocity < 60 else "snare"
    if pitch in (42, 44, 46, 51, 53):
        return "timekeeper"
    if pitch in (41, 43, 45, 47, 48, 50):
        return "tom"
    return "cymbal"


def _prog_touch(voice, drift, power, timing, touch, accent, offbeat):
    """Offsets in milliseconds and MIDI velocity units before amount scaling."""
    if voice == "kick":
        return (.12 * drift + 2 * timing, .5 * power + 5 * touch)
    if voice == "snare":
        return (.6 * drift + 2 + 5 * timing, power + 8 * touch)
    if voice == "ghost":
        return (drift - 2 + 7 * timing, .5 * power + 10 * touch)
    if voice == "timekeeper":
        return (.7 * drift + 6 * timing, power + 9 * touch + (5 if accent else -5 if offbeat else -2))
    if voice == "tom":
        return (.5 * drift + 4 * timing, power + 8 * touch)
    return (.3 * drift + 3 * timing, power + 5 * touch)


def humanize_drums(
    score: Score, key: RNGKey, amount: float, *,
    progressive_rock: bool = False, windows: tuple[dict, ...] = (),
) -> tuple[Score, dict]:
    """Move existing hits within their bars. Keep the original bass pocket as the reference."""
    if not 0 <= amount <= 1:
        raise ValueError("Drum humanization must be between 0 and 1.")
    voices: dict[str, dict[str, object]] = {}
    report = {"amount": amount, "voices": voices}
    drums = sorted((n for n in score if n.track == "drums"), key=lambda n: (n.ton, n.h))
    if not amount or not drums:
        return score, report
    ppq = score.ticks_per_beat
    ticks_ms = ppq * score.tempo_bpm / 60000
    widths = [s.bar_ticks(ppq) for s in score.sections for _ in range(s.bars)]
    if not widths:
        # Fusion without an explicit meter map uses 4/4.
        widths = [4*ppq] * (1 + drums[-1].ton // (4*ppq))
    bars = list(accumulate(widths, initial=0))
    sections = [s for s in score.sections for _ in range(s.bars)]
    steps = ([4 * ppq // s.denominator for s in sections]
             if progressive_rock and sections else [ppq] * len(widths))
    # Keep strokes inside the programmed fill region and out of intentional breaks.
    fill_start = {window["bar"] - 1: window["start"] for window in windows}
    if progressive_rock:
        report["profile"] = "progressive-rock"
    stream = key.derive("drums.humanize")
    feel = stream.derive("pulse").generator()
    hands = {name: stream.derive(name).generator()
             for name in ("kick", "snare", "ghost", "timekeeper", "tom", "cymbal")}
    # A shared, slowly changing pulse keeps the limbs moving together.
    drift = power = 0.
    pulse = {}
    for bar, width in enumerate(widths):
        for beat in range((width + steps[bar] - 1) // steps[bar]):
            drift = .65 * drift + feel.uniform(-3.5, 3.5)
            power = .6 * power + feel.uniform(-4., 4.)
            pulse[bar, beat] = drift, power

    # Each same-key attack owns the space up to the midpoint between onsets.
    # This prevents reordered attacks and stuck notes even in fast rolls.
    following = {}
    latest: dict[int, int] = {}
    for i in reversed(range(len(drums))):
        n = drums[i]
        following[i] = latest.get(n.h)
        latest[n.h] = n.ton
    previous: dict[int, int] = {}
    notes = [n for n in score if n.track != "drums"]
    stats = defaultdict(list)
    for i, n in enumerate(drums):
        bar = bisect_right(bars, n.ton) - 1
        start, end = bars[bar:bar+2]
        beat, phase = divmod(n.ton - start, steps[bar])
        drift, power = pulse[bar, beat]
        velocity = round(n.v * 127)
        voice = _voice(n.h, velocity)
        # Fill replacements must not perturb the timing stream of later bars.
        rng = (stream.derive(f"{bar}.{n.ton - start}.{n.h}").generator()
               if progressive_rock else hands[voice])
        timing = rng.triangular(-1., 1.)
        touch = rng.triangular(-1., 1.)
        if progressive_rock:
            odd = bool(sections and (sections[bar].numerator, sections[bar].denominator) == (7, 8))
            accent = phase == 0 and (beat in SEVEN_EIGHT_ACCENTS if odd else beat == 0)
            ms, dv = _prog_touch(voice, drift, power, timing, touch, accent, phase != 0)
            if n.ton == start or (accent and voice == "kick"):
                ms = 0.
            elif voice == "kick":
                ms = min(2., max(-2., ms))
        elif voice == "kick":
            ms = .28 * drift + 3.5 * timing
            dv = .55 * power + 6 * touch
        elif voice == "snare":
            ms = drift + 7 + 8 * timing
            dv = power + 10 * touch + (3 if beat == 3 else -1)
        elif voice == "ghost":
            ms = drift - 3 + 9 * timing
            dv = .5 * power + 12 * touch
        elif voice == "timekeeper":
            # Wrist accents on the beat, lighter strokes on the returning eighth.
            off = .375 <= phase / ppq < .625
            ms = drift + (9 if off else -2) + 8 * timing
            dv = power + 13 * touch + (-7 if off else 5 if beat % 2 == 0 else -2)
        elif voice == "tom":
            ms = drift - 4 + 7 * timing
            dv = power + 9 * touch
        else:
            ms = .65 * drift + 5 * timing
            dv = power + 6 * touch
        bound = min(22 * ticks_ms, ppq / 12)
        shift = round(amount * max(-bound, min(bound, ms * ticks_ms)))
        lower, upper = start, end - 1
        if bar in fill_start:
            if n.ton < fill_start[bar]:
                upper = min(upper, fill_start[bar] - 1)
            else:
                lower = max(lower, fill_start[bar])
        if n.h in previous:
            lower = max(lower, (previous[n.h] + n.ton)//2 + 1)
        next_onset = following[i]
        if next_onset is not None:
            upper = min(upper, (n.ton + next_onset)//2)
        previous[n.h] = n.ton
        onset = min(upper, max(lower, n.ton + shift))
        strength = max(1, min(59 if voice == "ghost" else 127, round(velocity + amount * dv)))
        # A drum carrying a pitch envelope may require its whole original duration.
        if n.pitch_curve or lower > upper:
            onset = n.ton
        stop = min(end, onset + n.toff - n.ton) if not n.pitch_curve else n.toff
        notes.append(replace(n, ton=onset, toff=stop, v=strength/127))
        stats[voice].append(((onset - n.ton) / ticks_ms, strength, strength - velocity))
    # Preserve full decay wherever the same drum isn't retriggered.
    notes.sort(key=lambda n: (n.ton, n.track, n.h))
    latest.clear()
    for i in reversed(range(len(notes))):
        n = notes[i]
        if n.track != "drums":
            continue
        next_hit = latest.get(n.h, n.toff)
        if n.ton < next_hit < n.toff and not n.pitch_curve:
            notes[i] = replace(n, toff=next_hit)
        latest[n.h] = n.ton
    for voice, values in stats.items():
        shifts, velocities, deltas = zip(*values)
        voices[voice] = dict(hits=len(values), mean_shift_ms=round(mean(shifts), 3),
                                        max_abs_shift_ms=round(max(map(abs, shifts)), 3),
                                        velocity_range=[min(velocities), max(velocities)])
        if progressive_rock:
            voices[voice].update(mean_velocity_change=round(mean(deltas), 3),
                                 max_abs_velocity_change=max(map(abs, deltas)))
    return replace(score, note_events=tuple(notes)), report


def update_drum_audit(score, pulses):
    """Report actual hit counts and peaks in each native pulse after timing changes."""
    widths = [4 * score.ticks_per_beat // s.denominator for s in score.sections
              for _ in range(s.bars * s.numerator)] or [score.ticks_per_beat] * len(pulses)
    ends = list(accumulate(widths))
    for row in pulses:
        row.update(drum_attacks=0, peak_drum_velocity=0)
    for n in score:
        if n.track == "drums":
            row = pulses[bisect_right(ends, n.ton)]
            row["drum_attacks"] += 1
            row["peak_drum_velocity"] = max(row["peak_drum_velocity"], round(n.v * 127))
