"""Lead, bass and keyboard realization for the developed 12-EDO fusion preset."""

from bisect import bisect_left
from dataclasses import replace
from math import pi, sin

from aimusic.core.core_types import NoteEvent, Score
from aimusic.core.rng import RNGKey
from aimusic.harmony import HarmonyChord
from aimusic.planning.fusion_lead_form import FusionLeadSection


_LEAD_RHYTHMS = (
    (tuple(i / 4 for i in range(8)), 2.0),
    (tuple(.25 + i / 6 for i in range(12)), 7 / 3),
    (tuple(i / 4 for i in range(10)), 2.5),
    (tuple(.25 + i / 6 for i in range(10)), 2.0),
    (tuple(i / 6 for i in range(6)), 1.0),
)
_SCALES = {
    "Dm7": ((0, 2, 3, 5, 7, 9, 10), (2, 3, 9)),
    "G7": ((0, 2, 4, 5, 7, 9, 10), (4, 9, 10)),
    "Cmaj7": ((0, 2, 4, 5, 7, 9, 11), (2, 4, 11)),
    "Cm9": ((0, 2, 3, 5, 7, 8, 10), (2, 3, 10)),
    "Gm7": ((0, 1, 3, 5, 7, 8, 10), (3, 5, 10)),
    "C7#11": ((0, 2, 4, 6, 7, 9, 10), (6, 9, 4)),
    "Fm9": ((0, 2, 3, 5, 7, 9, 10), (9, 2, 3)),
    "Bb13": ((0, 2, 4, 5, 7, 9, 10), (9, 4, 10)),
    "Ebmaj9#11": ((0, 2, 4, 6, 7, 9, 11), (6, 2, 11)),
    "G7alt": ((0, 1, 3, 4, 6, 8, 10), (4, 8, 1)),
    "Cmaj9#11": ((0, 2, 4, 6, 7, 9, 11), (6, 2, 4)),
}
_VAMP_VOICINGS = (
    (52, 58, 62, 66, 69),  # C13#11
    (54, 57, 61, 62),      # Dmaj7 over the C pedal
    (54, 57, 60, 64),      # F#m7b5 over C
    (52, 57, 62, 67),      # E–A–D–G
    (54, 59, 64, 69),      # F#–B–E–A
)
FUSION_FINALE_CHORD = "Cmaj9#11"
FUSION_FINALE_FORM = (
    FusionLeadSection("Intro", 8, 0),
    FusionLeadSection("Head", 24, .5, max_notes_per_bar=4),
    FusionLeadSection("Bass and keys", 24, .25, max_phrase_bars=1, max_notes_per_bar=3),
    FusionLeadSection("Solo build", 8, .75, max_phrase_bars=3, max_notes_per_bar=7),
    FusionLeadSection("Solo climax", 16, 1.0, max_phrase_bars=8),
)


def _in_register(pc: int, target: int, low: int, high: int) -> int:
    return min((pitch for pitch in range(low, high + 1) if pitch % 12 == pc),
               key=lambda pitch: abs(pitch - target))


def _sorted_score(score: Score, notes: list[NoteEvent]) -> Score:
    return replace(score, note_events=tuple(sorted(notes, key=lambda n: (n.ton, n.track, n.h))))


def develop_fusion_lead(
    score: Score, chords: tuple[HarmonyChord, ...], key: RNGKey, *, beats_per_bar: int = 4,
) -> Score:
    rng = key.derive("fusion-development.lead").generator()
    beat = score.ticks_per_beat
    notes = [n for n in score.note_events if n.track != "lead"]
    anchor = 72
    last_rhythm = -1
    for bar, chord in enumerate(chords[::beats_per_bar]):
        rhythm = rng.choice([i for i in range(len(_LEAD_RHYTHMS)) if i != last_rhythm])
        last_rhythm = rhythm
        onsets, hold_at = _LEAD_RHYTHMS[rhythm]
        if beats_per_bar == 5 and bar % 2 == 1:
            hold_at = 3.0
        scale, colors = _SCALES[chord.label]
        start = rng.randrange(len(scale))
        direction = 1 if bar % 2 == 0 else -1
        for i, (onset, following) in enumerate(zip(onsets, (*onsets[1:], hold_at), strict=True)):
            pc = (chord.root_pc + scale[(start + i * direction) % len(scale)]) % 12
            if i == 0 and bar % 16 == 0:
                pc = chord.root_pc
            anchor = _in_register(pc, anchor + direction * 2, 60, 87)
            tick = bar * beats_per_bar * beat + round(onset * beat)
            duration = round((following - onset) * beat * (.92 if rhythm in (1, 4) else .78))
            velocity = round(65 + 41 * sin(pi * (i + 1) / (len(onsets) + 1))) + rng.randint(-9, 12)
            if i == len(onsets) - 1 and bar % 3 == 1:
                velocity = rng.randint(65, 79)
            if bar % 4 == 1 and i == 0:
                velocity = 65
            elif bar % 4 == 0 and i == len(onsets) // 2:
                velocity = 120
            notes.append(NoteEvent(tick, tick + duration, anchor,
                                   min(120, max(65, velocity)) / 127, track="lead"))
        color = colors[0] if chord.label == "G7alt" else rng.choice(colors)
        anchor = _in_register((chord.root_pc + color) % 12, anchor, 60, 87)
        duration = round(min(rng.choice((1.5, 1.75, 2.0, 2.5, 3.0)), beats_per_bar - hold_at) * beat)
        onset = bar * beats_per_bar * beat + round(hold_at * beat)
        curve = tuple((round(duration * i / 24),
                       -.45 * max(0.0, 1 - i / 4)
                       + .42 * max(0.0, (i - 7) / 16) * sin(i * pi / 2))
                      for i in range(24))
        notes.append(NoteEvent(onset, onset + duration, anchor, rng.randint(89, 120) / 127,
                               track="lead", pitch_curve=curve))
    return _sorted_score(score, notes)


def _lead_windows(score: Score) -> tuple[list[int], list[int]]:
    lead = [n for n in score.note_events if n.track == "lead"]
    return [n.ton for n in lead], [n.toff for n in lead]


def _unoccupied_until(tick: int, starts: list[int], ends: list[int], stop: int) -> int:
    index = bisect_left(starts, tick)
    if index and ends[index - 1] > tick:
        return tick
    return min(stop, starts[index]) if index < len(starts) else stop


def develop_fusion_bass(
    score: Score, chords: tuple[HarmonyChord, ...], key: RNGKey, pocket_ms: float, *, beats_per_bar: int = 4,
) -> Score:
    rng = key.derive("fusion-development.bass").generator()
    beat = score.ticks_per_beat
    bar_ticks = beats_per_bar * beat
    offset = round(pocket_ms * score.tempo_bpm * beat / 60_000)
    bass = {n.ton: n for n in score.note_events if n.track == "bass"}
    kick_times = {n.ton for n in score.note_events if n.track == "drums" and n.h == 36}
    starts, ends = _lead_windows(score)

    for bar, chord in enumerate(chords[::beats_per_bar]):
        start = bar * bar_ticks
        chord_changed = bar > 0 and chord.label != chords[beats_per_bar * (bar - 1)].label
        if bar and (bar % 4 == 2 or (chord_changed and bar % 2 == 1)) and start + offset in bass:
            downbeat = bass.pop(start + offset)
            early = start - beat // 4 + offset
            root = _in_register(chord.root_pc, downbeat.h, 28, 44)
            bass[early] = replace(downbeat, ton=early, toff=early + beat // 2, h=root)

        in_bar = sorted(t for t in bass if start <= t < start + bar_ticks)
        if bar % 4 != 3:
            for tick in in_bar:
                if not start + beat <= tick <= start + (beats_per_bar - 1.5) * beat:
                    continue
                stop = _unoccupied_until(tick, starts, ends, start + bar_ticks)
                later_anchors = [t for t in in_bar if tick < t < stop and t in kick_times]
                if later_anchors:
                    stop = later_anchors[0]
                stop = min(stop, tick + round(rng.choice((1.25, 1.5, 1.75, 2.0)) * beat))
                if stop - tick < beat:
                    continue
                tones = {*chord.intervals, chord.fifth}
                choices = [p for p in range(45, 56) if (p - chord.root_pc) % 12 in tones]
                pitch = max(choices) if bar % 4 == 2 else rng.choice(choices)
                length = stop - tick
                curve = tuple((round(length * i / 16), -.38 * max(0, 1 - i / 4)
                               + .16 * max(0, (i - 7) / 8) * sin(i * pi / 2))
                              for i in range(16))
                bass[tick] = replace(bass[tick], h=pitch, toff=stop, v=rng.randint(82, 101) / 127,
                                     pitch_curve=curve)
                for t in in_bar:
                    if tick < t < stop:
                        del bass[t]
                break

        ghost = next((t for t in in_bar if t in bass and t not in kick_times
                      and (t - offset) % beat in (beat // 4, 3 * beat // 4)
                      and bass[t].toff - t < beat and t + beat // 4 < start + bar_ticks), None)
        if ghost is not None:
            bass[ghost] = replace(bass[ghost], v=rng.randint(35, 55) / 127,
                                  toff=min(bass[ghost].toff, ghost + beat // 4))

    notes = [n for n in score.note_events if n.track != "bass"]
    ordered = sorted(bass)
    for index, tick in enumerate(ordered):
        note = bass[tick]
        end = min(note.toff, ordered[index + 1] if index + 1 < len(ordered) else len(chords) * beat)
        curve = tuple(point for point in note.pitch_curve if point[0] < end - tick)
        notes.append(replace(note, toff=end, pitch_curve=curve))
    return _sorted_score(score, notes)


def develop_fusion_comping(
    score: Score, chords: tuple[HarmonyChord, ...], key: RNGKey, *, beats_per_bar: int = 4,
    three_note_shells: bool = False,
) -> Score:
    rng = key.derive("fusion-development.comping").generator()
    beat = score.ticks_per_beat
    starts, ends = _lead_windows(score)
    attacks: dict[int, list[NoteEvent]] = {}
    notes = []
    for note in score.note_events:
        if note.track == "comping":
            attacks.setdefault(note.ton, []).append(note)
        else:
            notes.append(note)
    ringing_until = 0
    held_bars = set()
    for tick, voices in sorted(attacks.items()):
        if tick < ringing_until:
            continue
        bar = tick // (beats_per_bar * beat)
        chord = chords[tick // beat]
        if three_note_shells and len(voices) <= 3:
            third, seventh = chord.intervals[:2]
            color = 9 if 9 in chord.intervals and (bar % 2 or 2 not in chord.intervals) else 2
            if color not in chord.intervals:
                color = chord.intervals[2]
            pitches = (
                _in_register((chord.root_pc + third) % 12, 53, 45, 58),
                _in_register((chord.root_pc + seventh) % 12, 63, 59, 70),
                _in_register((chord.root_pc + color) % 12, 70, 66, 77),
            )
            source = voices[0]
            voices = [replace(source, h=pitch, v=source.v * (1 - .05 * i))
                      for i, pitch in enumerate(pitches)]
        elif chord.label == "C7#11":
            voicing: tuple[int, ...] = _VAMP_VOICINGS[(bar % 16 + bar // 16) % len(_VAMP_VOICINGS)]
            if len(voices) <= 2:
                voicing = (voicing[0], voicing[-1]) if len(voices) == 2 else (voicing[0],)
            by_pitch = sorted(voices, key=lambda n: n.h)
            voices = [replace(by_pitch[min(i, len(by_pitch) - 1)], h=pitch) for i, pitch in enumerate(voicing)]
        if bar % 4 in (0, 2) and bar not in held_bars and len(voices) > 2:
            stop = _unoccupied_until(tick, starts, ends, (bar + 1) * beats_per_bar * beat)
            stop = min(stop, tick + round(rng.choice((1.5, 1.75, 2.0)) * beat))
            if stop - tick >= 1.5 * beat:
                voices = [replace(n, toff=stop, v=n.v * .82) for n in voices]
                ringing_until = stop
                held_bars.add(bar)
        notes.extend(note for note in voices if note.toff - note.ton >= beat // 16)
    return _sorted_score(score, notes)


def resolve_fusion_finale(score: Score, *, tonic: str = FUSION_FINALE_CHORD, beats_per_bar: int, bars: int, pocket_ms: float) -> Score:
    """Close the chart with a rolled tonic chord, bass root, and crash."""
    beat = score.ticks_per_beat
    end = bars * beats_per_bar * beat
    start = end - beats_per_bar * beat
    offset = round(pocket_ms * score.tempo_bpm * beat / 60_000)
    bass_onset = max(start, start + offset)
    tracks = {note.track for note in score.note_events}
    notes = []
    for note in score.note_events:
        if note.ton >= start:
            continue
        if note.toff > start:
            curve = tuple(point for point in note.pitch_curve if point[0] < start - note.ton)
            note = replace(note, toff=start, pitch_curve=curve)
        notes.append(note)
    if "comping" in tracks:
        voicing = {"Cmaj7": (48, 55, 59, 64), "Cm9": (48, 55, 58, 62, 63), FUSION_FINALE_CHORD: (48, 55, 59, 62, 64, 66)}
        for i, pitch in enumerate(voicing[tonic]):
            notes.append(NoteEvent(start + i * round(beat / 24), end, pitch, (99 - 3 * i) / 127,
                                   track="comping"))
    if "bass" in tracks:
        notes.append(NoteEvent(bass_onset, end, 36, 0.84, track="bass"))
    if "drums" in tracks:
        notes.extend((NoteEvent(start, min(start + beat * 3, end), 49, 0.88, track="drums"),
                      NoteEvent(bass_onset, bass_onset + beat // 4, 36, 0.83, track="drums")))
    return _sorted_score(score, notes)
