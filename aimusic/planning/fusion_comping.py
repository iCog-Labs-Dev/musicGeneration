"""Lead-aware comping over the existing fusion rhythm section."""

from bisect import bisect_left, bisect_right
from dataclasses import replace

from aimusic.core.core_types import NoteEvent, Score


def _lead_phrases(lead: list[NoteEvent], min_gap: int) -> list[tuple[int, int]]:
    phrases: list[tuple[int, int]] = []
    for note in lead:
        if phrases and note.ton - phrases[-1][1] < min_gap:
            start, end = phrases[-1]
            phrases[-1] = (start, max(end, note.toff))
        else:
            phrases.append((note.ton, note.toff))
    return phrases


def apply_fusion_comping_response(score: Score, chords: tuple[str, ...], *, beats_per_bar: int = 4) -> Score:
    """Keep the original chord voicings available for short answers between lead phrases."""
    source: dict[int, list[NoteEvent]] = {}
    lead: list[NoteEvent] = []
    other: list[NoteEvent] = []
    for note in score.note_events:
        if note.track == "comping":
            source.setdefault(note.ton, []).append(note)
        else:
            other.append(note)
            if note.track == "lead":
                lead.append(note)
    if not lead or not source:
        return score

    beat = score.ticks_per_beat
    slot = beat // 4
    gap_size = beat // 2
    total = len(chords) * beat
    phrases = _lead_phrases(lead, gap_size)
    starts = [start for start, _ in phrases]
    chord_edges = [0, *(i * beat for i in range(1, len(chords)) if chords[i] != chords[i - 1]), total]
    ticks = sorted(source)
    anchors = set()
    for start, end in zip(chord_edges, chord_edges[1:]):
        position = bisect_left(ticks, start)
        if position < len(ticks) and ticks[position] < end:
            anchors.add(ticks[position])

    comp: dict[int, list[NoteEvent]] = {}
    supported_bars = set()
    for tick in ticks:
        index = bisect_right(starts, tick) - 1
        phrase_end = phrases[index][1] if index >= 0 else 0
        voices = source[tick]
        if tick < phrase_end:
            bar = tick // (beats_per_bar * beat)
            if bar in supported_bars and tick not in anchors:
                continue
            supported_bars.add(bar)
            shell = sorted(voices, key=lambda note: note.h)
            if len(shell) > 2:
                shell = [shell[0], shell[-1]]
            comp[tick] = [replace(n, toff=min(n.toff, tick + slot), v=n.v * 0.68) for n in shell]
        else:
            next_lead = starts[index + 1] if index + 1 < len(starts) else total
            comp[tick] = [replace(n, toff=min(n.toff, next_lead)) for n in voices]

    answers = set()
    for i, (_, end) in enumerate(phrases):
        next_lead = starts[i + 1] if i + 1 < len(starts) else total
        if next_lead - end < gap_size:
            continue
        tick = ((end + slot // 2 + slot - 1) // slot) * slot
        if next_lead - tick < slot:
            continue
        chord_index = bisect_right(chord_edges, tick) - 1
        chord_start, chord_end = chord_edges[chord_index:chord_index + 2]
        near = bisect_left(ticks, tick)
        if near < len(ticks) and ticks[near] < min(tick + slot, chord_end, next_lead - slot + 1):
            tick = ticks[near]
        first, last = bisect_left(ticks, chord_start), bisect_left(ticks, chord_end)
        if first == last:
            continue
        voicing = source[min(ticks[first:last], key=lambda onset: abs(onset - tick))]
        stop = min(next_lead, chord_end, tick + gap_size)
        comp[tick] = [replace(n, ton=tick, toff=stop, v=n.v * 0.94) for n in voicing]
        answers.add(tick)

    # Make room around inserted stabs without adjusting any unrelated comping tails.
    output_ticks = sorted(comp)
    for index, tick in enumerate(output_ticks):
        following = output_ticks[index + 1] if index + 1 < len(output_ticks) else total
        if tick in answers or following in answers:
            comp[tick] = [replace(note, toff=min(note.toff, following)) for note in comp[tick]]
        other.extend(comp[tick])
    return replace(score, note_events=tuple(sorted(other, key=lambda n: (n.ton, n.track, n.h))))
