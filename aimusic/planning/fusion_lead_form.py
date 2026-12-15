"""Runtime lead entrances and space over an already planned fusion backing."""

from dataclasses import dataclass, replace
from math import ceil, floor

from aimusic.core.core_types import NoteEvent, Score


@dataclass(frozen=True)
class FusionLeadSection:
    name: str
    bars: int
    lead_activity: float
    max_phrase_bars: int = 2
    min_rest_bars: int = 1
    max_notes_per_bar: int | None = None
    max_sounding_beats_per_bar: float = 4.0

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("name must be a nonempty string.")
        for field in ("bars", "max_phrase_bars", "min_rest_bars", "max_notes_per_bar"):
            value = getattr(self, field)
            if value is None and field == "max_notes_per_bar":
                continue
            if type(value) is not int or value < 1:
                raise ValueError(f"{field} must be a positive integer.")
        for field, maximum in (("lead_activity", 1), ("max_sounding_beats_per_bar", 4)):
            value = getattr(self, field)
            if type(value) not in (int, float) or not 0 <= value <= maximum:
                raise ValueError(f"{field} must be a number between 0 and {maximum}.")


def parse_lead_form(config: object) -> tuple[FusionLeadSection, ...]:
    if not isinstance(config, list) or not config:
        raise ValueError("A lead form must be a nonempty list of sections.")
    sections = []
    for index, entry in enumerate(config, 1):
        if not isinstance(entry, dict):
            raise ValueError(f"Section {index} must be an object.")
        try:
            sections.append(FusionLeadSection(**entry))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Section {index}: {exc}") from exc
    return tuple(sections)


def schedule_lead_form(sections: tuple[FusionLeadSection, ...]) -> dict[int, FusionLeadSection]:
    """Spread the bar budget across bounded phrases, carrying rest across boundaries."""
    active: dict[int, FusionLeadSection] = {}
    section_start = next_entry = 0
    for section in sections:
        end = section_start + section.bars
        start = max(section_start, next_entry)
        section_start = end
        available = end - start
        if available <= 0:
            continue
        stride = section.max_phrase_bars + section.min_rest_bars
        blocks, remainder = divmod(available, stride)
        capacity = blocks * section.max_phrase_bars + min(remainder, section.max_phrase_bars)
        budget = min(capacity, floor(section.bars * section.lead_activity + 1e-9))
        if not budget or not section.max_sounding_beats_per_bar:
            continue
        phrase_count = ceil(budget / section.max_phrase_bars)
        phrase_size, long_phrases = divmod(budget, phrase_count)
        extra = available - budget - (phrase_count - 1) * section.min_rest_bars
        rest, longer_rests = divmod(extra, phrase_count)
        for i in range(phrase_count):
            phrase_end = start + phrase_size + int(i < long_phrases)
            active.update((bar, section) for bar in range(start, phrase_end))
            next_entry = phrase_end + section.min_rest_bars
            start = next_entry + rest + int(i < longer_rests)
    return active


def apply_fusion_lead_form(
    score: Score, active: dict[int, FusionLeadSection], *, beats_per_bar: int = 4,
) -> Score:
    """Keep only scheduled lead phrases and apply the per-bar note and sounding budgets."""
    beat = score.ticks_per_beat
    bar_ticks = beats_per_bar * beat
    lead_by_bar: dict[int, list[NoteEvent]] = {}
    notes = []
    for note in score.note_events:
        if note.track == "lead":
            lead_by_bar.setdefault(note.ton // bar_ticks, []).append(note)
        else:
            notes.append(note)

    for bar, section in active.items():
        phrase = lead_by_bar.get(bar, [])
        limit = section.max_notes_per_bar
        if limit is not None and len(phrase) > limit:
            phrase = [*phrase[:limit - 1], phrase[-1]] if limit > 1 else phrase[:1]
        remaining = floor(section.max_sounding_beats_per_bar * beat)
        for note in phrase:
            end = min(note.toff, (bar + 1) * bar_ticks, note.ton + remaining)
            if end <= note.ton:
                break
            if end != note.toff:
                curve = tuple(point for point in note.pitch_curve if point[0] < end - note.ton)
                note = replace(note, toff=end, pitch_curve=curve)
            notes.append(note)
            remaining -= end - note.ton

    return replace(score, note_events=tuple(sorted(notes, key=lambda n: (n.ton, n.track, n.h))))
