"""Map genre solver boundaries to the actual score clock, including eighth-note meters."""

from aimusic.core.core_types import ScoreSection


def _bar_starts(sections: tuple[ScoreSection, ...], ppq: int) -> dict[int, int]:
    pulse = tick = 0
    starts = {}
    for section in sections:
        width = section.bar_ticks(ppq)
        for _ in range(section.bars):
            starts[pulse] = tick
            pulse += section.numerator
            tick += width
    starts[pulse] = tick
    return starts


def genre_midpoint(sections: tuple[ScoreSection, ...], requested: int | None) -> int:
    """Pick the closest internal downbeat to half the duration, preferring the earlier tie."""
    starts = _bar_starts(sections, 480)
    total = max(starts)
    valid = [p for p in starts if 0 < p < total]
    if not valid:
        raise ValueError("Method B genre arrangements require at least two bars.")
    if requested is None:
        return min(valid, key=lambda p: abs(2 * starts[p] - starts[total]))
    if requested not in valid:
        nearest = sorted(valid, key=lambda p: abs(p - requested))[:2]
        raise ValueError(f"--loop-midpoint must be an internal downbeat in native pulses. Try {nearest}.")
    return requested


def midpoint_report(sections: tuple[ScoreSection, ...], pulse: int, ppq: int, tempo: float) -> dict:
    starts = _bar_starts(sections, ppq)
    tick = starts[pulse]
    return dict(pulse=pulse, bar=list(starts).index(pulse) + 1, tick=tick,
                quarter_notes=tick / ppq, seconds=tick * 60 / (ppq * tempo))
