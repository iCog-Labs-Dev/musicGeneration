"""Bounded Scala scale interchange, independent of MIDI and audio rendering."""
from __future__ import annotations

from dataclasses import dataclass
import math

MAX_SCALE_PITCHES = 256
MIN_INTERVAL_CENTS = 0.000001
MAX_INTERVAL_CENTS = 192000.0
MAX_LINE_CHARS = 1024


@dataclass(frozen=True)
class ScalaScale:
    """Ordered cents above implicit unison, including the final period.

    Source ratios/comments are not retained. Equality is semantic in the
    canonical floating-point cents representation, including the description.
    """

    description: str
    intervals_cents: tuple[float, ...]

    def __post_init__(self) -> None:
        if (not isinstance(self.description, str) or not self.description.strip()
                or len(self.description) > MAX_LINE_CHARS
                or any(ord(c) < 32 or ord(c) == 127 or c == '!' for c in self.description)):
            raise ValueError('Scala description must be nonempty text without controls or !')
        try:
            self.description.encode('utf-8')
        except UnicodeError as exc:
            raise ValueError('Scala description must be valid UTF-8') from exc
        object.__setattr__(self, 'description', self.description.strip())
        intervals = tuple(self.intervals_cents)
        if not 1 <= len(intervals) <= MAX_SCALE_PITCHES:
            raise ValueError(f'Scala pitch count must be 1..{MAX_SCALE_PITCHES}')
        previous = 0.0
        for cents in intervals:
            if (isinstance(cents, bool) or not isinstance(cents, (float, int))
                    or not math.isfinite(cents) or not MIN_INTERVAL_CENTS <= cents <= MAX_INTERVAL_CENTS):
                raise ValueError('Scala interval/period must be finite and within 0.000001..192000 cents')
            if cents <= previous:
                raise ValueError('Scala intervals must be strictly increasing, ending in the period')
            previous = cents
        object.__setattr__(self, 'intervals_cents', tuple(float(c) for c in intervals))

    @property
    def pitch_count(self) -> int:
        return len(self.intervals_cents)

    @property
    def period_cents(self) -> float:
        return self.intervals_cents[-1]


def edo_scale(n: int) -> ScalaScale:
    """Describe any supported equal division of the octave, not just 12-EDO."""
    if type(n) is not int or not 1 <= n <= MAX_SCALE_PITCHES:
        raise ValueError(f'EDO division count must be an integer in 1..{MAX_SCALE_PITCHES}')
    return ScalaScale(f'{n}-EDO', tuple(1200.0 * i / n for i in range(1, n + 1)))
