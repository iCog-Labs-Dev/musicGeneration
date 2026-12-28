"""Bounded Scala scale interchange, independent of MIDI and audio rendering."""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
import math
import re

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
                or any(ord(c) < 32 or ord(c) == 127 or c in '!\ufeff' for c in self.description)):
            raise ValueError('Scala description must be nonempty text without controls, BOM or !')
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
                    or not MIN_INTERVAL_CENTS <= cents <= MAX_INTERVAL_CENTS or not math.isfinite(cents)):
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


MAX_INPUT_BYTES = 65536
MAX_INPUT_LINES = 1024
MAX_NUMERIC_CHARS = 64
MAX_RATIO_COMPONENT = 10**12


def _parse_interval(token: str, line: int) -> float:
    if len(token) > MAX_NUMERIC_CHARS:
        raise ValueError(f'Scala line {line}: interval token exceeds {MAX_NUMERIC_CHARS} characters')
    if re.fullmatch(r'[0-9]+\.[0-9]*', token):
        return float(token)
    if re.fullmatch(r'[0-9]+(?:/[0-9]+)?', token):
        numerator, _, denominator = token.partition('/')
        top, bottom = int(numerator), int(denominator or '1')
        if not 1 <= top <= MAX_RATIO_COMPONENT or not 1 <= bottom <= MAX_RATIO_COMPONENT:
            raise ValueError(f'Scala line {line}: ratio components must be 1..{MAX_RATIO_COMPONENT}')
        return 1200.0 * math.log2(top / bottom)
    raise ValueError(f'Scala line {line}: unsupported interval syntax; use decimal cents or integer ratio')


def parse_scala(source: str | bytes) -> ScalaScale:
    """Parse bounded UTF-8 Scala text or bytes, or raise ``ValueError``.

    Blank lines and ! comments are ignored. Integers mean ratios, not cents.
    Only decimal-point cents and positive integer ratios are supported.
    No partial value is returned on count, ordering, range or syntax failure.
    """
    if len(source) > MAX_INPUT_BYTES:
        raise ValueError(f'Scala input exceeds {MAX_INPUT_BYTES} bytes')
    try:
        raw = source.encode('utf-8') if isinstance(source, str) else source
        text = raw.decode('utf-8')
    except UnicodeError as exc:
        raise ValueError('Scala input must be valid UTF-8') from exc
    if len(raw) > MAX_INPUT_BYTES:
        raise ValueError(f'Scala input exceeds {MAX_INPUT_BYTES} bytes')
    if '\ufeff' in text or any(ord(c) < 32 and c not in '\t\r\n' for c in text):
        raise ValueError('Scala input contains unsupported BOM or control characters')
    lines = text.split('\n')
    if len(lines) > MAX_INPUT_LINES:
        raise ValueError(f'Scala input exceeds {MAX_INPUT_LINES} lines')
    significant: list[tuple[int, str]] = []
    for number, line in enumerate(lines, 1):
        line = line.removesuffix('\r')
        if len(line) > MAX_LINE_CHARS:
            raise ValueError(f'Scala line {number} exceeds {MAX_LINE_CHARS} characters')
        if '\r' in line:
            raise ValueError(f'Scala line {number}: use LF or CRLF line endings')
        content = line.partition('!')[0].strip()
        if content:
            significant.append((number, content))
    if len(significant) < 2:
        raise ValueError('Scala input needs a description and pitch count')
    count_text = significant[1][1]
    if not re.fullmatch(r'[0-9]{1,3}', count_text) or not 1 <= int(count_text) <= MAX_SCALE_PITCHES:
        raise ValueError(f'Scala pitch count must be an integer in 1..{MAX_SCALE_PITCHES}')
    count = int(count_text)
    if len(significant) != count + 2:
        raise ValueError(f'Scala pitch count declares {count}, found {len(significant) - 2} intervals')
    intervals = tuple(_parse_interval(token, line) for line, token in significant[2:])
    return ScalaScale(significant[0][1], intervals)


def write_scala(scale: ScalaScale) -> str:
    """Return canonical UTF-8-compatible text: cents, LF, one final newline.

    A fixed comment replaces all source comments. Decimal expansion of repr
    preserves each float exactly on reparse, without exponent notation or the
    integer-as-ratio ambiguity. This is semantic, not source-text, round-trip.
    """
    intervals = []
    for value in scale.intervals_cents:
        token = format(Decimal(repr(value)), 'f')
        if '.' not in token:
            token += '.0'
        intervals.append(token)
    return '\n'.join(('! aimusic Scala scale', scale.description, str(scale.pitch_count), *intervals)) + '\n'
