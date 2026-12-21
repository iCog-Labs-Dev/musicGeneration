"""Deterministic multi-track MIDI fixtures for rhythm tests.

The writer lives in ``aimusic.rhythm.synthetic``. A ``Hit`` is ``(bar, slot,
velocity)`` for a drum voice or a pitched part. Slots are sixteenths inside the
bar. ``offset`` shifts the onset in ticks (negative is early).
"""

from __future__ import annotations

from typing import Iterable, Tuple

from aimusic.rhythm.synthetic import (  # noqa: F401
    CLOSED_HAT, KICK, RIDE, SLOT, SNARE, TPB, Hit, Part, layout, write_ensemble,
)


def drums(name: str, pitch: int, hits: Iterable[Tuple[int, int] | Tuple[int, int, int]]) -> Part:
    rows = []
    for item in hits:
        bar, slot, *rest = item
        rows.append(Hit(bar, slot, rest[0] if rest else 90, pitch))
    return Part(name, 9, None, tuple(rows))


def pitched(name: str, channel: int, program: int | None, pitch: int,
            hits: Iterable[Tuple[int, int] | Tuple[int, int, int]]) -> Part:
    rows = []
    for item in hits:
        bar, slot, *rest = item
        rows.append(Hit(bar, slot, rest[0] if rest else 90, pitch, length=2))
    return Part(name, channel, program, tuple(rows))
