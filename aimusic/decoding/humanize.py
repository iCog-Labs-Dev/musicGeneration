"""Performance humanization for decoded scores (addition on top of the spec).

The spec's tension -> microtiming map is applied by the decoder itself; this
step adds random, performer-like variation on top of it.

Quantized onsets with flat velocities are the single most audible cue of
"machine" music.  This module applies, as a pure function of an explicit RNG key:

* a slow shared tempo drift (the ensemble breathes together),
* per-track systematic feel (bass/comping slightly laid back, drums on top),
* per-note Gaussian timing jitter scaled by ``DecodeConfig.timing_jitter_ms``,
* a small bottom-to-top roll for chords (notes struck simultaneously),
* per-note velocity noise and slight duration variation.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Sequence, Tuple

from aimusic.core.config import DecodeConfig
from aimusic.core.core_types import NoteEvent
from aimusic.core.rng import RNGKey


# (systematic offset ms, relative jitter scale)
_TRACK_FEEL: Dict[str, Tuple[float, float]] = {
    "drums": (0.0, 0.6),
    "bass": (4.0, 0.9),
    "comping": (3.0, 1.1),
    "lead": (6.0, 1.3),
}


# Keys returned here are spawned, not ``next_key()``: the decoder hands humanization
# the last ``split`` key, whose next stream is the key ``decode_path`` returns.
_RETURN_KEY_TAG = 0x4A17


def humanize_events(
    events: Sequence[NoteEvent],
    *,
    decode_config: DecodeConfig,
    ticks_per_beat: int,
    tempo_bpm: float,
    rng: RNGKey,
) -> Tuple[Tuple[NoteEvent, ...], RNGKey]:
    """Return a humanized copy of ``events`` and the advanced key."""
    if not events:
        return (), rng.spawn(_RETURN_KEY_TAG)
    gen = rng.generator()
    ticks_per_ms = ticks_per_beat * tempo_bpm / 60000.0
    jitter_ms = decode_config.timing_jitter_ms

    last_beat = max(event.ton for event in events) // ticks_per_beat + 2
    drift: List[float] = []
    level = 0.0
    for _ in range(last_beat):
        level = max(-8.0, min(8.0, 0.9 * level + gen.gauss(0.0, 1.5)))
        drift.append(level)

    chords: Dict[Tuple[str, int], List[NoteEvent]] = defaultdict(list)
    for event in events:
        chords[(event.track, event.ton)].append(event)
    roll_rank: Dict[int, int] = {}
    for group in chords.values():
        if len(group) > 1:
            for rank, event in enumerate(sorted(group, key=lambda item: item.h)):
                roll_rank[id(event)] = rank

    # One timing deviation per (track, onset): notes of a chord are struck
    # together (plus a small roll), not scattered independently.
    group_shift_ms: Dict[Tuple[str, int], float] = {}
    for key in sorted(chords):
        offset_ms, scale = _TRACK_FEEL.get(key[0], (2.0, 1.0))
        beat = key[1] // ticks_per_beat
        group_shift_ms[key] = drift[min(beat, len(drift) - 1)] + offset_ms + gen.gauss(0.0, jitter_ms * scale)

    output: List[NoteEvent] = []
    for event in events:
        shift_ms = group_shift_ms[(event.track, event.ton)]
        if event.track != "drums":
            shift_ms += roll_rank.get(id(event), 0) * gen.uniform(2.0, 6.0)
        shift = int(round(shift_ms * ticks_per_ms))
        duration = event.toff - event.ton
        duration = max(1, int(round(duration * gen.uniform(0.94, 1.04))))
        ton = max(0, event.ton + shift)
        velocity = min(1.0, max(0.02, event.v + gen.gauss(0.0, decode_config.velocity_jitter)))
        output.append(
            NoteEvent(
                ton=ton,
                toff=ton + duration,
                h=event.h,
                v=velocity,
                e=event.e,
                track=event.track,
            )
        )
    return tuple(output), rng.spawn(_RETURN_KEY_TAG)
