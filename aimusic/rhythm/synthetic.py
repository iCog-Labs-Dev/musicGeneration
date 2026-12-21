"""Synthetic MIDI songs for tests and pipeline smoke runs.

These files exercise the machinery only. They are generated from the arranger's
own groove patterns, so results measured on them say nothing about real music.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import mido
import numpy as np

from aimusic.rhythm.features import default_grouping, group_heads

TPB = 480
SLOT = TPB // 4
KICK, SNARE, CLOSED_HAT, RIDE = 36, 38, 42, 51


@dataclass(frozen=True)
class Hit:
    bar: int
    slot: int
    velocity: int = 90
    pitch: int = 0
    offset: int = 0
    length: int = 1


@dataclass(frozen=True)
class Part:
    name: str
    channel: int
    program: int | None
    hits: Tuple[Hit, ...]


def layout(meters: Sequence[Tuple[int, int, int]]):
    """Return ``[(origin_tick, width_slots, bars)]`` for ``(num, den, bars)`` segments."""
    rows, origin = [], 0
    for numerator, denominator, bars in meters:
        width = numerator * (16 // denominator)
        rows.append((origin, width, bars))
        origin += bars * width * SLOT
    return rows


def write_ensemble(path: Path, parts: Sequence[Part],
                   meters: Sequence[Tuple[int, int, int]] = ((4, 4, 2),)) -> Path:
    segments = layout(meters)
    midi = mido.MidiFile(ticks_per_beat=TPB)
    conductor = midi.add_track()
    conductor.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(120), time=0))
    last = 0
    for (origin, _, _), (numerator, denominator, _) in zip(segments, meters):
        message = mido.MetaMessage("time_signature", numerator=numerator, denominator=denominator,
                                   time=origin - last)
        last = origin
        conductor.append(message)

    def tick_of(bar: int, slot: int) -> int:
        remaining = bar
        for origin, width, bars in segments:
            if remaining < bars:
                return origin + (remaining * width + slot) * SLOT
            remaining -= bars
        raise ValueError("bar outside the fixture layout")

    for part in parts:
        track = midi.add_track()
        track.append(mido.MetaMessage("track_name", name=part.name, time=0))
        if part.program is not None:
            track.append(mido.Message("program_change", channel=part.channel,
                                      program=part.program, time=0))
        events = []
        for hit in part.hits:
            on = max(0, tick_of(hit.bar, hit.slot) + hit.offset)
            off = on + hit.length * SLOT - 2
            events.append((off, 0, mido.Message("note_off", channel=part.channel,
                                                note=hit.pitch, velocity=0)))
            events.append((on, 1, mido.Message("note_on", channel=part.channel,
                                               note=hit.pitch, velocity=hit.velocity)))
        events.sort(key=lambda item: (item[0], item[1]))
        previous = 0
        for tick, _, message in events:
            message.time = tick - previous
            previous = tick
            track.append(message)
    midi.save(str(path))
    return path


# Pattern preferences per (progressive, bar width), in groove_form.vocabulary order.
_WEIGHTS: Dict[Tuple[bool, int], Tuple[float, ...]] = {
    (False, 16): (.35, .4, .2, .05), (False, 20): (.05, .15, .45, .35),
    (True, 14): (.05, .55, .3, .1), (True, 16): (.25, .15, .2, .4), (True, 20): (.1, .2, .6, .1),
}

PLANS: Dict[str, Tuple[Tuple[Tuple[int, int, int], ...], ...]] = {
    "fusion_jazz": (((4, 4, 16),), ((5, 4, 16),), ((4, 4, 8), (5, 4, 8))),
    "progressive_rock": (((7, 8, 4), (4, 4, 4), (5, 4, 4), (7, 8, 4)),
                         ((4, 4, 4), (7, 8, 4), (5, 4, 4), (4, 4, 4))),
}


def write_song(path: Path, genre: str, plan: Sequence[Tuple[int, int, int]], *,
               song_seed: int, version: int = 0) -> Path:
    """One song. Versions of a song share their pattern sequence and differ in noise."""
    from aimusic.planning.groove_form import vocabulary

    prog = genre == "progressive_rock"
    plan_rng = np.random.default_rng(song_seed)
    noise = np.random.default_rng(song_seed * 1000 + version + 1)
    rows: Dict[str, List[Hit]] = {k: [] for k in ("kick", "snare", "hats", "bass", "comp", "guitar")}
    bar_number = 0
    for numerator, denominator, bars in plan:
        stride = 16 // denominator
        width = numerator * stride
        heads = set(group_heads(default_grouping(numerator, denominator), stride))
        patterns = vocabulary(width, prog)
        weights = np.array(_WEIGHTS[(prog, width)])
        left, chosen = 0, patterns[0]
        for _ in range(bars):
            if left == 0:
                chosen = patterns[int(plan_rng.choice(len(patterns), p=weights / weights.sum()))]
                left = int(plan_rng.choice([2, 4]))
            left -= 1
            kick, bass = heads | set(chosen.kick), heads | set(chosen.bass)
            for pool in (kick, bass):
                extras = sorted(pool - heads)
                if extras and noise.random() < .08:
                    pool.discard(extras[int(noise.integers(len(extras)))])
                if noise.random() < .06:
                    pool.add(int(noise.integers(width)))
            for slot in sorted(kick):
                rows["kick"].append(Hit(bar_number, slot, 100 if slot in heads else 80,
                                        KICK, int(noise.normal(0, 3))))
            for slot in sorted(bass):
                rows["bass"].append(Hit(bar_number, slot, 96 if slot in heads else 76, 40,
                                        int(noise.normal(0, 3)), 2))
            late = 6 if chosen.name in ("deep pocket", "half-time") else 0
            for slot in chosen.snare:
                rows["snare"].append(Hit(bar_number, slot, 92, SNARE, late + int(noise.normal(0, 3))))
            for slot in chosen.hats:
                rows["hats"].append(Hit(bar_number, slot, 55 if slot % 2 == 0 else 40,
                                        RIDE if prog and chosen.energy > .7 else CLOSED_HAT,
                                        int(noise.normal(0, 3))))
            if prog:
                riff = heads | set(chosen.kick)
                for slot in sorted(riff):
                    rows["guitar"].append(Hit(bar_number, slot, 90, 45, int(noise.normal(0, 3)), 2))
            else:
                share = .75 if chosen.energy > .6 else .2
                comp = set(heads)
                comp |= {s for s in range(width) if s % stride == stride // 2 and noise.random() < share}
                for slot in sorted(comp):
                    rows["comp"].append(Hit(bar_number, slot, 70, 64, int(noise.normal(0, 3)), 2))
            bar_number += 1
    parts = [Part("Drums", 9, None, tuple(rows["kick"] + rows["snare"] + rows["hats"])),
             Part("Bass", 1, 33, tuple(rows["bass"]))]
    parts.append(Part("Guitar", 3, 29, tuple(rows["guitar"])) if prog
                 else Part("Keys", 2, 4, tuple(rows["comp"])))
    return write_ensemble(path, parts, plan)


def write_corpus(root: Path, genre: str, songs: int, *, seed: int = 0,
                 alternate_every: int = 3) -> Path:
    """Write ``songs`` songs, every ``alternate_every``-th with an alternate version,
    plus a confirmed manifest. Returns the manifest path."""
    root.mkdir(parents=True, exist_ok=True)
    plans = PLANS[genre]
    files = []
    for index in range(songs):
        plan = plans[index % len(plans)]
        song_id = f"{genre}_song_{index:02d}"
        versions = 2 if alternate_every and index % alternate_every == 0 else 1
        for version in range(versions):
            name = f"{song_id}{'_live' if version else ''}.mid"
            write_song(root / name, genre, plan, song_seed=seed * 7919 + index, version=version)
            files.append({"path": name, "song_id": song_id,
                          "version_id": "live" if version else "studio", "confirmed": True})
    manifest = root / "manifest.json"
    manifest.write_text(json.dumps({"manifest_version": 1, "genre": genre, "files": files}, indent=2),
                        encoding="utf-8")
    return manifest
