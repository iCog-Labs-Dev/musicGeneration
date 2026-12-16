"""Asset-free stereo preview instruments for unavailable headless stems."""

from collections import defaultdict
from pathlib import Path

import numpy as np

from aimusic.audio.midi_events import MidiEvents
from aimusic.audio.render.registry import RenderRequest
from aimusic.audio.render.util import render_frames, write_float_wav


# Second and third harmonic levels for pitched preview voices.
_OVERTONES = {
    "bass": (0.30, 0.12),
    "comping": (0.15, 0.19),
    "guitar": (0.36, 0.20),
    "lead": (0.22, 0.33),
}


def _drum(pitch: int, rate: int, rng: np.random.Generator) -> np.ndarray:
    """Synthesize short GM-style drum hits with distinct transients and tails."""
    if pitch in (35, 36):
        t = np.arange(round(0.24 * rate)) / rate
        phase = 2 * np.pi * (48 * t + 1.5 * (1 - np.exp(-t / 0.027)))
        return np.sin(phase) * np.exp(-19 * t)
    if pitch in (41, 43, 45, 47, 48, 50):
        t = np.arange(round(0.27 * rate)) / rate
        return np.sin(2 * np.pi * (55 + 2 * pitch) * t) * np.exp(-15 * t)
    if pitch in (37, 38, 39, 40):
        t = np.arange(round(0.20 * rate)) / rate
        noise = rng.uniform(-1, 1, len(t))
        return (0.8 * noise + 0.2 * np.sin(2 * np.pi * 170 * t)) * np.exp(-24 * t)
    # Closed hats decay faster than open hats, rides and crashes.
    length, decay = (0.08, 70) if pitch in (42, 44) else (0.45, 9)
    t = np.arange(round(length * rate)) / rate
    noise = np.diff(rng.uniform(-1, 1, len(t) + 1)) * 0.32
    return noise * np.exp(-decay * t)


def render(request: RenderRequest, *, role: str) -> Path:
    midi = MidiEvents.load(request.midi_path)
    if request.required_tuning == "channel_pitch":
        from aimusic.audio.render.headless_r import _validate_live_bends

        _validate_live_bends(midi)

    rate = request.sample_rate
    frames = render_frames(rate, request.duration_sec, request.release_tail_sec)
    stereo = np.zeros((frames, 2), dtype=np.float32)
    wheels = defaultdict(list)
    controls: defaultdict[int | None, dict[int, int]] = defaultdict(dict)
    for event in midi.events:
        message = event.message
        if message.type == "pitchwheel":
            wheels[event.channel].append((float(midi.tempo_map.seconds(event.tick)), message.pitch))
        if event.tick == 0 and message.type == "control_change":
            controls[event.channel][message.control] = message.value
    bend_curves = {}
    for channel, points in wheels.items():
        times, bends = np.asarray(points).T
        bend_curves[channel] = (times, np.r_[0, bends] * (2 / 8192))
    rng = np.random.default_rng(0)
    second, third = _OVERTONES.get(role, (0.22, 0.14))
    for note in midi.notes:
        start = float(midi.tempo_map.seconds(note.start))
        begin = round(start * rate)
        if begin >= frames:
            continue
        if note.channel == 9:
            wave = _drum(note.pitch, rate, rng)[:frames - begin]
        else:
            end = float(midi.tempo_map.seconds(note.end))
            size = min(frames - begin, max(1, round((end - start) * rate)))
            t = np.arange(size) / rate
            semitones = note.pitch - 69
            if request.required_tuning == "channel_pitch" and note.channel in bend_curves:
                times, bends = bend_curves[note.channel]
                semitones = semitones + bends[np.searchsorted(times, start + t, side="right")]
            phase = 2 * np.pi * (440 / rate) * np.cumsum(np.broadcast_to(2 ** (semitones / 12), t.shape))
            wave = np.sin(phase) + second * np.sin(2 * phase) + third * np.sin(3 * phase)
            wave *= np.minimum(1, t / 0.006) * np.minimum(1, (size / rate - t) / 0.018)
            wave *= np.exp(-t * (3.5 if role in ("guitar", "comping") else 0.9))
        cc = controls[note.channel]
        level = (note.velocity / 127) * (cc.get(7, 100) / 127) * (cc.get(11, 127) / 127)
        pan = cc.get(10, 64) / 127
        stereo[begin:begin + len(wave)] += (wave * (0.22 * level))[:, None] * np.array([1 - pan, pan])
    write_float_wav(request.output_path, stereo, rate)
    return request.output_path
