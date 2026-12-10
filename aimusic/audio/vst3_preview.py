"""Render a generated multitrack MIDI through an explicit instrument palette.

The JSON palette maps MIDI track names to a .vst3 path and an optional
.vstpreset file and optional parameter overrides. Paths are relative to
the palette file or absolute. Set "timidity" to true for a track that
should retain its General MIDI sound, or specify "apple_instrument" and
"apple_sampler" to render an installed EXS24 instrument on macOS.
For a single-channel instrument preset, "midi_channel" sets its input
channel (1–16) without changing the source MIDI.
"""

import argparse
import bisect
import json
import math
import subprocess
import tempfile
from pathlib import Path

import mido
import numpy as np


SAMPLE_RATE = 44_100


def _timeline(midi):
    if midi.type == 2:
        raise ValueError("Independent type-2 MIDI tracks have no shared timeline.")
    changes = {0: 500_000}
    tracks = []
    for track in midi.tracks:
        tick = 0
        events = []
        for message in track:
            tick += message.time
            events.append((tick, message))
            if message.type == "set_tempo":
                changes[tick] = message.tempo
        tracks.append(events)

    ticks = sorted(changes)
    tempos = [changes[tick] for tick in ticks]
    elapsed = [0.0]
    for start, end, tempo in zip(ticks, ticks[1:], tempos):
        elapsed.append(elapsed[-1] + mido.tick2second(end - start, midi.ticks_per_beat, tempo))

    def seconds(tick):
        index = bisect.bisect_right(ticks, tick) - 1
        return elapsed[index] + mido.tick2second(
            tick - ticks[index], midi.ticks_per_beat, tempos[index]
        )

    return tracks, seconds


def _plugin_events(events, seconds, config):
    messages = []
    volume = 100
    pan = 64
    channel = config.get("midi_channel")
    if channel is not None and (type(channel) is not int or not 1 <= channel <= 16):
        raise ValueError("midi_channel must be an integer from 1 to 16.")
    for tick, message in events:
        if message.is_meta or message.type == "program_change":
            continue
        if message.type == "control_change":
            if message.control in (0, 32):
                continue
            if tick == 0 and message.control in (7, 10):
                if message.control == 7:
                    volume = message.value
                else:
                    pan = message.value
                continue
        if message.type == "pitchwheel" and message.pitch:
            if channel is not None or not config.get("channel_bends_verified"):
                raise ValueError("Nonzero pitch bends require a verified multichannel plug-in mapping.")
        if channel is not None and hasattr(message, "channel"):
            message = message.copy(channel=channel - 1)
        messages.append((bytes(message.bytes()), seconds(tick)))
    return messages, volume, pan


def _timidity_stem(midi, indexes, folder, frames):
    from pedalboard.io import AudioFile

    stem = mido.MidiFile(type=1, ticks_per_beat=midi.ticks_per_beat)
    for index, track in enumerate(midi.tracks):
        if index in indexes:
            stem.tracks.append(track)
            continue
        timing = mido.MidiTrack()
        delta = 0
        for message in track:
            delta += message.time
            if message.type in ("set_tempo", "time_signature", "end_of_track"):
                timing.append(message.copy(time=delta))
                delta = 0
        stem.tracks.append(timing)
    midi_path = folder / "stem.mid"
    wav_path = folder / "stem.wav"
    stem.save(midi_path)
    result = subprocess.run(
        ["timidity", "-s", str(SAMPLE_RATE), "-Ow", "-o", str(wav_path), str(midi_path)],
        check=True, capture_output=True, text=True,
    )
    if "will not be heard" in result.stdout + result.stderr:
        raise RuntimeError(result.stdout + result.stderr)
    with AudioFile(str(wav_path)) as audio:
        return audio.read(frames)


def _apple_stem(messages, frames, executable, instrument):
    from pedalboard.io import AudioFile

    with tempfile.TemporaryDirectory() as temp:
        job = Path(temp) / "render.json"
        output = Path(temp) / "render.wav"
        events = [
            {"frame": round(timestamp * SAMPLE_RATE), "bytes": list(data)}
            for data, timestamp in messages
        ]
        job.write_text(json.dumps({"frames": frames, "events": events}))
        subprocess.run([str(executable), str(instrument), str(job), str(output)], check=True)
        with AudioFile(str(output)) as audio:
            return audio.read(frames)


def render_vst3_preview(midi_path, output, palette_path, *, reference=None):
    """Render MIDI to MP3. Unmapped tracks are errors; fallback is explicit."""
    from pedalboard import load_plugin
    from pedalboard.io import AudioFile

    midi_path, output, palette_path = map(Path, (midi_path, output, palette_path))
    palette = json.loads(palette_path.read_text())
    midi = mido.MidiFile(midi_path)
    tracks, seconds = _timeline(midi)
    music_frames = math.ceil(midi.length * SAMPLE_RATE)
    frames = music_frames + 3 * SAMPLE_RATE
    duration = frames / SAMPLE_RATE
    mix = np.zeros((2, frames), dtype=np.float32)
    fallback = set()
    plugin_instances = []
    rendered_any = False

    for index, (track, events) in enumerate(zip(midi.tracks, tracks)):
        if not any(message.type == "note_on" and message.velocity for _, message in events):
            continue
        config = palette.get(track.name)
        if config is None:
            raise ValueError(f"Palette has no assignment for MIDI track {track.name!r}.")
        if config.get("timidity"):
            fallback.add(index)
            continue
        messages, volume, pan = _plugin_events(events, seconds, config)
        if "socal_instrument" in config:
            from aimusic.audio.socal_drum_preview import render_socal

            instrument = palette_path.parent / config["socal_instrument"]
            stem = render_socal(messages, frames, instrument, palette_path.parent / config["socal_samples"])
            instrument_name = instrument.stem
        elif "apple_instrument" in config:
            instrument = palette_path.parent / config["apple_instrument"]
            stem = _apple_stem(messages, frames, palette_path.parent / config["apple_sampler"], instrument)
            instrument_name = instrument.stem
        else:
            path = palette_path.parent / config["plugin"]
            if path.suffix.lower() != ".vst3":
                raise ValueError(f"Track {track.name!r} must name an installed .vst3 instrument.")
            plugin = load_plugin(str(path), plugin_name=config.get("plugin_name"))
            # Keep native instances alive until the mix has been written.
            plugin_instances.append(plugin)
            instrument_name = plugin.name
            if not plugin.is_instrument:
                raise ValueError(f"{instrument_name} is not an instrument for {track.name!r}.")
            if "preset" in config:
                plugin.load_preset(str(palette_path.parent / config["preset"]))
            for name, value in config.get("parameters", {}).items():
                if name not in plugin.parameters:
                    raise ValueError(f"{instrument_name} has no parameter {name!r}.")
                setattr(plugin, name, value)
            stem = plugin(messages, sample_rate=SAMPLE_RATE, duration=duration, num_channels=2)
        if not np.isfinite(stem).all() or np.max(np.abs(stem)) < 1e-6:
            raise RuntimeError(f"{instrument_name} produced no usable audio for {track.name!r}.")
        balance = (pan - 64) / (63 if pan >= 64 else 64)
        gain = (volume / 127) * 10 ** (float(config.get("gain_db", 0)) / 20)
        stem[0] *= gain * (1 - max(0.0, balance))
        stem[1] *= gain * (1 + min(0.0, balance))
        mix[:, :stem.shape[1]] += stem
        rendered_any = True
        print(f"{track.name}: {instrument_name}", flush=True)

    if not rendered_any:
        raise ValueError("The palette must assign a VST3 or Apple sampler instrument to at least one track.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        folder = Path(temp)
        if fallback:
            stem = _timidity_stem(midi, fallback, folder, frames)
            mix[:, :stem.shape[1]] += stem
            print("TiMidity tracks: " + ", ".join(midi.tracks[i].name for i in sorted(fallback)), flush=True)

        if reference is not None:
            with AudioFile(str(reference)).resampled_to(SAMPLE_RATE) as original:
                baseline = original.read(music_frames)
            original_rms = float(np.sqrt(np.mean(baseline**2)))
            mix_rms = float(np.sqrt(np.mean(mix[:, :music_frames]**2)))
            if mix_rms <= 0 or original_rms <= 0:
                raise ValueError("Cannot match the level of a silent mix or baseline.")
            mix *= original_rms / mix_rms
        peak = float(np.max(np.abs(mix)))
        if peak > 0.87:
            mix *= 0.87 / peak
        wave = folder / "preview.wav"
        mp3 = folder / "preview.mp3"
        with AudioFile(str(wave), "w", SAMPLE_RATE, 2) as audio:
            audio.write(mix)
        subprocess.run(["lame", "--silent", "-V", "2", str(wave), str(mp3)], check=True)
        mp3.replace(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("midi", type=Path)
    parser.add_argument("palette", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--reference", type=Path, help="RMS reference preview for A/B listening")
    args = parser.parse_args()
    render_vst3_preview(args.midi, args.output, args.palette, reference=args.reference)
