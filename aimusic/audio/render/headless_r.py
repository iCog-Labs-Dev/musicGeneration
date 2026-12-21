"""Native stem adapter for local VST3 presets, SoCal samples and TiMidity."""
from __future__ import annotations

import json
from importlib.metadata import version
from math import isfinite
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any

import numpy as np
import soundfile as sf

from aimusic.audio.midi_events import MidiEvents
from aimusic.audio.render import socal, woodwinds
from aimusic.audio.render.registry import (
    MissingRendererResource, RenderRequest, RendererBackend, RendererCapabilities, UnsupportedTuning, file_digest,
)
from aimusic.audio.render.util import render_frames, write_float_wav


def _file_stamp(path: Path) -> tuple[int, int, int, int, int]:
    info = path.stat()
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _preset_events(source: MidiEvents, channel: int | None):
    """Route playing channels and take initial volume/pan out of the event stream."""
    playing = {note.channel for note in source.notes}
    if channel is not None and len(playing) != 1:
        raise ValueError("A headless single-channel preset requires one playing source channel.")
    messages = []
    volume, pan = 100, 64
    for event in source.events:
        message = event.message
        if event.channel not in playing or message.is_meta or message.type == "program_change":
            continue
        if message.type == "control_change":
            if message.control in (0, 32):
                continue
            if event.tick == 0 and message.control in (7, 10):
                if message.control == 7:
                    volume = message.value
                else:
                    pan = message.value
                continue
        if channel is not None:
            message = message.copy(channel=channel - 1)
        messages.append((bytes(message.bytes()), float(source.tempo_map.seconds(event.tick))))
    return messages, volume, pan


def _validate_live_bends(source: MidiEvents) -> None:
    """Admit the single-channel, monophonic ±2-semitone fusion tracks."""
    playing = {note.channel for note in source.notes}
    if len(playing) != 1 or 9 in playing:
        raise UnsupportedTuning("Headless live bends require one melodic source channel.")
    setup = [(0, 101, 0), (0, 100, 0), (0, 6, 2), (0, 38, 0)]
    controls = [
        (e.tick, e.message.control, e.message.value) for e in source.events
        if e.channel in playing and e.message.type == "control_change"
        and e.message.control not in (7, 10, 11)
    ]
    if controls not in (setup, setup + [(0, 101, 127), (0, 100, 127)]):
        raise UnsupportedTuning("Headless live bends require the initial ±2-semitone RPN setup.")
    notes = sorted(source.notes, key=lambda note: note.start)
    if any(left.end > right.start for left, right in zip(notes, notes[1:])):
        raise UnsupportedTuning("Headless live bends require non-overlapping notes.")
    if any(e.message.type == "pitchwheel" and e.channel not in playing for e in source.events):
        raise UnsupportedTuning("Headless live bends must be on the playing source channel.")


def build_backend(render: dict[str, Any], track_name: str | None) -> RendererBackend:
    """Resolve a named track assignment and pin the explicit local render assets."""
    palette_value = render.get("headless_palette")
    if not isinstance(palette_value, str) or not palette_value:
        raise ValueError("The headless renderer requires render.headless_palette.")
    palette_path = Path(palette_value).resolve()
    try:
        palette_bytes = palette_path.read_bytes()
    except (FileNotFoundError, NotADirectoryError, PermissionError) as exc:
        raise MissingRendererResource(f"Headless palette is unavailable: {palette_path}") from exc
    palette = json.loads(palette_bytes)
    config = palette.get(track_name) if isinstance(palette, dict) else None
    if not isinstance(config, dict):
        raise ValueError(f"Headless palette has no assignment for MIDI track {track_name!r}.")
    choices = [key for key in ("plugin", "socal_instrument", "timidity", "woodwinds") if config.get(key)]
    if len(choices) != 1:
        raise ValueError("Each headless assignment must select exactly one instrument.")
    kind = choices[0]
    parameters = config.get("parameters", {})
    if not isinstance(parameters, dict) or (parameters and kind != "plugin"):
        raise ValueError("parameters must be an object of VST3 parameter overrides.")
    layer = config.get("layer_preset")
    if layer is not None and (kind != "plugin" or not isinstance(layer, str) or not layer.strip()):
        raise ValueError("layer_preset must be a preset path on a VST3 assignment.")
    layer_db = config.get("layer_gain_db", 0)
    if "layer_gain_db" in config and (
        layer is None or type(layer_db) not in (int, float) or not isfinite(layer_db)
    ):
        raise ValueError("layer_gain_db requires layer_preset and a finite numeric gain.")
    live_bends = config.get("verified_live_bends", False)
    if type(live_bends) is not bool or (live_bends and kind != "plugin"):
        raise ValueError("verified_live_bends is a boolean for VST3 assignments.")
    if kind == "woodwinds":
        live_bends = True
    files = [palette_path]
    native: tuple[tuple[str, str], ...] = ()
    channel = config.get("midi_channel")
    if channel is not None and (type(channel) is not int or not 1 <= channel <= 16):
        raise ValueError("Headless MIDI channels must be between 1 and 16.")
    buffer_size = config.get("buffer_size", 512)
    if type(buffer_size) is not int or buffer_size < 1:
        raise ValueError("Headless VST3 buffer_size must be a positive integer.")
    instances: list[Any] = []

    if kind == "plugin":
        plugin_path = (palette_path.parent / config["plugin"]).resolve()
        if plugin_path.suffix.lower() != ".vst3":
            raise ValueError(f"Expected a VST3 bundle path: {plugin_path}")
        try:
            binaries = tuple(sorted(p for p in (plugin_path / "Contents/MacOS").iterdir() if p.is_file()))
        except (FileNotFoundError, NotADirectoryError, PermissionError) as exc:
            raise MissingRendererResource(f"VST3 bundle is unavailable: {plugin_path}") from exc
        if not binaries:
            raise MissingRendererResource(f"VST3 bundle contains no executable: {plugin_path}")
        try:
            from pedalboard import load_plugin
        except (ImportError, OSError) as exc:
            raise MissingRendererResource("Pedalboard VST3 hosting is unavailable.") from exc
        files.extend(binaries)
        preset = (palette_path.parent / config["preset"]).resolve()
        presets = [(preset, 1.0, parameters)]
        if layer is not None:
            presets.append(((palette_path.parent / layer).resolve(), 10 ** (layer_db / 20), {}))
        files.extend(path for path, _, _ in presets)
        native = (("pedalboard", version("pedalboard")),)
    elif kind == "woodwinds":
        try:
            banks, assets = woodwinds.load_banks(palette_path.parent / config["woodwinds"],
                                                  palette_path.parent / config["woodwind_samples"])
        except OSError as exc:
            raise MissingRendererResource(f"GarageBand woodwind library unavailable: {exc}") from exc
        files.extend(assets)
    elif kind == "socal_instrument":
        instrument = (palette_path.parent / config["socal_instrument"]).resolve()
        samples = (palette_path.parent / config["socal_samples"]).resolve()
        try:
            files.extend((instrument, Path(socal.__file__), *socal.sample_paths(instrument, samples)))
        except (FileNotFoundError, NotADirectoryError, PermissionError) as exc:
            raise MissingRendererResource(f"SoCal instrument is unavailable: {instrument}") from exc
    else:
        timidity = shutil.which("timidity")
        if timidity is None:
            raise MissingRendererResource("TiMidity is unavailable on PATH.")
        executable = timidity
        files.append(Path(executable).resolve())

    try:
        stamps = {path: _file_stamp(path) for path in files}
        digests = {str(path): file_digest(path) for path in stamps}
    except (FileNotFoundError, NotADirectoryError, PermissionError) as exc:
        raise MissingRendererResource(f"Headless {kind} asset is unavailable: {exc.filename}") from exc

    def verify_assets() -> None:
        if palette_path.read_bytes() != palette_bytes or any(
            _file_stamp(path) != stamp for path, stamp in stamps.items()
        ):
            raise ValueError("Headless instrument assets changed after stem planning; retry.")

    verify_assets()

    def render_stem(request: RenderRequest) -> Path:
        frames = render_frames(request.sample_rate, request.duration_sec, request.release_tail_sec)
        gain = 10 ** (float(config.get("gain_db", 0)) / 20)
        if kind == "timidity":
            with tempfile.TemporaryDirectory(prefix=".timidity-", dir=request.output_path.parent) as directory:
                wave = Path(directory).resolve(strict=True) / "stem.wav"
                result = subprocess.run(
                    [executable, "--preserve-silence", "-s", str(request.sample_rate),
                     "-Ow", "-o", str(wave), str(request.midi_path)],
                    check=True, capture_output=True, text=True,
                )
                if "will not be heard" in result.stdout + result.stderr:
                    raise ValueError("TiMidity could not play a headless stem instrument.")
                audio, rate = sf.read(wave, frames=frames, dtype="float32", always_2d=True)
                if rate != request.sample_rate or audio.shape[1] != 2:
                    raise ValueError("TiMidity must produce stereo audio at the requested sample rate.")
        else:
            source = MidiEvents.load(request.midi_path)
            if request.required_tuning == "channel_pitch":
                _validate_live_bends(source)
            events, volume, pan = _preset_events(source, channel)
            if kind == "woodwinds":
                if request.sample_rate != 44100:
                    raise ValueError("Woodwind samples require 44100 Hz.")
                audio = woodwinds.render(events, frames, banks)
                pan = 64  # use the individual seating positions
            elif kind == "socal_instrument":
                if request.sample_rate != 44100:
                    raise ValueError("The SoCal headless sampler requires 44100 Hz.")
                audio = socal.render_socal(events, frames, instrument, samples).T
            else:
                audio = None
                for preset, preset_gain, overrides in presets:
                    plugin = load_plugin(str(plugin_path), plugin_name=config.get("plugin_name"))
                    instances.append(plugin)
                    if not plugin.is_instrument:
                        raise ValueError(f"{track_name!r} must use a VST3 instrument.")
                    plugin.load_preset(str(preset))
                    for name, value in overrides.items():
                        if name not in plugin.parameters:
                            raise ValueError(f"{track_name!r} has no VST3 parameter {name!r}.")
                        setattr(plugin, name, value)
                    part = plugin(
                        events, sample_rate=request.sample_rate, duration=frames / request.sample_rate,
                        num_channels=2, buffer_size=buffer_size,
                    ).T
                    if audio is None:
                        audio = part
                    else:
                        audio += part * preset_gain
                assert audio is not None
            balance = (pan - 64) / (63 if pan >= 64 else 64)
            audio *= (volume / 127) * np.array([1 - max(0, balance), 1 + min(0, balance)])
        if not audio.size or not np.isfinite(audio).all() or np.max(np.abs(audio)) < 1e-6:
            raise ValueError(f"Headless track {track_name!r} produced no usable audio.")
        write_float_wav(request.output_path, (audio * gain).astype(np.float32), request.sample_rate)
        return request.output_path

    settings = (("track", track_name), ("assignment", config), ("asset_sha256", digests))
    modes = ("direct_12", "channel_pitch") if live_bends else ("direct_12",)
    revision = "monophonic-rpn0-2-semitones-v1" if live_bends else "1"
    return RendererBackend(
        "headless", "2", RendererCapabilities(modes, revision, True),
        file_digest(Path(__file__)), native, render_stem, settings, verify_assets,
    )
