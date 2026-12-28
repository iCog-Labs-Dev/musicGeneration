from __future__ import annotations

import argparse
from functools import partial
import base64
import html
import json
import math
import shutil
import subprocess
import traceback
import wave
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable

try:
    import gradio as gr
except ImportError:
    gr = None  # type: ignore[assignment]

import mido
import numpy as np

from aimusic.app.components import ComponentConfig, load_component_config
from aimusic.app.generation import (
    FUSION_DRUM_HUMANIZE,
    METER_CHOICES,
    GenerateRequest,
    GenerationResult,
    generate,
    render_rough_mix,
)
from aimusic.core.config import MicrotonalRendering
from aimusic.core.protocols import ScoreRenderer, ScoreDecoder, TonalMetric
from aimusic.core.vocab import DEFAULT_GROOVE_FAMILIES
from aimusic.evaluation.ui import build_evaluation_page
from aimusic.fusion_prog import FUSION_BASS_KICK_MODES
from aimusic.harmony import HARMONY_CHARTS
from aimusic.planning.fusion_pentatonic import FUSION_PENTATONIC_MODES
from aimusic.planning.fusion_vocabulary import FUSION_VOCABULARY_MODES
from aimusic.planning.protocols import CandidateGenerator
from aimusic.progressive_rock import PROG_RHYTHM_MODES


DEFAULT_SECTION_NAMES = ("intro", "theme", "bridge", "return")
# The form opens on `cli generate`'s defaults, so a run with untouched fields matches the CLI.
CLI_DEFAULTS = GenerateRequest()
# Tracks whose GM program the form can override; `guitar` exists only in progressive rock.
PROGRAM_TRACKS = ("bass", "comping", "lead", "guitar")
OUTPUT_DIR = Path("./outputs")
SOUNDFONT_PATH = Path("/usr/share/sounds/sf2/FluidR3_GM.sf2")
PREVIEW_SAMPLE_RATE = 22050
PREVIEW_TAIL_SECONDS = 0.35
MIDI_DRUM_CHANNEL = 9
PITCH_CLASS_NAMES_12 = ("C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")
DRUM_NOTE_NAMES = {
    35: "Acoustic kick",
    36: "Kick",
    38: "Snare",
    40: "Electric snare",
    42: "Closed hat",
    44: "Pedal hat",
    46: "Open hat",
}


@dataclass(frozen=True)
class GenerationParams:
    """The main form. ``None`` for beats, tempo or a program means "the arrangement's default"."""

    seed: int
    beats: int | None
    edo: int
    meter: str
    groove_family: str
    tempo_bpm: float | None
    sample_path: bool
    drum_density: float
    bass_density: float
    comping_density: float
    lead_density: float
    pitch_bend_range: int
    rendering_method: str
    bass_program: int | None
    comping_program: int | None
    lead_program: int | None
    drum_track: list[str]
    section_wise: bool = False
    guitar_program: int | None = None
    # Every other `cli generate` option, validated; the fields above override it.
    options: GenerateRequest = field(default_factory=GenerateRequest)


@dataclass(frozen=True)
class MidiPreviewNote:
    start_time: float
    end_time: float
    midi_note: int
    velocity: int
    channel: int
    pitch_bend: int = 0
    pitch_bend_range: float = 2.0


class MidiAudioConversionError(RuntimeError):
    """Raised when no usable MIDI-to-WAV converter is available."""


def _as_float(label: str, value: Any) -> float:
    """A finite number: the parse behind every numeric field."""
    try:
        numeric = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a number.") from exc
    if not math.isfinite(numeric):
        raise ValueError(f"{label} must be finite.")
    return numeric


def _as_int(label: str, value: Any, *, minimum: int | None = None, maximum: int | None = None) -> int:
    numeric = _as_float(label, value)
    if not numeric.is_integer():
        raise ValueError(f"{label} must be an integer.")
    integer = int(numeric)
    if minimum is not None and integer < minimum:
        raise ValueError(f"{label} must be >= {minimum}.")
    if maximum is not None and integer > maximum:
        raise ValueError(f"{label} must be <= {maximum}.")
    return integer


def _as_positive_float(label: str, value: Any) -> float:
    numeric = _as_float(label, value)
    if numeric <= 0:
        raise ValueError(f"{label} must be > 0.")
    return numeric


def _as_positive_or_zero_float(label: str, value: Any) -> float:
    numeric = _as_float(label, value)
    if numeric < 0:
        raise ValueError(f"{label} must be >= 0.")
    return numeric


def _as_unit_float(label: str, value: Any) -> float:
    numeric = _as_positive_or_zero_float(label, value)
    if numeric > 1:
        raise ValueError(f"{label} must be <= 1.")
    return numeric


def _as_bool(_label: str, value: Any) -> bool:
    return bool(value)


def _as_auto_int(label: str, value: Any) -> int | None:
    """Blank or 0 means "automatic" (the CLI's omitted flag)."""
    if value in (None, ""):
        return None
    return _as_int(label, value, minimum=0) or None


def _optional(convert: Callable[[str, Any], Any]) -> Callable[[str, Any], Any]:
    """Blank (or "auto") means "use the default"; anything else must pass ``convert``."""
    def wrapped(label: str, value: Any) -> Any:
        return None if value is None or str(value).strip().lower() in ("", "auto") else convert(label, value)
    return wrapped


def _as_choice(*choices: str) -> Callable[[str, Any], str]:
    def convert(label: str, value: Any) -> str:
        text = str(value).strip()
        if text not in choices:
            raise ValueError(f"{label} must be one of {', '.join(choices)}.")
        return text
    return convert


AUTO = "auto"
TRI_STATE = {AUTO: None, "on": True, "off": False}


def _as_auto_choice(*choices: str) -> Callable[[str, Any], str | None]:
    """A choice where ``auto`` leaves the CLI flag unset."""
    pick = _as_choice(AUTO, *choices)
    return lambda label, value: None if pick(label, value or AUTO) == AUTO else str(value)


def _as_tri_state(label: str, value: Any) -> bool | None:
    """``auto``/``on``/``off`` for the CLI's ``--flag / --no-flag`` options."""
    return TRI_STATE[_as_choice(*TRI_STATE)(label, value or AUTO)]


def _as_names(_label: str, value: Any) -> tuple[str, ...] | None:
    names = tuple(name for name in str(value or "").replace(",", " ").split() if name)
    return names or None


def _as_file(label: str, value: Any) -> str | None:
    path = getattr(value, "name", value)  # gradio may hand back a file wrapper or a path
    if not path:
        return None
    if not Path(path).is_file():
        raise ValueError(f"{label}: file not found: {path}")
    return str(path)


# Mutually exclusive lead treatments (the CLI's melody flag group), as one dropdown.
DEFAULT_LEAD_MODE = "bridge"
LEAD_MODES: dict[str, dict[str, Any]] = {
    DEFAULT_LEAD_MODE: {},
    "melodic-rules": {"melodic_rules": True},
    "fusion-development": {"fusion_development": True},
    "fusion-finale": {"fusion_finale": True},
    **{f"fusion-pentatonic: {mode}": {"fusion_pentatonic": mode} for mode in FUSION_PENTATONIC_MODES},
    **{f"fusion-vocabulary: {mode}": {"fusion_vocabulary": mode} for mode in FUSION_VOCABULARY_MODES},
}
ARRANGEMENTS = ("default", "fusion-prog", "progressive-rock")
# Suggestions only: both fields also accept other text (a bundle folder, another bundle's genre).
PRIOR_BUNDLES = ("main_model", "prog_rock_jazz_fusion_order2_epoch24", "corpus_12edo_o2_genre",
                 "corpus_19edo_o2_genre")
PRIOR_GENRES = ("jazz_fusion", "progressive_rock")

# `GenerateRequest` fields the form sets beyond the main inputs, with their validators.
# Keys are request field names, so labels and manifests line up with `cli generate` flags.
ADVANCED_INPUTS: dict[str, Callable[[str, Any], Any]] = {
    # Planner.
    "method": _as_choice("a", "b"),
    "loop_midpoint": _as_auto_int,
    "sections": _as_names,
    "sections_file": _as_file,
    "max_horizon_per_solve": _as_auto_int,
    "strict_phrase_grid": _as_bool,
    "section_guided_proposals": _as_bool,
    # Decoder and rendering.
    "decoder_style": _as_choice("basic", "natural"),
    "no_humanize": _as_bool,
    "swing_ratio": _as_positive_float,
    "subbeats_per_beat": partial(_as_int, minimum=1),
    "drum_humanize": _as_unit_float,
    "base_tuning": _as_int,
    "rough_mix": _as_tri_state,
    # Prior.
    "prior": _as_bool,
    "prior_bundle": _optional(lambda _label, value: str(value).strip()),
    "prior_genre": _optional(lambda _label, value: str(value).strip()),
    "prior_on_unavailable": _as_choice("error", "neutral"),
    "prior_dtype": _as_choice("float32", "float64"),
    "prior_batch_size": partial(_as_int, minimum=1),
    "prior_cache_size": partial(_as_int, minimum=0),
    "head_motion": _as_positive_or_zero_float,
    "phrase_periodicity": _as_positive_or_zero_float,
    "harmonic_rhythm": _as_positive_or_zero_float,
    "lambda_target_tension": _as_positive_or_zero_float,
    "lambda_groove_energy": _as_positive_or_zero_float,
    "lambda_section_style": _as_positive_or_zero_float,
    "sigma_tension": _as_positive_float,
    # Arrangement.
    "arrangement": _as_choice(*ARRANGEMENTS),
    "harmony_mode": _as_choice("fixed", "autonomous"),
    "harmony": _as_auto_choice(*HARMONY_CHARTS),
    "lead_mode": _as_choice(*LEAD_MODES),
    "ensemble_groove": _as_bool,
    "bridge_comping": _as_bool,
    "fill_mode": _as_choice("current", "autonomous"),
    "groove_mode": _as_choice("current", "autonomous"),
    "joint_rhythm": _as_tri_state,
    "bridge_performance": _as_tri_state,
    "fusion_lead_note_target": _as_auto_int,
    "fusion_lead_form": _as_file,
    "fusion_comping_response": _as_bool,
    "fusion_bass_kick": _as_auto_choice(*FUSION_BASS_KICK_MODES),
    "fusion_pocket_ms": _optional(_as_float),
    "fusion_groove_detail": _as_bool,
    "fusion_drums": _as_bool,
    "prog_rhythm": _as_auto_choice(*PROG_RHYTHM_MODES),
    "prog_motif_lead": _as_bool,
    "prog_tension_phrasing": _as_tri_state,
}
# Options shown for both genre presets; `fusion_*` and `prog_*` options belong to one preset each.
PERFORMANCE_INPUTS = ("ensemble_groove", "bridge_comping", "fill_mode", "groove_mode",
                      "joint_rhythm", "bridge_performance")


def _hidden(name: str, arrangement: str) -> bool:
    """Whether the form hides this option for ``arrangement``, as `_arrangement_defaults` does its group."""
    if name.startswith("fusion_"):
        return arrangement != "fusion-prog"
    if name.startswith("prog_"):
        return arrangement != "progressive-rock"
    return arrangement == "default" and name in PERFORMANCE_INPUTS


def _advanced_options(advanced: dict[str, Any]) -> GenerateRequest:
    unknown = advanced.keys() - ADVANCED_INPUTS.keys()
    if unknown:
        raise TypeError(f"unknown generation inputs: {', '.join(sorted(unknown))}")
    arrangement = advanced.get("arrangement", CLI_DEFAULTS.arrangement)
    values = {name: ADVANCED_INPUTS[name](name.replace("_", "-"), value) for name, value in advanced.items()
              if not _hidden(name, arrangement)}  # A setting left over from another preset must not block this one.
    values |= LEAD_MODES[values.pop("lead_mode", DEFAULT_LEAD_MODE)]
    if values.get("fusion_lead_form") is not None:
        values["fusion_lead_form"] = Path(values["fusion_lead_form"])
    return GenerateRequest(**values)


def _normalize_inputs(
    seed: Any,
    beats: Any,
    edo: Any,
    meter: str,
    groove_family: str,
    tempo_bpm: Any,
    sample_path: bool,
    drum_density: Any,
    bass_density: Any,
    comping_density: Any,
    lead_density: Any,
    pitch_bend_range: Any,
    rendering_method: str,
    bass_program: Any,
    comping_program: Any,
    lead_program: Any,
    drum_track: list[str],
    section_wise: bool = False,
    guitar_program: Any = None,
    **advanced: Any,
) -> GenerationParams:
    meter = str(meter).strip()
    groove_family = str(groove_family).strip()
    rendering_method = str(rendering_method).strip()

    if not meter:
        raise ValueError("meter must not be empty.")
    if not groove_family:
        raise ValueError("groove family must not be empty.")
    if not drum_track:
        raise ValueError("At least one track must be selected for drums.")
    supported_rendering_names = tuple(MicrotonalRendering.__members__)
    if rendering_method not in supported_rendering_names:
        raise ValueError(
            "rendering method must be one of "
            f"{', '.join(supported_rendering_names)}."
        )
    program = _optional(partial(_as_int, minimum=0, maximum=127))

    return GenerationParams(
        seed=_as_int("seed", seed),
        beats=_optional(partial(_as_int, minimum=1))("beats", beats),
        edo=_as_int("edo", edo, minimum=1),
        meter=meter,
        groove_family=groove_family,
        tempo_bpm=_optional(_as_positive_float)("tempo bpm", tempo_bpm),
        sample_path=bool(sample_path),
        drum_density=_as_unit_float("drum density", drum_density),
        bass_density=_as_unit_float("bass density", bass_density),
        comping_density=_as_unit_float("comping density", comping_density),
        lead_density=_as_unit_float("lead density", lead_density),
        pitch_bend_range=_as_int("pitch bend range", pitch_bend_range, minimum=1),
        rendering_method=rendering_method,
        bass_program=program("bass program", bass_program),
        comping_program=program("comping program", comping_program),
        lead_program=program("lead program", lead_program),
        drum_track=drum_track,
        section_wise=bool(section_wise),
        guitar_program=program("guitar program", guitar_program),
        options=_advanced_options(advanced),
    )


def _drum_track_names(drum_track: list[str]) -> tuple[str, ...]:
    return tuple(name.strip().lower() for name in drum_track if name.strip())


def _build_request(params: GenerationParams) -> GenerateRequest:
    """The service request for this form: the main inputs override ``params.options``."""
    if params.section_wise and params.options.method == "b":
        raise ValueError("Method B defines its own two-leg form. Turn off section-wise planning.")
    sections = (params.options.sections or DEFAULT_SECTION_NAMES) if params.section_wise else None
    if sections and params.beats is not None and params.beats < len(sections):
        raise ValueError(
            f"Section-wise planning needs at least {len(sections)} beats for {' / '.join(sections)}. "
            "Increase beats or turn off section-wise planning."
        )
    programs = zip(PROGRAM_TRACKS, (params.bass_program, params.comping_program,
                                    params.lead_program, params.guitar_program))
    return replace(
        params.options,
        seed=params.seed, beats=params.beats, edo=params.edo, meter=params.meter,
        groove_family=params.groove_family, tempo_bpm=params.tempo_bpm, sample_path=params.sample_path,
        drum_density=params.drum_density, bass_density=params.bass_density,
        comping_density=params.comping_density, lead_density=params.lead_density,
        pitch_bend_range=params.pitch_bend_range, rendering_method=params.rendering_method,
        track_program=tuple((name, program) for name, program in programs if program is not None),
        drum_track=_drum_track_names(params.drum_track), sections=sections, out=str(OUTPUT_DIR),
    )


def _generate_artifacts(
    params: GenerationParams,
    *,
    tonal_metric: TonalMetric | None = None,
    candidate_generator: CandidateGenerator | None = None,
    decoder: ScoreDecoder | None = None,
    renderer: ScoreRenderer | None = None,
    component_config: ComponentConfig | None = None,
) -> GenerationResult:
    return generate(
        _build_request(params), tonal_metric=tonal_metric, candidate_generator=candidate_generator,
        decoder=decoder, renderer=renderer, component_config=component_config,
    )


def _preview_wav_path(result: GenerationResult) -> Path:
    """Where the browser preview of ``result`` is rendered."""
    return result.output_dir / f"{result.run_id}.wav"


def _run_converter(command: list[str]) -> None:
    subprocess.run(command, check=True, capture_output=True, text=True)


def _first_midi_tempo(midi_file: mido.MidiFile) -> int:
    for track in midi_file.tracks:
        for message in track:
            if message.type == "set_tempo":
                return int(message.tempo)
    return int(mido.bpm2tempo(120))


def _extract_midi_preview_notes(midi_path: Path) -> list[MidiPreviewNote]:
    midi_file = mido.MidiFile(midi_path)
    tempo = _first_midi_tempo(midi_file)
    seconds_per_tick = tempo / 1_000_000 / midi_file.ticks_per_beat
    preview_notes: list[MidiPreviewNote] = []

    for track_index, track in enumerate(midi_file.tracks):
        absolute_tick = 0
        active_notes: dict[
            tuple[int, int, int],
            list[tuple[int, int, int, float]],
        ] = {}
        pitch_bends: dict[int, int] = {}
        pitch_bend_ranges: dict[int, float] = {}
        rpn_selection: dict[int, tuple[int, int]] = {}
        rpn_msb: dict[int, int] = {}
        rpn_lsb: dict[int, int] = {}
        for message in track:
            absolute_tick += int(message.time)
            if hasattr(message, "channel") and message.type == "pitchwheel":
                pitch_bends[int(message.channel)] = int(message.pitch)
                continue
            if hasattr(message, "channel") and message.type == "control_change":
                channel = int(message.channel)
                if message.control == 101:
                    rpn_msb[channel] = int(message.value)
                elif message.control == 100:
                    rpn_lsb[channel] = int(message.value)
                rpn_selection[channel] = (
                    rpn_msb.get(channel, 127),
                    rpn_lsb.get(channel, 127),
                )
                if message.control == 6 and rpn_selection[channel] == (0, 0):
                    pitch_bend_ranges[channel] = float(message.value)
                continue
            if not hasattr(message, "channel") or not hasattr(message, "note"):
                continue

            channel = int(message.channel)
            key = (track_index, channel, int(message.note))
            if message.type == "note_on" and message.velocity > 0:
                active_notes.setdefault(key, []).append(
                    (
                        absolute_tick,
                        int(message.velocity),
                        pitch_bends.get(channel, 0),
                        pitch_bend_ranges.get(channel, 2.0),
                    )
                )
            elif message.type == "note_off" or (
                message.type == "note_on" and message.velocity == 0
            ):
                starts = active_notes.get(key)
                if not starts:
                    continue
                start_tick, velocity, pitch_bend, pitch_bend_range = starts.pop(0)
                if absolute_tick <= start_tick:
                    continue
                preview_notes.append(
                    MidiPreviewNote(
                        start_time=start_tick * seconds_per_tick,
                        end_time=absolute_tick * seconds_per_tick,
                        midi_note=int(message.note),
                        velocity=velocity,
                        channel=channel,
                        pitch_bend=pitch_bend,
                        pitch_bend_range=pitch_bend_range,
                    )
                )

    return preview_notes


def _midi_note_frequency(
    midi_note: int,
    pitch_bend: int = 0,
    pitch_bend_range: float = 2.0,
) -> float:
    bend_scale = 8191 if pitch_bend >= 0 else 8192
    sounding_pitch = midi_note + (pitch_bend / bend_scale) * pitch_bend_range
    return 440.0 * (2.0 ** ((sounding_pitch - 69) / 12.0))


def _note_envelope(sample_count: int, sample_rate: int) -> np.ndarray:
    envelope = np.ones(sample_count, dtype=np.float32)
    if sample_count <= 2:
        return envelope

    attack = min(max(1, int(sample_rate * 0.005)), sample_count // 3)
    release = min(max(1, int(sample_rate * 0.040)), sample_count // 3)
    envelope[:attack] = np.linspace(0.0, 1.0, attack, dtype=np.float32)
    envelope[-release:] = np.linspace(1.0, 0.0, release, dtype=np.float32)
    return envelope


def _render_drum_preview(note: MidiPreviewNote, sample_rate: int) -> np.ndarray:
    duration = max(0.04, min(note.end_time - note.start_time, 0.45))
    sample_count = max(1, int(duration * sample_rate))
    t = np.arange(sample_count, dtype=np.float32) / sample_rate
    amplitude = 0.22 * (note.velocity / 127.0)

    if note.midi_note in (35, 36):
        wave_data = np.sin(2.0 * math.pi * 58.0 * t) * np.exp(-8.0 * t)
    elif note.midi_note in (38, 40):
        rng = np.random.default_rng(note.midi_note * 1009 + sample_count)
        noise = rng.uniform(-1.0, 1.0, sample_count).astype(np.float32)
        tone = np.sin(2.0 * math.pi * 180.0 * t)
        wave_data = ((0.65 * noise) + (0.35 * tone)) * np.exp(-14.0 * t)
    elif note.midi_note in (42, 44, 46):
        wave_data = (
            np.sin(2.0 * math.pi * 2300.0 * t)
            * np.sin(2.0 * math.pi * 3100.0 * t)
            * np.exp(-32.0 * t)
        )
    else:
        wave_data = np.sin(2.0 * math.pi * 440.0 * t) * np.exp(-16.0 * t)

    return (amplitude * wave_data).astype(np.float32)


def _render_melodic_preview(note: MidiPreviewNote, sample_rate: int) -> np.ndarray:
    duration = max(0.01, note.end_time - note.start_time)
    sample_count = max(1, int(duration * sample_rate))
    t = np.arange(sample_count, dtype=np.float32) / sample_rate
    frequency = _midi_note_frequency(
        note.midi_note,
        note.pitch_bend,
        note.pitch_bend_range,
    )
    amplitude = 0.13 * (note.velocity / 127.0)
    wave_data = (
        np.sin(2.0 * math.pi * frequency * t)
        + 0.25 * np.sin(2.0 * math.pi * frequency * 2.0 * t)
    )
    return (amplitude * wave_data * _note_envelope(sample_count, sample_rate)).astype(np.float32)


def _render_midi_preview_wav(
    midi_path: Path,
    wav_path: Path,
    *,
    sample_rate: int = PREVIEW_SAMPLE_RATE,
) -> None:
    preview_notes = _extract_midi_preview_notes(midi_path)
    if not preview_notes:
        raise MidiAudioConversionError("MIDI preview failed because the file contained no notes.")

    duration = max(note.end_time for note in preview_notes) + PREVIEW_TAIL_SECONDS
    samples = np.zeros(max(1, int(duration * sample_rate)), dtype=np.float32)

    for note in preview_notes:
        rendered = (
            _render_drum_preview(note, sample_rate)
            if note.channel == MIDI_DRUM_CHANNEL
            else _render_melodic_preview(note, sample_rate)
        )
        start_index = max(0, int(note.start_time * sample_rate))
        end_index = min(samples.size, start_index + rendered.size)
        if end_index <= start_index:
            continue
        samples[start_index:end_index] += rendered[: end_index - start_index]

    peak = float(np.max(np.abs(samples)))
    if peak > 0:
        samples *= min(0.95 / peak, 1.0)

    wav_path.parent.mkdir(parents=True, exist_ok=True)
    pcm = (samples * 32767.0).clip(-32768, 32767).astype("<i2")
    with wave.open(str(wav_path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(pcm.tobytes())


def _convert_midi_to_wav(midi_path: Path, wav_path: Path) -> str:
    midi_file = mido.MidiFile(midi_path)
    has_mts_tuning = any(
        message.type == "sysex"
        and tuple(message.data[:5]) == (0x7E, 0x7F, 0x08, 0x01, 0x00)
        for track in midi_file.tracks
        for message in track
    )
    if has_mts_tuning:
        raise MidiAudioConversionError(
            "The MIDI file uses MIDI Tuning Standard (MTS). Audio preview is "
            "disabled because the available preview converters cannot guarantee "
            "MTS tuning reproduction. Download the MIDI and play it with an "
            "MTS-compatible synthesizer."
        )

    conversion_errors: list[str] = []
    fluidsynth = shutil.which("fluidsynth")

    if fluidsynth is not None and SOUNDFONT_PATH.exists():
        try:
            _run_converter(
                [
                    fluidsynth,
                    "-ni",
                    str(SOUNDFONT_PATH),
                    str(midi_path),
                    "-F",
                    str(wav_path),
                    "-r",
                    "44100",
                ]
            )
            return "fluidsynth"
        except subprocess.CalledProcessError as exc:
            conversion_errors.append(f"fluidsynth failed: {exc.stderr or exc.stdout or exc}")
    elif fluidsynth is not None:
        conversion_errors.append(
            f"fluidsynth was found, but the soundfont is missing at {SOUNDFONT_PATH}."
        )

    timidity = shutil.which("timidity")
    if timidity is not None:
        try:
            _run_converter([timidity, str(midi_path), "-Ow", "-o", str(wav_path)])
            return "timidity"
        except subprocess.CalledProcessError as exc:
            conversion_errors.append(f"timidity failed: {exc.stderr or exc.stdout or exc}")

    try:
        _render_midi_preview_wav(midi_path, wav_path)
        return "built-in preview synth (MPE pitch bends applied)"
    except Exception as exc:
        conversion_errors.append(f"built-in preview synth failed: {exc}")

    details = "\n".join(conversion_errors)
    if details:
        details = f"\n\nConverter details:\n{details}"
    raise MidiAudioConversionError(
        "Could not create an audio preview for the generated MIDI. Install fluidsynth with "
        f"a General MIDI soundfont available at {SOUNDFONT_PATH}, or install timidity."
        "\n\nLinux example: sudo apt install fluidsynth fluid-soundfont-gm timidity"
        "\nmacOS example: brew install fluid-synth timidity"
        "\nWindows example: install FluidSynth and add fluidsynth.exe to PATH, or install TiMidity++."
        f"{details}"
    )


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _note_label(note: dict[str, Any], edo: int) -> str:
    track = str(note.get("track", "")).lower()
    pitch_height = int(note.get("h", 0))
    if track == "drums":
        return DRUM_NOTE_NAMES.get(pitch_height, f"Drum {pitch_height}")
    if edo == 12:
        return f"{PITCH_CLASS_NAMES_12[pitch_height % 12]}{(pitch_height // 12) - 1}"
    return f"pc_{pitch_height % edo}"


def _dashboard_note_events(score_data: dict[str, Any], edo: int) -> list[dict[str, Any]]:
    ticks_per_beat = int(score_data.get("ticks_per_beat", 480))
    tempo_bpm = float(score_data.get("tempo_bpm", 120.0))
    seconds_per_tick = 60.0 / tempo_bpm / ticks_per_beat

    events = []
    for note in score_data.get("note_events", []):
        events.append(
            {
                "start": round(int(note.get("ton", 0)) * seconds_per_tick, 4),
                "end": round(int(note.get("toff", 0)) * seconds_per_tick, 4),
                "track": str(note.get("track", "default")),
                "label": _note_label(note, edo),
            }
        )
    return events


def _dashboard_chord_events(
    manifest_data: dict[str, Any],
    tempo_bpm: float,
) -> list[dict[str, Any]]:
    seconds_per_beat = 60.0 / tempo_bpm
    events = []
    for event in manifest_data.get("structure", {}).get("chord_timeline", []):
        events.append(
            {
                "start": round(float(event.get("start_time", 0.0)) * seconds_per_beat, 4),
                "end": round(float(event.get("end_time", 0.0)) * seconds_per_beat, 4),
                "label": str(event.get("label", "unknown")),
            }
        )
    return events


def _build_playback_dashboard(
    wav_path: Path,
    score_path: Path,
    manifest_path: Path,
) -> str:
    score_data = _load_json(score_path)
    manifest_data = _load_json(manifest_path)
    tempo_bpm = float(score_data.get("tempo_bpm", 120.0))
    edo = int(manifest_data.get("config", {}).get("run_config", {}).get("edo", 12))
    notes = _dashboard_note_events(score_data, edo)
    chords = _dashboard_chord_events(manifest_data, tempo_bpm)
    audio_base64 = base64.b64encode(wav_path.read_bytes()).decode("ascii")

    payload = json.dumps(
        {
            "audio": f"data:audio/wav;base64,{audio_base64}",
            "notes": notes,
            "chords": chords,
        }
    )
    iframe_document = f"""<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <style>
    body {{
      margin: 0;
      font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      color: #f8fafc;
      background: #0f1115;
    }}
    .panel {{
      border: 1px solid #2b3340;
      border-radius: 8px;
      padding: 12px;
      background: #141820;
      box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.04);
    }}
    audio {{
      width: 100%;
      height: 40px;
      margin-bottom: 10px;
    }}
    .grid {{
      display: grid;
      grid-template-columns: 1fr 1fr 2fr;
      gap: 8px;
    }}
    .cell {{
      min-height: 54px;
      border: 1px solid #2b3340;
      border-radius: 6px;
      padding: 8px;
      background: #1b212c;
    }}
    .label {{
      color: #9aa4b2;
      font-size: 11px;
      text-transform: uppercase;
      letter-spacing: 0;
      margin-bottom: 4px;
    }}
    .value {{
      font-size: 18px;
      line-height: 1.25;
      font-weight: 650;
    }}
    .notes {{
      display: flex;
      flex-wrap: wrap;
      gap: 4px;
    }}
    .chip {{
      border-radius: 6px;
      padding: 3px 6px;
      background: #243b63;
      color: #d7e7ff;
      font-size: 12px;
      line-height: 1.2;
      white-space: nowrap;
    }}
    .track {{
      color: #9fb5d4;
    }}
    .bar {{
      height: 5px;
      margin-top: 10px;
      border-radius: 99px;
      background: #2a303a;
      overflow: hidden;
    }}
    .fill {{
      height: 100%;
      width: 0%;
      background: #7dd3fc;
    }}
  </style>
</head>
<body>
  <div class="panel">
    <audio id="player" controls src=""></audio>
    <div class="grid">
      <div class="cell">
        <div class="label">Time</div>
        <div id="time" class="value">0.00s</div>
      </div>
      <div class="cell">
        <div class="label">Chord</div>
        <div id="chord" class="value">-</div>
      </div>
      <div class="cell">
        <div class="label">Notes</div>
        <div id="notes" class="notes"><span class="chip">-</span></div>
      </div>
    </div>
    <div class="bar"><div id="progress" class="fill"></div></div>
  </div>
  <script>
    const data = {payload};
    const player = document.getElementById("player");
    const timeEl = document.getElementById("time");
    const chordEl = document.getElementById("chord");
    const notesEl = document.getElementById("notes");
    const progressEl = document.getElementById("progress");
    player.src = data.audio;

    function currentChord(t) {{
      return data.chords.find((item) => item.start <= t && t < item.end);
    }}

    function currentNotes(t) {{
      return data.notes.filter((item) => item.start <= t && t < item.end).slice(0, 14);
    }}

    function render() {{
      const t = player.currentTime || 0;
      const chord = currentChord(t);
      const notes = currentNotes(t);
      timeEl.textContent = t.toFixed(2) + "s";
      chordEl.textContent = chord ? chord.label : "-";
      notesEl.innerHTML = notes.length
        ? notes.map((note) => `<span class="chip">${{note.label}} <span class="track">${{note.track}}</span></span>`).join("")
        : `<span class="chip">-</span>`;
      const duration = player.duration || 0;
      progressEl.style.width = duration ? `${{Math.min(100, (t / duration) * 100)}}%` : "0%";
    }}

    let timer = null;
    player.addEventListener("loadedmetadata", render);
    player.addEventListener("timeupdate", render);
    player.addEventListener("seeked", render);
    player.addEventListener("play", () => {{
      render();
      timer = window.setInterval(render, 100);
    }});
    player.addEventListener("pause", () => {{
      if (timer) window.clearInterval(timer);
      timer = null;
      render();
    }});
    player.addEventListener("ended", () => {{
      if (timer) window.clearInterval(timer);
      timer = null;
      render();
    }});
    render();
  </script>
</body>
</html>"""
    return (
        '<iframe title="MIDI playback dashboard" '
        'style="width:100%;height:185px;border:0;border-radius:8px;" '
        f'srcdoc="{html.escape(iframe_document, quote=True)}"></iframe>'
    )


def _score_summary(score_path: Path, manifest_path: Path) -> str:
    score_data = _load_json(score_path)
    manifest_data = _load_json(manifest_path)

    notes = score_data.get("note_events", [])
    ticks_per_beat = int(score_data.get("ticks_per_beat", 480))
    tempo_bpm = float(score_data.get("tempo_bpm", 120.0))
    track_counts = score_data.get("track_event_counts", {})
    max_tick = max((int(note.get("toff", 0)) for note in notes), default=0)
    duration_beats = max_tick / ticks_per_beat
    duration_seconds = duration_beats * 60.0 / tempo_bpm
    # Genre forms change meter per section; fall back to the run's single meter.
    meters = dict.fromkeys(f"{s['numerator']}/{s['denominator']}" for s in score_data.get("sections", []))
    meter = ", ".join(meters) or manifest_data.get("config", {}).get("meter", "unknown")
    arrangement = manifest_data.get("config", {}).get("arrangement")
    prior = manifest_data.get("config", {}).get("prior", {})
    prior_text = " ".join(str(prior[key]) for key in ("mode", "model_family", "model_version") if prior.get(key))

    return (
        f"### Analysis{f' ({arrangement})' if arrangement else ''}\n"
        f"- Tempo: {tempo_bpm:g} BPM\n"
        f"- Meter: {meter}\n"
        f"- Prior: {prior_text or 'unknown'}\n"
        f"- Track count: {len(track_counts)}\n"
        f"- Duration: {duration_seconds:.2f}s ({duration_beats:.2f} beats)"
    )


def _score_table(score_path: Path, manifest_path: Path) -> str:
    score_data = _load_json(score_path)
    track_counts = score_data.get("track_event_counts", {})
    track_lines = "\n".join(
        f"| {track} | {count} |" for track, count in sorted(track_counts.items())
    )
    if not track_lines:
        track_lines = "| none | 0 |"
    return (
        "| Track | Notes |\n"
        "| --- | ---: |\n"
        f"{track_lines}"
    )


def _rough_mix_note(result: GenerationResult) -> str:
    """Render the requested rough mix (optional `[audio]` extra) and describe the outcome."""
    if result.rough_mix_profile is None:
        return ""
    try:
        return f"\n- Rough mix: `{render_rough_mix(result)}`"
    except (ImportError, ValueError, OSError, RuntimeError) as exc:
        return f"\n- Rough mix not rendered: {exc}"


def _error_markdown(message: str, *, include_traceback: bool = False) -> str:
    if include_traceback:
        return f"### Error\n```text\n{message}\n```"
    return f"### Error\n{message}"


def generate_music(
    *inputs: Any,
    advanced_names: tuple[str, ...] = (),
    component_config: ComponentConfig | None = None,
) -> tuple[
    str,
    dict[str, Any],
    dict[str, Any],
    dict[str, Any],
    dict[str, Any],
    dict[str, Any],
    str,
]:
    """Gradio handler: `_normalize_inputs` positional inputs, then values for `advanced_names`."""
    try:
        split = len(inputs) - len(advanced_names)
        params = _normalize_inputs(*inputs[:split], **dict(zip(advanced_names, inputs[split:])))
        artifacts = _generate_artifacts(params, component_config=component_config)
        summary = _score_summary(artifacts.score_path, artifacts.manifest_path)
        table = _score_table(artifacts.score_path, artifacts.manifest_path)
    except Exception as exc:
        # Invalid settings read best as one line; anything else is a bug worth its traceback.
        invalid = isinstance(exc, ValueError)
        return (
            "",
            gr.update(visible=False),
            gr.update(visible=False),
            gr.update(visible=False),
            gr.update(value="", visible=False),
            gr.update(value="", visible=False),
            _error_markdown(str(exc) if invalid else traceback.format_exc(), include_traceback=not invalid),
        )
    summary += _rough_mix_note(artifacts)

    try:
        wav_path = _preview_wav_path(artifacts)
        _ = _convert_midi_to_wav(artifacts.midi_path, wav_path)
        dashboard = _build_playback_dashboard(
            wav_path,
            artifacts.score_path,
            artifacts.manifest_path,
        )
    except MidiAudioConversionError as exc:
        return (
            "",
            gr.update(value=str(artifacts.midi_path), visible=True),
            gr.update(value=str(artifacts.score_path), visible=True),
            gr.update(value=str(artifacts.manifest_path), visible=True),
            gr.update(value=summary, visible=True),
            gr.update(value=table, visible=True),
            _error_markdown(str(exc)),
        )

    return (
        dashboard,
        gr.update(value=str(artifacts.midi_path), visible=True),
        gr.update(value=str(artifacts.score_path), visible=True),
        gr.update(value=str(artifacts.manifest_path), visible=True),
        gr.update(value=summary, visible=True),
        gr.update(value=table, visible=True),
        "",
    )


def _arrangement_defaults(arrangement: str) -> tuple[dict[str, Any], ...]:
    """Reset the form to `cli generate`'s defaults for ``arrangement`` and show only its options.

    Blank beats, tempo and programs let each arrangement supply its own form, tempo and mix,
    as the CLI does when those flags are left out.
    """
    preset = arrangement != "default"
    return (
        gr.update(value=""),
        gr.update(value=""),
        gr.update(value=False),
        *(gr.update(value="", visible=track != "guitar" or arrangement == "progressive-rock")
          for track in PROGRAM_TRACKS),
        gr.update(value=FUSION_DRUM_HUMANIZE if arrangement == "fusion-prog" else 0.0),
        gr.update(visible=preset),
        gr.update(visible=arrangement == "fusion-prog"),
        gr.update(visible=arrangement == "progressive-rock"),
    )


def _auto_box(label: str, info: str, visible: bool = True) -> gr.Textbox:
    """A number field that can be left blank: Gradio's Number sends 0 when it is empty."""
    return gr.Textbox(label=label, value="", placeholder="auto", info=info, visible=visible)


def _download_component(label: str) -> gr.components.Component:
    if hasattr(gr, "DownloadButton"):
        return gr.DownloadButton(label=label)
    return gr.File(label=label, interactive=False)


css = """
    .block { padding: 0 8px !important; }
    .form { gap: 2px !important; }
    .wrap { gap: 2px !important; padding: 0 !important; }
    label { margin-bottom: 0 !important; font-size: 11px !important; }
    .density-box { border: 1px solid #374151 !important; border-radius: 6px !important; padding: 2px 6px !important; }
    .density-box input[type=range] { height: 3px !important; }
    input[type=number] { padding: 1px 4px !important; }
    .drum-check .wrap { display: flex !important; flex-direction: row !important; flex-wrap: wrap !important; gap: 12px !important; }
"""

if gr is None:
    raise ImportError(
        "The 'gradio' package is required to launch the web interface.\n"
        "Please activate the virtual environment (.\\venv\\Scripts\\Activate.ps1) or install gradio: pip install gradio"
    )
def _startup_component_config() -> ComponentConfig | None:
    if __name__ != "__main__":
        return None
    parser = argparse.ArgumentParser(description="Music generation UI")
    parser.add_argument("--components", help="Trusted local JSON component configuration")
    return load_component_config(parser.parse_args().components)


startup_component_config = _startup_component_config()


with gr.Blocks(title="MIDI Generator", fill_height=True) as demo:
    gr.Markdown("## MIDI Generator <small style='font-weight:700;color:#9aa4b2;font-size:14px'>  | write configs and click 'generate'</small>")
    with gr.Row(equal_height=False):
        with gr.Column(scale=0):
            seed = gr.Number(label="seed", value=CLI_DEFAULTS.seed, precision=0)
            beats = _auto_box("beats", "Blank = arrangement default (8 for default).")
            section_wise = gr.Checkbox(
                label="Use section-wise planning", value=False,
                info="Intro / theme / bridge / return. Off = single-pass planning, as in the CLI.",
            )
            edo = gr.Number(label="edo", value=12, precision=0)
            meter = gr.Dropdown(
                label="meter",
                choices=list(METER_CHOICES),
                value="4/4",
                allow_custom_value=True,
            )
            groove_family = gr.Dropdown(
                label="groove-family",
                choices=list(DEFAULT_GROOVE_FAMILIES),
                value="straight",
            )
            tempo_bpm = _auto_box("tempo-bpm", "Blank = arrangement default (120 for default).")
            pitch_bend_range = gr.Number(label="pitch-bend-range", value=2, precision=0)
            rendering_method = gr.Dropdown(
                label="rendering-method",
                choices=[method.name for method in MicrotonalRendering],
                value=MicrotonalRendering.MPE.name,
            )

        with gr.Column(scale=2):
            with gr.Row(equal_height=True):
                with gr.Column(scale=1):
                    bass_program, comping_program, lead_program, guitar_program = (
                        _auto_box(f"track-program {track}", "Blank = arrangement's instrument (GM 0-127).",
                                  visible=track != "guitar")
                        for track in PROGRAM_TRACKS
                    )
                    drum_track = gr.CheckboxGroup(
                        label="drum-track",
                        choices=["drums", "bass", "comping", "lead"],
                        value=["drums"],
                        elem_classes="drum-check",
                    )
                with gr.Column(scale=2):
                    drum_density = gr.Slider(
                        label="drum-density",
                        minimum=0,
                        maximum=1,
                        step=0.01,
                        value=0.75,
                        elem_classes="density-box",
                    )
                    bass_density = gr.Slider(
                        label="bass-density",
                        minimum=0,
                        maximum=1,
                        step=0.01,
                        value=0.60,
                        elem_classes="density-box",
                    )
                    comping_density = gr.Slider(
                        label="comping-density",
                        minimum=0,
                        maximum=1,
                        step=0.01,
                        value=0.55,
                        elem_classes="density-box",
                    )
                    lead_density = gr.Slider(
                        label="lead-density",
                        minimum=0,
                        maximum=1,
                        step=0.01,
                        value=0.45,
                        elem_classes="density-box",
                    )
                    sample_path = gr.Checkbox(label="Choose Sample Path", value=False)
            with gr.Accordion("Arrangement (genre presets)", open=False):
                with gr.Row():
                    # Keyed by GenerateRequest field; the order is the handler's input order.
                    advanced: dict[str, gr.components.Component] = {
                        "arrangement": gr.Dropdown(
                            list(ARRANGEMENTS), value="default", label="arrangement",
                            info="Presets bring their own form, tempo and mix; blank fields use them.",
                        ),
                        "harmony_mode": gr.Radio(["fixed", "autonomous"], value="fixed", label="harmony-mode"),
                        "harmony": gr.Dropdown([AUTO, *HARMONY_CHARTS], value=AUTO, label="harmony"),
                        "lead_mode": gr.Dropdown(
                            list(LEAD_MODES), value=DEFAULT_LEAD_MODE, label="lead-mode",
                            info="One of the CLI's mutually exclusive melody flags.",
                        ),
                    }
                with gr.Group(visible=False) as performance_group:
                    with gr.Row():
                        with gr.Column(min_width=180):
                            advanced |= {
                                "ensemble_groove": gr.Checkbox(label="ensemble-groove", value=False),
                                "bridge_comping": gr.Checkbox(label="bridge-comping", value=False),
                            }
                        advanced |= {
                            "fill_mode": gr.Radio(["current", "autonomous"], value="current", label="fill-mode"),
                            "groove_mode": gr.Radio(["current", "autonomous"], value="current", label="groove-mode"),
                            "joint_rhythm": gr.Radio(list(TRI_STATE), value=AUTO, label="joint-rhythm"),
                            "bridge_performance": gr.Radio(list(TRI_STATE), value=AUTO, label="bridge-performance"),
                        }
                with gr.Group(visible=False) as fusion_group:
                    with gr.Row():
                        advanced |= {
                            "fusion_bass_kick": gr.Dropdown([AUTO, *FUSION_BASS_KICK_MODES], value=AUTO,
                                                            label="fusion-bass-kick"),
                            # A textbox, not a Number: blank must stay "auto", since any value locks bass and kick.
                            "fusion_pocket_ms": gr.Textbox(label="fusion-pocket-ms", placeholder="auto",
                                                           info="Milliseconds; negative is ahead."),
                            "fusion_lead_note_target": gr.Number(label="fusion-lead-note-target", value=0,
                                                                 precision=0, info="0 = off."),
                            "fusion_lead_form": gr.File(label="fusion-lead-form (JSON)", file_types=[".json"],
                                                        type="filepath"),
                        }
                        with gr.Column(min_width=200):
                            advanced |= {
                                "fusion_comping_response": gr.Checkbox(label="fusion-comping-response", value=False),
                                "fusion_groove_detail": gr.Checkbox(label="fusion-groove-detail", value=False),
                                "fusion_drums": gr.Checkbox(label="fusion-drums", value=False),
                            }
                with gr.Group(visible=False) as prog_group:
                    with gr.Row():
                        advanced |= {
                            "prog_rhythm": gr.Dropdown([AUTO, *PROG_RHYTHM_MODES], value=AUTO, label="prog-rhythm"),
                            "prog_motif_lead": gr.Checkbox(label="prog-motif-lead", value=False),
                            "prog_tension_phrasing": gr.Radio(list(TRI_STATE), value=AUTO,
                                                              label="prog-tension-phrasing"),
                        }
            with gr.Accordion("Advanced (same flags as `cli generate`)", open=False):
                with gr.Row():
                    with gr.Column(min_width=160):
                        advanced |= {
                            "method": gr.Radio(["a", "b"], value="a", label="method",
                                               info="B = two-leg loop; turn off section-wise."),
                            "loop_midpoint": gr.Number(label="loop-midpoint", value=0, precision=0,
                                                       info="Method B; 0 = half the beats."),
                            "sections": gr.Textbox(label="sections", placeholder=", ".join(DEFAULT_SECTION_NAMES),
                                                   info="Section-wise names; blank = the default four."),
                            "sections_file": gr.File(label="sections-file (JSON)", file_types=[".json"],
                                                     type="filepath"),
                            "max_horizon_per_solve": gr.Number(label="max-horizon-per-solve", value=0, precision=0,
                                                               info="0 = unlimited."),
                            "strict_phrase_grid": gr.Checkbox(label="strict-phrase-grid", value=False),
                            "section_guided_proposals": gr.Checkbox(label="section-guided-proposals", value=False),
                        }
                    with gr.Column(min_width=160):
                        advanced |= {
                            "decoder_style": gr.Radio(["basic", "natural"], value="basic", label="decoder-style"),
                            "no_humanize": gr.Checkbox(label="no-humanize", value=False),
                            "swing_ratio": gr.Slider(0.5, 0.75, value=0.64, step=0.01, label="swing-ratio",
                                                     elem_classes="density-box"),
                            "drum_humanize": gr.Slider(0, 1, value=0, step=0.01, label="drum-humanize",
                                                       elem_classes="density-box"),
                            "subbeats_per_beat": gr.Number(label="subbeats-per-beat", value=4, precision=0),
                            "base_tuning": gr.Number(label="base-tuning", value=0, precision=0),
                            "rough_mix": gr.Radio(list(TRI_STATE), value=AUTO, label="rough-mix",
                                                  info="Stereo WAV via the optional [audio] extra."),
                        }
                    with gr.Column(min_width=160):
                        advanced |= {
                            "prior": gr.Checkbox(label="prior", value=True, info="Off = --no-prior."),
                            "prior_bundle": gr.Dropdown([AUTO, *PRIOR_BUNDLES], value=AUTO, label="prior-bundle",
                                                        allow_custom_value=True,
                                                        info="Packaged bundle, or type a folder path."),
                            "prior_genre": gr.Dropdown([AUTO, *PRIOR_GENRES], value=AUTO, label="prior-genre",
                                                       allow_custom_value=True,
                                                       info="Needs a bundle trained with genres (corpus_…_genre)."),
                            "prior_on_unavailable": gr.Radio(["error", "neutral"], value="error",
                                                             label="prior-on-unavailable",
                                                             info="Neutral = run without a missing bundle."),
                            "prior_dtype": gr.Radio(["float32", "float64"], value="float32", label="prior-dtype"),
                            "prior_batch_size": gr.Number(label="prior-batch-size", value=32, precision=0),
                            "prior_cache_size": gr.Number(label="prior-cache-size", value=512, precision=0),
                        }
                        advanced |= {
                            name: gr.Number(label=name.replace("_", "-"), value=value, minimum=0)
                            for name, value in (
                                ("head_motion", 0.0), ("phrase_periodicity", 0.0), ("harmonic_rhythm", 0.0),
                                ("lambda_target_tension", 0.0), ("lambda_groove_energy", 0.0),
                                ("lambda_section_style", 0.0), ("sigma_tension", 0.1),
                            )
                        }
            generate_button = gr.Button("Generate", variant="primary")
            dashboard = gr.HTML()
            status = gr.Markdown()
            with gr.Row(equal_height=True):
                summary = gr.Markdown(visible=False, scale=1)
                table = gr.Markdown(visible=False, scale=1)
                with gr.Column(scale=1, min_width=160):
                    midi_download = _download_component("Download MIDI")
                    score_download = _download_component("Download score JSON")
                    manifest_download = _download_component("Download manifest JSON")
                    midi_download.visible = False
                    score_download.visible = False
                    manifest_download.visible = False

    generate_button.click(  # type: ignore[attr-defined]
        fn=partial(generate_music, advanced_names=tuple(advanced), component_config=startup_component_config),
        inputs=[
            seed,
            beats,
            edo,
            meter,
            groove_family,
            tempo_bpm,
            sample_path,
            drum_density,
            bass_density,
            comping_density,
            lead_density,
            pitch_bend_range,
            rendering_method,
            bass_program,
            comping_program,
            lead_program,
            drum_track,
            section_wise,
            guitar_program,
            *advanced.values(),
        ],
        outputs=[
            dashboard,
            midi_download,
            score_download,
            manifest_download,
            summary,
            table,
            status,
        ],
        show_progress="full",
    )
    advanced["arrangement"].change(  # type: ignore[attr-defined]
        fn=_arrangement_defaults,
        inputs=advanced["arrangement"],
        outputs=[beats, tempo_bpm, section_wise, bass_program, comping_program, lead_program, guitar_program,
                 advanced["drum_humanize"], performance_group, fusion_group, prog_group],
    )

# MUS-28 evaluation dashboard: a separate page, so the generation UI above is untouched.
with demo.route("Evaluation", "evaluation"):
    build_evaluation_page(demo)

if __name__ == "__main__":
    demo.queue()
    demo.launch(server_name="localhost", server_port=7860, inbrowser=True, css=css)
