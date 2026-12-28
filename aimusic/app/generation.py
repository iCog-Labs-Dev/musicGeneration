"""Score generation service shared by the CLI and the web UI."""

from __future__ import annotations

import argparse
import dataclasses
import importlib
import json
import math
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator, Optional

from aimusic.app.components import ComponentConfig, create_components, decode_path, load_component_config
from aimusic.core.component_types import RenderRequest, RenderResult, TrackInstrumentConfig
from aimusic.core.config import (
    DecodeConfig,
    EDOConfig,
    MicrotonalRendering,
    PlanConfig, PlanMethod,
    PriorWeights,
    SBConfig,
    SectioningStrategy,
    StyleConfig,
)
from aimusic.core.core_types import BeatState, Score, ScoreSection
from aimusic.core.diagnostics import RunManifest, SBDiagnostics, StructuralDiagnostics, TimelineEvent
from aimusic.core.protocols import ScoreDecoder, ScoreRenderer, TonalMetric
from aimusic.core.rng import RNGKey
from aimusic.core.vocab import DEFAULT_METER_SIGNATURES, Vocabularies, build_default_vocabularies
from aimusic.fusion_prog import arrange_fusion_prog, fusion_track_mix
from aimusic.harmony import HARMONY_CHARTS, HarmonyChord, harmony_pulses
from aimusic.performance import audit_performance
from aimusic.planning.fusion_comping import apply_fusion_comping_response
from aimusic.planning.fusion_development import (
    FUSION_FINALE_CHORD, FUSION_FINALE_FORM, develop_fusion_bass, develop_fusion_comping,
    develop_fusion_lead, resolve_fusion_finale,
)
from aimusic.planning.fusion_lead_form import (
    FusionLeadSection, apply_fusion_lead_form, parse_lead_form, schedule_lead_form,
)
from aimusic.planning.fusion_pentatonic import apply_fusion_pentatonic
from aimusic.planning.fusion_vocabulary import apply_fusion_vocabulary
from aimusic.planning.melodic_rules import MELODIC_RULE_CHARTS, apply_melodic_rules
from aimusic.planning.performance import Performance, performance_form
from aimusic.planning.plans import (
    MethodAPlanResult, MethodARunConfig, MethodBRunConfig, PlanningSection, SectionWisePlanResult,
    run_method_a, run_method_b,
)
from aimusic.planning.protocols import CandidateGenerator
from aimusic.planning.sections import SectionPlanError, SectionTimeline
from aimusic.progressive_rock import (
    DEFAULT_TEMPO, FORM_BEATS, METERS, MIX, PROG_FORMS, PROG_HARMONY, compose_progressive_rock,
)
from aimusic.render import render_midi
from aimusic.render.midi_adapter import MidiRenderSettings
from aimusic.render.package import write_render_package
from aimusic.scoring.priors import NeuralPrior, NullPrior, Prior, validate_prior_compatibility
from aimusic.scoring.projected_prior import ProjectedCountPrior
from aimusic.scoring.tension import compare_tension_curves, realized_tension_curve, target_tension_curve
from aimusic.theory.edo import EDO


# `cli generate` default drum humanization for the fusion-prog arrangement.
FUSION_DRUM_HUMANIZE = 0.85


class GenerationError(ValueError):
    """An invalid generation request. ``exit_code`` is what the CLI exits with."""

    def __init__(self, message: str, exit_code: int = 2) -> None:
        super().__init__(message)
        self.exit_code = exit_code


@contextmanager
def _invalid_request(*errors: type[Exception]) -> Iterator[None]:
    """Re-raise ``errors`` as the ``GenerationError`` that the CLI and UI handle."""
    try:
        yield
    except GenerationError:
        raise
    except errors as exc:
        raise GenerationError(str(exc)) from exc


# The meters a run can ask for, shared by the CLI flag and the UI dropdown.
METER_CHOICES = (*DEFAULT_METER_SIGNATURES, "2/4", "6/4", "7/8", "6/8", "12/8")

@dataclass(frozen=True)
class GenerateRequest:
    """Every ``cli generate`` option. Defaults match the CLI; ``None`` means "derive it"."""

    seed: int = 42
    beats: Optional[int] = None
    edo: int = 12
    meter: str = "4/4"
    groove_family: str = "straight"
    tempo_bpm: Optional[float] = None
    sample_path: bool = False
    out: str = "./outputs"
    # Planner.
    method: str = "a"
    loop_midpoint: Optional[int] = None
    sections: Optional[tuple[str, ...]] = None
    sections_file: Optional[str] = None
    max_horizon_per_solve: Optional[int] = None
    strict_phrase_grid: bool = False
    section_guided_proposals: bool = False
    # Prior and its weights.
    prior_bundle: Optional[str] = None
    prior: bool = True
    null_prior: bool = False
    prior_genre: Optional[str] = None
    prior_device: str = "cpu"
    prior_dtype: str = "float32"
    prior_batch_size: int = 32
    prior_cache_size: int = 512
    prior_on_unavailable: str = "error"
    lambda_data: float = 1.0
    lambda_gttm: float = 1.0
    head_motion: float = 0.0
    phrase_periodicity: float = 0.0
    harmonic_rhythm: float = 0.0
    lambda_target_tension: float = 0.0
    lambda_groove_energy: float = 0.0
    lambda_section_style: float = 0.0
    sigma_tension: float = 0.1
    # Decoder.
    decoder_style: str = "basic"
    no_humanize: bool = False
    swing_ratio: float = 0.64
    subbeats_per_beat: int = 4
    drum_humanize: Optional[float] = None
    drum_density: float = 0.75
    bass_density: float = 0.60
    comping_density: float = 0.55
    lead_density: float = 0.45
    # Rendering.
    base_tuning: int = 0
    pitch_bend_range: int = 2
    rendering_method: str = MicrotonalRendering.MPE.name
    track_program: tuple[tuple[str, int], ...] = ()
    drum_track: tuple[str, ...] = ()
    components: Optional[str] = None
    rough_mix: Optional[bool] = None
    # Genre arrangements.
    arrangement: str = "default"
    harmony_mode: str = "fixed"
    harmony: Optional[str] = None
    melodic_rules: bool = False
    fusion_pentatonic: Optional[str] = None
    fusion_vocabulary: Optional[str] = None
    fusion_development: bool = False
    fusion_finale: bool = False
    fusion_lead_note_target: Optional[int] = None
    fusion_lead_form: Optional[Path] = None
    fusion_comping_response: bool = False
    fusion_bass_kick: Optional[str] = None
    fusion_pocket_ms: Optional[float] = None
    fusion_groove_detail: bool = False
    fusion_drums: bool = False
    ensemble_groove: bool = False
    bridge_comping: bool = False
    fill_mode: str = "current"
    groove_mode: str = "current"
    joint_rhythm: Optional[bool] = None
    bridge_performance: Optional[bool] = None
    prog_rhythm: Optional[str] = None
    prog_motif_lead: bool = False
    prog_tension_phrasing: Optional[bool] = None

    @classmethod
    def from_namespace(cls, args: argparse.Namespace) -> "GenerateRequest":
        """Read the known options from parsed CLI arguments; absent ones keep their defaults."""
        values = {f.name: getattr(args, f.name) for f in dataclasses.fields(cls) if hasattr(args, f.name)}
        for name in ("sections", "track_program", "drum_track"):
            if values.get(name) is not None:
                values[name] = tuple(values[name])
        return cls(**values)

    @property
    def melody_options(self) -> tuple[str, ...]:
        """The set options among the CLI's mutually exclusive melody flags."""
        flags = {
            "melodic_rules": self.melodic_rules, "fusion_pentatonic": self.fusion_pentatonic,
            "fusion_vocabulary": self.fusion_vocabulary, "fusion_development": self.fusion_development,
            "fusion_finale": self.fusion_finale,
        }
        return tuple(name for name, value in flags.items() if value)

    def resolve(
        self, *, beats: int, tempo_bpm: float, drum_humanize: float, rough_mix_profile: Path | str | None,
    ) -> "ResolvedRequest":
        """Fill in the values ``generate`` derives from the arrangement."""
        return ResolvedRequest(**{**vars(self), "beats": beats, "tempo_bpm": tempo_bpm,
                                  "drum_humanize": drum_humanize, "rough_mix_profile": rough_mix_profile})


@dataclass(frozen=True)
class ResolvedRequest(GenerateRequest):
    """A request with every derived value filled in: exactly what the pipeline runs.

    ``generate`` builds it once the arrangement has fixed the length and tempo, so the
    planning, decoding and writing stages read concrete values instead of ``None``.
    """

    beats: int = 0
    tempo_bpm: float = 0.0
    drum_humanize: float = 0.0
    rough_mix_profile: Path | str | None = None


@dataclass(frozen=True)
class GenerationResult:
    run_id: str
    output_dir: Path
    score_path: Path
    midi_path: Path
    manifest_path: Path
    package_root: Path
    edo: int
    render_result: RenderResult | None = None
    woodwind_midi_path: Path | None = None
    rough_mix_profile: Path | str | None = None


def render_rough_mix(result: GenerationResult) -> Path:
    """Render the stereo rough mix of a generated RenderPackage (optional ``[audio]`` extra)."""
    if result.rough_mix_profile is None:
        raise ValueError("this run has no rough-mix profile.")
    if result.edo != 12:
        raise GenerationError("Headless rough mix requires verified tuning support; this non-12-EDO MIDI is saved.")
    out = result.output_dir / "audio" / result.package_root.name
    audio_entry = importlib.import_module("aimusic.audio.entry")
    audio_entry.render_generated_headless(result.package_root, result.rough_mix_profile, out)
    return out


def load_json_object(path: Path, *, kind: str) -> dict[str, Any]:
    """Load a JSON object, raising an actionable error for missing or malformed files."""
    if not path.exists():
        raise GenerationError(f"Could not find {kind} at {path}", exit_code=1)
    try:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
    except json.JSONDecodeError as exc:
        raise GenerationError(f"{path} is not valid JSON ({exc}).", exit_code=1) from exc
    if not isinstance(data, dict):
        raise GenerationError(
            f"{path} must contain a JSON object at the top level, got {type(data).__name__}.", exit_code=1,
        )
    return data


def _json_ready(value: Any) -> Any:
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _json_ready(dataclasses.asdict(value))
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, tuple | list):
        return [_json_ready(item) for item in value]
    if hasattr(value, "value"):
        enum_value = getattr(value, "value", None)
        if isinstance(enum_value, str):
            return enum_value
    return value


def _segment_timeline(values: Iterable[str]) -> list[TimelineEvent]:
    items = tuple(values)
    if not items:
        return []
    events: list[TimelineEvent] = []
    start = 0
    current = items[0]
    for index, label in enumerate(items[1:], start=1):
        if label == current:
            continue
        events.append(TimelineEvent(float(start), float(index), current))
        start = index
        current = label
    events.append(TimelineEvent(float(start), float(len(items)), current))
    return events


def _build_structural_diagnostics(
    path: tuple[Any, ...],
    vocabularies: Any,
    edo: int,
    sections: tuple[PlanningSection, ...] = (),
    transition_diagnostics: tuple[Any, ...] = (),
    *,
    tonal_metric: TonalMetric | None = None,
) -> StructuralDiagnostics:
    decoded_states = path[:-1] if len(path) > 1 else path
    key_labels = [vocabularies.keys.token_for_id(state.key_id).label for state in decoded_states]
    chord_labels = [vocabularies.chords.token_for_id(state.chord_id).label for state in decoded_states]
    role_labels = [vocabularies.roles.token_for_id(state.role_id).label for state in decoded_states]
    groove_labels = [vocabularies.grooves.token_for_id(state.groove_id).label for state in decoded_states]
    boundaries = [float(index) for index, state in enumerate(decoded_states) if state.boundary_lvl > 0]

    tension_curve = realized_tension_curve(
        decoded_states, vocabularies, edo, tonal_metric=tonal_metric,
    )
    tension_target_curve = target_tension_curve(sections) if sections else []
    deviation = (
        compare_tension_curves(tension_target_curve, tension_curve, sections)
        if tension_target_curve
        else None
    )

    return StructuralDiagnostics(
        key_timeline=_segment_timeline(key_labels),
        chord_timeline=_segment_timeline(chord_labels),
        role_timeline=_segment_timeline(role_labels),
        groove_timeline=_segment_timeline(groove_labels),
        boundaries=boundaries,
        tension_curve=tension_curve,
        target_tension_curve=tension_target_curve,
        tension_deviation=dataclasses.asdict(deviation) if deviation is not None else {},
        transition_diagnostics=_json_ready(transition_diagnostics),
    )


def _build_edo(edo: int, base_tuning: int, pitch_bend_range: int, rendering_method: str) -> EDO:
    return EDO(
        EDOConfig(
            n=edo,
            base_tuning=base_tuning,
            pitch_bend_range=pitch_bend_range,
            microtonal_rendering_method=MicrotonalRendering[rendering_method],
        )
    )


def _request_edo(req: GenerateRequest) -> EDO:
    return _build_edo(req.edo, req.base_tuning, req.pitch_bend_range, req.rendering_method)


def _build_track_instruments(
    track_program: Iterable[tuple[str, int]], drum_track: Iterable[str],
) -> dict[str, TrackInstrumentConfig]:
    instruments: dict[str, TrackInstrumentConfig] = {}
    for track_name, program in track_program:
        instruments[track_name.strip().lower()] = TrackInstrumentConfig(program=program)
    for track_name in drum_track:
        normalized = track_name.strip().lower()
        existing = instruments.get(normalized)
        instruments[normalized] = TrackInstrumentConfig(
            program=None if existing is None else existing.program,
            is_drum=True,
        )
    return instruments


def _override_mix(
    mix: dict[str, TrackInstrumentConfig], overrides: dict[str, TrackInstrumentConfig],
) -> dict[str, TrackInstrumentConfig]:
    merged = dict(mix)
    for name, override in overrides.items():
        if name not in mix:
            merged[name] = override
            continue
        original = mix[name]
        merged[name] = dataclasses.replace(
            original, program=original.program if override.program is None else override.program,
            is_drum=original.is_drum or override.is_drum,
            program_changes=original.program_changes if override.program is None else (),
        )
    return merged


def _genre_settings(arrangement: str) -> tuple[Path, dict[str, Any]] | None:
    if arrangement not in {"fusion-prog", "progressive-rock"}:
        return None
    # The local workspace stores trained artifacts alongside the checkout.
    config_path = Path(__file__).resolve().parents[3] / "music-generation-priors.json"
    if not config_path.is_file():
        return None
    return config_path, load_json_object(config_path, kind="genre defaults")


def _configured_genre_prior(
    arrangement: str, explicit_bundle: str | None, settings: tuple[Path, dict[str, Any]] | None,
) -> str | None:
    if explicit_bundle or settings is None:
        return explicit_bundle
    config_path, config = settings
    configured = config.get(arrangement)
    if not isinstance(configured, str) or not configured.strip():
        raise ValueError(f"{config_path.name} requires a prior bundle for {arrangement}.")
    bundle = (config_path.parent / configured).resolve()
    if not (bundle / "manifest.json").is_file() or not (bundle / "vocabularies.json").is_file():
        raise ValueError(f"The configured prior bundle for {arrangement} is incomplete: {bundle}")
    return str(bundle)


def _load_sections_file(path: Path) -> tuple[PlanningSection, ...]:
    """Read a ``--sections-file``: a JSON list of ``PlanningSection`` objects."""
    if not path.exists():
        raise GenerationError(f"Could not find sections file at {path}", exit_code=1)
    try:
        raw_sections = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise GenerationError(f"Could not read sections file {path}: {exc}", exit_code=1) from exc
    if not isinstance(raw_sections, list):
        raise GenerationError(f"{path} must contain a JSON list of section objects.", exit_code=1)

    def optional(item: dict[str, Any], key: str, convert: Any) -> Any:
        return None if item.get(key) is None else convert(item[key])

    sections = []
    for idx, item in enumerate(raw_sections):
        if not isinstance(item, dict):
            raise GenerationError(f"Section item at index {idx} must be a dictionary.", exit_code=1)
        try:
            sections.append(PlanningSection(
                name=str(item["name"]),
                start_time=int(item["start_time"]),
                end_time=int(item["end_time"]),
                boundary_level=int(item.get("boundary_level", 2)),
                target_tension_arc=tuple(float(v) for v in item["target_tension_arc"]),
                allowed_meters=optional(item, "allowed_meters", lambda v: tuple(map(str, v))),
                groove_family=optional(item, "groove_family", str),
                target_key_id=optional(item, "target_key_id", int),
                key_region=optional(item, "key_region", lambda v: tuple(map(int, v))),
                target_density=optional(item, "target_density", float),
                target_groove_energy_arc=item.get("target_groove_energy_arc"),
                preferred_roles=optional(item, "preferred_roles", lambda v: tuple(map(str, v))),
            ))
        except SectionPlanError as exc:
            raise GenerationError(f"SectionPlanError: {exc}", exit_code=1) from exc
        except Exception as exc:
            raise GenerationError(
                f"SectionPlanError: Failed to construct PlanningSection at index {idx}: {exc}", exit_code=1,
            ) from exc
    return tuple(sections)


@dataclass(frozen=True)
class _PriorSelection:
    """The prior a run scores with, and what its bundle sets for planning."""

    prior: Prior | None
    genre: str | None
    details: dict[str, object] = dataclasses.field(default_factory=lambda: {"mode": "algorithmic_neutral"})
    memory_order: int = 1
    bundle: NeuralPrior | None = None  # Loaded even with ``--no-prior``, which keeps its vocabulary.

    @property
    def trained(self) -> bool:
        return self.bundle is not None and not isinstance(self.prior, NullPrior)


def _select_prior(
    req: GenerateRequest, bundle: str | None, *, preset_genre: str | None = None, edo: int | None = None,
) -> _PriorSelection:
    """Load ``bundle`` and settle the genre, memory order and ``--no-prior`` for one run."""
    if not bundle:
        return _PriorSelection(NullPrior() if req.null_prior or not req.prior else None, req.prior_genre)
    if req.null_prior:
        raise GenerationError("--null-prior and --prior-bundle are mutually exclusive.")
    from aimusic.ml.inference import InferenceConfig, describe_prior, load_trained_neural_prior

    loaded = load_trained_neural_prior(bundle, edo=edo, inference=InferenceConfig(
        device=req.prior_device, dtype=req.prior_dtype, batch_size=req.prior_batch_size,
        cache_size=req.prior_cache_size, on_unavailable=req.prior_on_unavailable,
    ))
    genre = req.prior_genre
    if not isinstance(loaded, NeuralPrior):  # Bundle missing, with ``--prior-on-unavailable neutral``.
        return _PriorSelection(loaded, genre, describe_prior(loaded if req.prior else None))
    assert loaded.manifest is not None
    genres = loaded.manifest.genres
    if genre is None:
        genre = preset_genre if preset_genre in genres else None
    elif not genres:
        raise GenerationError(f"prior bundle '{bundle}' does not support genre conditioning (--prior-genre {genre!r}).")
    elif genre not in genres:
        raise GenerationError(f"unsupported prior genre {genre!r}; expected one of {genres}.")
    if not req.prior:
        return _PriorSelection(NullPrior(), genre, bundle=loaded)
    return _PriorSelection(loaded, genre, describe_prior(loaded), loaded.manifest.memory_order or 1, loaded)


def _match_vocabularies(
    run: ResolvedRequest, style: StyleConfig, selection: _PriorSelection,
) -> tuple[Prior | None, Vocabularies | None]:
    """The prior and vocabularies to plan with, once the bundle is known to fit the run."""
    bundle = selection.bundle
    if bundle is None:
        return selection.prior, None
    trained = bundle.expected_vocabularies
    assert trained is not None and bundle.manifest is not None
    covered = (set(style.allowed_meters) <= trained.meters.label_map.keys()
               and set(style.groove_families) <= {groove.family for groove in trained.grooves})
    if run.arrangement != "fusion-prog":
        if covered:
            return selection.prior, trained
        validate_prior_compatibility(bundle, bundle.manifest.memory_order or 1, run.edo,
                                     build_default_vocabularies(style, edo=run.edo))
        return selection.prior, None
    trained_edo = len(trained.keys)
    if not covered or bundle.manifest.expected_edo not in (None, trained_edo):
        raise GenerationError(f"fusion-prog needs a compatible prior with {run.meter} and straight/syncopated grooves.")
    if trained_edo == run.edo:
        return selection.prior, trained
    if run.edo == 19 and trained_edo == 12 and bundle.manifest.model_family == "jax_count_prior":
        vocabularies = build_default_vocabularies(style, edo=run.edo)
        projected = ProjectedCountPrior(bundle, vocabularies, trained)
        return projected if selection.trained else selection.prior, vocabularies
    raise GenerationError("prior tuning must match the run or be a 12-EDO count prior for 19-EDO fusion.")


def _generate_progressive_rock(
    req: GenerateRequest, sections: tuple[PlanningSection, ...] | None, *,
    drum_humanize: float, rough_mix_profile: Path | str | None,
    component_config: ComponentConfig, renderer: ScoreRenderer | None,
) -> GenerationResult:
    if req.edo != 12 or req.beats not in (None, *PROG_FORMS) or req.subbeats_per_beat != 4:
        lengths = ", ".join(map(str, PROG_FORMS))
        raise GenerationError(f"progressive-rock requires 12-EDO and one of these lengths in quarter notes: {lengths}.", exit_code=2)
    if (req.sections or req.max_horizon_per_solve is not None
            or req.meter != "4/4" or req.groove_family != "straight"):
        raise GenerationError("progressive-rock supplies its own meters and sections; omit custom form options.", exit_code=2)
    densities = {"bass": req.bass_density, "comping": req.comping_density,
                 "drums": req.drum_density, "lead": req.lead_density}
    if any(not 0.0 <= value <= 1.0 for value in densities.values()):
        raise GenerationError("track density must be in [0, 1].", exit_code=2)
    muted = frozenset(name for name, value in densities.items() if value == 0.0)
    tempo = DEFAULT_TEMPO if req.tempo_bpm is None else req.tempo_bpm
    selection = _select_prior(req, req.prior_bundle, preset_genre="progressive_rock")
    vocab = None
    if selection.bundle is not None:
        from aimusic.ml.midi_ingest import METER_GRID

        vocab, trained = selection.bundle.expected_vocabularies, selection.bundle.manifest
        assert vocab is not None and trained is not None
        metadata = dict(trained.metadata)
        if (trained.expected_edo != 12 or metadata.get("meter_grid") != METER_GRID
                or not metadata.get("7/8_transitions", "").isdigit()
                or int(metadata["7/8_transitions"]) <= 0
                or not set(METERS).issubset(vocab.meters.label_map)
                or not {"straight_8ths", "syncopated_8ths"}.issubset(vocab.grooves.label_map)):
            raise GenerationError("progressive-rock needs a 12-EDO prior trained on the denominator-aware 7/8 grid,"
                  " with 4/4, 5/4, 7/8 and straight/syncopated grooves.", exit_code=2)

    mix = _override_mix(MIX, _build_track_instruments(req.track_program, req.drum_track))
    components = None
    if renderer is not None or component_config.renderer is not None:
        with _invalid_request(TypeError):
            components = create_components(
                component_config, midi_settings=MidiRenderSettings(_request_edo(req).config, mix), renderer=renderer,
            )
    form_beats = req.beats if req.beats is not None else FORM_BEATS
    rhythm_mode = req.prog_rhythm
    motif_lead = req.prog_motif_lead
    mode = req.harmony_mode
    if mode == "fixed" and motif_lead and req.harmony != PROG_HARMONY:
        raise GenerationError("--prog-motif-lead requires --harmony prog-e-minor.", exit_code=2)
    try:
        weights = PriorWeights(
            phrase_periodicity=req.phrase_periodicity,
            head_motion=req.head_motion,
            harmonic_rhythm=req.harmonic_rhythm,
            lambda_target_tension=req.lambda_target_tension,
            lambda_groove_energy=req.lambda_groove_energy,
            sigma_tension=req.sigma_tension,
        )
        arrangement = compose_progressive_rock(
            RNGKey(req.seed), tempo_bpm=tempo, muted=muted, vocabularies=vocab, prior=selection.prior,
            harmony_name=req.harmony, form_beats=form_beats, rhythm_mode=rhythm_mode,
            motif_lead=motif_lead, section_targets=sections, prior_weights=weights,
            bridge_performance=req.bridge_performance is not False,
            lead_density=req.lead_density, joint_rhythm=req.joint_rhythm,
            bridge_comping=req.bridge_comping, harmony_mode=mode,
            groove_mode=req.groove_mode,
            fill_mode=req.fill_mode, fill_humanize=drum_humanize,
            ensemble_groove=req.ensemble_groove,
            tension_phrasing=req.prog_tension_phrasing,
            memory_order=selection.memory_order, genre=selection.genre,
        )
    except ValueError as exc:
        raise GenerationError(str(exc)) from exc
    score = arrangement.score
    tick = pulse = 0
    boundaries = []
    key_timeline: list[TimelineEvent] = []
    chord_timeline: list[TimelineEvent] = []
    groove_timeline: list[TimelineEvent] = []
    for section in score.sections:
        boundaries.append(tick / score.ticks_per_beat)
        pulse_ticks = section.bar_ticks(score.ticks_per_beat) // section.numerator
        for _ in range(section.bars * section.numerator):
            start, end = tick / score.ticks_per_beat, (tick + pulse_ticks) / score.ticks_per_beat
            state = arrangement.path[pulse]
            vocab = arrangement.vocabularies
            labels = {"key": vocab.keys.token_for_id(state.key_id).label,
                      "chord": (arrangement.harmony_labels[pulse] if arrangement.harmony_labels
                                else vocab.chords.token_for_id(state.chord_id).label),
                      "groove": vocab.grooves.token_for_id(state.groove_id).label}
            for timeline, label in ((key_timeline, "key"), (chord_timeline, "chord"),
                                    (groove_timeline, "groove")):
                if timeline and timeline[-1].label == labels[label]:
                    previous = timeline[-1]
                    timeline[-1] = TimelineEvent(previous.start_time, end, labels[label])
                else:
                    timeline.append(TimelineEvent(start, end, labels[label]))
            tick += pulse_ticks
            pulse += 1
    manifest = RunManifest(
        seed=req.seed,
        config_dump=_json_ready({"arrangement": "progressive-rock", "planning": "metered-bridge",
                                 "beats": form_beats, "tempo_bpm": tempo, "muted_tracks": sorted(muted),
                                 "path_timebase": "meter-denominator-pulse", "path_pulses": pulse,
                                 "prior_bundle": req.prior_bundle, "prior": selection.details,
                                 "prior_type": "trained" if selection.trained else "null",
                                 **({"prior_genre": selection.genre} if selection.genre else {}),
                                 "track_instruments": mix,
                                 **({"components": {"renderer": components.provenance["renderer"]}} if components else {}),
                                 **({"ensemble_groove": True} if req.ensemble_groove else {}),
                                 **({"bridge_comping": arrangement.comping_report} if arrangement.comping_report else {}),
                                 **({"joint_rhythm": arrangement.rhythm_report} if arrangement.rhythm_report else {}),
                                 **({"prog_rhythm": rhythm_mode} if rhythm_mode else {}),
                                 **({"performance": arrangement.performance_report, "prog_lead": "bridge"}
                                    if arrangement.performance_report else {"prog_lead": "motif"} if motif_lead else {}),
                                 **({"prog_lead_phrasing": arrangement.lead_phrasing}
                                    if arrangement.lead_phrasing else {}),
                                 "sections": sections, "prior_weights": weights,
                                 **({"harmony": "autonomous", "harmonic_plan": arrangement.harmonic_plan}
                                    if arrangement.harmonic_plan else
                                    {"harmony": req.harmony} if arrangement.harmony_labels else {})}),
        structural_stats=StructuralDiagnostics(
            key_timeline=key_timeline,
            chord_timeline=chord_timeline, groove_timeline=groove_timeline, boundaries=boundaries,
            transition_diagnostics=list(arrangement.transition_diagnostics),
        ),
        sb_stats=SBDiagnostics.from_solution(arrangement.solution),
    )
    run = req.resolve(beats=form_beats, tempo_bpm=tempo, drum_humanize=drum_humanize,
                      rough_mix_profile=rough_mix_profile)
    return _write_generation(run, score, manifest, mix, path=arrangement.path, vocabularies=arrangement.vocabularies,
                             renderer=components.renderer if components else None)


@_invalid_request(ValueError)
def generate(
    request: GenerateRequest,
    *,
    tonal_metric: TonalMetric | None = None,
    candidate_generator: CandidateGenerator | None = None,
    decoder: ScoreDecoder | None = None,
    renderer: ScoreRenderer | None = None,
    component_config: ComponentConfig | None = None,
) -> GenerationResult:
    """Plan, decode and write the score, MIDI, manifest and RenderPackage for ``request``."""
    req = request
    melody = req.melody_options
    if len(melody) > 1:  # argparse enforces this for the CLI; API callers reach it here.
        raise GenerationError(f"choose one melody option, not {' and '.join(melody)}.")
    if req.rendering_method not in MicrotonalRendering.__members__:
        raise GenerationError(f"unknown rendering method {req.rendering_method!r}.")
    method_b = req.method == "b"
    midpoint = req.loop_midpoint
    if midpoint is not None and not method_b:
        raise GenerationError("--loop-midpoint requires --method b")
    if method_b and (req.sections or req.sections_file
                     or req.arrangement != "default" or req.harmony):
        raise GenerationError("Method B defines its own form and requires the default arrangement")

    drum_humanize = req.drum_humanize
    if drum_humanize is None:
        drum_humanize = FUSION_DRUM_HUMANIZE if req.arrangement == "fusion-prog" else 0.0
    if not 0 <= drum_humanize <= 1:
        raise GenerationError("--drum-humanize must be between 0 and 1.", exit_code=2)
    sections: Optional[tuple[PlanningSection, ...]] = None
    beats = req.beats
    if req.sections_file:
        sections = _load_sections_file(Path(req.sections_file))
        if req.arrangement != "progressive-rock":
            if beats is None and sections:
                beats = sections[-1].end_time
            try:
                SectionTimeline(sections=sections, total_beats=0 if beats is None else beats, edo=req.edo)
            except SectionPlanError as exc:
                raise GenerationError(f"SectionPlanError: {exc}", exit_code=1) from exc

    harmony_name = req.harmony
    if "autonomous" in (req.groove_mode, req.fill_mode):
        if req.joint_rhythm is False:
            raise GenerationError("autonomous grooves or fills require joint rhythm.", exit_code=2)
        req = dataclasses.replace(req, joint_rhythm=True)
    if req.ensemble_groove:
        req = dataclasses.replace(req, bridge_comping=True)
    autonomous = req.harmony_mode == "autonomous"
    if autonomous:
        bases = {"fusion-prog": "fusion-development", "progressive-rock": PROG_HARMONY}
        genre = req.arrangement
        if (genre not in bases or harmony_name not in (None, bases[genre])
                or req.bridge_performance is False
                or any((req.fusion_pentatonic, req.fusion_vocabulary, req.fusion_lead_note_target,
                        req.sections, req.melodic_rules))):
            raise GenerationError("autonomous harmony requires a genre performance bridge without chart overrides.", exit_code=2)
    finale = req.fusion_finale
    developed = req.fusion_development or finale
    fusion_prog = req.arrangement == "fusion-prog"
    if developed:
        if (not fusion_prog or req.edo != 12 or harmony_name not in (None, "fusion-development", "minor-i-iv-v", "major-ii-v-i")
                or req.rendering_method != MicrotonalRendering.MPE.name):
            raise GenerationError("developed fusion requires 12-EDO fusion-prog, fusion-development, minor-i-iv-v or major-ii-v-i, "
                  "and pitch-wheel rendering.", exit_code=2)
        harmony_name = harmony_name or "fusion-development"
    tonic = {"minor-i-iv-v": "Cm9", "major-ii-v-i": "Cmaj7"}.get(harmony_name or "", FUSION_FINALE_CHORD)
    beats_per_bar = 5 if developed and req.meter == "5/4" else 4
    distinct_grooves = req.fusion_groove_detail
    if distinct_grooves and beats_per_bar != 5:
        raise GenerationError("--fusion-groove-detail requires developed fusion in 5/4.", exit_code=2)
    expressive_drums = req.fusion_drums or developed
    fusion_pentatonic = req.fusion_pentatonic
    fusion_vocabulary = req.fusion_vocabulary
    if fusion_vocabulary and (req.arrangement != "fusion-prog"
                              or harmony_name != "fusion-scales" or req.edo != 12):
        raise GenerationError("--fusion-vocabulary requires fusion-prog, fusion-scales, and 12-EDO.", exit_code=2)
    if fusion_vocabulary == "expressive" and req.rendering_method != MicrotonalRendering.MPE.name:
        raise GenerationError("expressive fusion vocabulary requires MPE pitch-wheel rendering.", exit_code=2)
    if fusion_pentatonic and (req.arrangement != "fusion-prog"
                              or harmony_name != "cm7-vamp" or req.edo != 12):
        raise GenerationError("--fusion-pentatonic requires fusion-prog, cm7-vamp, and 12-EDO.", exit_code=2)
    if expressive_drums and req.arrangement != "fusion-prog":
        raise GenerationError("--fusion-drums requires the fusion-prog arrangement.", exit_code=2)
    if req.melodic_rules and harmony_name not in MELODIC_RULE_CHARTS:
        raise GenerationError("--melodic-rules requires major-ii-v-i, minor-line-cliche, or a modal vamp.", exit_code=2)
    if harmony_name and (req.arrangement == "default" or req.sections):
        raise GenerationError("--harmony requires fusion-prog or progressive-rock with no custom sections.", exit_code=2)
    pocket_ms = req.fusion_pocket_ms
    bass_kick_mode = req.fusion_bass_kick
    if developed:
        bass_kick_mode = bass_kick_mode or "counterpoint"
        pocket_ms = 12.0 if pocket_ms is None else pocket_ms
    if bass_kick_mode is None and pocket_ms is not None:
        bass_kick_mode = "locked"
    if bass_kick_mode and not fusion_prog:
        raise GenerationError("fusion bass-kick and pocket controls require the fusion-prog arrangement.", exit_code=2)
    lead_form_path = req.fusion_lead_form
    target = req.fusion_lead_note_target
    if target is not None and not (developed and req.lead_density > 0 and (lead_form_path or finale)):
        raise GenerationError("--fusion-lead-note-target requires a developed fusion lead with a form.", exit_code=2)
    if lead_form_path is not None and not fusion_prog:
        raise GenerationError("--fusion-lead-form requires the fusion-prog arrangement.", exit_code=2)
    if req.fusion_comping_response and not fusion_prog:
        raise GenerationError("--fusion-comping-response requires the fusion-prog arrangement.", exit_code=2)
    if req.arrangement != "progressive-rock" and (
        req.prog_rhythm or req.prog_motif_lead
        or req.prog_tension_phrasing
        or harmony_name == PROG_HARMONY
    ):
        raise GenerationError("the prog-rock rhythm, lead, and chart options require the progressive-rock arrangement.", exit_code=2)
    arrangement_name = req.arrangement
    try:
        settings = _genre_settings(arrangement_name)
        req = dataclasses.replace(
            req, prior_bundle=_configured_genre_prior(arrangement_name, req.prior_bundle, settings),
        )
        rough_mix = req.rough_mix
        rough_mix_profile: Path | str | None = "portable-preview" if rough_mix else None
        if settings is not None and rough_mix is not False:
            config_path, config = settings
            profiles = config.get("rough_mix_profiles", {})
            if not isinstance(profiles, dict):
                raise ValueError(f"{config_path.name} requires rough_mix_profiles to be an object.")
            profile = profiles.get(arrangement_name)
            if profile is not None:
                if not isinstance(profile, str) or not profile.strip():
                    raise ValueError(f"{config_path.name} requires a rough-mix profile path for {arrangement_name}.")
                genre_profile = config_path.parent / profile
                if not genre_profile.is_file():
                    raise ValueError(f"Missing genre rough-mix profile: {genre_profile}")
                rough_mix_profile = genre_profile
    except GenerationError:
        raise
    except ValueError as exc:
        raise GenerationError(str(exc)) from exc
    if component_config is not None and req.components is not None:
        raise GenerationError("supply one component configuration, not both an object and a file.")
    if component_config is None:
        with _invalid_request(OSError, TypeError):
            component_config = load_component_config(req.components)
    if fusion_prog and (decoder is not None or component_config.decoder is not None):
        raise GenerationError("fusion-prog writes its own parts, so it does not support a custom decoder.")
    if arrangement_name == "progressive-rock":
        # Its composer plans and writes the parts itself, so only the renderer can be replaced.
        overrides = {"tonal_metric": tonal_metric, "candidate_generator": candidate_generator, "decoder": decoder}
        unsupported = [role for role, override in overrides.items()
                       if override is not None or getattr(component_config, role) is not None]
        if unsupported:
            raise GenerationError(f"progressive-rock supports only a renderer override, not {', '.join(unsupported)}.")
        return _generate_progressive_rock(req, sections, drum_humanize=drum_humanize,
                                          rough_mix_profile=rough_mix_profile,
                                          component_config=component_config, renderer=renderer)
    lead_form: tuple[FusionLeadSection, ...] = ()
    if lead_form_path is not None:
        try:
            config = load_json_object(Path(lead_form_path), kind="fusion lead form")
            lead_form = parse_lead_form(config.get("sections"))
        except GenerationError:
            raise
        except ValueError as exc:
            raise GenerationError(f"invalid fusion lead form. {exc}") from exc
    flow = req.ensemble_groove and fusion_prog and not lead_form and target is None
    if finale and flow:
        if beats is None:
            beats = beats_per_bar * (1 + sum(s.bars for s in FUSION_FINALE_FORM))
        if beats < 2 * beats_per_bar:
            raise GenerationError("ensemble finale needs a groove bar and a final chord.", exit_code=2)
    elif finale:
        lead_form = (*(lead_form or FUSION_FINALE_FORM), FusionLeadSection("Final chord", 1, 0))
    if lead_form:
        if target is not None:
            size = len(schedule_lead_form(lead_form))
            if not size or not 2 * size <= target <= 13 * size:
                raise GenerationError(f"need active lead bars and {2 * size} to {13 * size} attacks.", exit_code=2)
        form_beats = beats_per_bar * sum(section.bars for section in lead_form)
        if beats is not None and beats != form_beats:
            raise GenerationError(f"--beats must match the fusion lead form ({form_beats} beats).", exit_code=2)
        beats = form_beats
    if beats is None:
        if autonomous:
            beats = 16 * beats_per_bar
        else:
            beats = beats_per_bar * len(HARMONY_CHARTS[harmony_name].split()) if harmony_name else 8
    tempo_bpm = req.tempo_bpm
    if tempo_bpm is None:
        tempo_bpm = 118.0 if developed else 120.0
    run = req.resolve(beats=beats, tempo_bpm=tempo_bpm, drum_humanize=drum_humanize,
                      rough_mix_profile=rough_mix_profile)
    if pocket_ms is not None and (not math.isfinite(pocket_ms) or abs(pocket_ms) * run.tempo_bpm > 7_500):
        raise GenerationError("fusion pocket offset must be within half a sixteenth note at this tempo.", exit_code=2)
    if fusion_prog and (run.edo not in (12, 19) or run.meter != f"{beats_per_bar}/4"
                        or run.beats < beats_per_bar or run.beats % beats_per_bar or run.subbeats_per_beat != 4):
        raise GenerationError("fusion-prog requires 12-EDO or 19-EDO, 4/4 (or 5/4 with --fusion-development), "
              "a whole number of bars, and four subbeats per beat.", exit_code=2)
    if run.melodic_rules and run.edo != 12:
        raise GenerationError("--melodic-rules requires 12-EDO.", exit_code=2)
    performance = None
    requested = run.bridge_performance
    specialist = any((run.fusion_pentatonic, run.fusion_vocabulary, run.fusion_lead_note_target, run.sections))
    if run.joint_rhythm and (
        not fusion_prog or specialist or requested is False or bass_kick_mode == "locked"
    ):
        raise GenerationError("joint rhythm needs a genre performance bridge and unlocked bass and drums.", exit_code=2)
    if run.bridge_comping and (not fusion_prog or specialist or requested is False):
        raise GenerationError("bridge comping requires a genre performance bridge.", exit_code=2)
    if requested and (not fusion_prog or specialist):
        raise GenerationError("bridge performance needs one genre bridge without a separate melody override.", exit_code=2)
    if fusion_prog and not specialist and requested is not False:
        segments = tuple(ScoreSection(s.name, beats_per_bar, 4, s.bars) for s in lead_form) or (
            ScoreSection("Fusion", beats_per_bar, 4, run.beats // beats_per_bar),
        )
        if flow and finale:
            segments = (ScoreSection("Groove", beats_per_bar, 4, run.beats // beats_per_bar - 1),
                        ScoreSection("Final chord", beats_per_bar, 4, 1))
        performance = performance_form("fusion-prog", segments, run.lead_density, key=RNGKey(run.seed),
                                       targets=sections, lead_form=lead_form,
                                       ensemble_groove=run.ensemble_groove)
        if sections is None:
            sections = performance.sections()
    style_config = StyleConfig(
        strict_phrase_grid=run.strict_phrase_grid,
        allowed_meters=(run.meter,),
        groove_families=("straight", "syncopated") if fusion_prog else (run.groove_family,),
    )
    prior_bundle = run.prior_bundle
    if (prior_bundle is None and not run.null_prior and run.edo == 12 and run.meter in ("4/4", "5/4", "7/4")
            and set(style_config.groove_families) <= {"straight", "syncopated"}):
        prior_bundle = "main_model"
    selection = _select_prior(run, prior_bundle, preset_genre="jazz_fusion" if fusion_prog else None,
                              edo=None if fusion_prog else run.edo)
    prior, bundle_vocab = _match_vocabularies(run, style_config, selection)
    decode_config = DecodeConfig(
        decoder_style=run.decoder_style,
        humanize=not run.no_humanize,
        swing_ratio=run.swing_ratio,
        subbeats_per_beat=run.subbeats_per_beat,
        drum_density=run.drum_density,
        bass_density=run.bass_density,
        comping_density=run.comping_density,
        lead_density=run.lead_density,
    )
    plan_config = PlanConfig(
        sectioning_strategy=(
            SectioningStrategy.SECTION_WISE if run.sections
            else SectioningStrategy.SINGLE_PASS
        ),
        section_names=tuple(run.sections or ()),
        section_guided_proposals=bool(run.section_guided_proposals),
    )
    sb_config = SBConfig(
        horizon_t=run.beats,
        k_max=24 if fusion_prog else SBConfig().k_max,
        proposal_budget=96 if fusion_prog else SBConfig().proposal_budget,
        max_horizon_per_solve=run.max_horizon_per_solve,
        section_guided_proposals=bool(run.section_guided_proposals),
        memory_order=selection.memory_order,
    )
    prior_weights = PriorWeights(
        lambda_data=run.lambda_data,
        lambda_gttm=run.lambda_gttm,
        phrase_periodicity=run.phrase_periodicity,
        head_motion=run.head_motion,
        harmonic_rhythm=run.harmonic_rhythm,
        lambda_target_tension=run.lambda_target_tension,
        lambda_section_style=run.lambda_section_style,
        lambda_groove_energy=run.lambda_groove_energy,
        sigma_tension=run.sigma_tension,
    )
    if method_b:
        plan_config = dataclasses.replace(plan_config, method=PlanMethod.METHOD_B,
                                          loop_midpoint=run.beats // 2 if midpoint is None else midpoint)
    run_config = (MethodBRunConfig if method_b else MethodARunConfig)(
        total_beats=run.beats,
        seed=run.seed,
        use_sampling=run.sample_path,
        style_config=style_config,
        decode_config=decode_config,
        prior_weights=prior_weights,
        plan_config=plan_config,
        sb_config=sb_config,
        edo=run.edo,
        sections=sections,
        genre=selection.genre,
    )
    track_instruments = _build_track_instruments(run.track_program, run.drum_track)
    if developed:
        track_instruments.setdefault("lead", TrackInstrumentConfig(program=80))
    if fusion_prog:
        track_instruments = _override_mix(
            fusion_track_mix(run.beats // beats_per_bar, beats_per_bar), track_instruments,
        )
    with _invalid_request(TypeError):
        components = create_components(
            component_config, midi_settings=MidiRenderSettings(_request_edo(run).config, track_instruments),
            tonal_metric=tonal_metric, candidate_generator=candidate_generator, decoder=decoder, renderer=renderer,
        )
    widths = (beats_per_bar,) * (run.beats // beats_per_bar)
    if autonomous:
        from aimusic.planning.harmonic_form import plan_harmony
        assert performance is not None
        try:
            harmony, harmonic_plan = plan_harmony(performance, widths, RNGKey(run.seed))
        except ValueError as exc:
            raise GenerationError(str(exc)) from exc
    else:
        harmony = harmony_pulses(harmony_name, widths, final_chord=tonic if finale else None)
    plan_result: MethodAPlanResult | SectionWisePlanResult
    if isinstance(run_config, MethodBRunConfig):
        plan_result, next_key = run_method_b(
            run_config, key=RNGKey(run.seed), prior=prior, vocabularies=bundle_vocab,
            tonal_metric=components.tonal_metric, candidate_generator=components.candidate_generator,
        )
    else:
        plan_result, next_key = run_method_a(
            run_config, key=RNGKey(seed=run.seed), prior=prior, vocabularies=bundle_vocab,
            tonal_metric=components.tonal_metric, candidate_generator=components.candidate_generator,
            harmony_form=tuple(chord.bridge_chord_in(run.edo) for chord in harmony), performance=performance,
        )
    structural_stats = _build_structural_diagnostics(
        plan_result.path,
        plan_result.vocabularies,
        edo=run.edo,
        sections=plan_result.endpoints.sections,
        transition_diagnostics=plan_result.diagnostics.transition_diagnostics,
        tonal_metric=components.tonal_metric,
    )
    if fusion_prog:
        arrangement = arrange_fusion_prog(plan_result.path, plan_result.vocabularies, key=next_key,
                                          tempo_bpm=run.tempo_bpm, decode_config=decode_config,
                                          harmony=harmony, expressive_drums=expressive_drums, edo=run.edo,
                                          bass_kick_mode=bass_kick_mode, pocket_ms=pocket_ms or 0.0,
                                          beats_per_bar=beats_per_bar, distinct_grooves=distinct_grooves,
                                          performance=performance, lead_bends=developed)
        score = arrangement.score
        structural_stats.chord_timeline = _segment_timeline(arrangement.chords)
        structural_stats.key_timeline = _segment_timeline(arrangement.keys)
        structural_stats.groove_timeline = _segment_timeline(arrangement.grooves)
    else:
        score, _ = decode_path(
            components.decoder, plan_result.path, decode_config=decode_config, vocabularies=plan_result.vocabularies,
            edo=run.edo, tempo_bpm=run.tempo_bpm, key=next_key,
            sections=plan_result.endpoints.sections,
        )
    manifest = RunManifest(
        seed=run.seed,
        config_dump=_json_ready(
            {
                "run_config": run_config,
                "meter": run.meter,
                **({"meter_grouping": [3, 2]} if beats_per_bar == 5 else {}),
                **({"ensemble_groove": True} if run.ensemble_groove else {}),
                **({"fusion_groove_mapping": "per-label"} if distinct_grooves else {}),
                "groove_family": run.groove_family,
                "tempo_bpm": run.tempo_bpm,
                "output_dir": run.out,
                "base_tuning": run.base_tuning,
                "pitch_bend_range": run.pitch_bend_range,
                "rendering_method": run.rendering_method,
                "track_instruments": track_instruments,
                **({"arrangement": "fusion-prog"} if fusion_prog else {}),
                **({"prior_bundle": prior_bundle} if prior_bundle or fusion_prog else {}),
                **({"harmony": "autonomous", "harmonic_plan": harmonic_plan}
                   if autonomous else {"harmony": harmony_name} if harmony else {}),
                **({"drum_mode": "fusion-contour"} if expressive_drums else {}),
                **({"bass_kick_mode": bass_kick_mode, "pocket_ms": pocket_ms or 0.0} if bass_kick_mode else {}),
                **({"fusion_flow": True} if flow else {}),
                **({"final_chord": tonic} if finale else {}),
                **({"prior_pitch_projection": "19-edo-to-12-edo"} if isinstance(prior, ProjectedCountPrior) else {}),
                "prior": selection.details,
                "prior_type": "trained" if selection.trained else "null" if isinstance(prior, NullPrior) else "configured",
                **({"prior_genre": selection.genre} if selection.genre else {}),
                "components": components.provenance,
            }
        ),
        structural_stats=structural_stats,
        sb_stats=SBDiagnostics.from_plan(plan_result),
    )
    return _write_generation(run, score, manifest, track_instruments, path=plan_result.path,
                      vocabularies=plan_result.vocabularies, lead_form=lead_form,
                      comping_chords=arrangement.chords if fusion_prog else (), harmony=harmony,
                      beats_per_bar=beats_per_bar,
                      renderer=components.renderer, performance=performance)


def _write_generation(
    run: ResolvedRequest, score: Score, manifest: RunManifest,
    track_instruments: dict[str, TrackInstrumentConfig], *,
    path: tuple[BeatState, ...] = (), vocabularies: Vocabularies | None = None,
    lead_form: tuple[FusionLeadSection, ...] = (),
    renderer: ScoreRenderer | None = None,
    performance: Performance | None = None,
    comping_chords: tuple[str, ...] = (),
    harmony: tuple[HarmonyChord, ...] = (),
    beats_per_bar: int = 4,
) -> GenerationResult:
    finale = run.fusion_finale
    developed = run.fusion_development or finale
    if performance:
        manifest.config_dump["melody_mode"] = "bridge-performance"
    if run.melodic_rules and run.lead_density > 0:
        assert vocabularies is not None and run.harmony is not None  # validated in generate()
        score = apply_melodic_rules(score, path, vocabularies, chart=run.harmony, key=RNGKey(run.seed))
        manifest.config_dump["melody_mode"] = "structured-bridge"
    fusion_pentatonic = run.fusion_pentatonic
    if fusion_pentatonic:
        manifest.config_dump["melody_mode"] = fusion_pentatonic
        if run.lead_density > 0:
            score = apply_fusion_pentatonic(score, bars=run.beats // 4, mode=fusion_pentatonic,
                                          key=RNGKey(run.seed))
    fusion_vocabulary = run.fusion_vocabulary
    if fusion_vocabulary:
        manifest.config_dump["melody_mode"] = f"fusion-{fusion_vocabulary}"
        if run.lead_density > 0:
            score = apply_fusion_vocabulary(score, bars=run.beats // 4, mode=fusion_vocabulary,
                                          key=RNGKey(run.seed), bend_range=run.pitch_bend_range)
    if developed and not performance:
        manifest.config_dump["melody_mode"] = "fusion-development"
        if run.lead_density > 0:
            score = develop_fusion_lead(score, harmony, RNGKey(run.seed), beats_per_bar=beats_per_bar)
    if lead_form:
        if performance:
            planned_bars = sorted({1 + n.ton // (score.ticks_per_beat * beats_per_bar)
                                   for n in score.note_events if n.track == "lead"})
        else:
            active = schedule_lead_form(lead_form)
            planned_bars = [bar + 1 for bar in active]
            score = apply_fusion_lead_form(score, active, beats_per_bar=beats_per_bar)
        manifest.config_dump["fusion_lead_form"] = {
            "sections": _json_ready(lead_form),
            "scheduled_lead_bars": planned_bars,
        }
    if developed and manifest.config_dump.get("bass_kick_mode") == "counterpoint":
        score = develop_fusion_bass(score, harmony, RNGKey(run.seed), manifest.config_dump["pocket_ms"],
                                   beats_per_bar=beats_per_bar)
    if run.fusion_comping_response or developed:
        score = apply_fusion_comping_response(score, comping_chords, beats_per_bar=beats_per_bar)
        manifest.config_dump["comping_mode"] = "lead-response"
    if developed:
        score = develop_fusion_comping(score, harmony, RNGKey(run.seed), beats_per_bar=beats_per_bar,
                                       three_note_shells=finale)
        manifest.config_dump["comping_mode"] = "lead-response-planing"
    if finale:
        score = resolve_fusion_finale(score, tonic=harmony[-1].label, beats_per_bar=beats_per_bar, bars=run.beats // beats_per_bar,
                                      pocket_ms=manifest.config_dump["pocket_ms"])
    if performance:
        assert vocabularies is not None
        joint = run.joint_rhythm
        if joint is True or (joint is None and manifest.config_dump.get("bass_kick_mode") != "locked"):
            from aimusic.planning.joint_rhythm import joint_rhythm
            score, rhythm = joint_rhythm(score, path, vocabularies, performance, harmony, RNGKey(run.seed),
                                         pocket_ms=manifest.config_dump.get("pocket_ms", 0.), edo=run.edo,
                                         funk=performance.ensemble_groove,
                                         groove_mode=run.groove_mode,
                                         fill_mode=run.fill_mode,
                                         fill_humanize=run.drum_humanize)
            manifest.config_dump["joint_rhythm"] = rhythm
        if run.bridge_comping:
            from aimusic.planning.bridge_comping import bridge_comping
            score, keys = bridge_comping(score, path, vocabularies, performance, harmony, RNGKey(run.seed),
                                           edo=run.edo)
            manifest.config_dump.update(comping_mode="bridge", bridge_comping=keys)
        manifest.config_dump["performance"] = audit_performance(score, path, vocabularies, performance,
                                                                  harmony, run.edo)
    target = run.fusion_lead_note_target
    if target is not None:
        from aimusic.planning.fusion_density import realize_density_lead

        # Freeze the responsive backing for controlled comparisons.
        assert vocabularies is not None and lead_form
        score, counts = realize_density_lead(score, harmony, path, vocabularies, active,
                                             beats_per_bar, target, RNGKey(run.seed))
        manifest.config_dump["fusion_density_bridge"] = {
            "target": target, "attacks_by_bar": {str(i + 1): n for i, n in counts.items()},
        }
    if amount := run.drum_humanize:
        from aimusic.drum_humanizer import humanize_drums
        fills = manifest.config_dump.get("joint_rhythm", {}).get("fill_plan")
        if fills:
            report = fills.pop("humanize")
        else:
            score, report = humanize_drums(score, RNGKey(run.seed), amount)
        manifest.config_dump["drum_humanize"] = report
        if audit := manifest.config_dump.get("performance"):
            from aimusic.drum_humanizer import update_drum_audit
            update_drum_audit(score, audit["pulses"])
    out_dir = Path(run.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    score_path = out_dir / f"{manifest.run_id}_score.json"
    midi_path = out_dir / f"{manifest.run_id}.mid"
    manifest_path = out_dir / f"{manifest.run_id}_manifest.json"
    with score_path.open("w", encoding="utf-8") as f:
        json.dump(score.to_dict(), f, indent=2)

    render_result: RenderResult | None = None
    if renderer is None:
        render_midi(score, _request_edo(run), str(midi_path), track_instruments=track_instruments)
    else:
        render_result = renderer(score, RenderRequest(str(midi_path), "midi"))
        midi_path = Path(render_result.output_path)

    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest.to_dict(), f, indent=2)

    track_programs = {
        name: (None if cfg.is_drum else cfg.program)
        for name, cfg in track_instruments.items()
    }
    package = write_render_package(
        out_dir,
        score=score,
        midi_path=midi_path,
        manifest=manifest,
        path=path,
        vocabularies=vocabularies,
        edo=run.edo,
        base_tuning=run.base_tuning,
        pitch_bend_range=run.pitch_bend_range,
        rendering_method=run.rendering_method,
        track_programs=track_programs,
        run_id=manifest.run_id,
    )
    woodwind_midi_path = None
    if run.arrangement == "fusion-prog" and run.edo == 12:
        from aimusic.render.woodwinds import export_trio
        companion = out_dir / "woodwinds" / midi_path.name
        if export_trio(midi_path, companion):
            woodwind_midi_path = companion
    return GenerationResult(
        run_id=manifest.run_id, output_dir=out_dir, score_path=score_path, midi_path=midi_path,
        manifest_path=manifest_path, package_root=package.root, edo=run.edo, render_result=render_result,
        woodwind_midi_path=woodwind_midi_path, rough_mix_profile=run.rough_mix_profile,
    )
