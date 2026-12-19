"""Score generation service shared by the CLI and the web UI."""

from __future__ import annotations

import argparse
import dataclasses
import importlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Optional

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
from aimusic.core.vocab import Vocabularies, build_default_vocabularies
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
from aimusic.planning.plans import MethodARunConfig, MethodBRunConfig, PlanningSection, run_method_a, run_method_b
from aimusic.planning.protocols import CandidateGenerator
from aimusic.progressive_rock import (
    DEFAULT_TEMPO, FORM_BEATS, METERS, MIX, PROG_FORMS, PROG_HARMONY, compose_progressive_rock,
)
from aimusic.render import render_midi
from aimusic.render.midi_adapter import MidiRenderSettings
from aimusic.render.package import write_render_package
from aimusic.scoring.priors import NullPrior, Prior
from aimusic.scoring.projected_prior import ProjectedCountPrior
from aimusic.scoring.tension import compare_tension_curves, realized_tension_curve, target_tension_curve
from aimusic.theory.edo import EDO


_MELODY_OPTIONS = ("melodic_rules", "fusion_pentatonic", "fusion_vocabulary", "fusion_development", "fusion_finale")


class GenerationError(ValueError):
    """An invalid generation request. ``exit_code`` is what the CLI exits with."""

    def __init__(self, message: str, exit_code: int = 2) -> None:
        super().__init__(message)
        self.exit_code = exit_code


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

    def _working_args(self) -> argparse.Namespace:
        # Resolution fills derived values (beats, tempo, ...) on a private mutable copy.
        return argparse.Namespace(**{f.name: getattr(self, f.name) for f in dataclasses.fields(self)})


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


def _build_edo(args: argparse.Namespace) -> EDO:
    return EDO(
        EDOConfig(
            n=args.edo,
            base_tuning=args.base_tuning,
            pitch_bend_range=args.pitch_bend_range,
            microtonal_rendering_method=MicrotonalRendering[args.rendering_method],
        )
    )



def _build_track_instruments(args: argparse.Namespace) -> dict[str, TrackInstrumentConfig]:
    instruments: dict[str, TrackInstrumentConfig] = {}
    for track_name, program in args.track_program:
        instruments[track_name.strip().lower()] = TrackInstrumentConfig(program=program)
    for track_name in args.drum_track:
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


def _generate_progressive_rock(
    args: argparse.Namespace, sections: tuple[PlanningSection, ...] | None = None,
) -> GenerationResult:
    if args.edo != 12 or args.beats not in (None, *PROG_FORMS) or args.subbeats_per_beat != 4:
        lengths = ", ".join(map(str, PROG_FORMS))
        raise GenerationError(f"progressive-rock requires 12-EDO and one of these lengths in quarter notes: {lengths}.", exit_code=2)
    if (args.sections or args.max_horizon_per_solve is not None
            or args.meter != "4/4" or args.groove_family != "straight"):
        raise GenerationError("progressive-rock supplies its own meters and sections; omit custom form options.", exit_code=2)
    densities = {"bass": args.bass_density, "comping": args.comping_density,
                 "drums": args.drum_density, "lead": args.lead_density}
    if any(not 0.0 <= value <= 1.0 for value in densities.values()):
        raise GenerationError("track density must be in [0, 1].", exit_code=2)
    muted = frozenset(name for name, value in densities.items() if value == 0.0)
    tempo = DEFAULT_TEMPO if args.tempo_bpm is None else args.tempo_bpm
    vocab = None
    prior = None
    if args.prior_bundle:
        try:
            from aimusic.ml.bundle import load_vocabularies_json
            from aimusic.ml.inference import load_trained_neural_prior
            from aimusic.ml.midi_ingest import METER_GRID
        except ImportError:
            raise GenerationError("loading the trained prior requires JAX and Orbax in this Python environment.", exit_code=1)
        bundle = Path(args.prior_bundle)
        loaded_prior = load_trained_neural_prior(str(bundle))
        if getattr(args, "prior", True):
            prior = loaded_prior
        _, _, vocab = load_vocabularies_json(bundle / "vocabularies.json")
        assert loaded_prior.manifest is not None
        metadata = dict(loaded_prior.manifest.metadata)
        if (loaded_prior.manifest.expected_edo != 12 or metadata.get("meter_grid") != METER_GRID
                or not metadata.get("7/8_transitions", "").isdigit()
                or int(metadata["7/8_transitions"]) <= 0
                or not set(METERS).issubset(vocab.meters.label_map)
                or not {"straight_8ths", "syncopated_8ths"}.issubset(vocab.grooves.label_map)):
            raise GenerationError("progressive-rock needs a 12-EDO prior trained on the denominator-aware 7/8 grid,"
                  " with 4/4, 5/4, 7/8 and straight/syncopated grooves.", exit_code=2)

    form_beats = args.beats if args.beats is not None else FORM_BEATS
    rhythm_mode = getattr(args, "prog_rhythm", None)
    motif_lead = getattr(args, "prog_motif_lead", False)
    mode = getattr(args, "harmony_mode", "fixed")
    if mode == "fixed" and motif_lead and getattr(args, "harmony", None) != PROG_HARMONY:
        raise GenerationError("--prog-motif-lead requires --harmony prog-e-minor.", exit_code=2)
    try:
        weights = PriorWeights(
            phrase_periodicity=getattr(args, "phrase_periodicity", 0.0),
            head_motion=getattr(args, "head_motion", 0.0),
            harmonic_rhythm=getattr(args, "harmonic_rhythm", 0.0),
            lambda_target_tension=getattr(args, "lambda_target_tension", 0.0),
            lambda_groove_energy=getattr(args, "lambda_groove_energy", 0.0),
            sigma_tension=getattr(args, "sigma_tension", 0.1),
        )
        arrangement = compose_progressive_rock(
            RNGKey(args.seed), tempo_bpm=tempo, muted=muted, vocabularies=vocab, prior=prior,
            harmony_name=getattr(args, "harmony", None), form_beats=form_beats, rhythm_mode=rhythm_mode,
            motif_lead=motif_lead, section_targets=sections, prior_weights=weights,
            bridge_performance=getattr(args, "bridge_performance", None) is not False,
            lead_density=args.lead_density, joint_rhythm=getattr(args, "joint_rhythm", None),
            bridge_comping=getattr(args, "bridge_comping", False), harmony_mode=mode,
            groove_mode=getattr(args, "groove_mode", "current"),
            fill_mode=getattr(args, "fill_mode", "current"), fill_humanize=getattr(args, "drum_humanize", 0.),
            ensemble_groove=getattr(args, "ensemble_groove", False),
            tension_phrasing=getattr(args, "prog_tension_phrasing", None),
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
    mix = _override_mix(MIX, _build_track_instruments(args))
    manifest = RunManifest(
        seed=args.seed,
        config_dump=_json_ready({"arrangement": "progressive-rock", "planning": "metered-bridge",
                                 "beats": form_beats, "tempo_bpm": tempo, "muted_tracks": sorted(muted),
                                 "path_timebase": "meter-denominator-pulse", "path_pulses": pulse,
                                 "prior_bundle": args.prior_bundle, "prior_type": "trained" if prior else "null",
                                 "track_instruments": mix,
                                 **({"ensemble_groove": True} if getattr(args, "ensemble_groove", False) else {}),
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
                                    {"harmony": args.harmony} if arrangement.harmony_labels else {})}),
        structural_stats=StructuralDiagnostics(
            key_timeline=key_timeline,
            chord_timeline=chord_timeline, groove_timeline=groove_timeline, boundaries=boundaries,
            transition_diagnostics=list(arrangement.transition_diagnostics),
        ),
        sb_stats=SBDiagnostics.from_solution(arrangement.solution),
    )
    return _write_generation(args, score, manifest, mix, path=arrangement.path, vocabularies=arrangement.vocabularies)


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
    args = request._working_args()
    melody = [name for name in _MELODY_OPTIONS if getattr(args, name)]
    if len(melody) > 1:  # argparse enforces this for the CLI; API callers reach it here.
        raise GenerationError(f"choose one melody option, not {' and '.join(melody)}.")
    method_b = getattr(args, "method", "a") == "b"
    midpoint = getattr(args, "loop_midpoint", None)
    if midpoint is not None and not method_b:
        raise ValueError("--loop-midpoint requires --method b")
    if method_b and (getattr(args, "sections", None) or getattr(args, "sections_file", None)
                     or getattr(args, "arrangement", "default") != "default" or getattr(args, "harmony", None)):
        raise ValueError("Method B defines its own form and requires the default arrangement")

    if getattr(args, "drum_humanize", None) is None:
        args.drum_humanize = .85 if getattr(args, "arrangement", None) == "fusion-prog" else 0.
    if not 0 <= args.drum_humanize <= 1:
        raise GenerationError("--drum-humanize must be between 0 and 1.", exit_code=2)
    sections: Optional[tuple[PlanningSection, ...]] = None
    if getattr(args, "sections_file", None):
        sections_path = Path(args.sections_file)
        if not sections_path.exists():
            raise GenerationError(f"Could not find sections file at {sections_path}", exit_code=1)
        try:
            with sections_path.open("r", encoding="utf-8") as f:
                raw_sections = json.load(f)
        except Exception as exc:
            raise GenerationError(f"Could not read sections file {sections_path}: {exc}", exit_code=1) from exc
        if not isinstance(raw_sections, list):
            raise GenerationError(f"{sections_path} must contain a JSON list of section objects.", exit_code=1)

        from aimusic.planning.sections import SectionPlanError, SectionTimeline

        parsed_sections = []
        for idx, item in enumerate(raw_sections):
            if not isinstance(item, dict):
                raise GenerationError(f"Section item at index {idx} must be a dictionary.", exit_code=1)
            try:
                sec = PlanningSection(
                    name=str(item["name"]),
                    start_time=int(item["start_time"]),
                    end_time=int(item["end_time"]),
                    boundary_level=int(item.get("boundary_level", 2)),
                    target_tension_arc=tuple(float(v) for v in item["target_tension_arc"]),
                    allowed_meters=tuple(str(m) for m in item["allowed_meters"]) if "allowed_meters" in item and item["allowed_meters"] is not None else None,
                    groove_family=str(item["groove_family"]) if "groove_family" in item and item["groove_family"] is not None else None,
                    target_key_id=int(item["target_key_id"]) if "target_key_id" in item and item["target_key_id"] is not None else None,
                    key_region=tuple(int(k) for k in item["key_region"]) if "key_region" in item and item["key_region"] is not None else None,
                    target_density=float(item["target_density"]) if "target_density" in item and item["target_density"] is not None else None,
                    target_groove_energy_arc=item.get("target_groove_energy_arc"),
                    preferred_roles=tuple(str(r) for r in item["preferred_roles"]) if "preferred_roles" in item and item["preferred_roles"] is not None else None,
                )
                parsed_sections.append(sec)
            except SectionPlanError as exc:
                raise GenerationError(f"SectionPlanError: {exc}", exit_code=1) from exc
            except Exception as exc:
                raise GenerationError(
                    f"SectionPlanError: Failed to construct PlanningSection at index {idx}: {exc}", exit_code=1,
                ) from exc

        sections = tuple(parsed_sections)
        if getattr(args, "arrangement", "default") != "progressive-rock":
            if args.beats is None and sections:
                args.beats = sections[-1].end_time
            try:
                SectionTimeline(sections=sections, total_beats=args.beats, edo=args.edo)
            except SectionPlanError as exc:
                raise GenerationError(f"SectionPlanError: {exc}", exit_code=1) from exc

    harmony_name = getattr(args, "harmony", None)
    if "autonomous" in (getattr(args, "groove_mode", "current"), getattr(args, "fill_mode", "current")):
        if getattr(args, "joint_rhythm", None) is False:
            raise GenerationError("autonomous grooves or fills require joint rhythm.", exit_code=2)
        args.joint_rhythm = True
    if getattr(args, "ensemble_groove", False):
        args.bridge_comping = True
    autonomous = getattr(args, "harmony_mode", "fixed") == "autonomous"
    if autonomous:
        bases = {"fusion-prog": "fusion-development", "progressive-rock": PROG_HARMONY}
        genre = getattr(args, "arrangement", "default")
        if (genre not in bases or harmony_name not in (None, bases[genre])
                or getattr(args, "bridge_performance", None) is False
                or any(getattr(args, name, None) for name in (
                    "fusion_pentatonic", "fusion_vocabulary", "fusion_lead_note_target", "sections", "melodic_rules"
                ))):
            raise GenerationError("autonomous harmony requires a genre performance bridge without chart overrides.", exit_code=2)
    finale = getattr(args, "fusion_finale", False)
    developed = getattr(args, "fusion_development", False) or finale
    fusion_prog = getattr(args, "arrangement", "default") == "fusion-prog"
    if developed:
        if (not fusion_prog or args.edo != 12 or harmony_name not in (None, "fusion-development", "minor-i-iv-v", "major-ii-v-i")
                or args.rendering_method != MicrotonalRendering.MPE.name):
            raise GenerationError("developed fusion requires 12-EDO fusion-prog, fusion-development, minor-i-iv-v or major-ii-v-i, "
                  "and pitch-wheel rendering.", exit_code=2)
        harmony_name = harmony_name or "fusion-development"
    tonic = {"minor-i-iv-v": "Cm9", "major-ii-v-i": "Cmaj7"}.get(harmony_name or "", FUSION_FINALE_CHORD)
    beats_per_bar = 5 if developed and args.meter == "5/4" else 4
    distinct_grooves = getattr(args, "fusion_groove_detail", False)
    if distinct_grooves and beats_per_bar != 5:
        raise GenerationError("--fusion-groove-detail requires developed fusion in 5/4.", exit_code=2)
    expressive_drums = getattr(args, "fusion_drums", False) or developed
    fusion_pentatonic = getattr(args, "fusion_pentatonic", None)
    fusion_vocabulary = getattr(args, "fusion_vocabulary", None)
    if fusion_vocabulary and (getattr(args, "arrangement", "default") != "fusion-prog"
                              or harmony_name != "fusion-scales" or args.edo != 12):
        raise GenerationError("--fusion-vocabulary requires fusion-prog, fusion-scales, and 12-EDO.", exit_code=2)
    if fusion_vocabulary == "expressive" and args.rendering_method != MicrotonalRendering.MPE.name:
        raise GenerationError("expressive fusion vocabulary requires MPE pitch-wheel rendering.", exit_code=2)
    if fusion_pentatonic and (getattr(args, "arrangement", "default") != "fusion-prog"
                              or harmony_name != "cm7-vamp" or args.edo != 12):
        raise GenerationError("--fusion-pentatonic requires fusion-prog, cm7-vamp, and 12-EDO.", exit_code=2)
    if expressive_drums and getattr(args, "arrangement", "default") != "fusion-prog":
        raise GenerationError("--fusion-drums requires the fusion-prog arrangement.", exit_code=2)
    if getattr(args, "melodic_rules", False) and harmony_name not in MELODIC_RULE_CHARTS:
        raise GenerationError("--melodic-rules requires major-ii-v-i, minor-line-cliche, or a modal vamp.", exit_code=2)
    if harmony_name and (getattr(args, "arrangement", "default") == "default" or args.sections):
        raise GenerationError("--harmony requires fusion-prog or progressive-rock with no custom sections.", exit_code=2)
    pocket_ms = getattr(args, "fusion_pocket_ms", None)
    bass_kick_mode = getattr(args, "fusion_bass_kick", None)
    if developed:
        bass_kick_mode = bass_kick_mode or "counterpoint"
        pocket_ms = 12.0 if pocket_ms is None else pocket_ms
    if bass_kick_mode is None and pocket_ms is not None:
        bass_kick_mode = "locked"
    if bass_kick_mode and not fusion_prog:
        raise GenerationError("fusion bass-kick and pocket controls require the fusion-prog arrangement.", exit_code=2)
    lead_form_path = getattr(args, "fusion_lead_form", None)
    target = getattr(args, "fusion_lead_note_target", None)
    if target is not None and not (developed and args.lead_density > 0 and (lead_form_path or finale)):
        raise GenerationError("--fusion-lead-note-target requires a developed fusion lead with a form.", exit_code=2)
    if lead_form_path is not None and not fusion_prog:
        raise GenerationError("--fusion-lead-form requires the fusion-prog arrangement.", exit_code=2)
    if getattr(args, "fusion_comping_response", False) and not fusion_prog:
        raise GenerationError("--fusion-comping-response requires the fusion-prog arrangement.", exit_code=2)
    if getattr(args, "arrangement", "default") != "progressive-rock" and (
        getattr(args, "prog_rhythm", None) or getattr(args, "prog_motif_lead", False)
        or getattr(args, "prog_tension_phrasing", False)
        or harmony_name == PROG_HARMONY
    ):
        raise GenerationError("the prog-rock rhythm, lead, and chart options require the progressive-rock arrangement.", exit_code=2)
    arrangement_name = getattr(args, "arrangement", "default")
    try:
        settings = _genre_settings(arrangement_name)
        args.prior_bundle = _configured_genre_prior(arrangement_name, getattr(args, "prior_bundle", None), settings)
        rough_mix = getattr(args, "rough_mix", None)
        args.genre_rough_mix_profile = "portable-preview" if rough_mix else None
        if settings is not None and rough_mix is not False:
            config_path, config = settings
            profiles = config.get("rough_mix_profiles", {})
            if not isinstance(profiles, dict):
                raise ValueError(f"{config_path.name} requires rough_mix_profiles to be an object.")
            profile = profiles.get(arrangement_name)
            if profile is not None:
                if not isinstance(profile, str) or not profile.strip():
                    raise ValueError(f"{config_path.name} requires a rough-mix profile path for {arrangement_name}.")
                args.genre_rough_mix_profile = config_path.parent / profile
                if not args.genre_rough_mix_profile.is_file():
                    raise ValueError(f"Missing genre rough-mix profile: {args.genre_rough_mix_profile}")
    except GenerationError:
        raise
    except ValueError as exc:
        raise GenerationError(str(exc)) from exc
    if arrangement_name == "progressive-rock":
        return _generate_progressive_rock(args, sections)
    lead_form: tuple[FusionLeadSection, ...] = ()
    if lead_form_path is not None:
        try:
            config = load_json_object(Path(lead_form_path), kind="fusion lead form")
            lead_form = parse_lead_form(config.get("sections"))
        except GenerationError:
            raise
        except ValueError as exc:
            raise GenerationError(f"invalid fusion lead form. {exc}") from exc
    flow = getattr(args, "ensemble_groove", False) and fusion_prog and not lead_form and target is None
    if finale and flow:
        if args.beats is None:
            args.beats = beats_per_bar * (1 + sum(s.bars for s in FUSION_FINALE_FORM))
        if args.beats < 2 * beats_per_bar:
            raise GenerationError("ensemble finale needs a groove bar and a final chord.", exit_code=2)
    elif finale:
        lead_form = (*(lead_form or FUSION_FINALE_FORM), FusionLeadSection("Final chord", 1, 0))
    if lead_form:
        if target is not None:
            size = len(schedule_lead_form(lead_form))
            if not size or not 2 * size <= target <= 13 * size:
                raise GenerationError(f"need active lead bars and {2 * size} to {13 * size} attacks.", exit_code=2)
        form_beats = beats_per_bar * sum(section.bars for section in lead_form)
        if args.beats is not None and args.beats != form_beats:
            raise GenerationError(f"--beats must match the fusion lead form ({form_beats} beats).", exit_code=2)
        args.beats = form_beats
    if args.beats is None:
        if autonomous:
            args.beats = 16 * beats_per_bar
        else:
            args.beats = beats_per_bar * len(HARMONY_CHARTS[harmony_name].split()) if harmony_name else 8
    if args.tempo_bpm is None:
        args.tempo_bpm = 118.0 if developed else 120.0
    if pocket_ms is not None and (not math.isfinite(pocket_ms) or abs(pocket_ms) * args.tempo_bpm > 7_500):
        raise GenerationError("fusion pocket offset must be within half a sixteenth note at this tempo.", exit_code=2)
    if fusion_prog and (args.edo not in (12, 19) or args.meter != f"{beats_per_bar}/4"
                        or args.beats < beats_per_bar or args.beats % beats_per_bar or args.subbeats_per_beat != 4):
        raise GenerationError("fusion-prog requires 12-EDO or 19-EDO, 4/4 (or 5/4 with --fusion-development), "
              "a whole number of bars, and four subbeats per beat.", exit_code=2)
    if getattr(args, "melodic_rules", False) and args.edo != 12:
        raise GenerationError("--melodic-rules requires 12-EDO.", exit_code=2)
    performance = None
    requested = getattr(args, "bridge_performance", None)
    specialist = any(getattr(args, name, None) for name in (
        "fusion_pentatonic", "fusion_vocabulary", "fusion_lead_note_target", "sections",
    ))
    if getattr(args, "joint_rhythm", False) and (
        not fusion_prog or specialist or requested is False or bass_kick_mode == "locked"
    ):
        raise GenerationError("joint rhythm needs a genre performance bridge and unlocked bass and drums.", exit_code=2)
    if getattr(args, "bridge_comping", False) and (not fusion_prog or specialist or requested is False):
        raise GenerationError("bridge comping requires a genre performance bridge.", exit_code=2)
    if requested and (not fusion_prog or specialist):
        raise GenerationError("bridge performance needs one genre bridge without a separate melody override.", exit_code=2)
    if fusion_prog and not specialist and requested is not False:
        segments = tuple(ScoreSection(s.name, beats_per_bar, 4, s.bars) for s in lead_form) or (
            ScoreSection("Fusion", beats_per_bar, 4, args.beats // beats_per_bar),
        )
        if flow and finale:
            segments = (ScoreSection("Groove", beats_per_bar, 4, args.beats // beats_per_bar - 1),
                        ScoreSection("Final chord", beats_per_bar, 4, 1))
        performance = performance_form("fusion-prog", segments, args.lead_density, key=RNGKey(args.seed),
                                       targets=sections, lead_form=lead_form,
                                       ensemble_groove=getattr(args, "ensemble_groove", False))
        if sections is None:
            sections = performance.sections()
    style_config = StyleConfig(
        strict_phrase_grid=getattr(args, "strict_phrase_grid", False),
        allowed_meters=(args.meter,),
        groove_families=("straight", "syncopated") if fusion_prog else (args.groove_family,),
    )
    decode_config = DecodeConfig(
        decoder_style=getattr(args, "decoder_style", "basic"),
        humanize=not getattr(args, "no_humanize", False),
        swing_ratio=getattr(args, "swing_ratio", 0.64),
        subbeats_per_beat=args.subbeats_per_beat,
        drum_density=args.drum_density,
        bass_density=args.bass_density,
        comping_density=args.comping_density,
        lead_density=args.lead_density,
    )
    plan_config = PlanConfig(
        sectioning_strategy=(
            SectioningStrategy.SECTION_WISE if getattr(args, "sections", None)
            else SectioningStrategy.SINGLE_PASS
        ),
        section_names=tuple(getattr(args, "sections", None) or ()),
        section_guided_proposals=bool(getattr(args, "section_guided_proposals", False)),
    )
    sb_config = SBConfig(
        horizon_t=args.beats,
        k_max=24 if fusion_prog else SBConfig().k_max,
        proposal_budget=96 if fusion_prog else SBConfig().proposal_budget,
        max_horizon_per_solve=getattr(args, "max_horizon_per_solve", None),
        section_guided_proposals=bool(getattr(args, "section_guided_proposals", False)),
    )
    prior_weights = PriorWeights(
        lambda_data=getattr(args, "lambda_data", PriorWeights().lambda_data),
        lambda_gttm=getattr(args, "lambda_gttm", PriorWeights().lambda_gttm),
        phrase_periodicity=getattr(args, "phrase_periodicity", 0.0),
        head_motion=getattr(args, "head_motion", 0.0),
        harmonic_rhythm=getattr(args, "harmonic_rhythm", 0.0),
        lambda_target_tension=getattr(args, "lambda_target_tension", 0.0),
        lambda_section_style=getattr(args, "lambda_section_style", 0.0),
        lambda_groove_energy=getattr(args, "lambda_groove_energy", 0.0),
        sigma_tension=getattr(args, "sigma_tension", 0.1),
    )
    if method_b:
        plan_config = dataclasses.replace(plan_config, method=PlanMethod.METHOD_B,
                                          loop_midpoint=args.beats // 2 if midpoint is None else midpoint)
    run_config = (MethodBRunConfig if method_b else MethodARunConfig)(
        total_beats=args.beats,
        seed=args.seed,
        use_sampling=args.sample_path,
        style_config=style_config,
        decode_config=decode_config,
        prior_weights=prior_weights,
        plan_config=plan_config,
        sb_config=sb_config,
        edo=args.edo,
        sections=sections,
    )
    prior_enabled = getattr(args, "prior", True)
    prior: Prior | None = NullPrior() if getattr(args, "null_prior", False) else None
    bundle_vocab = None
    projected_prior = False
    prior_bundle = getattr(args, "prior_bundle", None)
    if prior_bundle:
        try:
            from aimusic.ml.inference import load_trained_neural_prior
        except ImportError:
            raise GenerationError("loading the trained prior requires JAX and Orbax in this Python environment.", exit_code=1)
        loaded_prior = load_trained_neural_prior(prior_bundle)
        prior = loaded_prior
        if fusion_prog:
            from aimusic.ml.bundle import load_vocabularies_json

            _, _, trained_vocab = load_vocabularies_json(Path(prior_bundle) / "vocabularies.json")
            assert loaded_prior.manifest is not None
            trained_edo = len(trained_vocab.keys)
            if (loaded_prior.manifest.expected_edo not in (None, trained_edo)
                    or args.meter not in trained_vocab.meters.label_map
                    or not {"straight", "syncopated"}.issubset({g.family for g in trained_vocab.grooves})):
                raise GenerationError(f"fusion-prog needs a compatible prior with {args.meter} and straight/syncopated grooves.", exit_code=2)
            if trained_edo == args.edo:
                bundle_vocab = trained_vocab
            elif args.edo == 19 and trained_edo == 12 and loaded_prior.manifest.model_family == "jax_count_prior":
                bundle_vocab = build_default_vocabularies(style_config, edo=args.edo)
                prior = ProjectedCountPrior(loaded_prior, bundle_vocab, trained_vocab)
                projected_prior = True
            else:
                raise GenerationError("prior tuning must match the run or be a 12-EDO count prior for 19-EDO fusion.", exit_code=2)
    if not prior_enabled:
        prior = NullPrior()
    if component_config is not None and getattr(args, "components", None) is not None:
        raise ValueError("supply one component configuration, not both an object and a file.")
    track_instruments = _build_track_instruments(args)
    if developed:
        track_instruments.setdefault("lead", TrackInstrumentConfig(program=80))
    if fusion_prog:
        track_instruments = _override_mix(
            fusion_track_mix(args.beats // beats_per_bar, beats_per_bar), track_instruments,
        )
    components = create_components(
        component_config if component_config is not None else load_component_config(getattr(args, "components", None)),
        midi_settings=MidiRenderSettings(_build_edo(args).config, track_instruments),
        tonal_metric=tonal_metric, candidate_generator=candidate_generator, decoder=decoder, renderer=renderer,
    )
    widths = (beats_per_bar,) * (args.beats // beats_per_bar)
    if autonomous:
        from aimusic.planning.harmonic_form import plan_harmony
        assert performance is not None
        try:
            harmony, harmonic_plan = plan_harmony(performance, widths, RNGKey(args.seed))
        except ValueError as exc:
            raise GenerationError(str(exc)) from exc
    else:
        harmony = harmony_pulses(harmony_name, widths, final_chord=tonic if finale else None)
    from aimusic.planning.plans import MethodAPlanResult, SectionWisePlanResult
    plan_result: MethodAPlanResult | SectionWisePlanResult
    if isinstance(run_config, MethodBRunConfig):
        plan_result, next_key = run_method_b(
            run_config, key=RNGKey(args.seed), prior=prior, vocabularies=bundle_vocab,
            tonal_metric=components.tonal_metric, candidate_generator=components.candidate_generator,
        )
    else:
        plan_result, next_key = run_method_a(
            run_config, key=RNGKey(seed=args.seed), prior=prior, vocabularies=bundle_vocab,
            tonal_metric=components.tonal_metric, candidate_generator=components.candidate_generator,
            harmony_form=tuple(chord.bridge_chord_in(args.edo) for chord in harmony), performance=performance,
        )
    structural_stats = _build_structural_diagnostics(
        plan_result.path,
        plan_result.vocabularies,
        edo=args.edo,
        sections=plan_result.endpoints.sections,
        transition_diagnostics=plan_result.diagnostics.transition_diagnostics,
        tonal_metric=components.tonal_metric,
    )
    if fusion_prog:
        arrangement = arrange_fusion_prog(plan_result.path, plan_result.vocabularies, key=next_key,
                                          tempo_bpm=args.tempo_bpm, decode_config=decode_config,
                                          harmony=harmony, expressive_drums=expressive_drums, edo=args.edo,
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
            edo=args.edo, tempo_bpm=args.tempo_bpm, key=next_key,
            sections=plan_result.endpoints.sections,
        )
    manifest = RunManifest(
        seed=args.seed,
        config_dump=_json_ready(
            {
                "run_config": run_config,
                "meter": args.meter,
                **({"meter_grouping": [3, 2]} if beats_per_bar == 5 else {}),
                **({"ensemble_groove": True} if getattr(args, "ensemble_groove", False) else {}),
                **({"fusion_groove_mapping": "per-label"} if distinct_grooves else {}),
                "groove_family": args.groove_family,
                "tempo_bpm": args.tempo_bpm,
                "output_dir": args.out,
                "base_tuning": args.base_tuning,
                "pitch_bend_range": args.pitch_bend_range,
                "rendering_method": args.rendering_method,
                "track_instruments": track_instruments,
                **({"arrangement": "fusion-prog", "prior_bundle": prior_bundle} if fusion_prog else {}),
                **({"harmony": "autonomous", "harmonic_plan": harmonic_plan}
                   if autonomous else {"harmony": harmony_name} if harmony else {}),
                **({"drum_mode": "fusion-contour"} if expressive_drums else {}),
                **({"bass_kick_mode": bass_kick_mode, "pocket_ms": pocket_ms or 0.0} if bass_kick_mode else {}),
                **({"fusion_flow": True} if flow else {}),
                **({"final_chord": tonic} if finale else {}),
                **({"prior_pitch_projection": "19-edo-to-12-edo"} if projected_prior and prior_enabled else {}),
                "prior_type": "trained" if prior_bundle and prior_enabled else "null" if isinstance(prior, NullPrior) else "configured",
                "components": components.provenance,
            }
        ),
        structural_stats=structural_stats,
        sb_stats=SBDiagnostics.from_plan(plan_result),
    )
    return _write_generation(args, score, manifest, track_instruments, path=plan_result.path,
                      vocabularies=plan_result.vocabularies, lead_form=lead_form,
                      comping_chords=arrangement.chords if fusion_prog else (), harmony=harmony,
                      beats_per_bar=beats_per_bar,
                      renderer=components.renderer, performance=performance)


def _write_generation(
    args: argparse.Namespace, score: Score, manifest: RunManifest,
    track_instruments: dict[str, TrackInstrumentConfig], *,
    path: tuple[BeatState, ...] = (), vocabularies: Vocabularies | None = None,
    lead_form: tuple[FusionLeadSection, ...] = (),
    renderer: ScoreRenderer | None = None,
    performance: Performance | None = None,
    comping_chords: tuple[str, ...] = (),
    harmony: tuple[HarmonyChord, ...] = (),
    beats_per_bar: int = 4,
) -> GenerationResult:
    finale = getattr(args, "fusion_finale", False)
    developed = getattr(args, "fusion_development", False) or finale
    if performance:
        manifest.config_dump["melody_mode"] = "bridge-performance"
    if getattr(args, "melodic_rules", False) and args.lead_density > 0:
        assert vocabularies is not None
        score = apply_melodic_rules(score, path, vocabularies, chart=args.harmony, key=RNGKey(args.seed))
        manifest.config_dump["melody_mode"] = "structured-bridge"
    fusion_pentatonic = getattr(args, "fusion_pentatonic", None)
    if fusion_pentatonic:
        manifest.config_dump["melody_mode"] = fusion_pentatonic
        if args.lead_density > 0:
            score = apply_fusion_pentatonic(score, bars=args.beats // 4, mode=fusion_pentatonic,
                                          key=RNGKey(args.seed))
    fusion_vocabulary = getattr(args, "fusion_vocabulary", None)
    if fusion_vocabulary:
        manifest.config_dump["melody_mode"] = f"fusion-{fusion_vocabulary}"
        if args.lead_density > 0:
            score = apply_fusion_vocabulary(score, bars=args.beats // 4, mode=fusion_vocabulary,
                                          key=RNGKey(args.seed), bend_range=args.pitch_bend_range)
    if developed and not performance:
        manifest.config_dump["melody_mode"] = "fusion-development"
        if args.lead_density > 0:
            score = develop_fusion_lead(score, harmony, RNGKey(args.seed), beats_per_bar=beats_per_bar)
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
        score = develop_fusion_bass(score, harmony, RNGKey(args.seed), manifest.config_dump["pocket_ms"],
                                   beats_per_bar=beats_per_bar)
    if getattr(args, "fusion_comping_response", False) or developed:
        score = apply_fusion_comping_response(score, comping_chords, beats_per_bar=beats_per_bar)
        manifest.config_dump["comping_mode"] = "lead-response"
    if developed:
        score = develop_fusion_comping(score, harmony, RNGKey(args.seed), beats_per_bar=beats_per_bar,
                                       three_note_shells=finale)
        manifest.config_dump["comping_mode"] = "lead-response-planing"
    if finale:
        score = resolve_fusion_finale(score, tonic=harmony[-1].label, beats_per_bar=beats_per_bar, bars=args.beats // beats_per_bar,
                                      pocket_ms=manifest.config_dump["pocket_ms"])
    if performance:
        assert vocabularies is not None
        joint = getattr(args, "joint_rhythm", None)
        if joint is True or (joint is None and manifest.config_dump.get("bass_kick_mode") != "locked"):
            from aimusic.planning.joint_rhythm import joint_rhythm
            score, rhythm = joint_rhythm(score, path, vocabularies, performance, harmony, RNGKey(args.seed),
                                         pocket_ms=manifest.config_dump.get("pocket_ms", 0.), edo=args.edo,
                                         funk=performance.ensemble_groove,
                                         groove_mode=getattr(args, "groove_mode", "current"),
                                         fill_mode=getattr(args, "fill_mode", "current"),
                                         fill_humanize=getattr(args, "drum_humanize", 0.))
            manifest.config_dump["joint_rhythm"] = rhythm
        if getattr(args, "bridge_comping", False):
            from aimusic.planning.bridge_comping import bridge_comping
            score, keys = bridge_comping(score, path, vocabularies, performance, harmony, RNGKey(args.seed),
                                           edo=args.edo)
            manifest.config_dump.update(comping_mode="bridge", bridge_comping=keys)
        manifest.config_dump["performance"] = audit_performance(score, path, vocabularies, performance,
                                                                  harmony, args.edo)
    target = getattr(args, "fusion_lead_note_target", None)
    if target is not None:
        from aimusic.planning.fusion_density import realize_density_lead

        # Freeze the responsive backing for controlled comparisons.
        assert vocabularies is not None and lead_form
        score, counts = realize_density_lead(score, harmony, path, vocabularies, active,
                                             beats_per_bar, target, RNGKey(args.seed))
        manifest.config_dump["fusion_density_bridge"] = {
            "target": target, "attacks_by_bar": {str(i + 1): n for i, n in counts.items()},
        }
    if amount := getattr(args, "drum_humanize", 0.):
        from aimusic.drum_humanizer import humanize_drums
        fills = manifest.config_dump.get("joint_rhythm", {}).get("fill_plan")
        if fills:
            report = fills.pop("humanize")
        else:
            score, report = humanize_drums(score, RNGKey(args.seed), amount)
        manifest.config_dump["drum_humanize"] = report
        if audit := manifest.config_dump.get("performance"):
            from aimusic.drum_humanizer import update_drum_audit
            update_drum_audit(score, audit["pulses"])
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    score_path = out_dir / f"{manifest.run_id}_score.json"
    midi_path = out_dir / f"{manifest.run_id}.mid"
    manifest_path = out_dir / f"{manifest.run_id}_manifest.json"
    with score_path.open("w", encoding="utf-8") as f:
        json.dump(score.to_dict(), f, indent=2)

    render_result: RenderResult | None = None
    if renderer is None:
        render_midi(score, _build_edo(args), str(midi_path), track_instruments=track_instruments)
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
        edo=args.edo,
        base_tuning=args.base_tuning,
        pitch_bend_range=args.pitch_bend_range,
        rendering_method=args.rendering_method,
        track_programs=track_programs,
        run_id=manifest.run_id,
    )
    woodwind_midi_path = None
    if getattr(args, "arrangement", None) == "fusion-prog" and args.edo == 12:
        from aimusic.render.woodwinds import export_trio
        companion = out_dir / "woodwinds" / midi_path.name
        if export_trio(midi_path, companion):
            woodwind_midi_path = companion
    return GenerationResult(
        run_id=manifest.run_id, output_dir=out_dir, score_path=score_path, midi_path=midi_path,
        manifest_path=manifest_path, package_root=package.root, edo=args.edo, render_result=render_result,
        woodwind_midi_path=woodwind_midi_path, rough_mix_profile=getattr(args, "genre_rough_mix_profile", None),
    )
