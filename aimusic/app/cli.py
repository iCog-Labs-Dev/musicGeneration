from __future__ import annotations

import argparse
import dataclasses
import importlib
import json
import math
import sys
from pathlib import Path
from typing import Any, Iterable, Optional

from functools import wraps
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from aimusic.core.diagnostics import (
        RunManifest,
        SBDiagnostics,
        StructuralDiagnostics,
        TimelineEvent,
    )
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
    from aimusic.core.core_types import BeatState, Score, ScoreSection, ScoreValidationError
    from aimusic.core.rng import RNGKey
    from aimusic.core.vocab import (
        DEFAULT_GROOVE_FAMILIES, DEFAULT_METER_SIGNATURES, Vocabularies, build_default_vocabularies,
    )
    from aimusic.performance import audit_performance
    from aimusic.planning.performance import Performance, performance_form
    from aimusic.fusion_prog import FUSION_BASS_KICK_MODES, arrange_fusion_prog, fusion_track_mix
    from aimusic.planning.plans import MethodARunConfig, MethodBRunConfig, PlanningSection, run_method_a, run_method_b
    from aimusic.harmony import HARMONY_CHARTS, HarmonyChord, harmony_pulses
    from aimusic.planning.fusion_comping import apply_fusion_comping_response
    from aimusic.planning.fusion_development import (
        FUSION_FINALE_CHORD, FUSION_FINALE_FORM, develop_fusion_bass, develop_fusion_comping,
        develop_fusion_lead, resolve_fusion_finale,
    )
    from aimusic.planning.fusion_lead_form import (
        FusionLeadSection, apply_fusion_lead_form, parse_lead_form, schedule_lead_form,
    )
    from aimusic.planning.fusion_pentatonic import FUSION_PENTATONIC_MODES, apply_fusion_pentatonic
    from aimusic.planning.fusion_vocabulary import FUSION_VOCABULARY_MODES, apply_fusion_vocabulary
    from aimusic.planning.melodic_rules import MELODIC_RULE_CHARTS, apply_melodic_rules
    from aimusic.progressive_rock import (
        DEFAULT_TEMPO, FORM_BEATS, METERS, MIX, PROG_FORMS, PROG_HARMONY,
        PROG_RHYTHM_MODES, compose_progressive_rock,
    )
    from aimusic.core.component_types import TrackInstrumentConfig
    from aimusic.scoring.priors import NullPrior, Prior, validate_prior_compatibility
    from aimusic.scoring.projected_prior import ProjectedCountPrior
    from aimusic.core.protocols import ScoreRenderer, ScoreDecoder, TonalMetric
    from aimusic.core.component_types import RenderRequest
    from aimusic.app.components import ComponentConfig, create_components, decode_path, load_component_config
    from aimusic.render.midi_adapter import MidiRenderSettings
    from aimusic.planning.protocols import CandidateGenerator
    from aimusic.scoring.tension import (
        compare_tension_curves,
        realized_tension_curve,
        target_tension_curve,
    )
    from aimusic.theory.edo import EDO


_SYMBOLIC_LOADED = False


def _load_symbolic() -> None:
    global _SYMBOLIC_LOADED
    if not _SYMBOLIC_LOADED:
        dependencies = importlib.import_module("aimusic.app._cli_imports")
        globals().update({name: getattr(dependencies, name) for name in dependencies.__all__})
        _SYMBOLIC_LOADED = True


def _symbolic(function):
    @wraps(function)
    def loaded(*args, **kwargs):
        _load_symbolic()
        return function(*args, **kwargs)
    return loaded


@_symbolic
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


@_symbolic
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


@_symbolic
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


@_symbolic
def _build_edo(args: argparse.Namespace) -> EDO:
    return EDO(
        EDOConfig(
            n=args.edo,
            base_tuning=args.base_tuning,
            pitch_bend_range=args.pitch_bend_range,
            microtonal_rendering_method=MicrotonalRendering[args.rendering_method],
        )
    )


@_symbolic
def _parse_track_program(value: str) -> tuple[str, int]:
    track_name, separator, program_text = value.partition("=")
    if not separator or not track_name.strip():
        raise argparse.ArgumentTypeError("track program must be in the form track=program.")
    try:
        program = int(program_text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("program must be an integer.") from exc
    if program < 0 or program > 127:
        raise argparse.ArgumentTypeError("program must be in MIDI range 0..127.")
    return track_name.strip(), program


@_symbolic
def _load_render_module():
    try:
        from aimusic.render import TrackInstrumentConfig, render_midi
        from aimusic.render.package import write_render_package
        return TrackInstrumentConfig, render_midi, write_render_package
    except ImportError:
        print(
            "Error: MIDI rendering requires the 'mido' package.\n"
            "Please install it by running:\n"
            "    pip install mido\n"
            "or:\n"
            "    pip install -e \".[dev]\"",
            file=sys.stderr,
        )
        sys.exit(1)


@_symbolic
def _build_track_instruments(args: argparse.Namespace) -> dict[str, Any]:
    TrackInstrumentConfig, _, _ = _load_render_module()
    instruments: dict[str, Any] = {}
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


@_symbolic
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


@_symbolic
def _genre_settings(arrangement: str) -> tuple[Path, dict[str, Any]] | None:
    if arrangement not in {"fusion-prog", "progressive-rock"}:
        return None
    # The local workspace stores trained artifacts alongside the checkout.
    config_path = Path(__file__).resolve().parents[3] / "music-generation-priors.json"
    if not config_path.is_file():
        return None
    return config_path, _load_json_file(config_path, kind="genre defaults")


@_symbolic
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


@_symbolic
def _generate_progressive_rock(
    args: argparse.Namespace, sections: tuple[PlanningSection, ...] | None = None,
) -> None:
    if args.edo != 12 or args.beats not in (None, *PROG_FORMS) or args.subbeats_per_beat != 4:
        lengths = ", ".join(map(str, PROG_FORMS))
        print(f"Error: progressive-rock requires 12-EDO and one of these lengths in quarter notes: {lengths}.",
              file=sys.stderr)
        sys.exit(2)
    if (args.sections or args.max_horizon_per_solve is not None
            or args.meter != "4/4" or args.groove_family != "straight"):
        print("Error: progressive-rock supplies its own meters and sections; omit custom form options.",
              file=sys.stderr)
        sys.exit(2)
    densities = {"bass": args.bass_density, "comping": args.comping_density,
                 "drums": args.drum_density, "lead": args.lead_density}
    if any(not 0.0 <= value <= 1.0 for value in densities.values()):
        print("Error: track density must be in [0, 1].", file=sys.stderr)
        sys.exit(2)
    muted = frozenset(name for name, value in densities.items() if value == 0.0)
    tempo = DEFAULT_TEMPO if args.tempo_bpm is None else args.tempo_bpm
    vocab = None
    prior: Prior | None = None
    prior_memory_order = 1
    explicit_prior_genre = getattr(args, "prior_genre", None)
    prior_genre: str | None = explicit_prior_genre
    prior_enabled = getattr(args, "prior", True)
    prior_details: dict[str, object] = {"mode": "algorithmic_neutral"}
    if args.prior_bundle:
        try:
            from aimusic.ml.inference import InferenceConfig, describe_prior, load_trained_neural_prior
            from aimusic.ml.midi_ingest import METER_GRID
        except ImportError:
            print("Error: loading the trained prior requires JAX and Orbax in this Python environment.",
                  file=sys.stderr)
            sys.exit(1)
        runtime = InferenceConfig(
            device=getattr(args, "prior_device", "cpu"),
            dtype=getattr(args, "prior_dtype", "float32"),
            batch_size=getattr(args, "prior_batch_size", 32),
            cache_size=getattr(args, "prior_cache_size", 512),
            on_unavailable=getattr(args, "prior_on_unavailable", "error"),
        )
        loaded_prior = load_trained_neural_prior(str(args.prior_bundle), inference=runtime)
        prior_details = describe_prior(loaded_prior)
        if isinstance(loaded_prior, NullPrior):
            prior = loaded_prior
        else:
            if prior_enabled:
                prior = loaded_prior
            vocab = loaded_prior.expected_vocabularies
            assert vocab is not None
            assert loaded_prior.manifest is not None
            metadata = dict(loaded_prior.manifest.metadata)
            if (loaded_prior.manifest.expected_edo != 12 or metadata.get("meter_grid") != METER_GRID
                    or not metadata.get("7/8_transitions", "").isdigit()
                    or int(metadata["7/8_transitions"]) <= 0
                    or not set(METERS).issubset(vocab.meters.label_map)
                    or not {"straight_8ths", "syncopated_8ths"}.issubset(vocab.grooves.label_map)):
                print("Error: progressive-rock needs a 12-EDO prior trained on the denominator-aware 7/8 grid,"
                      " with 4/4, 5/4, 7/8 and straight/syncopated grooves.", file=sys.stderr)
                sys.exit(2)
            if prior_enabled:
                prior_memory_order = int(loaded_prior.manifest.memory_order or 1)
            supported_genres = tuple(getattr(loaded_prior.manifest, "genres", ()))
            if explicit_prior_genre is not None:
                if not supported_genres:
                    print(
                        f"Error: prior bundle '{args.prior_bundle}' does not support genre conditioning "
                        f"(--prior-genre {explicit_prior_genre!r}).",
                        file=sys.stderr,
                    )
                    sys.exit(2)
                if explicit_prior_genre not in supported_genres:
                    print(
                        f"Error: unsupported prior genre {explicit_prior_genre!r}; expected one of {supported_genres}.",
                        file=sys.stderr,
                    )
                    sys.exit(2)
            elif "progressive_rock" in supported_genres:
                prior_genre = "progressive_rock"
    if not prior_enabled:
        prior = NullPrior()
        prior_details = {"mode": "algorithmic_neutral"}

    form_beats = args.beats if args.beats is not None else FORM_BEATS
    rhythm_mode = getattr(args, "prog_rhythm", None)
    motif_lead = getattr(args, "prog_motif_lead", False)
    mode = getattr(args, "harmony_mode", "fixed")
    if mode == "fixed" and motif_lead and getattr(args, "harmony", None) != PROG_HARMONY:
        print("Error: --prog-motif-lead requires --harmony prog-e-minor.", file=sys.stderr)
        sys.exit(2)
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
            rhythm_prior=getattr(args, "rhythm_hook", None),
            ensemble_groove=getattr(args, "ensemble_groove", False),
            tension_phrasing=getattr(args, "prog_tension_phrasing", None),
            memory_order=prior_memory_order,
            genre=prior_genre,
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(2)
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
                                 "prior_bundle": args.prior_bundle,
                                 "prior": prior_details,
                                 "prior_type": "trained" if (prior is not None and not isinstance(prior, NullPrior)) else "null",
                                 **({"prior_genre": prior_genre} if prior_genre else {}),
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
    _write_generation(args, score, manifest, mix, path=arrangement.path, vocabularies=arrangement.vocabularies)


@_symbolic
def handle_generate(
    args: argparse.Namespace,
    *,
    tonal_metric: TonalMetric | None = None,
    candidate_generator: CandidateGenerator | None = None,
    decoder: ScoreDecoder | None = None,
    renderer: ScoreRenderer | None = None,
    component_config: ComponentConfig | None = None,
) -> None:
    """Plan, decode and export score, MIDI and manifest artifacts."""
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
        print("Error: --drum-humanize must be between 0 and 1.", file=sys.stderr)
        sys.exit(2)
    sections: Optional[tuple[PlanningSection, ...]] = None
    if getattr(args, "sections_file", None):
        sections_path = Path(args.sections_file)
        if not sections_path.exists():
            print(f"Error: Could not find sections file at {sections_path}", file=sys.stderr)
            sys.exit(1)
        try:
            with sections_path.open("r", encoding="utf-8") as f:
                raw_sections = json.load(f)
        except Exception as exc:
            print(f"Error reading sections file {sections_path}: {exc}", file=sys.stderr)
            sys.exit(1)
        if not isinstance(raw_sections, list):
            print(f"Error: {sections_path} must contain a JSON list of section objects.", file=sys.stderr)
            sys.exit(1)

        from aimusic.planning.sections import SectionPlanError, SectionTimeline

        parsed_sections = []
        for idx, item in enumerate(raw_sections):
            if not isinstance(item, dict):
                print(f"Error: Section item at index {idx} must be a dictionary.", file=sys.stderr)
                sys.exit(1)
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
                print(f"SectionPlanError: {exc}", file=sys.stderr)
                sys.exit(1)
            except Exception as exc:
                print(f"SectionPlanError: Failed to construct PlanningSection at index {idx}: {exc}", file=sys.stderr)
                sys.exit(1)

        sections = tuple(parsed_sections)
        if getattr(args, "arrangement", "default") != "progressive-rock":
            if args.beats is None and sections:
                args.beats = sections[-1].end_time
            try:
                SectionTimeline(sections=sections, total_beats=args.beats, edo=args.edo)
            except SectionPlanError as exc:
                print(f"SectionPlanError: {exc}", file=sys.stderr)
                sys.exit(1)

    """Generate a score through the requested planner and export its artifacts."""
    harmony_name = getattr(args, "harmony", None)
    if "autonomous" in (getattr(args, "groove_mode", "current"), getattr(args, "fill_mode", "current")):
        if getattr(args, "joint_rhythm", None) is False:
            print("Error: autonomous grooves or fills require joint rhythm.", file=sys.stderr)
            sys.exit(2)
        args.joint_rhythm = True
    if getattr(args, "rhythm_prior", None):
        if getattr(args, "joint_rhythm", None) is False:
            print("Error: --rhythm-prior steers joint rhythm; do not pass --no-joint-rhythm.", file=sys.stderr)
            sys.exit(2)
        if getattr(args, "arrangement", "default") not in ("fusion-prog", "progressive-rock"):
            print("Error: --rhythm-prior requires the fusion-prog or progressive-rock arrangement.",
                  file=sys.stderr)
            sys.exit(2)
        try:
            from aimusic.rhythm.hook import RhythmHook
            hook = RhythmHook.from_bundle(args.rhythm_prior, weight=getattr(args, "rhythm_weight", 1.0))
            hook.require_genre(args.arrangement)
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            sys.exit(2)
        args.rhythm_hook = hook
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
            print("Error: autonomous harmony requires a genre performance bridge without chart overrides.",
                  file=sys.stderr)
            sys.exit(2)
    finale = getattr(args, "fusion_finale", False)
    developed = getattr(args, "fusion_development", False) or finale
    fusion_prog = getattr(args, "arrangement", "default") == "fusion-prog"
    if developed:
        if (not fusion_prog or args.edo != 12 or harmony_name not in (None, "fusion-development", "minor-i-iv-v", "major-ii-v-i")
                or args.rendering_method != MicrotonalRendering.MPE.name):
            print("Error: developed fusion requires 12-EDO fusion-prog, fusion-development, minor-i-iv-v or major-ii-v-i, "
                  "and pitch-wheel rendering.", file=sys.stderr)
            sys.exit(2)
        harmony_name = harmony_name or "fusion-development"
    tonic = {"minor-i-iv-v": "Cm9", "major-ii-v-i": "Cmaj7"}.get(harmony_name or "", FUSION_FINALE_CHORD)
    beats_per_bar = 5 if developed and args.meter == "5/4" else 4
    distinct_grooves = getattr(args, "fusion_groove_detail", False)
    if distinct_grooves and beats_per_bar != 5:
        print("Error: --fusion-groove-detail requires developed fusion in 5/4.", file=sys.stderr)
        sys.exit(2)
    expressive_drums = getattr(args, "fusion_drums", False) or developed
    fusion_pentatonic = getattr(args, "fusion_pentatonic", None)
    fusion_vocabulary = getattr(args, "fusion_vocabulary", None)
    if fusion_vocabulary and (getattr(args, "arrangement", "default") != "fusion-prog"
                              or harmony_name != "fusion-scales" or args.edo != 12):
        print("Error: --fusion-vocabulary requires fusion-prog, fusion-scales, and 12-EDO.", file=sys.stderr)
        sys.exit(2)
    if fusion_vocabulary == "expressive" and args.rendering_method != MicrotonalRendering.MPE.name:
        print("Error: expressive fusion vocabulary requires MPE pitch-wheel rendering.", file=sys.stderr)
        sys.exit(2)
    if fusion_pentatonic and (getattr(args, "arrangement", "default") != "fusion-prog"
                              or harmony_name != "cm7-vamp" or args.edo != 12):
        print("Error: --fusion-pentatonic requires fusion-prog, cm7-vamp, and 12-EDO.", file=sys.stderr)
        sys.exit(2)
    if expressive_drums and getattr(args, "arrangement", "default") != "fusion-prog":
        print("Error: --fusion-drums requires the fusion-prog arrangement.", file=sys.stderr)
        sys.exit(2)
    if getattr(args, "melodic_rules", False) and harmony_name not in MELODIC_RULE_CHARTS:
        print("Error: --melodic-rules requires major-ii-v-i, minor-line-cliche, or a modal vamp.",
              file=sys.stderr)
        sys.exit(2)
    if harmony_name and (getattr(args, "arrangement", "default") == "default" or args.sections):
        print("Error: --harmony requires fusion-prog or progressive-rock with no custom sections.",
              file=sys.stderr)
        sys.exit(2)
    pocket_ms = getattr(args, "fusion_pocket_ms", None)
    bass_kick_mode = getattr(args, "fusion_bass_kick", None)
    if developed:
        bass_kick_mode = bass_kick_mode or "counterpoint"
        pocket_ms = 12.0 if pocket_ms is None else pocket_ms
    if bass_kick_mode is None and pocket_ms is not None:
        bass_kick_mode = "locked"
    if bass_kick_mode and not fusion_prog:
        print("Error: fusion bass–kick and pocket controls require the fusion-prog arrangement.", file=sys.stderr)
        sys.exit(2)
    lead_form_path = getattr(args, "fusion_lead_form", None)
    target = getattr(args, "fusion_lead_note_target", None)
    if target is not None and not (developed and args.lead_density > 0 and (lead_form_path or finale)):
        print("Error: --fusion-lead-note-target requires a developed fusion lead with a form.", file=sys.stderr)
        sys.exit(2)
    if lead_form_path is not None and not fusion_prog:
        print("Error: --fusion-lead-form requires the fusion-prog arrangement.", file=sys.stderr)
        sys.exit(2)
    if getattr(args, "fusion_comping_response", False) and not fusion_prog:
        print("Error: --fusion-comping-response requires the fusion-prog arrangement.", file=sys.stderr)
        sys.exit(2)
    if getattr(args, "arrangement", "default") != "progressive-rock" and (
        getattr(args, "prog_rhythm", None) or getattr(args, "prog_motif_lead", False)
        or getattr(args, "prog_tension_phrasing", False)
        or harmony_name == PROG_HARMONY
    ):
        print("Error: the prog-rock rhythm, lead, and chart options require the progressive-rock arrangement.",
              file=sys.stderr)
        sys.exit(2)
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
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(2)
    if arrangement_name == "progressive-rock":
        _generate_progressive_rock(args, sections)
        return
    lead_form: tuple[FusionLeadSection, ...] = ()
    if lead_form_path is not None:
        try:
            config = _load_json_file(lead_form_path, kind="fusion lead form")
            lead_form = parse_lead_form(config.get("sections"))
        except ValueError as exc:
            print(f"Error: invalid fusion lead form. {exc}", file=sys.stderr)
            sys.exit(2)
    flow = getattr(args, "ensemble_groove", False) and fusion_prog and not lead_form and target is None
    if finale and flow:
        if args.beats is None:
            args.beats = beats_per_bar * (1 + sum(s.bars for s in FUSION_FINALE_FORM))
        if args.beats < 2 * beats_per_bar:
            print("Error: ensemble finale needs a groove bar and a final chord.", file=sys.stderr)
            sys.exit(2)
    elif finale:
        lead_form = (*(lead_form or FUSION_FINALE_FORM), FusionLeadSection("Final chord", 1, 0))
    if lead_form:
        if target is not None:
            size = len(schedule_lead_form(lead_form))
            if not size or not 2 * size <= target <= 13 * size:
                print(f"Error: need active lead bars and {2 * size} to {13 * size} attacks.", file=sys.stderr)
                sys.exit(2)
        form_beats = beats_per_bar * sum(section.bars for section in lead_form)
        if args.beats is not None and args.beats != form_beats:
            print(f"Error: --beats must match the fusion lead form ({form_beats} beats).", file=sys.stderr)
            sys.exit(2)
        args.beats = form_beats
    if args.beats is None:
        if autonomous:
            args.beats = 16 * beats_per_bar
        else:
            args.beats = beats_per_bar * len(HARMONY_CHARTS[harmony_name].split()) if harmony_name else 8
    if args.tempo_bpm is None:
        args.tempo_bpm = 118.0 if developed else 120.0
    if pocket_ms is not None and (not math.isfinite(pocket_ms) or abs(pocket_ms) * args.tempo_bpm > 7_500):
        print("Error: fusion pocket offset must be within half a sixteenth note at this tempo.", file=sys.stderr)
        sys.exit(2)
    if fusion_prog and (args.edo not in (12, 19) or args.meter != f"{beats_per_bar}/4"
                        or args.beats < beats_per_bar or args.beats % beats_per_bar or args.subbeats_per_beat != 4):
        print("Error: fusion-prog requires 12-EDO or 19-EDO, 4/4 (or 5/4 with --fusion-development), "
              "a whole number of bars, and four subbeats per beat.",
              file=sys.stderr)
        sys.exit(2)
    if getattr(args, "melodic_rules", False) and args.edo != 12:
        print("Error: --melodic-rules requires 12-EDO.", file=sys.stderr)
        sys.exit(2)
    performance = None
    requested = getattr(args, "bridge_performance", None)
    specialist = any(getattr(args, name, None) for name in (
        "fusion_pentatonic", "fusion_vocabulary", "fusion_lead_note_target", "sections",
    ))
    if getattr(args, "joint_rhythm", False) and (
        not fusion_prog or specialist or requested is False or bass_kick_mode == "locked"
    ):
        print("Error: joint rhythm needs a genre performance bridge and unlocked bass and drums.", file=sys.stderr)
        sys.exit(2)
    if getattr(args, "bridge_comping", False) and (not fusion_prog or specialist or requested is False):
        print("Error: bridge comping requires a genre performance bridge.", file=sys.stderr)
        sys.exit(2)
    if requested and (not fusion_prog or specialist):
        print("Error: bridge performance needs one genre bridge without a separate melody override.", file=sys.stderr)
        sys.exit(2)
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
    explicit_prior_genre = getattr(args, "prior_genre", None)
    prior_genre = explicit_prior_genre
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
        genre=prior_genre,
    )
    prior_enabled = getattr(args, "prior", True)
    prior: Prior | None = NullPrior() if getattr(args, "null_prior", False) else None
    bundle_vocab = None
    projected_prior = False
    prior_bundle = getattr(args, "prior_bundle", None)
    prior_details: dict[str, object] = {"mode": "algorithmic_neutral"}
    if (prior_bundle is None and prior is None and args.edo == 12
            and args.meter in ("4/4", "5/4", "7/4")
            and set(style_config.groove_families).issubset({"straight", "syncopated"})):
        prior_bundle = "main_model"
    if prior_bundle:
        if isinstance(prior, NullPrior):
            raise ValueError("--null-prior and --prior-bundle are mutually exclusive.")
        from aimusic.ml.inference import InferenceConfig, describe_prior, load_trained_neural_prior

        runtime = InferenceConfig(
            device=getattr(args, "prior_device", "cpu"),
            dtype=getattr(args, "prior_dtype", "float32"),
            batch_size=getattr(args, "prior_batch_size", 32),
            cache_size=getattr(args, "prior_cache_size", 512),
            on_unavailable=getattr(args, "prior_on_unavailable", "error"),
        )
        loaded_prior = load_trained_neural_prior(
            prior_bundle, inference=runtime, edo=None if fusion_prog else args.edo, memory_order=None,
        )
        prior_details = describe_prior(loaded_prior)
        prior = loaded_prior
        if isinstance(loaded_prior, NullPrior):
            # Unavailable-model fallback (--prior-on-unavailable neutral): keep unavailable_fallback metadata.
            pass
        elif fusion_prog:
            trained_vocab = loaded_prior.expected_vocabularies
            assert trained_vocab is not None
            assert loaded_prior.manifest is not None
            trained_edo = len(trained_vocab.keys)
            if (loaded_prior.manifest.expected_edo not in (None, trained_edo)
                    or args.meter not in trained_vocab.meters.label_map
                    or not {"straight", "syncopated"}.issubset({g.family for g in trained_vocab.grooves})):
                print(f"Error: fusion-prog needs a compatible prior with {args.meter} and straight/syncopated grooves.",
                      file=sys.stderr)
                sys.exit(2)
            if trained_edo == args.edo:
                bundle_vocab = trained_vocab
            elif args.edo == 19 and trained_edo == 12 and loaded_prior.manifest.model_family == "jax_count_prior":
                bundle_vocab = build_default_vocabularies(style_config, edo=args.edo)
                prior = ProjectedCountPrior(loaded_prior, bundle_vocab, trained_vocab)
                projected_prior = True
            else:
                print("Error: prior tuning must match the run or be a 12-EDO count prior for 19-EDO fusion.",
                      file=sys.stderr)
                sys.exit(2)
            bundle_order = int(loaded_prior.manifest.memory_order or 1)
            if prior_enabled and bundle_order != sb_config.memory_order:
                sb_config = dataclasses.replace(sb_config, memory_order=bundle_order)
                run_config = dataclasses.replace(run_config, sb_config=sb_config)
            bundle_genres = getattr(loaded_prior.manifest, "genres", ())
            if explicit_prior_genre is None and "jazz_fusion" in bundle_genres:
                prior_genre = "jazz_fusion"
                run_config = dataclasses.replace(run_config, genre=prior_genre)
            prior_details = describe_prior(loaded_prior)
        else:
            run_vocab = build_default_vocabularies(style_config, edo=args.edo)
            loaded_manifest = getattr(loaded_prior, "manifest", None)
            bundle_order = int(loaded_manifest.memory_order) if loaded_manifest is not None else 1
            if prior_enabled and bundle_order != sb_config.memory_order:
                sb_config = dataclasses.replace(sb_config, memory_order=bundle_order)
                run_config = dataclasses.replace(run_config, sb_config=sb_config)
            if (
                hasattr(loaded_prior, "expected_vocabularies")
                and loaded_prior.expected_vocabularies is not None
                and all(m in loaded_prior.expected_vocabularies.meters.label_map for m in style_config.allowed_meters)
                and all(
                    any(g.family == fam for g in loaded_prior.expected_vocabularies.grooves)
                    for fam in style_config.groove_families
                )
            ):
                bundle_vocab = loaded_prior.expected_vocabularies
            else:
                validate_prior_compatibility(loaded_prior, bundle_order, args.edo, run_vocab)
        if explicit_prior_genre is not None and not isinstance(prior, NullPrior):
            manifest_obj = getattr(prior, "manifest", None)
            supported_genres = tuple(getattr(manifest_obj, "genres", ()))
            if not supported_genres:
                raise ValueError(
                    f"Prior bundle '{prior_bundle}' does not support genre conditioning "
                    f"(--prior-genre {explicit_prior_genre!r})."
                )
            if explicit_prior_genre not in supported_genres:
                raise ValueError(
                    f"Unsupported prior genre {explicit_prior_genre!r}; expected one of {supported_genres}."
                )
    if not prior_enabled:
        prior = NullPrior()
        prior_details = {"mode": "algorithmic_neutral"}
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
            print(f"Error: {exc}", file=sys.stderr)
            sys.exit(2)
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
                "track_instruments": track_instruments,
                **({"arrangement": "fusion-prog"} if fusion_prog else {}),
                **({"prior_bundle": prior_bundle} if prior_bundle or fusion_prog else {}),
                **({"harmony": "autonomous", "harmonic_plan": harmonic_plan}
                   if autonomous else {"harmony": harmony_name} if harmony else {}),
                **({"drum_mode": "fusion-contour"} if expressive_drums else {}),
                **({"bass_kick_mode": bass_kick_mode, "pocket_ms": pocket_ms or 0.0} if bass_kick_mode else {}),
                **({"fusion_flow": True} if flow else {}),
                **({"final_chord": tonic} if finale else {}),
                **({"prior_pitch_projection": "19-edo-to-12-edo"} if projected_prior and prior_enabled else {}),
                "prior": prior_details,
                "prior_type": "trained" if prior_bundle and prior_enabled and not isinstance(prior, NullPrior) else "null" if isinstance(prior, NullPrior) else "configured",
                **({"prior_genre": prior_genre} if prior_genre else {}),
                "components": components.provenance,
            }
        ),
        structural_stats=structural_stats,
        sb_stats=SBDiagnostics.from_plan(plan_result),
    )
    _write_generation(args, score, manifest, track_instruments, path=plan_result.path,
                      vocabularies=plan_result.vocabularies, lead_form=lead_form,
                      comping_chords=arrangement.chords if fusion_prog else (), harmony=harmony,
                      beats_per_bar=beats_per_bar,
                      renderer=components.renderer, performance=performance)


@_symbolic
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
) -> None:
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
                                         fill_humanize=getattr(args, "drum_humanize", 0.),
                                         rhythm_prior=getattr(args, "rhythm_hook", None))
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

    _, render_midi, write_render_package = _load_render_module()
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

    print(f"Generated score JSON: {score_path}")
    print(f"Generated multitrack MIDI: {midi_path}")
    if getattr(args, "arrangement", None) == "fusion-prog" and args.edo == 12:
        from aimusic.render.woodwinds import export_trio
        companion = out_dir / "woodwinds" / midi_path.name
        if export_trio(midi_path, companion):
            print(f"Generated woodwind MIDI: {companion}")
    print(f"Generated manifest: {manifest_path}")
    print(f"Generated RenderPackage: {package.root}")
    profile = getattr(args, "genre_rough_mix_profile", None)
    if profile is not None:
        if args.edo != 12:
            print("Headless rough mix requires verified tuning support; this non-12-EDO MIDI is saved.",
                  file=sys.stderr)
            return
        audio_entry = importlib.import_module("aimusic.audio.entry")
        try:
            audio_entry.render_generated_headless(package.root, profile, out_dir / "audio" / package.root.name)
        except (ImportError, ValueError, OSError, RuntimeError) as exc:
            print(f"Error: headless rough mix failed. MIDI and RenderPackage are available. {exc}", file=sys.stderr)
            sys.exit(1)


@_symbolic
def _load_json_file(path: Path, *, kind: str) -> Any:
    """Load a JSON file, converting missing/malformed files into actionable exits."""
    if not path.exists():
        print(f"Error: Could not find {kind} at {path}")
        sys.exit(1)
    try:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
    except json.JSONDecodeError as exc:
        print(f"Error: {path} is not valid JSON ({exc}).")
        sys.exit(1)
    if not isinstance(data, dict):
        print(f"Error: {path} must contain a JSON object at the top level, got {type(data).__name__}.")
        sys.exit(1)
    return data


@_symbolic
def _print_timeline(title: str, events: list) -> None:
    """Print a structural timeline as its labeled segments, not just a count."""
    print(f"\n--- {title} ---")
    if not events:
        print("  (no segments)")
        return
    for event in events:
        start = event.get("start_time")
        end = event.get("end_time")
        label = event.get("label")
        print(f"  {start:>5.1f} -> {end:<5.1f} : {label}")


@_symbolic
def handle_inspect(args: argparse.Namespace) -> None:
    """Handles the 'inspect' CLI command."""
    manifest_path = Path(args.file)
    data = _load_json_file(manifest_path, kind="manifest")

    required_keys = ("run_id", "sb_stats", "structure")
    missing = [key for key in required_keys if key not in data]
    if missing:
        print(
            f"Error: {manifest_path} is not a valid run manifest "
            f"(missing field(s): {', '.join(missing)})."
        )
        sys.exit(1)

    print(f"\n=== Inspection Report for Run: {data.get('run_id')} ===")

    # --- SB Math Diagnostics ---
    if (data.get("config") or {}).get("planning") == "section-form":
        print("\nPlanning: seeded section form")
    else:
        sb = data.get("sb_stats", {})
        print("\n--- Schrödinger Bridge Health ---")
        status = "Converged" if sb.get("converged") else "FAILED"
        print(f"Status:      {status} (in {sb.get('iterations_run')} iterations)")
        print(f"Max Delta:   {sb.get('final_max_delta')}")
        entropy = sb.get("effective_entropy")
        entropy_display = f"{entropy:.4f}" if isinstance(entropy, (int, float)) else "n/a"
        print(f"Entropy:     {entropy_display} (Lower = More Confident)")
        print(f"Pruned dead: {sb.get('pruned_nodes')} nodes")
        print(f"Layer sizes: {sb.get('layer_sizes')}")

    report = (data.get("config") or {}).get("performance")
    if report:
        print("\n--- Bridge performance in the symbolic score ---")
        for label, observed, planned in (
            ("Lead attacks", "actual_attacks", "planned_attacks"),
            ("Matched lead heads", "matched_heads", "heads"),
            ("Preserved rests", "preserved_rests", "rests"),
            ("Exact lead pulses", "exact_pulses", "total_pulses"),
        ):
            print(f"{label}  {report[observed]} / {report[planned]}")
        print("Motifs  " + ", ".join(f"{k} {v}" for k, v in report["motifs"].items()))

    config = data.get("config")
    prior_info = config.get("prior") if isinstance(config, dict) else None
    if isinstance(prior_info, dict) and prior_info.get("mode"):
        print(f"Prior mode:  {prior_info['mode']}")
        if prior_info.get("model_family"):
            print(f"Prior model: {prior_info['model_family']} {prior_info.get('model_version', '')}".rstrip())
        if prior_info.get("reason"):
            print(f"Prior status: {prior_info['reason']}")

    # --- Structural Timelines ---
    structure = data.get("structure", {})
    _print_timeline("Key Timeline", structure.get("key_timeline", []))
    _print_timeline("Chord Timeline", structure.get("chord_timeline", []))
    _print_timeline("Role Timeline", structure.get("role_timeline", []))
    _print_timeline("Groove Timeline", structure.get("groove_timeline", []))

    print("\n--- Boundaries ---")
    boundaries = structure.get("boundaries", [])
    if boundaries:
        print("  " + ", ".join(f"{beat:.1f}" for beat in boundaries))
    else:
        print("  (none)")

    realized = structure.get("tension_curve", [])
    target = structure.get("target_tension_curve", [])

    print("\n--- Tension Arc (realized) ---")
    for time_val, tension in realized:
        bar = "#" * int(tension * 20)
        print(f"Beat {time_val:04.1f}: {bar} ({tension:.3f})")

    if target:
        print("\n--- Target vs Realized Tension ---")
        target_by_time = {t: v for t, v in target}
        for time_val, r_tension in realized:
            t_tension = target_by_time.get(time_val)
            r_bar = "#" * int(r_tension * 20)
            if t_tension is None:
                print(f"  t={time_val:04.1f}  realized {r_bar:<20} ({r_tension:.3f})  target n/a")
                continue
            t_bar = "*" * int(t_tension * 20)
            delta = r_tension - t_tension
            sign = "+" if delta >= 0 else "-"
            print(
                f"  t={time_val:04.1f}  "
                f"target   {t_bar:<20} ({t_tension:.3f})  |  "
                f"realized {r_bar:<20} ({r_tension:.3f})  "
                f"[{sign}{abs(delta):.3f}]"
            )

    deviation = structure.get("tension_deviation", {})
    if deviation:
        print("\n--- Tension Deviation Report ---")
        mae = deviation.get("mean_absolute_error")
        max_err = deviation.get("max_absolute_error")
        peak_off = deviation.get("peak_timing_offset")
        shape_corr = deviation.get("shape_correlation")
        print(f"Mean absolute error:  {mae:.4f}" if isinstance(mae, (int, float)) else f"Mean absolute error:  {mae}")
        print(f"Max absolute error:   {max_err:.4f}" if isinstance(max_err, (int, float)) else f"Max absolute error:   {max_err}")
        print(f"Target peak time:     {deviation.get('target_peak_time')}")
        print(f"Realized peak time:   {deviation.get('realized_peak_time')}")
        print(
            f"Peak timing offset:   {peak_off:+.2f} beats (realized - target)"
            if isinstance(peak_off, (int, float))
            else f"Peak timing offset:   {peak_off}"
        )
        print(
            f"Shape correlation:    {shape_corr:.4f} (Pearson, -1..1)"
            if isinstance(shape_corr, (int, float))
            else f"Shape correlation:    {shape_corr}"
        )
        section_errors = deviation.get("section_errors", {})
        if section_errors:
            print("Section-level MAE:")
            for name, err in section_errors.items():
                print(f"  {name}: {err:.4f}" if isinstance(err, (int, float)) else f"  {name}: {err}")

    print("=========================================================\n")


@_symbolic
def handle_export(
    args: argparse.Namespace,
    *,
    renderer: ScoreRenderer | None = None,
    component_config: ComponentConfig | None = None,
) -> None:
    """Handle the export command by rendering a serialized Score to MIDI."""
    _, render_midi, _ = _load_render_module()
    score_path = Path(args.file)
    data = _load_json_file(score_path, kind="score file")

    try:
        score = Score.from_dict(data)
    except ScoreValidationError as exc:
        print(f"Error: {score_path} is not a valid score file ({exc}).")
        sys.exit(1)

    edo = _build_edo(args)
    output_path = Path(args.out) if args.out else score_path.with_suffix(".mid")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if component_config is not None and getattr(args, "components", None) is not None:
        raise ValueError("supply one component configuration, not both an object and a file.")
    components = create_components(
        component_config if component_config is not None else load_component_config(getattr(args, "components", None)),
        midi_settings=MidiRenderSettings(edo.config, _build_track_instruments(args)), renderer=renderer,
    )
    render_result = components.renderer(score, RenderRequest(str(output_path), "midi"))
    print(f"Exported multitrack MIDI to: {render_result.output_path}")


def handle_render_audio(args: argparse.Namespace) -> None:
    """Keep audio imports optional, including during CLI help and generation."""
    _handle_audio(args, imported=False)


def handle_render_midi(args: argparse.Namespace) -> None:
    _handle_audio(args, imported=True)


def _handle_audio(args: argparse.Namespace, *, imported: bool) -> None:
    command = "render-midi" if imported else "render-audio"
    source = Path(args.midi if imported else args.package)
    valid_path = source.is_file() if imported else source.is_dir()
    if not valid_path:
        kind = "MIDI file" if imported else "RenderPackage directory"
        print(f"Error: {kind} not found: {source}", file=sys.stderr)
        sys.exit(1)
    try:
        entry = importlib.import_module("aimusic.audio.entry")
        render = entry.render_midi if imported else entry.render_audio
        options = {
            "profile": args.profile,
            "validate_only": args.validate_only,
            "output_dir": getattr(args, "output_dir", None),
            "soundfont": getattr(args, "soundfont", None),
        }
        if not imported:
            options.update(
                restyle_mode=getattr(args, "restyle_mode", None),
                cassette_path=getattr(args, "restyle_cassette", None),
                diagnostic_dir=getattr(args, "restyle_diagnostics", None),
                allow_paid_restyle=getattr(args, "allow_paid_restyle", False),
            )
        exit_code = render(source, **options)
    except ImportError as exc:
        print(
            f"Error: {command} requires optional audio dependencies ({exc}).\n"
            "Install with: pip install -e '.[audio]'",
            file=sys.stderr,
        )
        sys.exit(1)
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"Error: {command}: {exc}", file=sys.stderr)
        sys.exit(1)
    sys.exit(exit_code)


def handle_audio_showcase(args: argparse.Namespace) -> None:
    """Lazy dispatch; even command help needs no optional audio dependencies."""
    generation = args.command == "generate-audio-showcase"
    options = ("package", "soundfont", "soundfont-license", "asset-name",
               "asset-approval-reference", "work-root", "out") if generation else ("archive", "expected-sha256")
    argv = ["generate" if generation else "verify"]
    for option in options:
        argv.extend(("--" + option, getattr(args, option.replace("-", "_"))))
    entry = importlib.import_module("aimusic.audio.showcase")
    sys.exit(entry.main(argv))


def _audio_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--profile", type=str, default=None,
                        help="Named preview, listening or portable-preview profile, or audio config YAML path")
    parser.add_argument("--out", "--output-dir", dest="output_dir", type=str, default=None,
                        help="Exact audio output directory (existing artifacts are never overwritten)")
    parser.add_argument("--soundfont", type=str, default=None,
                        help="Local license-approved SoundFont; overrides profile/config and AIMUSIC_SOUNDFONT")
    parser.add_argument("--validate-only", action=argparse.BooleanOptionalAction, default=True,
                        help="Validate input only (default); --no-validate-only generates WAV stems and rough mix")


def _restyle_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--restyle-mode", choices=("mock", "replay", "live"),
                        help="Explicit native M3 mode; omitted keeps paid restyle disabled")
    parser.add_argument("--restyle-cassette", type=str,
                        help="Sanitized replay cassette path (required for replay mode)")
    parser.add_argument("--restyle-diagnostics", type=str,
                        help="Private external destination for bounded failure diagnostics")
    parser.add_argument("--allow-paid-restyle", action="store_true",
                        help="Authorize paid restyle for this command only; live mode still needs a local credential")



def _direct_score_command(command: str, argv: list[str]) -> None:
    parser = argparse.ArgumentParser(prog=f"aimusic {command}", allow_abbrev=False)
    operation = "score" if command == "score-audio" else "verify"
    if operation == "score":
        for option in ("reference", "render-manifest", "profile", "out"):
            parser.add_argument("--" + option, required=True, type=Path)
        parser.add_argument("--candidate", required=True, action="append", type=Path)
        parser.add_argument("--role", required=True, action="append",
                            choices=("drums", "bass", "lead", "comping", "pads", "ornament", "piano", "mix", "unknown"))
        parser.add_argument("--source-track", required=True, action="append")
    else:
        for option in ("targets", "report"):
            parser.add_argument("--" + option, required=True, type=Path)
        parser.add_argument("--input", required=True, action="append", type=Path)
        parser.add_argument("--input-name", required=True, action="append")
    args = parser.parse_args(argv)
    args.operation = operation
    entry = importlib.import_module("aimusic.audio.scoring.cli")
    sys.exit(entry.run(args))


def main() -> None:
    if len(sys.argv) == 1 or sys.argv[1] in ("-h", "--help"):
        parser = argparse.ArgumentParser(description="GTTM + SB Symbolic Music Generator", allow_abbrev=False)
        commands = parser.add_subparsers(dest="command", required=True)
        for command, description in (
            ("generate", "Generate a new score"), ("inspect", "Inspect diagnostics"),
            ("export", "Export a generated score to MIDI"),
            ("render-audio", "Validate or render a RenderPackage"),
            ("render-midi", "Validate or render imported MIDI"),
            ("generate-audio-showcase", "Build a verified capability showcase"),
            ("verify-audio-showcase", "Verify a capability showcase offline"),
            ("score-audio", "Score explicit local MIDI/audio files offline"),
            ("verify-audio-score", "Verify bound fidelity evidence without DSP"),
        ):
            commands.add_parser(command, allow_abbrev=False, help=description)
        parser.parse_args()
        return
    if len(sys.argv) > 1 and sys.argv[1] in ("score-audio", "verify-audio-score"):
        _direct_score_command(sys.argv[1], sys.argv[2:])
        return
    _load_symbolic()
    parser = argparse.ArgumentParser(description="GTTM + SB Symbolic Music Generator", allow_abbrev=False)
    subparsers = parser.add_subparsers(dest="command", required=True)

    gen_parser = subparsers.add_parser("generate", allow_abbrev=False, help="Generate a new score")
    gen_parser.add_argument("--seed", type=int, default=42)
    gen_parser.add_argument("--decoder-style", choices=("basic", "natural"), default="basic")
    gen_parser.add_argument("--no-humanize", action="store_true")
    gen_parser.add_argument("--swing-ratio", type=float, default=0.64)
    gen_parser.add_argument("--method", choices=("a", "b"), default="a")
    gen_parser.add_argument("--loop-midpoint", type=int, help="Method B midpoint (defaults to half the horizon)")
    gen_parser.add_argument("--beats", type=int, help="Quarter-note beats (default: 8, or 174 for progressive-rock).")
    gen_parser.add_argument("--sections", nargs="+", help="Ordered section names; enables one SB solve per section.")
    gen_parser.add_argument("--max-horizon-per-solve", type=int, help="Maximum beat transitions in any one graph/SB solve.")
    gen_parser.add_argument("--edo", type=int, default=12)
    gen_parser.add_argument(
        "--meter",
        choices=(*DEFAULT_METER_SIGNATURES, "2/4", "6/4", "7/8", "6/8", "12/8"),
        default="4/4",
    )
    gen_parser.add_argument("--groove-family", choices=DEFAULT_GROOVE_FAMILIES, default="straight")
    gen_parser.add_argument("--tempo-bpm", type=float, help="Tempo (default: 120, or 110 for progressive-rock).")
    gen_parser.add_argument("--sample-path", action="store_true")
    gen_parser.add_argument("--arrangement", choices=("default", "fusion-prog", "progressive-rock"),
                            default="default", help="Choose a seeded fusion or progressive rock preset.")
    gen_parser.add_argument("--harmony-mode", choices=("fixed", "autonomous"), default="fixed",
                            help="Use the existing chart policy or plan genre progressions before Method A.")
    gen_parser.add_argument("--harmony", choices=tuple(HARMONY_CHARTS),
                            help="Play a named chord chart.")
    gen_parser.add_argument("--prog-rhythm", choices=PROG_RHYTHM_MODES,
                            help="Vary the 7/8 guitar riff with locked or responsive bass and drums.")
    gen_parser.add_argument("--prog-motif-lead", action="store_true",
                            help="Use a recurring lead motif over prog-e-minor or autonomous harmony.")
    gen_parser.add_argument("--prog-tension-phrasing", action=argparse.BooleanOptionalAction, default=None,
                            help="Use build, hold, and resolve phrasing (default with motif and section targets).")
    melody_group = gen_parser.add_mutually_exclusive_group()
    melody_group.add_argument("--melodic-rules", action="store_true",
                            help="Use a lead-only bridge with melodic rules for supported harmony charts.")
    melody_group.add_argument("--fusion-pentatonic", choices=FUSION_PENTATONIC_MODES,
                              help="Choose a pentatonic lead mode for the 12-EDO fusion Cm7 vamp.")
    melody_group.add_argument("--fusion-vocabulary", choices=FUSION_VOCABULARY_MODES,
                              help="Choose a 12-EDO lead mode for the fusion-scales chart.")
    melody_group.add_argument("--fusion-development", action="store_true",
                              help="Use the 118 BPM fusion form with a modulating bridge and developed phrasing.")
    melody_group.add_argument("--fusion-finale", action="store_true",
                              help="Use developed fusion with a closing solo, three-note shells, and a tonic tag.")
    gen_parser.add_argument("--fusion-lead-note-target", type=int,
                            help="Redistribute lead attacks via a second bridge over fixed developed backing.")
    gen_parser.add_argument("--fusion-lead-form", type=Path,
                            help="Read fusion lead sections, activity, and phrase limits from JSON.")
    gen_parser.add_argument("--fusion-comping-response", action="store_true",
                            help="Thin fusion comping under the lead and answer in phrase gaps.")
    gen_parser.add_argument("--fusion-bass-kick", choices=FUSION_BASS_KICK_MODES,
                            help="Choose shared bass–kick attacks or bass counterpoint in fusion-prog.")
    gen_parser.add_argument("--fusion-pocket-ms", type=float,
                            help="Shift the fusion bass and kick together. Negative is ahead, positive is behind.")
    gen_parser.add_argument("--fusion-groove-detail", action="store_true",
                            help="Give each bridge groove label a distinct pattern in developed 5/4 fusion.")
    gen_parser.add_argument("--fusion-drums", action="store_true",
                            help="Use the dynamic rhythm-section drum pass in fusion-prog.")
    gen_parser.add_argument("--subbeats-per-beat", type=int, default=4)
    gen_parser.add_argument("--drum-humanize", type=float, metavar="AMOUNT",
                            help="Seeded drum timing and touch from 0 (unchanged) to 1 (full). Defaults to 0.85 for fusion-prog and 0 otherwise.")
    gen_parser.add_argument("--drum-density", type=float, default=0.75)
    gen_parser.add_argument("--bass-density", type=float, default=0.60)
    gen_parser.add_argument("--comping-density", type=float, default=0.55)
    gen_parser.add_argument("--ensemble-groove", action="store_true",
                            help="Layer sustained keys with short fusion calls or prog riff answers. "
                                 "An explicit fusion lead form overrides the call schedule.")
    gen_parser.add_argument("--bridge-comping", action="store_true",
                            help="Plan keyboard voicings and attacks on the frozen ensemble path.")
    gen_parser.add_argument("--fill-mode", choices=("current", "autonomous"), default="current",
                            help="Plan meter-aware drum fills and breaks on the selected rhythm.")
    gen_parser.add_argument("--groove-mode", choices=("current", "autonomous"), default="current",
                            help="Choose multi-bar groove phrases before joint bass and drum planning.")
    gen_parser.add_argument("--rhythm-prior", default=None, metavar="BUNDLE",
                            help="Genre rhythm prior bundle (python -m aimusic.rhythm.cli train) that "
                                 "adds a learned weight to the joint bass and drum bridge.")
    gen_parser.add_argument("--rhythm-weight", type=float, default=1.0,
                            help="Scale of the learned rhythm weight against the hand-tuned scores.")
    gen_parser.add_argument("--joint-rhythm", action=argparse.BooleanOptionalAction, default=None,
                            help="Plan bass and drums together with a bridge conditioned on the selected path.")
    gen_parser.add_argument("--bridge-performance", action=argparse.BooleanOptionalAction, default=None,
                            help="Jointly plan heads, rests and motifs. Disable to replay the legacy arranger.")
    gen_parser.add_argument("--lead-density", type=float, default=0.45)
    gen_parser.add_argument("--base-tuning", type=int, default=0)
    gen_parser.add_argument("--pitch-bend-range", type=int, default=2)
    gen_parser.add_argument(
        "--rendering-method",
        choices=[method.name for method in MicrotonalRendering],
        default=MicrotonalRendering.MPE.name,
    )
    gen_parser.add_argument(
        "--track-program",
        action="append",
        type=_parse_track_program,
        default=[],
        help="Override a symbolic track's GM program using track=program; repeatable.",
    )
    gen_parser.add_argument(
        "--drum-track",
        action="append",
        default=[],
        help="Treat the named symbolic track as percussion; repeatable.",
    )
    gen_parser.add_argument("--strict-phrase-grid", action="store_true",
                            help="Gate internal boundaries on the four-bar phrase and sixteen-bar section grid.")
    gen_parser.add_argument("--head-motion", type=float, default=0.0, help="Weight for stepwise melodic planning.")
    gen_parser.add_argument("--phrase-periodicity", type=float, default=0.0,
                            help="Weight for four-bar phrases and sixteen-bar sections.")
    gen_parser.add_argument("--harmonic-rhythm", type=float, default=0.0,
                            help="Weight for chord changes on metrically strong beats.")
    gen_parser.add_argument("--lambda-target-tension", type=float, default=0.0, help="Weight for section target tension tracking.")
    gen_parser.add_argument("--lambda-groove-energy", type=float, default=0.0,
                            help="Weight for section groove energy tracking after graph pruning.")
    gen_parser.add_argument("--lambda-section-style", type=float, default=0.0, help="Weight for section style preference matching.")
    gen_parser.add_argument("--sigma-tension", type=float, default=0.1, help="Standard deviation parameter for tension tracking penalty.")
    gen_parser.add_argument(
        "--section-guided-proposals",
        action="store_true",
        default=False,
        help="Enable proposal candidate steering toward section-preferred structural tokens.",
    )
    gen_parser.add_argument(
        "--sections-file",
        type=str,
        default=None,
        help="Path to JSON file containing a list of PlanningSection definitions.",
    )
    gen_parser.add_argument("--out", type=str, default="./outputs")
    gen_parser.add_argument(
        "--prior-bundle",
        type=str,
        default=None,
        help="Select main_model (default for compatible 12-EDO runs), prog_rock_jazz_fusion_order2_epoch24, corpus_12edo_o2_genre, corpus_19edo_o2_genre, or a bundle directory.",
    )
    gen_parser.add_argument("--prior-device", choices=("cpu",), default="cpu")
    gen_parser.add_argument("--prior-dtype", choices=("float32", "float64"), default="float32")
    gen_parser.add_argument("--prior-batch-size", type=int, default=32)
    gen_parser.add_argument("--prior-cache-size", type=int, default=512)
    gen_parser.add_argument("--prior-on-unavailable", choices=("error", "neutral"), default="error")
    gen_parser.add_argument("--prior-genre", type=str, default=None,
                            help="Optional genre label for genre-conditioned neural priors (e.g. jazz_fusion, progressive_rock).")
    gen_parser.add_argument("--prior", action=argparse.BooleanOptionalAction, default=True,
                            help="Use trained prior scores. --no-prior keeps the configured vocabulary for comparisons.")
    gen_parser.add_argument("--rough-mix", action=argparse.BooleanOptionalAction, default=None,
                            help="Render a stereo rough mix. Automatic with a local genre audio profile.")
    gen_parser.add_argument("--components", type=str, default=None, help="JSON configuration selecting trusted installed component factories.")
    gen_parser.set_defaults(func=handle_generate)

    ins_parser = subparsers.add_parser("inspect", allow_abbrev=False, help="Inspect diagnostics")
    ins_parser.add_argument("file", type=str)
    ins_parser.set_defaults(func=handle_inspect)

    
    exp_parser = subparsers.add_parser("export", allow_abbrev=False, help="Export a generated score to MIDI")
    exp_parser.add_argument("file", type=str, help="Path to the score data")
    exp_parser.add_argument("--out", type=str, default=None, help="Output MIDI path")
    exp_parser.add_argument("--edo", type=int, default=12, help="EDO division for rendering")
    exp_parser.add_argument(
        "--base-tuning",
        type=int,
        default=0,
        help="Base MIDI note used by the EDO converter",
    )
    exp_parser.add_argument(
        "--pitch-bend-range",
        type=int,
        default=2,
        help="Pitch-bend range in semitones for MPE rendering",
    )
    exp_parser.add_argument(
        "--rendering-method",
        choices=[method.name for method in MicrotonalRendering],
        default=MicrotonalRendering.MPE.name,
        help="Microtonal MIDI rendering method",
    )
    exp_parser.add_argument(
        "--track-program",
        action="append",
        type=_parse_track_program,
        default=[],
        help="Override a symbolic track's GM program using track=program; repeatable.",
    )
    exp_parser.add_argument(
        "--drum-track",
        action="append",
        default=[],
        help="Treat the named symbolic track as percussion; repeatable.",
    )
    exp_parser.add_argument("--components", type=str, default=None, help="JSON component configuration.")
    exp_parser.set_defaults(func=handle_export)

    render_parser = subparsers.add_parser("render-audio", allow_abbrev=False,
        help="Validate or render audio from a RenderPackage directory",
    )
    render_parser.add_argument(
        "package",
        type=str,
        help="Path to run_<hash>/ RenderPackage directory",
    )
    _audio_options(render_parser)
    _restyle_options(render_parser)
    render_parser.set_defaults(func=handle_render_audio)

    midi_parser = subparsers.add_parser("render-midi", allow_abbrev=False, help="Validate or render supported imported MIDI")
    midi_parser.add_argument("midi", type=str, help="Path to a type-0/type-1 MIDI file (never modified)")
    _audio_options(midi_parser)
    midi_parser.set_defaults(func=handle_render_midi)

    for command, description, options in (
        ("generate-audio-showcase", "Build a verified capability showcase create-only",
         ("package", "soundfont", "soundfont-license", "asset-name", "asset-approval-reference", "work-root", "out")),
        ("verify-audio-showcase", "Verify a capability showcase offline",
         ("archive", "expected-sha256")),
    ):
        showcase_parser = subparsers.add_parser(command, allow_abbrev=False, help=description)
        for option in options:
            showcase_parser.add_argument("--" + option, required=True)
        showcase_parser.set_defaults(func=handle_audio_showcase)

    for command in ("score-audio", "verify-audio-score"):
        subparsers.add_parser(command, allow_abbrev=False, help="Direct offline fidelity scoring or verification")
    args = parser.parse_args()
    if args.command == "generate":
        try:
            args.func(args)
        except ValueError as exc:
            parser.error(str(exc))
    else:
        args.func(args)

if __name__ == "__main__":
    main()
