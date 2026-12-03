import argparse
import dataclasses
import importlib
import json
import sys
from pathlib import Path
from typing import Any, Iterable, Optional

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
    PlanConfig,
    PriorWeights,
    SBConfig,
    SectioningStrategy,
    StyleConfig,
)
from aimusic.core.core_types import Score, ScoreValidationError
from aimusic.core.protocols import ScoreRenderer, ScoreDecoder, TonalMetric
from aimusic.core.component_types import RenderRequest
from aimusic.app.components import ComponentConfig, create_components, load_component_config
from aimusic.render.midi_adapter import MidiRenderSettings
from aimusic.core.rng import RNGKey
from aimusic.core.vocab import DEFAULT_GROOVE_FAMILIES, DEFAULT_METER_SIGNATURES
from aimusic.planning.plans import MethodARunConfig, PlanningSection, run_method_a
from aimusic.planning.protocols import CandidateGenerator
from aimusic.render import TrackInstrumentConfig
from aimusic.scoring.priors import NullPrior, Prior
from aimusic.scoring.tension import (
    compare_tension_curves,
    realized_tension_curve,
    target_tension_curve,
)
from aimusic.theory.edo import EDO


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


def handle_generate(
    args: argparse.Namespace,
    *,
    tonal_metric: TonalMetric | None = None,
    candidate_generator: CandidateGenerator | None = None,
    decoder: ScoreDecoder | None = None,
    renderer: ScoreRenderer | None = None,
    component_config: ComponentConfig | None = None,
) -> None:
    """Run the current Method A pipeline and export score, MIDI, and manifest artifacts."""
    TrackInstrumentConfig, render_midi, write_render_package = _load_render_module()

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
        if args.beats is None and sections:
            args.beats = sections[-1].end_time

        try:
            SectionTimeline(sections=sections, total_beats=args.beats, edo=args.edo)
        except SectionPlanError as exc:
            print(f"SectionPlanError: {exc}", file=sys.stderr)
            sys.exit(1)

    if args.beats is None:
        args.beats = 8

    style_config = StyleConfig(
        allowed_meters=(args.meter,),
        groove_families=(args.groove_family,),
    )
    decode_config = DecodeConfig(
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
        max_horizon_per_solve=getattr(args, "max_horizon_per_solve", None),
        section_guided_proposals=bool(getattr(args, "section_guided_proposals", False)),
    )
    prior_weights = PriorWeights(
        lambda_data=getattr(args, "lambda_data", PriorWeights().lambda_data),
        lambda_gttm=getattr(args, "lambda_gttm", PriorWeights().lambda_gttm),
        lambda_target_tension=getattr(args, "lambda_target_tension", 0.0),
        lambda_section_style=getattr(args, "lambda_section_style", 0.0),
        sigma_tension=getattr(args, "sigma_tension", 0.1),
    )
    run_config = MethodARunConfig(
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
    prior: Prior | None = (
        NullPrior() if getattr(args, "null_prior", False) else None
    )
    prior_bundle = getattr(args, "prior_bundle", None)
    if prior_bundle:
        try:
            from aimusic.ml.inference import load_trained_neural_prior
        except ImportError:
            print(
                "Error: --prior-bundle requires optional ML dependencies.\n"
                "Install with: pip install -e '.[ml]'",
                file=sys.stderr,
            )
            sys.exit(1)
        prior = load_trained_neural_prior(prior_bundle)
    if component_config is not None and getattr(args, "components", None) is not None:
        raise ValueError("supply one component configuration, not both an object and a file.")
    components = create_components(
        component_config if component_config is not None else load_component_config(getattr(args, "components", None)),
        midi_settings=MidiRenderSettings(_build_edo(args).config, _build_track_instruments(args)),
        tonal_metric=tonal_metric, candidate_generator=candidate_generator, decoder=decoder, renderer=renderer,
    )
    plan_result, next_key = run_method_a(
        run_config, key=RNGKey(seed=args.seed), prior=prior,
        tonal_metric=components.tonal_metric, candidate_generator=components.candidate_generator,
    )
    score, _ = components.decoder(
        plan_result.path,
        decode_config=decode_config,
        vocabularies=plan_result.vocabularies,
        edo=args.edo,
        tempo_bpm=args.tempo_bpm,
        key=next_key,
        sections=plan_result.endpoints.sections,
    )
    structural_stats = _build_structural_diagnostics(
        plan_result.path,
        plan_result.vocabularies,
        edo=args.edo,
        sections=plan_result.endpoints.sections,
        transition_diagnostics=plan_result.diagnostics.transition_diagnostics,
        tonal_metric=components.tonal_metric,
    )
    manifest = RunManifest(
        seed=args.seed,
        config_dump=_json_ready(
            {
                "run_config": run_config,
                "meter": args.meter,
                "groove_family": args.groove_family,
                "tempo_bpm": args.tempo_bpm,
                "output_dir": args.out,
                "track_instruments": _build_track_instruments(args),
                "prior_type": "null" if isinstance(prior, NullPrior) else "configured",
                "components": components.provenance,
            }
        ),
        structural_stats=structural_stats,
        sb_stats=SBDiagnostics.from_plan(plan_result),
    )

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    score_path = out_dir / f"{manifest.run_id}_score.json"
    midi_path = out_dir / f"{manifest.run_id}.mid"
    manifest_path = out_dir / f"{manifest.run_id}_manifest.json"
    track_instruments = _build_track_instruments(args)

    with score_path.open("w", encoding="utf-8") as f:
        json.dump(score.to_dict(), f, indent=2)

    render_result = components.renderer(score, RenderRequest(str(midi_path), "midi"))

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
        path=plan_result.path,
        vocabularies=plan_result.vocabularies,
        edo=args.edo,
        base_tuning=args.base_tuning,
        pitch_bend_range=args.pitch_bend_range,
        rendering_method=args.rendering_method,
        track_programs=track_programs,
        run_id=manifest.run_id,
    )

    print(f"Generated score JSON: {score_path}")
    print(f"Generated multitrack MIDI: {midi_path}")
    print(f"Generated manifest: {manifest_path}")
    print(f"Generated RenderPackage: {package.root}")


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
        exit_code = render(
            source,
            profile=args.profile,
            validate_only=args.validate_only,
            output_dir=getattr(args, "output_dir", None),
            soundfont=getattr(args, "soundfont", None),
        )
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


def _audio_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--profile", type=str, default=None,
                        help="Named preview/listening profile or audio config YAML path")
    parser.add_argument("--out", "--output-dir", dest="output_dir", type=str, default=None,
                        help="Exact audio output directory (existing artifacts are never overwritten)")
    parser.add_argument("--soundfont", type=str, default=None,
                        help="Local license-approved SoundFont; overrides profile/config and AIMUSIC_SOUNDFONT")
    parser.add_argument("--validate-only", action=argparse.BooleanOptionalAction, default=True,
                        help="Validate input only (default); --no-validate-only generates WAV stems and rough mix")


def main() -> None:
    parser = argparse.ArgumentParser(description="GTTM + SB Symbolic Music Generator")
    subparsers = parser.add_subparsers(dest="command", required=True)

    gen_parser = subparsers.add_parser("generate", help="Generate a new score")
    gen_parser.add_argument("--seed", type=int, default=42)
    gen_parser.add_argument("--beats", type=int, default=None)
    gen_parser.add_argument("--sections", nargs="+", help="Ordered section names; enables one SB solve per section.")
    gen_parser.add_argument("--max-horizon-per-solve", type=int, help="Maximum beat transitions in any one graph/SB solve.")
    gen_parser.add_argument("--edo", type=int, default=12)
    gen_parser.add_argument("--meter", choices=DEFAULT_METER_SIGNATURES, default="4/4")
    gen_parser.add_argument("--groove-family", choices=DEFAULT_GROOVE_FAMILIES, default="straight")
    gen_parser.add_argument("--tempo-bpm", type=float, default=120.0)
    gen_parser.add_argument("--sample-path", action="store_true")
    gen_parser.add_argument("--subbeats-per-beat", type=int, default=4)
    gen_parser.add_argument("--drum-density", type=float, default=0.75)
    gen_parser.add_argument("--bass-density", type=float, default=0.60)
    gen_parser.add_argument("--comping-density", type=float, default=0.55)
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
    gen_parser.add_argument("--lambda-target-tension", type=float, default=0.0, help="Weight for section target tension tracking.")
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
        help="Path to a trained prior artifact bundle (requires optional [ml] extra).",
    )
    gen_parser.add_argument("--components", type=str, default=None, help="JSON configuration selecting trusted installed component factories.")
    gen_parser.set_defaults(func=handle_generate)

    ins_parser = subparsers.add_parser("inspect", help="Inspect diagnostics")
    ins_parser.add_argument("file", type=str)
    ins_parser.set_defaults(func=handle_inspect)

    
    exp_parser = subparsers.add_parser("export", help="Export a generated score to MIDI")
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

    render_parser = subparsers.add_parser(
        "render-audio",
        help="Validate or render audio from a RenderPackage directory",
    )
    render_parser.add_argument(
        "package",
        type=str,
        help="Path to run_<hash>/ RenderPackage directory",
    )
    _audio_options(render_parser)
    render_parser.set_defaults(func=handle_render_audio)

    midi_parser = subparsers.add_parser("render-midi", help="Validate or render supported imported MIDI")
    midi_parser.add_argument("midi", type=str, help="Path to a type-0/type-1 MIDI file (never modified)")
    _audio_options(midi_parser)
    midi_parser.set_defaults(func=handle_render_midi)

    args = parser.parse_args()
    args.func(args)

if __name__ == "__main__":
    main()
