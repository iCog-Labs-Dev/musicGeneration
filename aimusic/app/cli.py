import argparse
import dataclasses
import importlib
import json
import sys
from pathlib import Path
from typing import Any, Iterable, cast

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
    NeuralPriorConfig,
    PlanConfig,
    PlanMethod,
    SectioningStrategy,
    StyleConfig,
)
from aimusic.core.core_types import Score
from aimusic.core.rng import RNGKey
from aimusic.core.vocab import DEFAULT_GROOVE_FAMILIES, DEFAULT_METER_SIGNATURES
from aimusic.decode import decode_path_to_score, tension_curve
from aimusic.planning.plans import (
    MethodAPlanResult,
    MethodARunConfig,
    MethodBPlanResult,
    MethodBRunConfig,
    SectionWisePlanResult,
    run_method_a,
    run_method_a_sectioned,
    run_method_b,
)
from aimusic.render import render_midi
from aimusic.render.midi_render import TrackInstrumentConfig
from aimusic.scoring.priors import NullPrior, Prior, load_neural_prior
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
    path: tuple[Any, ...], vocabularies: Any, edo: int = 12
) -> StructuralDiagnostics:
    decoded_states = path[:-1] if len(path) > 1 else path
    key_labels = [vocabularies.keys.token_for_id(state.key_id).label for state in decoded_states]
    chord_labels = [vocabularies.chords.token_for_id(state.chord_id).label for state in decoded_states]
    role_labels = [vocabularies.roles.token_for_id(state.role_id).label for state in decoded_states]
    groove_labels = [vocabularies.grooves.token_for_id(state.groove_id).label for state in decoded_states]
    boundaries = [float(index) for index, state in enumerate(decoded_states) if state.boundary_lvl > 0]
    # Spec 14.2: tension curve derived from tonal distances and roles (same tau(t) as the decoder).
    tension_values = tension_curve(decoded_states, vocabularies, edo)
    tension_points = [(float(index), round(value, 4)) for index, value in enumerate(tension_values)]
    return StructuralDiagnostics(
        key_timeline=tuple(_segment_timeline(key_labels)),
        chord_timeline=tuple(_segment_timeline(chord_labels)),
        role_timeline=tuple(_segment_timeline(role_labels)),
        groove_timeline=tuple(_segment_timeline(groove_labels)),
        boundaries=tuple(boundaries),
        tension_curve=tuple(tension_points),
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


def _build_prior(args: argparse.Namespace) -> Prior:
    if args.prior_mode == "null":
        return NullPrior()
    if args.prior_mode == "neural":
        config = NeuralPriorConfig(manifest_path=args.prior_manifest)
        model = None
        if args.neural_model_factory:
            module_name, separator, factory_name = args.neural_model_factory.partition(":")
            if not separator or not module_name or not factory_name:
                raise ValueError("--neural-model-factory must use module:function syntax.")
            factory = getattr(importlib.import_module(module_name), factory_name)
            model = factory()
        return load_neural_prior(config, model=model)
    raise ValueError(f"Unsupported prior mode: {args.prior_mode}")


def handle_generate(args: argparse.Namespace) -> None:
    """Run Method A or cyclic Method B and export score, MIDI, and diagnostics."""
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
        decoder_style=getattr(args, "decoder_style", "natural"),
        humanize=not getattr(args, "no_humanize", False),
        swing_ratio=getattr(args, "swing_ratio", 0.64),
    )
    prior = _build_prior(args)
    if args.method == "b":
        if args.section_names.strip():
            raise ValueError("--section-names currently applies to Method A section-wise planning.")
        midpoint = args.loop_midpoint if args.loop_midpoint is not None else args.beats // 2
        b_config = MethodBRunConfig(
            total_beats=args.beats,
            seed=args.seed,
            use_sampling=args.sample_path,
            style_config=style_config,
            decode_config=decode_config,
            plan_config=PlanConfig(method=PlanMethod.METHOD_B, loop_midpoint=midpoint),
            edo=args.edo,
        )
        b_result = run_method_b(b_config, prior=prior)
        run_config: MethodARunConfig | MethodBRunConfig = b_config
        plan_result: MethodAPlanResult | MethodBPlanResult | SectionWisePlanResult = b_result
        section_starts: tuple[int, ...] | None = (0, midpoint)  # the middle passage is a landmark
        sb_stats = SBDiagnostics.from_solutions(
            (b_result.leg1.sb_solution, b_result.leg2.sb_solution)
        )
        sb_legs = {
            "start_to_middle": SBDiagnostics.from_solution(b_result.leg1.sb_solution),
            "middle_to_start": SBDiagnostics.from_solution(b_result.leg2.sb_solution),
        }
    else:
        if args.loop_midpoint is not None:
            raise ValueError("--loop-midpoint is only valid with --method b.")
        section_names = tuple(
            name.strip() for name in args.section_names.split(",") if name.strip()
        )
        sectioning = (
            SectioningStrategy.SECTION_WISE
            if section_names
            else SectioningStrategy.SINGLE_PASS
        )
        a_config = MethodARunConfig(
            total_beats=args.beats,
            seed=args.seed,
            use_sampling=args.sample_path,
            style_config=style_config,
            decode_config=decode_config,
            plan_config=PlanConfig(
                method=PlanMethod.METHOD_A,
                sectioning_strategy=sectioning,
                section_names=section_names,
            ),
            edo=args.edo,
        )
        run_config = a_config
        if sectioning is SectioningStrategy.SECTION_WISE:
            sectioned = run_method_a_sectioned(a_config, prior=prior)
            plan_result = sectioned
            section_starts = tuple(item.section.start_time for item in sectioned.section_results)
            sb_stats = SBDiagnostics.from_solutions(
                tuple(item.sb_solution for item in sectioned.section_results)
            )
            sb_legs = {
                item.section.name: SBDiagnostics.from_solution(item.sb_solution)
                for item in sectioned.section_results
            }
        else:
            single = run_method_a(a_config, prior=prior)
            plan_result = single
            section_starts = None  # inferred from the boundary tokens
            sb_stats = SBDiagnostics.from_solution(single.sb_solution)
            sb_legs = {}
    score = decode_path_to_score(
        plan_result.path,
        decode_config=decode_config,
        vocabularies=plan_result.vocabularies,
        edo=args.edo,
        tempo_bpm=args.tempo_bpm,
        rng=RNGKey(seed=args.seed).spawn(7),
        section_starts=section_starts,
    )
    structural_stats = _build_structural_diagnostics(plan_result.path, plan_result.vocabularies, args.edo)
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
                "prior_mode": args.prior_mode,
            }
        ),
        structural_stats=structural_stats,
        sb_stats=sb_stats,
        sb_legs=sb_legs,
    )

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    score_path = out_dir / f"{manifest.run_id}_score.json"
    midi_path = out_dir / f"{manifest.run_id}.mid"
    manifest_path = out_dir / f"{manifest.run_id}_manifest.json"

    with score_path.open("w", encoding="utf-8") as f:
        json.dump(score.to_dict(), f, indent=2)

    render_midi(
        score,
        _build_edo(args),
        str(midi_path),
        track_instruments=_build_track_instruments(args),
    )

    with manifest_path.open("w", encoding="utf-8") as f:
        json.dump(manifest.to_dict(), f, indent=2)

    print(f"Generated score JSON: {score_path}")
    print(f"Generated multitrack MIDI: {midi_path}")
    print(f"Generated manifest: {manifest_path}")

def handle_inspect(args: argparse.Namespace) -> None:
    """Handles the 'inspect' CLI command."""
    manifest_path = Path(args.file)
    if not manifest_path.exists():
        print(f"Error: Could not find manifest at {args.file}")
        sys.exit(1)
        
    with open(manifest_path, "r") as f:
        data = json.load(f)
        
    print(f"\n=== Inspection Report for Run: {data.get('run_id')} ===")
    
    # --- SB Math Diagnostics ---
    sb = data.get("sb_stats", {})
    print("\n--- Schrödinger Bridge Health ---")
    status = "🟢 Converged" if sb.get("converged") else "🔴 FAILED"
    print(f"Status:      {status} (in {sb.get('iterations_run')} iterations)")
    print(f"Max Delta:   {sb.get('final_max_delta')}")
    print(f"Entropy:     {sb.get('effective_entropy'):.4f} (Lower = More Confident)")
    print(f"Pruned dead: {sb.get('pruned_nodes')} nodes")
    print(f"Layer sizes: {sb.get('layer_sizes')}")

    # --- Structural Timelines ---
    structure = data.get("structure", {})
    print("\n--- Tension Arc ---")
    for time_val, tension in structure.get("tension_curve", []):
        bar = "█" * int(tension * 20)
        print(f"Beat {time_val:04.1f}: {bar} ({tension})")
    print("=========================================================\n")


def handle_export(args: argparse.Namespace) -> None:
    """Handle the export command by rendering a serialized Score to MIDI."""
    score_path = Path(args.file)
    if not score_path.exists():
        print(f"Error: Could not find score file at {args.file}")
        sys.exit(1)

    with score_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    score = cast(Any, Score).from_dict(data)
    edo = _build_edo(args)
    output_path = Path(args.out) if args.out else score_path.with_suffix(".mid")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    render_midi(
        score,
        edo,
        str(output_path),
        track_instruments=_build_track_instruments(args),
    )
    print(f"Exported multitrack MIDI to: {output_path}")

def main() -> None:
    parser = argparse.ArgumentParser(description="GTTM + SB Symbolic Music Generator")
    subparsers = parser.add_subparsers(dest="command", required=True)

    gen_parser = subparsers.add_parser("generate", help="Generate a new score")
    gen_parser.add_argument("--seed", type=int, default=42)
    gen_parser.add_argument("--beats", type=int, default=8)
    gen_parser.add_argument(
        "--method",
        choices=("a", "b"),
        default="a",
        help="Generation plan: a=start-to-end, b=start-to-middle-to-start.",
    )
    gen_parser.add_argument(
        "--loop-midpoint",
        type=int,
        default=None,
        help="Method B midpoint beat; defaults to half of --beats.",
    )
    gen_parser.add_argument("--edo", type=int, default=12)
    gen_parser.add_argument("--meter", choices=DEFAULT_METER_SIGNATURES, default="4/4")
    gen_parser.add_argument("--groove-family", choices=DEFAULT_GROOVE_FAMILIES, default="straight")
    gen_parser.add_argument("--tempo-bpm", type=float, default=120.0)
    gen_parser.add_argument("--sample-path", action="store_true")
    gen_parser.add_argument(
        "--prior-mode",
        choices=("null", "neural"),
        default="null",
    )
    gen_parser.add_argument("--prior-manifest", type=str, default=None)
    gen_parser.add_argument(
        "--neural-model-factory",
        type=str,
        default=None,
        help="External NeuralPriorModel factory in module:function form.",
    )
    gen_parser.add_argument(
        "--section-names",
        type=str,
        default="",
        help="Comma-separated Method A sections; enables section-wise SB.",
    )
    gen_parser.add_argument("--subbeats-per-beat", type=int, default=4)
    gen_parser.add_argument("--drum-density", type=float, default=0.75)
    gen_parser.add_argument("--bass-density", type=float, default=0.60)
    gen_parser.add_argument("--comping-density", type=float, default=0.55)
    gen_parser.add_argument("--lead-density", type=float, default=0.45)
    gen_parser.add_argument(
        "--decoder-style",
        choices=("natural", "basic"),
        default="natural",
        help="natural: phrase/groove-aware decoder; basic: original one-event-per-beat decoder",
    )
    gen_parser.add_argument(
        "--no-humanize", action="store_true", help="Disable microtiming/velocity humanization"
    )
    gen_parser.add_argument(
        "--swing-ratio", type=float, default=0.64, help="Swung off-beat position (0.5 = straight)"
    )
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
    gen_parser.add_argument("--out", type=str, default="./outputs")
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
    exp_parser.set_defaults(func=handle_export)

    args = parser.parse_args()
    args.func(args)

if __name__ == "__main__":
    main()
