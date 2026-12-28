from __future__ import annotations

import argparse
import importlib
import sys
from functools import wraps
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from aimusic.app.components import ComponentConfig, create_components, load_component_config
    from aimusic.app.generation import (
        METER_CHOICES,
        GenerateRequest,
        GenerationError,
        _build_edo,
        _build_track_instruments,
        generate,
        load_json_object,
        render_rough_mix,
    )
    from aimusic.core.component_types import RenderRequest
    from aimusic.core.config import MicrotonalRendering
    from aimusic.core.core_types import Score, ScoreValidationError
    from aimusic.core.protocols import ScoreDecoder, ScoreRenderer, TonalMetric
    from aimusic.core.vocab import DEFAULT_GROOVE_FAMILIES
    from aimusic.fusion_prog import FUSION_BASS_KICK_MODES
    from aimusic.harmony import HARMONY_CHARTS
    from aimusic.planning.fusion_pentatonic import FUSION_PENTATONIC_MODES
    from aimusic.planning.fusion_vocabulary import FUSION_VOCABULARY_MODES
    from aimusic.planning.protocols import CandidateGenerator
    from aimusic.progressive_rock import PROG_RHYTHM_MODES
    from aimusic.render.midi_adapter import MidiRenderSettings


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
    try:
        result = generate(
            GenerateRequest.from_namespace(args), tonal_metric=tonal_metric,
            candidate_generator=candidate_generator, decoder=decoder, renderer=renderer,
            component_config=component_config,
        )
    except GenerationError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(exc.exit_code)
    print(f"Generated score JSON: {result.score_path}")
    print(f"Generated multitrack MIDI: {result.midi_path}")
    if result.woodwind_midi_path is not None:
        print(f"Generated woodwind MIDI: {result.woodwind_midi_path}")
    print(f"Generated manifest: {result.manifest_path}")
    print(f"Generated RenderPackage: {result.package_root}")
    if result.rough_mix_profile is None:
        return
    try:
        render_rough_mix(result)
    except GenerationError as exc:  # Unsupported tuning: the MIDI and RenderPackage still succeeded.
        print(exc, file=sys.stderr)
    except (ImportError, ValueError, OSError, RuntimeError) as exc:
        print(f"Error: headless rough mix failed. MIDI and RenderPackage are available. {exc}", file=sys.stderr)
        sys.exit(1)


@_symbolic
def _load_json_file(path: Path, *, kind: str) -> Any:
    """Load a JSON file, converting missing/malformed files into actionable exits."""
    try:
        return load_json_object(path, kind=kind)
    except GenerationError as exc:
        print(f"Error: {exc}")
        sys.exit(exc.exit_code)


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
    score_path = Path(args.file)
    data = _load_json_file(score_path, kind="score file")

    try:
        score = Score.from_dict(data)
    except ScoreValidationError as exc:
        print(f"Error: {score_path} is not a valid score file ({exc}).")
        sys.exit(1)

    edo = _build_edo(args.edo, args.base_tuning, args.pitch_bend_range, args.rendering_method)
    output_path = Path(args.out) if args.out else score_path.with_suffix(".mid")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if component_config is not None and getattr(args, "components", None) is not None:
        raise ValueError("supply one component configuration, not both an object and a file.")
    components = create_components(
        component_config if component_config is not None else load_component_config(getattr(args, "components", None)),
        midi_settings=MidiRenderSettings(edo.config, _build_track_instruments(args.track_program, args.drum_track)),
        renderer=renderer,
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


def _midi_render_options(parser: argparse.ArgumentParser) -> None:
    """Tuning and instrument flags shared by ``generate`` and ``export``."""
    parser.add_argument("--edo", type=int, default=12, help="EDO division for rendering")
    parser.add_argument("--base-tuning", type=int, default=0, help="Base MIDI note used by the EDO converter")
    parser.add_argument("--pitch-bend-range", type=int, default=2,
                        help="Pitch-bend range in semitones for MPE rendering")
    parser.add_argument("--rendering-method", choices=[method.name for method in MicrotonalRendering],
                        default=MicrotonalRendering.MPE.name, help="Microtonal MIDI rendering method")
    parser.add_argument("--track-program", action="append", type=_parse_track_program, default=[],
                        help="Override a symbolic track's GM program using track=program; repeatable.")
    parser.add_argument("--drum-track", action="append", default=[],
                        help="Treat the named symbolic track as percussion; repeatable.")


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
    gen_parser.add_argument("--meter", choices=METER_CHOICES, default="4/4")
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
    gen_parser.add_argument("--joint-rhythm", action=argparse.BooleanOptionalAction, default=None,
                            help="Plan bass and drums together with a bridge conditioned on the selected path.")
    gen_parser.add_argument("--bridge-performance", action=argparse.BooleanOptionalAction, default=None,
                            help="Jointly plan heads, rests and motifs. Disable to replay the legacy arranger.")
    gen_parser.add_argument("--lead-density", type=float, default=0.45)
    _midi_render_options(gen_parser)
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
    _midi_render_options(exp_parser)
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
