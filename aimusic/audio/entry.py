"""CLI entry points for the audio quarantine (lazy-imported from ``aimusic.app.cli``)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tempfile
from typing import Any

from aimusic.audio import require_audio_extra
from aimusic.audio.config import AudioConfig, load_audio_config, resolve_soundfont
from aimusic.audio.restyle_config import RestyleMode
from aimusic.audio.from_score import AudioPackageContext, ValidationReport, from_score, validate_package
from aimusic.audio.from_midi import ImportedMidiContext, from_midi
from aimusic.core.render_package import load_render_package


def _format_validation_report(report: ValidationReport, config: AudioConfig) -> str:
    enabled_stages = [
        name
        for name, enabled in (
            ("analysis", config.stages.analysis),
            ("expressivization", config.stages.expressivization),
            ("render", config.stages.render),
            ("prompts", config.stages.prompts),
            ("restyle", config.stages.restyle),
            ("scoring", config.stages.scoring),
            ("mixmaster", config.stages.mixmaster),
        )
        if enabled
    ]
    microtonal = ", ".join(report.microtonal_tracks) if report.microtonal_tracks else "(none)"
    tracks = ", ".join(report.track_names) if report.track_names else "(none)"
    return (
        f"RenderPackage validation OK\n"
        f"  run_id: {report.run_id}\n"
        f"  schema: {report.schema}\n"
        f"  provenance: {report.provenance}\n"
        f"  edo: {report.edo}\n"
        f"  tracks ({report.track_count}): {tracks}\n"
        f"  microtonal: {microtonal}\n"
        f"  content_hash: {report.content_hash}\n"
        f"  config: {config.source_path}\n"
        f"  render.backend: {config.render.backend}\n"
        f"  stages enabled: {', '.join(enabled_stages) or '(none)'}\n"
    )


def render_audio(
    package_root: Path | str,
    *,
    profile: Path | str | None = None,
    validate_only: bool = True,
    output_dir: Path | str | None = None,
    soundfont: Path | str | None = None,
    restyle_mode: RestyleMode | None = None,
    cassette_path: Path | str | None = None,
    diagnostic_dir: Path | str | None = None,
    allow_paid_restyle: bool = False,
) -> int:
    """Validate a RenderPackage; optionally run M1 deterministic spine."""
    require_audio_extra()
    if restyle_mode not in (None, "mock", "replay", "live"):
        raise ValueError("restyle mode must be mock, replay, or live")
    if restyle_mode == "replay" and cassette_path is None:
        raise ValueError("replay mode requires --restyle-cassette")
    if restyle_mode != "replay" and cassette_path is not None:
        raise ValueError("--restyle-cassette is valid only in replay mode")
    if allow_paid_restyle and restyle_mode != "live":
        raise ValueError("--allow-paid-restyle is valid only in live mode")
    if restyle_mode == "live" and not allow_paid_restyle:
        raise ValueError("live mode requires per-command --allow-paid-restyle authorization")
    config = load_audio_config(profile, restyle_mode=restyle_mode)
    ctx = from_score(package_root)
    report = validate_package(ctx)
    print(_format_validation_report(report, config), end="")
    if validate_only:
        return 0

    from aimusic.audio.bridge import render_audio_from_package, resolve_backend
    cfg = _render_config(config, soundfont)
    cfg["restyle_runtime"] = {
        "cassette_path": str(Path(cassette_path).expanduser().resolve())
        if cassette_path is not None else None,
        "diagnostic_dir": str(Path(diagnostic_dir).expanduser().resolve())
        if diagnostic_dir is not None else None,
        "allow_paid": allow_paid_restyle,
    }
    backend = resolve_backend()
    out_dir = Path(output_dir) if output_dir is not None else Path(config.paths.output_dir) / report.run_id
    if backend == "m2a":
        audio_out = render_audio_from_package(
            ctx.package,
            output_dir=out_dir,
            config=cfg,
        )
    else:
        audio_out = _run_native(ctx, cfg, out_dir)
    _print_audio_result(audio_out, backend)
    return 0


def render_midi(
    midi_path: Path | str,
    *,
    profile: Path | str | None = None,
    validate_only: bool = True,
    output_dir: Path | str | None = None,
    soundfont: Path | str | None = None,
) -> int:
    """Validate imported event evidence; opt in to safe deterministic rendering."""
    require_audio_extra()
    config = load_audio_config(profile)
    ctx = from_midi(midi_path)
    doc = ctx.analysis_document()
    print('Imported MIDI validation OK')
    print(f'  provenance: {ctx.provenance}')
    print('  planner reconciliation: not applicable (no planner/Score metadata)')
    print(f'  MIDI type: {ctx.events.type}; tracks: {len(doc["tracks"])}; notes: {doc["total_notes"]}')
    print(f'  source_sha256: {ctx.source_sha256}')
    print(f'  render.backend: {config.render.backend}')
    print('  audio pitch accuracy: unmeasured; intended lattice: unknown')
    if validate_only:
        return 0

    from aimusic.audio.bridge import resolve_backend

    if resolve_backend() != 'native':
        raise ValueError('render-midi requires AIMUSIC_AUDIO_BACKEND=native; imported context is not supported by m2a')
    cfg = _render_config(config, soundfont)
    out_dir = Path(output_dir) if output_dir is not None else Path(config.paths.output_dir) / ctx.run_id
    audio_out = _run_native(ctx, cfg, out_dir)
    _print_audio_result(audio_out, 'native')
    return 0


def render_generated_headless(package_root: Path, profile: Path | str, output_dir: Path) -> Path:
    """Render a verified package's MIDI via the native stereo preview pipeline."""
    from aimusic.audio.drum_retriggers import prepare_drum_retriggers

    require_audio_extra()
    config = load_audio_config(profile)
    if config.render.backend not in ("headless", "portable") or not config.raw["render"].get("stereo_mix"):
        raise ValueError("The default genre mix requires a headless or portable stereo profile.")
    if config.stages.expressivization:
        raise ValueError("The default genre mix must preserve the generated MIDI timing.")
    cfg = _render_config(config, None)
    package = load_render_package(package_root)
    midi_path = package.midi_path
    original_sha256 = hashlib.sha256(midi_path.read_bytes()).hexdigest()
    with tempfile.TemporaryDirectory(prefix=".genre-preview-") as temp:
        prepared = Path(temp).resolve() / midi_path.name
        adjusted = prepare_drum_retriggers(midi_path, prepared)
        context = from_midi(prepared if adjusted else midi_path)
        cfg["generated_preview"] = {
            "package_hash": package.content_hash,
            "original_midi_sha256": original_sha256,
            "drum_releases_shortened": adjusted,
        }
        rendered = _run_native(context, cfg, output_dir)
    _print_audio_result(rendered, "native")
    return rendered / "stems" / "rough_mix.wav"


def _render_config(config: AudioConfig, soundfont: Path | str | None) -> dict[str, Any]:
    cfg = config.to_dict()
    asset = resolve_soundfont(config, explicit=soundfont)
    cfg['paths']['soundfont'] = str(asset) if asset is not None else None
    return cfg


def _run_native(ctx: AudioPackageContext | ImportedMidiContext, cfg: dict[str, Any], out_dir: Path) -> Path:
    from aimusic.audio.orchestrator import Orchestrator

    cfg['paths']['output_dir'] = str(out_dir)
    return Orchestrator(config=cfg, cache_dir=Path(cfg['paths']['cache_dir'])).run(ctx, output_dir=out_dir)


def _print_audio_result(audio_out: Path, backend: str) -> None:
    stems = audio_out / "stems"
    mix = stems / "rough_mix.wav"
    print(f"Audio render OK (backend={backend})")
    print(f"  output: {audio_out}")
    if mix.is_file():
        print(f"  rough_mix: {mix}")
    evidence = stems / "render.json"
    if backend == "native" and evidence.is_file():
        for renderer in json.loads(evidence.read_text(encoding="utf-8")).get("renderers", ()):
            if reason := renderer.get("fallback_reason"):
                print(f"  {renderer['role']}: {renderer['effective_backend']} fallback ({reason})")
