"""Explicit local-only FluidSynth scorer acceptance; never downloads/approves assets.

Executable: python -m tests.fluidsynth_scoring_evidence
See docs/audio-fluidsynth-scoring.md. Synthetic callers are contract tests only.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path
import platform
import sys
import tempfile
import time
from typing import Any
from unittest.mock import patch

import mido

from aimusic.audio.config import load_audio_config
from aimusic.audio.demo_sources import build_source
from aimusic.audio.from_midi import from_midi
from aimusic.audio.orchestrator import Orchestrator
from aimusic.audio.run_receipt import AudioRunReceipt
from aimusic.audio.scoring import _verify_targets as independent_targets
from aimusic.audio.scoring import graph
from aimusic.audio.scoring.fidelity_model import ScoringRequest, canonical_bytes
from aimusic.audio.scoring.notes import classify_note_domain
from aimusic.audio.scoring.native_inputs import admit_render, ref
from aimusic.audio.scoring.profile import FidelityProfile, load_fidelity_profile
from aimusic.audio.scoring.serialized import validate_score_report
from aimusic.audio.scoring.targets import MidiReference, OriginalReference, derive_targets
from tests.audio_native_support import load_native_manifest, verify_native_runtime

SCHEMA = 'aimusic.fluidsynth-scoring-evidence/1'
RUNS = (('cold', 'cache-a'), ('cold-repeat', 'cache-b'), ('warm', 'cache-a'))
LIMITATIONS = ['same_machine_only_no_cross_platform_pcm_claim', 'monophonic_bass_lead_direct_12_only',
               'native_windows_unmeasured', 'controlled_tuning_unmeasured',
               'clap_fad_mastering_aesthetics_production_quality_unmeasured']


def digest(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def scoring_config(soundfont: str | None, *, backend: str = 'fluidsynth') -> dict[str, Any]:
    config = load_audio_config('listening').to_dict()
    config['paths']['soundfont'] = soundfont
    config['render']['backend'] = backend
    config['render']['routing'] = {role: {'default': backend, 'microtonal': backend} for role in ('bass', 'lead')}
    config['groove'] = {'spec': {}}
    # Disable transformations: no wall-clock provenance exception in canonical targets.
    config['stages'] = {name: name in ('analysis', 'render', 'scoring') for name in config['stages']}
    config['scoring'] = load_fidelity_profile({
        'name': 'fidelity-v1', 'weights': {'rhythm': .5, 'notes': .5, 'tuning': 0}}, enabled=True).to_dict()
    validate_setup(config)
    return config


def validate_setup(config: dict[str, Any]) -> None:
    profile = load_fidelity_profile(config.get('scoring'), enabled=True)
    require(profile.name == 'fidelity-v1' and profile.max_polyphony == 1
            and dict(profile.weights) == {'rhythm': .5, 'notes': .5, 'tuning': 0}
            and dict(profile.floors) == {'rhythm_f': .85, 'notes_f1': .70, 'tuning_cents_p95': 15.0}
            and dict(profile.tolerances) == dict(FidelityProfile.defaults().tolerances),
            'incompatible bounded scorer profile')
    require(config['stages']['scoring'] is True and config['stages']['render'] is True
            and config['stages']['expressivization'] is False, 'incompatible scorer stages/profile')
    require(config['render']['allow_simple_fallback'] is False, 'fallback is incompatible with acceptance')


def write_reference(path: Path) -> None:
    """First bar of existing fixture-12: unchanged bass/lead notes and programs.

    Drop drums/comping rather than pretending polyphonic note support. Preserve
    channel setup and ticks. This is an imported reference, not Score provenance.
    """
    payload, _ = build_source('fixture-12', seed=11)
    midi = mido.MidiFile(file=io.BytesIO(payload))
    midi.tracks = [midi.tracks[index] for index in (0, 2, 4)]
    for track in midi.tracks:
        tick, last = 0, 0
        retained = []
        for msg in track:
            tick += msg.time
            if tick >= 1920 or msg.type == 'end_of_track':
                break
            retained.append(msg)
            last = tick
        track[:] = retained + [mido.MetaMessage('end_of_track', time=1920 - last)]
    midi.save(path)
    payload = path.read_bytes()
    midi_ref = MidiReference(ref('source.mid', payload, 'midi'), payload)
    targets = derive_targets(midi_ref, original=OriginalReference('imported_midi', midi_ref),
                             roles={1: 'bass', 2: 'lead'})
    require(len(targets.notes) == 10, 'fixture note inventory changed')
    for index, role in ((1, 'bass'), (2, 'lead')):
        domain = classify_note_domain(tuple(n for n in targets.notes if n.source_track_index == index), role)
        require(domain.state == 'supported' and domain.polyphony == 1, 'incompatible monophonic reference domain')


def metric_rows(report: Any) -> list[dict[str, Any]]:
    return [{'path': artifact.path, 'role': artifact.role, 'domain': artifact.domain,
             'metrics': {m.name: {'state': m.state, 'value': m.value, 'floor': m.floor,
                                  'required': m.required, 'reason': m.reason} for m in artifact.metrics}}
            for artifact in report.artifacts]


def verify_run(out: Path, source: Path, config: dict[str, Any], *, expected_backend: str,
               manifest: dict[str, Any] | None = None, runtime: dict[str, str] | None = None) -> dict[str, Any]:
    """Independent serialized verifier + native candidate provenance, never DSP."""
    validate_setup(config)
    reference_bytes = source.read_bytes()  # Caller-owned reference, never a report-selected path.
    paths = list(out.rglob('*'))
    require(not any(p.is_symlink() for p in paths), 'published artifact symlink is not admitted')
    inputs = {p.relative_to(out).as_posix(): p.read_bytes() for p in paths if p.is_file()}
    require(inputs.get('source.mid') == reference_bytes, 'published source.mid differs from supplied reference')
    target_bytes = inputs['score.targets.json']
    report_bytes = inputs['score.report.json']
    # Re-admit the complete native envelope against the independently supplied
    # renderer MIDI. Hash-only checks would miss envelope-resigned substitutions.
    render, admitted, roles = admit_render(inputs, reference_bytes)
    envelope = json.loads(inputs['stems/cache_manifest.json'])
    require({p.name for p in (out / 'stems').iterdir()} == set(envelope['outputs']) | {'cache_manifest.json'},
            'native render envelope inventory mismatch')
    require(roles == {1: 'bass', 2: 'lead'}, 'admitted source-track roles differ from bounded reference')
    original = independent_targets.MidiReference(ref('original/source.mid', reference_bytes, 'midi'), reference_bytes)
    renderer = independent_targets.MidiReference(ref('renderer/source.mid', reference_bytes, 'midi'), reference_bytes)
    targets = independent_targets.reconstruct_targets(
        renderer, original=independent_targets.OriginalReference('imported_midi', original), roles=roles)
    request = ScoringRequest(
        renderer.identity,
        tuple(ref(path, inputs[path], 'audio', 'mix' if index is None else roles[index])
              for path, index in sorted(admitted.items())),
        ref('render.json', inputs['render.json'], 'render_manifest'),
        load_fidelity_profile(config['scoring'], enabled=True), ('score.targets.json', 'score.report.json'))
    inputs[original.identity.path] = reference_bytes
    inputs[renderer.identity.path] = reference_bytes
    report = validate_score_report(report_bytes, target_bytes, request=request, inputs=inputs, expected_targets=targets)
    require(report.aggregate.state == 'passed', 'native scorer did not pass')
    require(report.profile.to_dict() == config['scoring'], 'report profile differs from requested profile')
    receipt_bytes = inputs['audio.run.json']
    receipt = AudioRunReceipt.from_bytes(receipt_bytes)
    receipt.verify_references(out)
    require(receipt.to_bytes() == receipt_bytes, 'noncanonical run receipt')
    require(dict(receipt.stages) == config['stages'], 'receipt stage configuration mismatch')
    require(receipt.statuses['scoring'] == 'passed' and receipt.statuses['render'] == 'passed', 'receipt stage failure')
    require(dict(receipt.scoring_config) == config['scoring'], 'receipt scoring profile mismatch')
    require(receipt.render is not None and
            (receipt.render.path, receipt.render.sha256, receipt.render.size) ==
            (request.render_manifest.path, request.render_manifest.sha256, request.render_manifest.size),
            'receipt render identity differs from independently admitted request')
    require([(item.path, item.sha256, item.size) for item in receipt.score_references] ==
            [(name, digest(inputs[name]), len(inputs[name])) for name in request.output_names],
            'receipt target/report identities differ from verified bytes')
    require(render['application_backend'] == {'requested_backend': 'native', 'effective_backend': 'native',
                                              'fallback_reason': None}, 'application backend mismatch')
    for row in render['renderers']:
        require(row['requested_backend'] == expected_backend == row['effective_backend']
                and row['fallback_reason'] is None and row['required_tuning'] == 'direct_12', 'renderer mismatch')
        if manifest is not None:
            require(row['soundfont_sha256'] == manifest['soundfont_sha256'], 'asset digest mismatch')
            require(dict(row['backend']['native_versions']) == runtime, 'native runtime mismatch')
    index = json.loads(inputs['stems/role_index.json'])
    require([(row['role'], row['note_count']) for row in index['stems']] == [('bass', 2), ('lead', 8)],
            'role/source inventory mismatch')
    require({path: row['source_track_index'] for path, row in report.graph['analyses'].items()} == admitted,
            'candidate/source-track binding mismatch')
    if report.request is None:
        raise ValueError('missing complete scoring request')
    candidates = {ref.path: ref.sha256 for ref in report.request.candidates}
    require(set(candidates) == set(admitted), 'candidate inventory mismatch')
    for path, sha in candidates.items():
        require(digest(inputs[path]) == sha, 'candidate digest mismatch')
    return {'artifact_sha256': {name: digest(inputs[name]) for name in
                                ('score.targets.json', 'score.report.json', 'audio.run.json')},
            'candidate_sha256': candidates, 'metrics': metric_rows(report),
            'scorer': report.to_dict()['scorer'], 'scoring_runtime': report.to_dict()['runtime'],
            'cache_hits': dict(receipt.cache_hits), 'cache_misses': dict(receipt.cache_misses)}


def run_series(root: Path, config: dict[str, Any], *, expected_backend: str = 'fluidsynth',
               manifest: dict[str, Any] | None = None, runtime: dict[str, str] | None = None) -> dict[str, Any]:
    summary: dict[str, Any] = {'schema': SCHEMA, 'status': 'failed', 'limitations': LIMITATIONS,
                               'runs': {}, 'comparisons': {}, 'profile': config['scoring'],
                               'runtime': {'python': sys.version, 'executable': sys.executable,
                                           'platform': platform.platform(), 'machine': platform.machine(),
                                           'native': runtime}, 'asset': manifest,
                               'execution_kind': 'native' if expected_backend == 'fluidsynth' else 'synthetic_contract_only'}
    source = root / 'source.mid'
    original_produce = graph.produce_report
    try:
        validate_setup(config)
        write_reference(source)
        summary['source_sha256'] = digest(source.read_bytes())
        (root / 'config.json').write_bytes(canonical_bytes(config))
        for name, cache in RUNS:
            out = root / name
            runner = Orchestrator(config, root / cache)
            start = time.perf_counter()
            # Observer only: retain independently verified private diagnostics even
            # when the unchanged orchestrator gate subsequently rejects admission.
            def observe(request: Any, targets: Any, candidates: Any, **kwargs: Any) -> Any:
                report = original_produce(request, targets, candidates, **kwargs)
                validate_score_report(report.canonical_bytes(), targets.canonical_bytes(),
                                      request=request, inputs=kwargs['inputs'])
                diagnostics = root / 'diagnostics' / name
                diagnostics.mkdir(parents=True)
                (diagnostics / 'score.targets.json').write_bytes(targets.canonical_bytes())
                (diagnostics / 'score.report.json').write_bytes(report.canonical_bytes())
                summary['runs'][name] = {'diagnostic_state': report.aggregate.state, 'metrics': metric_rows(report),
                                          'target_sha256': targets.sha256, 'report_sha256': report.sha256,
                                          'candidate_sha256': {ref.path: ref.sha256 for ref in request.candidates}}
                return report
            try:
                with patch.object(graph, 'produce_report', observe):
                    runner.run(from_midi(source), output_dir=out)
            finally:
                summary['runs'].setdefault(name, {}).update(
                    elapsed_sec=time.perf_counter() - start, cache_hits=dict(runner.cache_hits),
                    cache_misses=dict(runner.cache_misses))
            row = verify_run(out, source, config, expected_backend=expected_backend, manifest=manifest, runtime=runtime)
            row['elapsed_sec'] = time.perf_counter() - start
            require(row['cache_hits'] == runner.cache_hits and row['cache_misses'] == runner.cache_misses,
                    'receipt differs from invocation cache counters')
            for stage in ('render', 'scoring'):
                require(row['cache_hits'].get(stage, 0) == int(name == 'warm')
                        and row['cache_misses'].get(stage, 0) == int(name != 'warm'), f'{name} {stage} cache decision')
            summary['runs'][name] = row
        for filename, key in [('score.targets.json', 'targets_bytes_equal'), ('score.report.json', 'report_bytes_equal')]:
            values = [(root / name / filename).read_bytes() for name, _ in RUNS]
            require(values[0] == values[1] == values[2], f'cold/repeat/warm {filename} bytes differ')
            summary['comparisons'][key] = True
        candidates = [summary['runs'][name]['candidate_sha256'] for name, _ in RUNS]
        require(candidates[0] == candidates[1] == candidates[2], 'same-machine candidate bytes differ')
        summary['comparisons']['candidate_bytes_equal'] = True
        receipts = [(root / name / 'audio.run.json').read_bytes() for name, _ in RUNS]
        require(receipts[0] == receipts[1], 'independent cold receipts differ')
        summary['comparisons']['cold_receipt_bytes_equal'] = True
        normalized = [json.loads(value) for value in receipts]
        for row in normalized:
            row.pop('cache_hits')
            row.pop('cache_misses')
        require(normalized[0] == normalized[1] == normalized[2], 'warm receipt changed beyond cache decisions')
        summary['comparisons']['warm_receipt_semantics_equal'] = True
        require(digest(source.read_bytes()) == summary['source_sha256'], 'source modified')
        summary['status'] = 'passed'
    except Exception as exc:
        summary['failure'] = {'type': type(exc).__name__, 'message': str(exc)[:4096]}
        raise
    finally:
        (root / 'summary.json').write_bytes(canonical_bytes(summary))
    return summary


def run_native() -> Path:
    require(os.environ.get('AIMUSIC_RUN_FLUIDSYNTH_SCORING') == '1', 'set AIMUSIC_RUN_FLUIDSYNTH_SCORING=1 explicitly')
    require(not sys.flags.optimize, 'optimized Python cannot execute assertion-based native prerequisites')
    require(sys.version_info >= (3, 11) and os.name == 'posix', 'requires Python >=3.11 on POSIX; native Windows unmeasured')
    manifest = load_native_manifest()
    runtime = verify_native_runtime(manifest)
    config = scoring_config(manifest['soundfont_path'])
    parent = Path(os.environ.get('AIMUSIC_FLUIDSYNTH_ARTIFACTS', ''))
    checkout = Path(__file__).resolve().parents[1]
    require(parent.is_absolute(), 'AIMUSIC_FLUIDSYNTH_ARTIFACTS must be an existing absolute external directory')
    # Resolve caller aliases once, then use only this canonical path for creation
    # and publication. In particular, macOS /var is an alias for /private/var.
    parent = parent.resolve(strict=True)
    require(parent.is_dir() and not parent.is_relative_to(checkout),
            'AIMUSIC_FLUIDSYNTH_ARTIFACTS must be an existing absolute external directory')
    root = Path(tempfile.mkdtemp(prefix='fluidsynth-scoring-', dir=parent))
    print(f'Scorer evidence (local only): {root}', flush=True)
    manifest_path = Path(os.environ['AIMUSIC_FLUIDSYNTH_MANIFEST'])
    (root / 'asset.json').write_bytes(canonical_bytes(manifest))
    (root / 'manifest.sha256').write_text(digest(manifest_path.read_bytes()) + '\n')
    run_series(root, config, manifest=manifest, runtime=runtime)
    return root


if __name__ == '__main__':
    try:
        run_native()
    except Exception as error:
        print(f'FluidSynth scoring acceptance failed: {error}', file=sys.stderr)
        raise SystemExit(1) from error
