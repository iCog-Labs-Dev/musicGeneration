"""Allowlisted capture of admitted native provenance; no DSP imports at import time.

Raw run/cache manifests and the package's timestamped, path-bearing manifest stay
private. Their digests are retained, not rewritten and presented as original bytes.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from importlib import metadata
import platform
from pathlib import Path
import re
import subprocess
from typing import TYPE_CHECKING, Any, Literal

from aimusic.audio.review_bundle import FileRef, canonical_bytes, load_json
from aimusic.audio.showcase_archive import _wav
from aimusic.audio.showcase_model import (
    DEPENDENCIES, MATRIX_REVISION, InvocationRecord, OutputRecord, RenderRecord, ShowcaseFile,
    SOURCE_CONDITIONS, SourceRecord, _public_json,
)

if TYPE_CHECKING:
    from aimusic.audio.showcase_matrix import NativeRun, ShowcaseInputs


_SOURCE_KEYS = {'input_kind', 'midi_sha256', 'source_hash', 'package_hash', 'structure_sha256', 'tuning_sha256'}
# Exact generated labels only; see docs/audio-capability-showcase.md. A name is
# free-form MIDI text too, not permission to export a path or a person's details.
_PUBLIC_MIDI_NAMES = frozenset({
    'Conductor', 'default', '12-EDO Export', '19-EDO Export',
    'fixture-12', 'reference-19', 'multitrack-19',
    'reference', 'drums', 'bass', 'comping', 'lead',
})


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _file(path: str, data: bytes) -> ShowcaseFile:
    return ShowcaseFile(path, _sha(data), len(data))


def runtime_identity() -> dict[str, Any]:
    """Versions only, from named distributions; never pip freeze, env, or sys.path."""
    versions = {}
    for name in DEPENDENCIES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = 'not-installed'
    result = {'python': platform.python_version(), 'platform': platform.platform(),
              'dependencies': versions}
    _public_json(result)
    return result


def capture_code_revision() -> str:
    """Record Git HEAD when available, plus actual installed audio source identity.

    The source digest also identifies uncommitted implementations and wheel installs;
    no author, remote URL, environment, checkout path, or wall-clock data is exposed.
    """
    audio = Path(__file__).resolve().parent
    code = {p.relative_to(audio).as_posix(): _sha(p.read_bytes())
            for p in sorted(audio.rglob('*.py'))}
    content = 'audio-sha256:' + _sha(canonical_bytes(code))
    checkout = audio.parent.parent
    if (checkout / '.git').exists():
        result = subprocess.run(['git', 'rev-parse', '--verify', 'HEAD'], cwd=checkout,
                                capture_output=True, text=True, check=False, timeout=10)
        head = result.stdout.strip()
        if result.returncode == 0 and re.fullmatch('[0-9a-f]{40}', head):
            return f'git:{head}+{content}'
    return content


def logical_invocation(inputs: ShowcaseInputs) -> InvocationRecord:
    """Output/work variables bind to the recipe, avoiding a circular ZIP digest.

    PACKAGE binds to the RenderPackage content hash. Asset variables bind to exact
    file bytes. WORK_ROOT/ARCHIVE bind to the canonical matrix/input/asset recipe;
    they mean fresh operator-chosen destinations, not existing file identities.
    """
    from aimusic.audio.from_score import from_score

    inputs.verify()
    package = from_score(inputs.package_root).verified_identity['package_hash']
    recipe = _sha(canonical_bytes({'matrix_revision': MATRIX_REVISION,
                                  'package_sha256': package, 'asset': inputs.asset}))
    return InvocationRecord('aimusic.audio.showcase', (
        'generate', '--package', '$PACKAGE', '--soundfont', '$SOUNDFONT',
        '--soundfont-license', '$SOUNDFONT_LICENSE', '--asset-name', inputs.asset.name,
        '--asset-approval-reference', inputs.asset.approval_reference,
        '--work-root', '$WORK_ROOT', '--out', '$ARCHIVE',
    ), {'PACKAGE': package, 'SOUNDFONT': inputs.asset.soundfont_sha256,
        'SOUNDFONT_LICENSE': inputs.asset.license_sha256, 'WORK_ROOT': recipe, 'ARCHIVE': recipe})


@dataclass(frozen=True)
class NativeProvenance:
    source: SourceRecord
    render: RenderRecord
    files: tuple[tuple[str, bytes], ...]


def _smf_framing(data: bytes) -> None:
    """Account for every byte before a permissive MIDI reader sees the input."""
    if len(data) < 14 or data[:8] != b'MThd\x00\x00\x00\x06':
        raise ValueError('SMF requires an exact six-byte header')
    format_id = int.from_bytes(data[8:10], 'big')
    count = int.from_bytes(data[10:12], 'big')
    if format_id not in (0, 1) or count == 0 or (format_id == 0 and count != 1):
        raise ValueError('invalid SMF format or declared track count')
    offset = 14
    for _ in range(count):
        if offset + 8 > len(data) or data[offset:offset + 4] != b'MTrk':
            raise ValueError('missing SMF track chunk')
        size = int.from_bytes(data[offset + 4:offset + 8], 'big')
        offset += 8 + size
        if size < 4 or offset > len(data):
            raise ValueError('invalid SMF track length')
    if offset != len(data):
        raise ValueError('undeclared or trailing SMF bytes')


def _public_midi(data: bytes) -> None:
    """Reject unneeded free-form metadata rather than exporting possible secrets."""
    import io
    import mido

    allowed = {'track_name', 'instrument_name', 'set_tempo', 'time_signature',
               'key_signature', 'end_of_track', 'channel_prefix', 'midi_port', 'smpte_offset'}
    _smf_framing(data)
    try:
        midi = mido.MidiFile(file=io.BytesIO(data))
    except (EOFError, OSError, ValueError, IndexError, KeyError) as exc:
        raise ValueError('invalid SMF event encoding') from exc
    for track in midi.tracks:
        for message in track:
            if message.type == 'sysex' or (message.is_meta and message.type not in allowed):
                raise ValueError('free-form MIDI metadata excluded from public showcase')
            if message.type in ('track_name', 'instrument_name') and message.name not in _PUBLIC_MIDI_NAMES:
                raise ValueError('free-form MIDI name metadata excluded from public showcase')
            _public_json(message.dict())
    # Fixed-length meta decoders may consume but ignore excess payload bytes.
    # Compare, never sanitize: exported bytes must represent exactly these events.
    encoded = io.BytesIO()
    midi.save(file=encoded)
    if encoded.getvalue() != data:
        raise ValueError('SMF encoding must round-trip without ignored or rewritten bytes')


def capture_native(inputs: ShowcaseInputs, run: NativeRun, *, code_revision: str) -> NativeProvenance:
    """Re-admit pinned inputs, then select named media and project provenance only."""
    from aimusic.audio.showcase_evidence import adapt_evidence
    from aimusic.audio.showcase_matrix import NativeRun, ShowcaseInputs, select_fluidsynth_outputs

    if type(inputs) is not ShowcaseInputs or type(run) is not NativeRun:
        raise ValueError('prepared showcase inputs and admitted native run required')
    inputs.verify()
    if capture_code_revision() != code_revision:
        raise ValueError('code revision changed or does not identify this implementation')
    evidence = adapt_evidence(inputs.work_root, run.request,
                              report_path=f'evidence/{run.condition}/admission.json')
    if evidence.candidate != run.candidate:
        raise ValueError('admitted native provenance changed before capture')
    candidate = evidence.candidate
    document = candidate.render.to_dict()
    config = document['effective_config']
    runtime = document['runtime']
    if set(runtime) != {'python', 'platform', 'dependencies'} or not set(runtime['dependencies']) <= set(DEPENDENCIES):
        raise ValueError('unknown runtime provenance fields')
    identity = dict(candidate.source.identity)
    if not set(identity) <= _SOURCE_KEYS:
        raise ValueError('unknown source provenance fields')
    manifest = load_json(candidate.render.manifest.read_verified(inputs.work_root))
    code = manifest['code']
    if not isinstance(code, dict) or not code:
        raise ValueError('missing native code identity')
    for name, digest in code.items():
        # A code filename is not an archive member (e.g. cache.py is legitimate).
        FileRef(name, digest, 0)
        if not name.endswith('.py'):
            raise ValueError('non-code native identity')
    code = [{'module': name, 'sha256': digest} for name, digest in sorted(code.items())]
    _public_json((config, runtime, code, document['renderers']))
    transformation = {'groove-on': 'groove', 'light-cleanup': 'light_cleanup',
                      'flattened-12-control': 'flattened_control'}.get(run.condition, 'none')
    config['transformation'] = transformation
    if config['stages']['expressivization']:
        current = runtime_identity()['dependencies']
        runtime['dependencies'].update({name: current[name] for name in DEPENDENCIES
                                        if name not in runtime['dependencies']})
    source_id = SOURCE_CONDITIONS[run.condition]
    source_kind: Literal['fixture', 'render_package', 'imported_midi'] = (
        'render_package' if run.condition == 'package-12' else
        'imported_midi' if run.condition == 'imported-12' else 'fixture')
    payloads = {evidence.report.path: evidence.payload}
    midi = next(ref for ref in candidate.source.files if ref.path.endswith('.mid'))
    midi_data = midi.read_verified(inputs.work_root)
    _public_midi(midi_data)
    midi_ref = _file(f'sources/{source_id}/source.mid', midi_data)
    payloads[midi_ref.path] = midi_data
    source_files = [midi_ref]
    if source_kind == 'render_package':
        identity['package_sha256'] = identity['package_hash']
        # Exact input inventory, including private manifest bytes, without copying
        # its run ID, wall clock, output_dir, arbitrary config or diagnostics.
        identity['package_members'] = {
            Path(ref.path).name: {'sha256': ref.sha256, 'size': ref.size}
            for ref in candidate.source.files}
    if run.source_evidence:
        for ref in run.source_evidence:
            data = ref.read_verified(inputs.work_root)
            if ref.path.endswith('/expected.json'):
                intent = load_json(data)
                _public_json(intent)
                from aimusic.audio.demo_sources import build_source
                name = 'reference-19' if run.request.flattened else source_id
                expected_midi, expected_intent = build_source(name)
                if data != canonical_bytes(expected_intent) + b'\n':
                    raise ValueError('source scale-degree intent differs from fixed revision')
                if not run.request.flattened and midi_data != expected_midi:
                    raise ValueError('source MIDI differs from fixed composition')
                identity.update(source_schema=intent['schema'], composition_id=intent['composition_id'],
                                edo=intent['edo'])
                public = _file(f'sources/{source_id}/expected.json', data)
                payloads[public.path] = data
                source_files.append(public)
                identity['intent_sha256'] = public.sha256
    if run.request.original_midi is not None:
        identity['original_midi_sha256'] = run.request.original_midi.sha256
    source = SourceRecord(source_id, source_kind, tuple(source_files), identity)

    reports = {Path(ref.path).relative_to(run.request.output).as_posix(): ref
               for ref in candidate.render.reports if ref.path.startswith(run.request.output + '/')}
    selected: list[tuple[str, FileRef, str | None]] = [
        ('rough_mix', reports['stems/rough_mix.wav'], None)]
    if run.condition == 'fluidsynth-12':
        selected = [(row.kind, row.file, row.role) for row in select_fluidsynth_outputs(inputs, run)]
    if config['stages']['expressivization']:
        stem = 'score' if source_kind == 'render_package' else 'source'
        selected.extend((('expressive_midi', reports[f'{stem}.expressive.mid'], None),
                         ('groove_diff', reports[f'{stem}.expressive.mid.diff.json'], None)))
    if run.request.intent is not None:
        selected.append(('tuning_report', reports['tuning-check.json'], None))
    outputs = []
    for kind, ref, role in selected:
        data = ref.read_verified(inputs.work_root)
        name = Path(ref.path).name
        public = _file(f'media/{run.condition}/{name}', data)
        if name.endswith('.json'):
            _public_json(load_json(data))
        elif name.endswith('.mid'):
            _public_midi(data)
        rate, frames = _wav(data) if name.endswith('.wav') else (None, None)
        outputs.append(OutputRecord.from_dict({'kind': kind, 'file': public.to_dict(),
                                               'role': role, 'sample_rate': rate, 'frames': frames}))
        payloads[public.path] = data
    renderers = document['renderers']
    backend = {'application': 'native', 'renderer': run.request.expected_backend,
               'fallback': False, 'code_revision': code_revision, 'code': code,
               'renderers': renderers}
    route = 'channel_pitch' if source_id in ('reference-19', 'multitrack-19') else 'direct_12'
    if any(row['required_tuning'] != ('direct_12' if row['role'] == 'drums' else route)
           for row in renderers):
        raise ValueError('showcase requires one supported tuning route')
    render = RenderRecord.from_dict({
        'id': run.condition, 'source_id': source_id, 'classification': evidence.classification,
        'invocation': logical_invocation(inputs).to_dict(), 'config': config, 'runtime': runtime,
        'backend': backend, 'tuning_route': route,
        'outputs': [row.to_dict() for row in outputs],
        'evidence': [row.to_dict() for row in evidence.records],
    })
    inputs.verify()
    return NativeProvenance(source, render, tuple(sorted(payloads.items())))


__all__ = ['NativeProvenance', 'capture_code_revision', 'capture_native',
           'logical_invocation', 'runtime_identity']
