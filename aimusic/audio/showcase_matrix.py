"""Fixed native capability matrix over explicit, snapshotted local inputs."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import hashlib
import io
from pathlib import Path
import stat
from typing import Any, Literal

import mido

from aimusic.audio.config import load_audio_config
from aimusic.audio.demo_sources import build_source, write_source
from aimusic.audio.from_midi import ImportedMidiContext, from_midi
from aimusic.audio.from_score import AudioPackageContext, from_score
from aimusic.audio.inputs import InputPlan, InputSnapshot, MAX_SOUNDFONT_BYTES, plan_inputs
from aimusic.audio.midi_events import MidiEvents
from aimusic.audio.orchestrator import Orchestrator
from aimusic.audio.render.registry import file_digest, resolve_renderer
from aimusic.audio.review_admission import CandidateEvidence, CandidateRequest, read_candidate
from aimusic.audio.review_bundle import FileRef, canonical_bytes, load_json
from aimusic.audio.showcase_evidence import Classification, classify_candidate
from aimusic.audio.showcase_model import AssetRecord


ROLES = ('drums', 'bass', 'comping', 'lead')
GROOVE_SPEC = {'swing': {'ratio': .6, 'subdivision': 8, 'applies_to': ['lead']}}


def _existing(path: Path, *, directory: bool) -> Path:
    path = Path(path).absolute()
    info = path.lstat()
    expected = stat.S_ISDIR(info.st_mode) if directory else stat.S_ISREG(info.st_mode)
    if not expected or stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400:
        raise ValueError(f'explicit input is not a regular {"directory" if directory else "file"}: {path}')
    return path.resolve(strict=True)


def _fresh(path: Path) -> Path:
    path = Path(path).absolute()
    parent = path.parent.resolve(strict=True)
    if not parent.is_dir():
        raise ValueError(f'destination parent is not a directory: {parent}')
    aliases = {entry.name.casefold() for entry in parent.iterdir()}
    if path.name.casefold() in aliases:
        raise FileExistsError(f'destination or casefold alias exists: {path}')
    return parent / path.name


def _inside(path: Path, root: Path) -> bool:
    try:
        path.resolve(strict=False).relative_to(root.resolve(strict=False))
        return True
    except ValueError:
        return False


@dataclass(frozen=True)
class ShowcaseInputs:
    work_root: Path
    archive: Path
    package_root: Path
    soundfont: Path
    soundfont_license: Path
    package_snapshot: InputSnapshot
    soundfont_snapshot: InputSnapshot
    license_snapshot: InputSnapshot
    asset: AssetRecord

    def verify(self) -> None:
        self.package_snapshot.verify()
        self.soundfont_snapshot.verify()
        self.license_snapshot.verify()
        if self.archive.exists():
            raise ValueError('showcase archive destination changed or was created early')


@dataclass(frozen=True)
class NativeRun:
    condition: str
    candidate: CandidateEvidence
    output: Path
    request: CandidateRequest
    source_evidence: tuple[FileRef, ...] = ()

    def __post_init__(self) -> None:
        classify_candidate(self.candidate, flattened=self.request.flattened)
        if (self.condition == 'flattened-12-control') != self.request.flattened:
            raise ValueError('condition/negative control mismatch')
        if self.condition == 'reference-19':
            metric = next(m for m in self.candidate.render.metrics if m.name == 'controlled_tuning')
            if metric.state != 'passed':
                raise ValueError('reference-19 requires measured controlled tuning')

    @property
    def classification(self) -> Classification:
        return classify_candidate(self.candidate, flattened=self.request.flattened)


@dataclass(frozen=True)
class SelectedOutput:
    kind: Literal['rough_mix', 'role_stem', 'isolated_midi', 'click']
    file: FileRef
    role: str | None = None


def prepare_inputs(work_root: Path, *, archive: Path, package: Path,
                   soundfont: Path, soundfont_license: Path, asset_name: str,
                   approval_reference: str,
                   expected: tuple[InputPlan, InputPlan, InputPlan] | None = None) -> ShowcaseInputs:
    """Validate and snapshot exact inputs into a fresh private work root.

    Residue after failure is diagnostic only. The public archive is never created
    by this phase and the returned snapshots must be reverified before publication.
    """
    package = _existing(package, directory=True)
    soundfont = _existing(soundfont, directory=False)
    soundfont_license = _existing(soundfont_license, directory=False)
    if len({package.resolve(), soundfont.resolve(), soundfont_license.resolve()}) != 3:
        raise ValueError('package, SoundFont, and license inputs must not alias')
    archive = _fresh(archive)
    work_root = _fresh(work_root)
    for destination in (archive, work_root):
        if any(_inside(destination, source) for source in (package, soundfont, soundfont_license)):
            raise ValueError('destination aliases or lies inside an explicit input')
    if _inside(archive, work_root):
        raise ValueError('private work and public archive destinations alias')

    plans = expected if expected is not None else (
        plan_inputs(package, package=True), plan_inputs(soundfont, limit=MAX_SOUNDFONT_BYTES),
        plan_inputs(soundfont_license))
    work_root.mkdir(mode=0o700)
    inputs = work_root / 'inputs'
    inputs.mkdir()
    package_snapshot = InputSnapshot.capture(package, inputs / 'package', package=True, expected=plans[0])
    soundfont_snapshot = InputSnapshot.capture(soundfont, inputs / 'soundfont', expected=plans[1])
    license_snapshot = InputSnapshot.capture(soundfont_license, inputs / 'license', expected=plans[2])
    context = from_score(inputs / 'package')
    if context.structure.edo != 12:
        raise ValueError('showcase requires a 12-EDO RenderPackage')
    asset_file, license_record = soundfont_snapshot.files[0], license_snapshot.files[0]
    if asset_file.sha256 is None or license_record.sha256 is None:
        raise ValueError('SoundFont and license snapshots are required')
    asset = AssetRecord(asset_name, approval_reference, asset_file.sha256,
                        asset_file.size, license_record.sha256)
    prepared = ShowcaseInputs(
        work_root, archive, inputs / 'package',
        inputs / 'soundfont' / soundfont.name,
        inputs / 'license' / soundfont_license.name,
        package_snapshot, soundfont_snapshot, license_snapshot, asset,
    )
    prepared.verify()
    return prepared


def native_config(backend: str, inputs: ShowcaseInputs) -> dict[str, Any]:
    """Return one detached fixed configuration with uniform role routing."""
    if backend not in ('simple', 'fluidsynth'):
        raise ValueError('fixed showcase backend must be simple or fluidsynth')
    config = deepcopy(load_audio_config('preview' if backend == 'simple' else 'listening').to_dict())
    config['render']['backend'] = backend
    config['render']['allow_simple_fallback'] = False
    config['render']['allow_environment_soundfont'] = False
    config['render']['routing'] = {
        role: {'default': backend, 'microtonal': backend} for role in ROLES
    }
    config['paths']['soundfont'] = None if backend == 'simple' else str(inputs.soundfont)
    config['stages']['expressivization'] = False
    return config


def _run_context(inputs: ShowcaseInputs, *, condition: str,
                 context: AudioPackageContext | ImportedMidiContext,
                 backend: str, config: dict[str, Any], tuning: str = 'direct_12',
                 intent: FileRef | None = None, original_midi: FileRef | None = None,
                 flattened: bool = False, source_evidence: tuple[FileRef, ...] = ()) -> NativeRun:
    if isinstance(context, AudioPackageContext):
        source = context.package.root
        midi = context.package.midi_path
        source_kind: Literal['imported_midi', 'render_package'] = 'render_package'
    else:
        source = context.midi_path
        midi = context.midi_path
        source_kind = 'imported_midi'
    relative_source = source.relative_to(inputs.work_root).as_posix()
    output_name = f'renders/{condition}'
    output = inputs.work_root / output_name
    selected = resolve_renderer('lead', config=config, tuning=tuning,
                                soundfont=None if backend == 'simple' else inputs.soundfont)
    try:
        for reference in source_evidence:
            reference.read_verified(inputs.work_root)
        scratch_parent = inputs.work_root / 'scratch'
        scratch_parent.mkdir(exist_ok=True)
        Orchestrator(config, inputs.work_root / 'cache' / condition).run(
            context, output_dir=output, scratch_parent=scratch_parent)
        identity = {'midi_sha256': file_digest(midi), **context.verified_identity}
        if isinstance(context, AudioPackageContext):
            identity.update(structure_sha256=file_digest(context.package.structure_path),
                            tuning_sha256=file_digest(context.package.tuning_path))
        request = CandidateRequest(
            output_name, relative_source, source_kind, identity,
            file_digest(output / 'render.json'), backend, selected.soundfont_sha256,
            cache_manifest_sha256=file_digest(output / 'stems/cache_manifest.json'),
            intent=intent, original_midi=original_midi, flattened=flattened,
        )
        candidate = read_candidate(inputs.work_root, request)
        classify_candidate(candidate, flattened=flattened)
        if intent is not None:
            metric = next(m for m in candidate.render.metrics if m.name == 'controlled_tuning')
            with (output / 'tuning-check.json').open('xb') as stream:
                stream.write(canonical_bytes(metric.observations))
            # Bind the retained report to a second full read, not just its success flag.
            candidate = read_candidate(inputs.work_root, request)
        for reference in source_evidence:
            reference.read_verified(inputs.work_root)
    except (OSError, ValueError, RuntimeError) as exc:
        raise ValueError(f'showcase condition {condition} failed: {exc}') from exc
    selected.verify_asset()
    inputs.verify()
    return NativeRun(condition, candidate, output, request, source_evidence)


def generate_base_conditions(inputs: ShowcaseInputs) -> dict[str, NativeRun]:
    """Generate and objectively admit the fixed simple/FluidSynth fixture pair."""
    if type(inputs) is not ShowcaseInputs:
        raise ValueError('prepared showcase inputs required')
    inputs.verify()
    sources = inputs.work_root / 'sources'
    sources.mkdir()
    source = write_source('fixture-12', sources / 'fixture-12')
    source_evidence = _fixture_intent(inputs, source)
    result = {}
    for condition, backend in (('simple-12', 'simple'),
                               ('fluidsynth-12', 'fluidsynth')):
        result[condition] = _run_context(
            inputs, condition=condition, context=from_midi(source), backend=backend,
            config=native_config(backend, inputs), source_evidence=source_evidence,
        )
    inputs.verify()
    return result


def generate_parity_conditions(inputs: ShowcaseInputs) -> dict[str, NativeRun]:
    """Admit package/import views of the exact snapshotted package score MIDI."""
    if type(inputs) is not ShowcaseInputs:
        raise ValueError('prepared showcase inputs required')
    inputs.verify()
    package = from_score(inputs.package_root)
    contexts: tuple[tuple[str, AudioPackageContext | ImportedMidiContext], ...] = (
        ('package-12', package),
        ('imported-12', from_midi(package.package.midi_path)),
    )
    result = {}
    for condition, context in contexts:
        config = native_config('fluidsynth', inputs)
        config['stages']['expressivization'] = False
        result[condition] = _run_context(
            inputs, condition=condition, context=context, backend='fluidsynth',
            config=config,
        )
    inputs.verify()
    return result


def generate_groove_conditions(inputs: ShowcaseInputs) -> dict[str, NativeRun]:
    """Generate the fixed off, expressive, and light-cleanup timing conditions."""
    if type(inputs) is not ShowcaseInputs:
        raise ValueError('prepared showcase inputs required')
    inputs.verify()
    sources = inputs.work_root / 'sources'
    sources.mkdir(exist_ok=True)
    fixture = sources / 'fixture-12' / 'source.mid'
    if not fixture.exists():
        fixture = write_source('fixture-12', sources / 'fixture-12')
    source_evidence = _fixture_intent(inputs, fixture)
    context = from_midi(fixture)
    settings = (
        ('groove-off', False, False),
        ('groove-on', True, False),
        ('light-cleanup', True, True),
    )
    result = {}
    for condition, enabled, light_cleanup in settings:
        config = native_config('fluidsynth', inputs)
        config['stages']['expressivization'] = enabled
        config['groove'] = {'spec': deepcopy(GROOVE_SPEC),
                            'light_cleanup': light_cleanup}
        result[condition] = _run_context(
            inputs, condition=condition, context=context, backend='fluidsynth',
            config=config, source_evidence=source_evidence,
        )
    inputs.verify()
    return result


def _validate_controlled_source(payload: bytes, intent: dict[str, Any], name: str) -> None:
    """Independently enforce musical floors before any controlled render starts."""
    midi = mido.MidiFile(file=io.BytesIO(payload))
    timing = []
    for index, track in enumerate(midi.tracks):
        tick = 0
        for message in track:
            tick += message.time
            if message.type in ('set_tempo', 'time_signature'):
                timing.append((index, tick, message))
    expected_timing = [
        (0, 0, mido.MetaMessage('set_tempo', tempo=500000)),
        (0, 0, mido.MetaMessage('time_signature', numerator=4, denominator=4)),
    ]
    if (midi.type != 1 or midi.ticks_per_beat != 480
            or [(i, t, m.copy(time=0)) for i, t, m in timing] != expected_timing):
        raise ValueError('controlled source timing requires fixed 4/4, 480 PPQN, 120 BPM')
    end = sum(message.time for message in midi.tracks[0])
    if end < 8 * 4 * 480:
        raise ValueError('controlled source requires at least 8 bars')
    count = sum(message.type == 'note_on' and message.velocity > 0
                for track in midi.tracks[1:] for message in track)
    if count < 16:
        raise ValueError('controlled source requires at least 16 positive-velocity notes')
    events = MidiEvents.from_mido(midi)
    if any(note.end > end for note in events.notes):
        raise ValueError('controlled source notes exceed conductor timing')
    _, shared = build_source('fixture-12')
    neutral = ('logical_note_id', 'role', 'voice', 'start_tick', 'end_tick',
               'scale_degree', 'velocity', 'drum_key')
    expected_notes = [row for row in shared['notes']
                      if name != 'reference-19' or row['role'] == 'lead']
    notes = intent.get('notes', [])
    edo = 12 if name == 'fixture-12' else 19
    scale = [0, 2, 4, 5, 7, 9, 11] if edo == 12 else [0, 3, 6, 8, 11, 14, 17]
    if (intent.get('schema') != 'aimusic.listening-sources/3'
            or intent.get('source') != name or intent.get('edo') != edo
            or intent.get('composition_id') != shared['composition_id']
            or intent.get('composition') != shared['composition']
            or intent.get('temperament_mapping') != {
                'edo': edo, 'scale_steps': scale, 'tonic_step_from_a4': -scale[5]}
            or [{key: row.get(key) for key in neutral} for row in notes]
            != [{key: row[key] for key in neutral} for row in expected_notes]):
        raise ValueError('controlled source schema, composition identity or scale-degree intent differs')
    if name == 'reference-19':
        windows = intent['windows']
        if intent['sample_rate'] != 48000 or len(windows) != len(events.notes):
            raise ValueError('controlled source windows must cover every note')
        for window, note in zip(windows, events.notes):
            start, stop = window['start_sample'], window['stop_sample']
            if (type(start) is not int or type(stop) is not int
                    or not note.start * 50 < start < stop < note.end * 50):
                raise ValueError('controlled source window must lie inside its note')


def _fixture_intent(inputs: ShowcaseInputs, source: Path) -> tuple[FileRef, ...]:
    _, intent = build_source('fixture-12')
    data = canonical_bytes(intent) + b'\n'
    ref = FileRef('sources/fixture-12/expected.json', hashlib.sha256(data).hexdigest(), len(data))
    ref.read_verified(inputs.work_root)
    _validate_controlled_source(source.read_bytes(), intent, 'fixture-12')
    return (ref,)


def _tuning_source(inputs: ShowcaseInputs, name: str) -> tuple[Path, tuple[FileRef, ...]]:
    """Pin fixed fixture bytes to the versioned generator, not a mutable sidecar."""
    expected_midi, expected_intent = build_source(name)
    directory = inputs.work_root / 'sources' / name
    midi = write_source(name, directory)
    references = tuple(
        FileRef(f'sources/{name}/{filename}', hashlib.sha256(data).hexdigest(), len(data))
        for filename, data in (('source.mid', expected_midi),
                               ('expected.json', canonical_bytes(expected_intent) + b'\n'))
    )
    for reference in references:
        reference.read_verified(inputs.work_root)
    _validate_controlled_source(references[0].read_verified(inputs.work_root), expected_intent, name)
    return midi, references


def generate_tuning_conditions(inputs: ShowcaseInputs) -> dict[str, NativeRun]:
    """Render the bounded channel-pitch pair and an explicitly rejected control.

    Original 19-EDO targets and steady windows never change. Only a private MIDI
    copy has wheels flattened; no fallback, retiming, or polyphonic f0 inference.
    """
    if type(inputs) is not ShowcaseInputs:
        raise ValueError('prepared showcase inputs required')
    inputs.verify()
    (inputs.work_root / 'sources').mkdir(exist_ok=True)
    reference_midi, reference_refs = _tuning_source(inputs, 'reference-19')
    multitrack, multitrack_refs = _tuning_source(inputs, 'multitrack-19')
    flat = MidiEvents.from_bytes(reference_refs[0].read_verified(inputs.work_root)).to_mido()
    for track in flat.tracks:
        for index, message in enumerate(track):
            if message.type == 'pitchwheel':
                track[index] = message.copy(pitch=0)
    flat_path = inputs.work_root / 'sources/flattened-12.mid'
    with flat_path.open('xb') as stream:
        flat.save(file=stream)

    result = {}
    for name, source, refs in (('reference-19', reference_midi, reference_refs),
                               ('multitrack-19', multitrack, multitrack_refs),
                               ('flattened-12-control', flat_path, reference_refs)):
        flattened = name == 'flattened-12-control'
        result[name] = _run_context(
            inputs, condition=name, context=from_midi(source), backend='fluidsynth',
            config=native_config('fluidsynth', inputs),
            tuning='direct_12' if flattened else 'channel_pitch',
            intent=reference_refs[1] if name != 'multitrack-19' else None,
            original_midi=reference_refs[0] if flattened else None,
            flattened=flattened, source_evidence=refs,
        )
    for reference in (*reference_refs, *multitrack_refs):
        reference.read_verified(inputs.work_root)
    inputs.verify()
    return result


def select_fluidsynth_outputs(inputs: ShowcaseInputs,
                              run: NativeRun) -> tuple[SelectedOutput, ...]:
    """Select the fixed fixture outputs only from already-admitted references."""
    if run.condition != 'fluidsynth-12':
        raise ValueError('role showcase selection requires fluidsynth-12')
    run.candidate.render.require_admitted()
    references = {reference.path: reference for reference in run.candidate.render.reports}
    prefix = f'renders/{run.condition}/stems/'
    index_path = prefix + 'role_index.json'
    if index_path not in references:
        raise ValueError('admitted render lacks role index')
    index = load_json(references[index_path].read_verified(inputs.work_root))
    if not isinstance(index, dict) or not isinstance(index.get('stems'), list):
        raise ValueError('invalid selected role index')
    rows = index['stems']
    roles = [row.get('role') for row in rows if isinstance(row, dict)]
    if len(rows) != len(ROLES) or set(roles) != set(ROLES) or len(set(roles)) != len(roles):
        raise ValueError('fixture selection requires exactly one drums/bass/comping/lead stem')

    selected: list[SelectedOutput] = []

    def add(kind: Literal['rough_mix', 'role_stem', 'isolated_midi', 'click'],
            path: str, role: str | None = None) -> None:
        reference = references.get(path)
        if reference is None:
            raise ValueError(f'admitted render lacks declared selected output: {path}')
        reference.read_verified(inputs.work_root)
        selected.append(SelectedOutput(kind, reference, role))

    add('rough_mix', prefix + 'rough_mix.wav')
    add('click', prefix + 'click.wav')
    for role in ROLES:
        row = next(item for item in rows if item['role'] == role)
        midi, wav = row.get('midi'), row.get('wav')
        if (not isinstance(midi, str) or not isinstance(wav, str)
                or '/' in midi or '/' in wav):
            raise ValueError('invalid role output names')
        add('isolated_midi', prefix + midi, role)
        add('role_stem', prefix + wav, role)
    inputs.verify()
    return tuple(selected)


__all__ = [
    'GROOVE_SPEC', 'ROLES', 'NativeRun', 'SelectedOutput', 'ShowcaseInputs',
    'generate_base_conditions', 'generate_groove_conditions',
    'generate_parity_conditions', 'generate_tuning_conditions', 'native_config', 'prepare_inputs',
    'select_fluidsynth_outputs',
]
