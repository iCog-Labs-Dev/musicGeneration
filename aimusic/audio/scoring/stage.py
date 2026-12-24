"""Native-only post-render scoring, private cache restore and retained evidence.

No user-tree publication occurs here. Orchestrator owns the run transaction.
Invalid existing scoring entries fail closed rather than being silently repaired.
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
import hashlib
from pathlib import Path
import tempfile
from typing import TYPE_CHECKING, Any
from types import MappingProxyType

from aimusic.audio.cache import CACHE_VERSION, MANIFEST, canonical, fingerprint, restored_entry
from aimusic.audio.from_score import AudioPackageContext
from aimusic.audio.from_midi import ImportedMidiContext
from aimusic.audio.inputs import SnapshotFile, plan_inputs, read_bounded
from aimusic.audio.publication import PinnedOutput, validate_names
from aimusic.audio.publication_records import Ownership
from aimusic.audio.review_bundle import FileRef
from aimusic.audio.run_receipt import RECEIPT_NAME, build_run_receipt
from aimusic.audio.scoring import graph
from aimusic.audio.scoring.fidelity_model import ScoringRequest, _json_object
from aimusic.audio.scoring.native_inputs import admit_render, original_intents, ref
from aimusic.audio.scoring.profile import load_fidelity_profile
from aimusic.audio.scoring.snapshots import MAX_SCORING_BYTES, MAX_SCORING_INPUTS
from aimusic.audio.scoring.targets import BoundDocument, MidiReference, OriginalReference, Transformation, derive_targets
from aimusic.audio.spine import RenderEvidence
from aimusic.audio.stage_identity import STAGE_IDENTITY_VERSION

if TYPE_CHECKING:
    from aimusic.audio.orchestrator import Orchestrator

NAMES = ('score.targets.json', 'score.report.json')
OUTPUT_NAMES = (*NAMES, RECEIPT_NAME)


def _retain(path: Path) -> SnapshotFile:
    retained = plan_inputs(path)[0]
    digest, size = read_bounded(retained)
    result = SnapshotFile(path, path, digest, size, retained.stamp, retained.stamp)
    result.verify()
    return result


def _payload(retained: SnapshotFile) -> bytes:
    """Capture through a bounded descriptor, then bind *these* bytes to identity."""
    retained.verify()
    plan = plan_inputs(retained.path, limit=retained.size)[0]
    if plan.stamp is None or retained.snapshot_stamp is None or (
            plan.stamp.device, plan.stamp.inode, plan.stamp.size) != (
            retained.snapshot_stamp.device, retained.snapshot_stamp.inode, retained.size):
        raise ValueError('scoring capture identity changed')
    chunks: list[bytes] = []
    observed = read_bounded(plan, write=chunks.append)
    payload = b''.join(chunks)
    if observed != (retained.sha256, retained.size) or (
            hashlib.sha256(payload).hexdigest(), len(payload)) != (retained.sha256, retained.size):
        raise ValueError('scoring captured bytes differ from retained identity')
    retained.verify()
    return payload


@dataclass(frozen=True)
class CapturedArtifacts:
    payloads: Mapping[str, bytes]
    files: tuple[tuple[str, SnapshotFile], ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, 'payloads', MappingProxyType(dict(self.payloads)))

    def verify(self) -> None:
        for name, retained in self.files:
            if _payload(retained) != self.payloads[name]:
                raise ValueError('captured artifact bytes changed')


def _write_bound(path: Path, payload: bytes) -> SnapshotFile:
    """Write validated bytes once; never adopt a later output as new evidence."""
    with path.open('xb') as stream:
        stream.write(payload)
    retained = _retain(path)
    if (retained.sha256, retained.size) != (hashlib.sha256(payload).hexdigest(), len(payload)):
        raise ValueError('written scoring output differs from validated bytes')
    if _payload(retained) != payload:
        raise ValueError('written scoring output bytes changed')
    return retained


def _cache_payloads(directory: Path, key: str) -> CapturedArtifacts:
    """Validate the envelope against captured bytes, never a later path read."""
    if directory.is_symlink() or {path.name for path in directory.iterdir()} != {*NAMES, MANIFEST}:
        raise ValueError('invalid scoring cache inventory')
    files = {name: _retain(directory / name) for name in (*NAMES, MANIFEST)}
    if any(item.size > 16 * 1024 * 1024 for item in files.values()):
        raise ValueError('scoring cache artifact exceeds byte budget')
    payloads = {name: _payload(item) for name, item in files.items()}
    envelope = _json_object(payloads[MANIFEST])
    if (envelope.get('schema_version') != CACHE_VERSION or envelope.get('complete') is not True or
            envelope.get('key') != key or fingerprint(envelope.get('fingerprint')) != key or
            envelope.get('outputs') != {name: hashlib.sha256(payloads[name]).hexdigest() for name in NAMES}):
        raise ValueError('invalid scoring cache envelope; remove it explicitly before retrying')
    for item in files.values():
        item.verify()
    return CapturedArtifacts(payloads, tuple(files.items()))


@dataclass(frozen=True)
class ScoringEvidence:
    render: RenderEvidence
    files: tuple[tuple[str, SnapshotFile], ...]
    receipt: bytes | None
    verify_config: Callable[[], None]

    source_gate: Any = None

    def verify_published(self, root: PinnedOutput, owners: tuple[Ownership, ...],
                         stems: PinnedOutput, stem_owners: tuple[Ownership, ...]) -> None:
        from aimusic.audio.scoring.publication_evidence import verify_owned
        root_ids = {owner.name: owner.identity for owner in owners}
        stem_ids = {owner.name: owner.identity for owner in stem_owners}
        for name, retained in self.files:
            retained.verify()
            if retained.sha256 is None:
                raise ValueError('required scoring evidence lacks digest')
            selected, ids, leaf = (stems, stem_ids, name.removeprefix('stems/')) if name.startswith('stems/') else (root, root_ids, name)
            verify_owned(selected, leaf, ids[leaf], retained.sha256, retained.size)
        if self.receipt is not None:
            verify_owned(root, RECEIPT_NAME, root_ids[RECEIPT_NAME], hashlib.sha256(self.receipt).hexdigest(), len(self.receipt))
        self.verify_config()

    def verify(self, directory: Path) -> None:
        self.verify_config()
        self.render.verify(directory)
        for name, retained in self.files:
            retained.verify()
            if read_bounded(plan_inputs(directory / name, limit=retained.size)[0]) != (retained.sha256, retained.size):
                raise ValueError(f'scoring evidence bytes changed: {name}')
        if self.receipt is not None:
            receipt = read_bounded(plan_inputs(directory / RECEIPT_NAME, limit=len(self.receipt))[0])
            if receipt != (hashlib.sha256(self.receipt).hexdigest(), len(self.receipt)):
                raise ValueError('current-run receipt bytes changed')


def _cache(runner: Orchestrator, identity: dict[str, Any], produce: Callable[[Path], CapturedArtifacts],
           validate: Callable[[Mapping[str, bytes]], None], verify: Callable[[], None]) -> Path:
    root = runner.cache_dir / 'scoring'
    if root.is_symlink():
        raise ValueError('scoring cache root must not be a symlink')
    root.mkdir(exist_ok=True)
    key = fingerprint(identity)
    destination = root / key

    def present() -> bool:
        if destination.exists() or destination.is_symlink():
            if destination.is_symlink():
                raise ValueError('scoring cache entry must not be a symlink')
            captured = _cache_payloads(destination, key)
            validate(captured.payloads)
            captured.verify()
            return True
        return False

    verify()
    hit = present()
    if not hit:
        with tempfile.TemporaryDirectory(prefix='.pending-', dir=root) as tmp:
            staging = Path(tmp)
            produced = produce(staging)
            produced.verify()
            verify()
            envelope = {'schema_version': CACHE_VERSION, 'complete': True, 'key': key,
                        'fingerprint': identity, 'outputs': {name: hashlib.sha256(produced.payloads[name]).hexdigest() for name in NAMES}}
            (staging / MANIFEST).write_text(canonical(envelope), encoding='utf-8')
            captured = _cache_payloads(staging, key)
            if any(captured.payloads[name] != produced.payloads[name] for name in NAMES):
                raise ValueError('scoring producer changed before cache publication')
            produced.verify()
            captured.verify()
            verify()
            if not present():
                try:
                    staging.rename(destination)
                except OSError:
                    if not present():
                        raise
    verify()
    counts = runner.cache_hits if hit else runner.cache_misses
    counts['scoring'] = counts.get('scoring', 0) + 1
    return destination


def run_scoring(runner: Orchestrator, midi: Path, out: Path, context: Any,
                render: RenderEvidence, verify_inputs: Callable[[], None]) -> ScoringEvidence:
    profile = load_fidelity_profile(runner.config.get('scoring'), enabled=True)
    config_identity = fingerprint(runner.config)

    def verify_config() -> None:
        if fingerprint(runner.config) != config_identity:
            raise ValueError('current scoring configuration changed during run')
        verify_inputs()

    renderer = out / f'{midi.stem}.expressive.mid' if runner.config.get('stages', {}).get('expressivization', True) else midi
    render.verify(out)
    captured: list[SnapshotFile] = []
    total = 0

    def capture(path: Path, retained: SnapshotFile | None = None) -> tuple[SnapshotFile, bytes]:
        nonlocal total
        item = retained if retained is not None else _retain(path)
        total += item.size
        if total > MAX_SCORING_BYTES:
            raise ValueError('native scoring aggregate input budget exceeded')
        data = _payload(item)
        captured.append(item)
        return item, data

    retained_renderer, renderer_bytes = capture(renderer)
    emitted: list[tuple[str, SnapshotFile]] = []
    if runner.config.get('stages', {}).get('expressivization', True):
        emitted.append((renderer.name, retained_renderer))
    envelope_file, envelope_bytes = capture(out / 'stems' / MANIFEST)
    envelope = _json_object(envelope_bytes)
    validate_names(list(envelope['outputs']))
    def verify_inventory() -> None:
        if {path.name for path in (out / 'stems').iterdir()} != set(envelope['outputs']) | {MANIFEST}:
            raise ValueError('native render envelope inventory changed')

    verify_inventory()
    local_names = ['render.json', 'stems/' + MANIFEST, *('stems/' + name for name in envelope['outputs'])]
    local = {name: capture(out / name) for name in local_names if name != 'stems/' + MANIFEST}
    local['stems/' + MANIFEST] = (envelope_file, envelope_bytes)
    retained = tuple((name, local[name][0]) for name in local_names)
    inputs = {name: local[name][1] for name in local_names}
    manifest, bindings, roles = admit_render(inputs, renderer_bytes)
    if len(bindings) > MAX_SCORING_INPUTS - 2:
        raise ValueError('native scoring candidate count exceeds bounded domain')
    _, original_bytes = capture(midi)
    if hashlib.sha256(original_bytes).hexdigest() != manifest['source']['midi_sha256']:
        raise ValueError('captured original MIDI contradicts retained render source')
    if isinstance(context, ImportedMidiContext):
        original_emitted, emitted_bytes = capture(out / 'source.mid')
        if emitted_bytes != original_bytes:
            raise ValueError('emitted original MIDI differs from scored original bytes')
        emitted.append(('source.mid', original_emitted))
    original_midi = MidiReference(ref('original/source.mid', original_bytes, 'midi'), original_bytes)
    if isinstance(context, AudioPackageContext):
        package = context.package
        documents = []
        for kind, path in (('score', package.score_path), ('structure', package.structure_path),
                           ('tuning', package.tuning_path), ('manifest', package.manifest_path),
                           ('reconciliation', out / f'{midi.stem}.reconciliation.json')):
            _, data = capture(path)
            name = 'reconciliation.json' if kind == 'reconciliation' else path.name
            documents.append(BoundDocument(ref('original/' + name, data, kind), data))
        beatstates = capture(package.beatstates_path)[1] if package.beatstates_path else b''
        original = OriginalReference('render_package', original_midi, tuple(documents),
                                     package.source_hash, package.content_hash, beatstates)
    else:
        original = OriginalReference('imported_midi', original_midi)
    renderer_ref = MidiReference(ref('renderer/' + renderer.name, renderer_bytes, 'midi'), renderer_bytes)
    transformations: tuple[Transformation, ...] = ()
    if render.diff is not None:
        diff_file, data = capture(render.diff.path, render.diff)
        emitted.append((render.diff.path.name, diff_file))
        diff = BoundDocument(ref(render.diff.path.name, data, 'transformation'), data)
        transformations = (Transformation(original.midi.identity.sha256, renderer_ref.identity.sha256, (diff,)),)
    targets = derive_targets(renderer_ref, original=original, transformations=transformations, roles=roles)
    # M3 transforms isolated roles, not the diagnostic rough mix. Preserve the
    # native scorer's full inventory for non-restyle runs. Every submitted stem
    # still requires its complete role/domain metric subset.
    if runner.config.get('stages', {}).get('restyle', False):
        bindings = {name: index for name, index in bindings.items() if index is not None}
    intents = original_intents(targets, bindings)
    inputs[renderer_ref.identity.path] = renderer_ref.payload
    inputs[original.midi.identity.path] = original.midi.payload
    inputs.update({doc.identity.path: doc.payload for doc in original.documents})
    if original.beatstates:
        inputs['original/beatstates.json'] = original.beatstates
    for transformation in transformations:
        inputs.update({doc.identity.path: doc.payload for doc in transformation.documents})
    candidates = {name: inputs[name] for name in bindings}
    request = ScoringRequest(renderer_ref.identity,
                             tuple(ref(name, candidates[name], 'audio', 'mix' if index is None else roles[index])
                                   for name, index in sorted(bindings.items())),
                             ref('render.json', inputs['render.json'], 'render_manifest'), profile, NAMES)

    def verify() -> None:
        verify_config()
        render.verify(out)
        verify_inventory()
        for item in captured:
            item.verify()

    identity = {'stage_identity_version': STAGE_IDENTITY_VERSION, 'stage': 'scoring',
                'request': request.to_dict(), 'targets_sha256': targets.sha256,
                'source_tracks': bindings, 'intents': {name: intent.to_dict() for name, intent in intents.items()},
                'scorer': graph.scorer_identity(), 'runtime': graph.runtime_identity(),
                'code': {name: hashlib.sha256((Path(__file__).parent / name).read_bytes()).hexdigest()
                         for name in ('stage.py', 'native_inputs.py', 'publication_evidence.py', '../run_receipt.py',
                                       '../publication_bytes.py', '../publication_transaction.py')},
                'render_envelope_sha256': ref(MANIFEST, inputs['stems/' + MANIFEST], 'manifest').sha256}

    def validate(reports: Mapping[str, bytes]) -> None:
        # No path reads: the exact captured payloads below are the ones published.
        verify()
        report = graph.validate_score_report(reports[NAMES[1]], reports[NAMES[0]],
                                             request=request, inputs=inputs, expected_targets=targets)
        # The graph validates roles/indices internally; the native seam also
        # binds them to independently admitted render provenance and Score intent.
        for name, index in bindings.items():
            if report.graph['analyses'][name]['source_track_index'] != index:
                raise ValueError('report changed native source-track binding')
            artifact = next(a for a in report.artifacts if a.path == name)
            supplied = next(m for m in artifact.metrics if m.name == 'tuning').to_dict()['observations']['intent']
            expected = intents[name].to_dict() if name in intents else None
            if supplied != expected:
                raise ValueError('report changed independently admitted original tuning intent')
        if report.aggregate.state != 'passed':
            raise ValueError('required native scoring gate failed; private diagnostics are not admitted output')
        verify()

    def produce(directory: Path) -> CapturedArtifacts:
        report = graph.produce_report(request, targets, candidates, source_tracks=bindings,
                                      tuning_intents=intents, reference_bytes=renderer_ref.payload, inputs=inputs)
        payloads = MappingProxyType({NAMES[0]: targets.canonical_bytes(), NAMES[1]: report.canonical_bytes()})
        validate(payloads)
        files = tuple((name, _write_bound(directory / name, payloads[name])) for name in NAMES)
        produced = CapturedArtifacts(payloads, files)
        produced.verify()
        return produced

    cache = _cache(runner, identity, produce, validate, verify)
    with restored_entry(cache, fingerprint(identity), list(NAMES), scratch_parent=out) as restored:
        restored_capture = _cache_payloads(restored, fingerprint(identity))
        validate(restored_capture.payloads)
        restored_capture.verify()
        score_files = tuple((name, _write_bound(out / name, restored_capture.payloads[name])) for name in NAMES)
        restored_capture.verify()
    # All later reads retain these output identities and the validated payloads;
    # no validation/copy/receipt step is allowed to recapture a new pathname value.
    outputs = CapturedArtifacts({name: restored_capture.payloads[name] for name in NAMES}, score_files)
    outputs.verify()
    if runner.config.get('stages', {}).get('restyle', False):
        from aimusic.audio.restyle_scoring import SourceScore
        source = SourceScore(request, targets, outputs.payloads[NAMES[1]], tuple(inputs.items()),
                             tuple(bindings.items()), tuple(intents.items()))
        evidence = ScoringEvidence(render, retained + tuple(emitted) + score_files, None, verify, source)
        evidence.verify(out)
        return evidence
    statuses = {stage: 'passed' for stage in ('analysis', 'expressivization', 'render', 'scoring')
                if runner.config.get('stages', {}).get(stage, stage != 'scoring')}
    statuses['scoring'] = 'passed'
    references = tuple(FileRef(name, hashlib.sha256(outputs.payloads[name]).hexdigest(), len(outputs.payloads[name])) for name in NAMES)
    render_ref = FileRef('render.json', hashlib.sha256(inputs['render.json']).hexdigest(), len(inputs['render.json']))
    receipt = build_run_receipt({**runner.config, 'scoring': profile.to_dict()}, statuses=statuses, cache_hits=runner.cache_hits,
                                cache_misses=runner.cache_misses, render=render_ref, score_references=references)
    receipt_bytes = receipt.to_bytes()
    receipt_file = _write_bound(out / RECEIPT_NAME, receipt_bytes)
    outputs.verify()
    evidence = ScoringEvidence(render, retained + tuple(emitted) + score_files + ((RECEIPT_NAME, receipt_file),),
                               receipt_bytes, verify)
    evidence.verify(out)
    return evidence
