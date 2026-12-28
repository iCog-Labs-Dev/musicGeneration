"""Cache-producing analysis/expression/render spine; no scoring runner dependencies."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
import shutil
from pathlib import Path
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from aimusic.audio.cache import MANIFEST, fingerprint, restored_entry
from aimusic.audio.from_midi import ImportedMidiContext
from aimusic.audio.from_score import AudioPackageContext, ValidationReport
from aimusic.audio.inputs import SnapshotFile, plan_inputs, read_bounded
from aimusic.audio.publication import PinnedOutput, pin_output
from aimusic.audio.publication_bytes import verify_owned_backend
from aimusic.audio.publication_records import Ownership
from aimusic.audio.publication_transaction import publication_check, publication_group
from aimusic.audio.render.registry import file_digest
from aimusic.audio.render_manifest import RENDER_SCHEMA, render_config_projection
from aimusic.audio.stage_identity import STAGE_IDENTITY_VERSION, stage_code_identity, stage_identity

if TYPE_CHECKING:
    from aimusic.audio.orchestrator import Orchestrator


@dataclass(frozen=True)
class RenderEvidence:
    """Retained render identity, verified while run publications can still roll back."""
    verify_inputs: Callable[[], None]
    diff: SnapshotFile | None
    manifest_sha256: str
    manifest_size: int

    def verify_published(self, root: PinnedOutput, owners: tuple[Ownership, ...],
                         stems: PinnedOutput, stem_owners: tuple[Ownership, ...]) -> None:
        """Read transaction-owned bytes without relaxing general input sharing."""
        self.verify_inputs()
        root_ids = {owner.name: owner.identity for owner in owners}
        stem_ids = {owner.name: owner.identity for owner in stem_owners}
        if self.diff is not None:
            self.diff.verify()
            name = self.diff.path.name
            if name in root_ids:
                if self.diff.sha256 is None:
                    raise ValueError('required render diff lacks digest')
                verify_owned_backend(root.backend, name, root_ids[name], self.diff.sha256, self.diff.size)
            elif self.diff.path != root.path / name:
                raise ValueError('published render diff lacks ownership')
            # In the private spine the diff is already at its retained path;
            # only the two manifests are being published at that boundary.
        for selected, identities in ((root, root_ids), (stems, stem_ids)):
            verify_owned_backend(selected.backend, 'render.json', identities['render.json'],
                                 self.manifest_sha256, self.manifest_size)

    def verify(self, directory: Path) -> None:
        self.verify_inputs()
        if self.diff is not None:
            self.diff.verify()
            _verify_bytes(directory / self.diff.path.name, self.diff.sha256, self.diff.size)
        for name in ('render.json', 'stems/render.json'):
            _verify_bytes(directory / name, self.manifest_sha256, self.manifest_size)


def _verify_bytes(path: Path, digest: str | None, size: int) -> None:
    try:
        if read_bounded(plan_inputs(path, limit=size)[0]) != (digest, size):
            raise ValueError('digest mismatch')
    except (OSError, ValueError) as exc:
        raise ValueError(f'render evidence bytes/identity changed: {path.name}') from exc


def run_spine(runner: Orchestrator, midi_path: Path, out: Path,
              context: AudioPackageContext | ImportedMidiContext | None,
              validation: ValidationReport | None, verify_inputs: Callable[[], None], *,
              runtime_identity: Callable[[str], dict[str, Any]]) -> RenderEvidence | None:
    stages = runner.config.get("stages", {})
    code_version = str(runner.config.get("code_version", "0.1.0"))

    from aimusic.audio.analysis.from_midi import analyze_midi
    from aimusic.audio.groove.apply import apply_groove
    from aimusic.audio.render.stems import (
        STEM_LAYOUT_VERSION, prepare_stem_render, render_role_stems,
    )

    source_identity = {'midi_sha256': file_digest(midi_path),
                       **(context.verified_identity if context else {})}
    if isinstance(context, AudioPackageContext):
        source_identity['structure_sha256'] = file_digest(context.package.structure_path)
        source_identity['tuning_sha256'] = file_digest(context.package.tuning_path)
    analysis_doc: dict[str, Any] | None = None
    expressive_midi = midi_path

    if context is None and stages.get("render", True):
        # Only raw MIDI caches analysis below. Reject unsupported source
        # tuning first; context paths already preflight before any cache.
        # Later checks still use full analysis and transformed groove MIDI.
        prepare_stem_render(midi_path, config=runner.config)

    if context is not None:
        analysis_doc = context.analysis_document()
        if isinstance(context, ImportedMidiContext):
            shutil.copyfile(midi_path, out / 'source.mid')
            (out / f"{midi_path.stem}.reconciliation.json").write_text(
                json.dumps(context.reconciliation, indent=2, sort_keys=True), encoding='utf-8')
        if validation is not None:
            analysis_doc["tracks"] = list(validation.reconciliation.tracks)
            (out / f"{midi_path.stem}.reconciliation.json").write_text(
                json.dumps(validation.reconciliation.to_dict(), indent=2, sort_keys=True),
                encoding="utf-8",
            )
        (out / f"{midi_path.stem}.analysis.json").write_text(
            json.dumps(analysis_doc, indent=2, sort_keys=True), encoding="utf-8"
        )
    elif stages.get("analysis", True):
        identity: dict[str, Any] = {**stage_identity('analysis', runner.config),
                                    'source': source_identity, 'runtime': runtime_identity('analysis')}
        names = [f'{midi_path.stem}.analysis.json', f'{midi_path.stem}.analysis.json.json']
        identity['artifacts'] = names
        cached = runner._cached_stage('analysis', identity, names,
                                    lambda directory: analyze_midi(midi_path, config=runner.config,
                                                                   output_path=directory / names[0]),
                                    verify_inputs=verify_inputs)
        dest = out / f"{midi_path.stem}.analysis.json"
        with restored_entry(cached, fingerprint(identity), names, scratch_parent=out) as verified:
            runner._copy_stage_artifacts(verified / names[0], dest, '.json', scratch_parent=out)
        analysis_doc = json.loads(dest.read_text(encoding='utf-8'))

    if stages.get("render", True):
        # Admit original channel evidence before any transform/cache lookup
        # can replace it. Expressive MIDI is independently checked below.
        prepare_stem_render(midi_path, config=runner.config, analysis=analysis_doc,
                            score=context.score if isinstance(context, AudioPackageContext) else None)

    if stages.get("expressivization", True):
        groove_spec = runner._load_groove_spec()
        light = bool(runner.config.get("groove", {}).get("light_cleanup", False))
        identity = {'source': source_identity, 'groove': groove_spec, 'light_cleanup': light,
                    'analysis': _semantic_analysis(analysis_doc),
                     **stage_identity('expressivization', runner.config, groove_spec=groove_spec),
                    'runtime': runtime_identity('expressivization'), 'code_version': code_version}
        names = [f'{midi_path.stem}.expressive.mid{suffix}' for suffix in ('', '.diff.json', '.json')]
        identity['artifacts'] = names
        cached = runner._cached_stage('expressivization', identity, names,
            lambda directory: apply_groove(midi_path, groove_spec, analysis=analysis_doc,
                                            output_path=directory / names[0],
                                            config=runner.config, light_cleanup=light), verify_inputs=verify_inputs)
        dest = out / f"{midi_path.stem}.expressive.mid"
        with restored_entry(cached, fingerprint(identity), names, scratch_parent=out) as verified:
            runner._copy_stage_artifacts(verified / names[0], dest, '.diff.json', '.json', scratch_parent=out)
        expressive_midi = dest

    if stages.get("render", True):
        plan = prepare_stem_render(expressive_midi, config=runner.config, analysis=analysis_doc,
                                   score=context.score if isinstance(context, AudioPackageContext) else None)
        effective = render_config_projection(plan.config, groove_spec=(
            groove_spec if stages.get('expressivization', True) else None))
        diff = None
        if stages.get('expressivization', True):
            diff_path = Path(str(expressive_midi) + '.diff.json')
            retained = plan_inputs(diff_path)[0]
            digest, size = read_bounded(retained)
            diff = SnapshotFile(diff_path, diff_path, digest, size, retained.stamp, retained.stamp)
            diff.verify()
        render_subset = {
            'schema': RENDER_SCHEMA, 'stage_identity_version': STAGE_IDENTITY_VERSION,
            'stem_layout_version': STEM_LAYOUT_VERSION, 'source': source_identity,
            'expressive_midi_sha256': plan.source_sha256,
            'analysis': _semantic_analysis(analysis_doc), 'effective_config': effective,
            'application_backend': {'requested_backend': 'native', 'effective_backend': 'native',
                                    'fallback_reason': None},
            'renderers': [dict(choice.identity(), source_track_index=stem.source_track_index,
                               role=stem.role, role_source=stem.role_source, tuning_evidence=evidence)
                          for stem, choice, evidence in zip(plan.stems, plan.renderers, plan.tuning_evidence)],
            'duration_sec': plan.duration_sec, 'release_tail_sec': plan.release_tail_sec,
            'code': stage_code_identity('render'), 'runtime': runtime_identity('render'),
            'transformation': {
                'kind': ('light_cleanup' if effective.get('groove', {}).get('light_cleanup') else 'groove')
                        if stages.get('expressivization', True) else 'none',
                'original_midi_sha256': source_identity['midi_sha256'],
                'renderer_midi_sha256': plan.source_sha256,
                'diff_sha256': diff.sha256 if diff is not None else None,
            },
        }

        def verify_render_inputs() -> None:
            verify_inputs()
            plan.verify_inputs(expressive_midi)
            if diff is not None:
                diff.verify()

        manifest_bytes = json.dumps(render_subset, indent=2, sort_keys=True).encode('utf-8')
        evidence = RenderEvidence(verify_render_inputs, diff, hashlib.sha256(manifest_bytes).hexdigest(),
                                  len(manifest_bytes))

        def produce(directory: Path) -> None:
            render_role_stems(expressive_midi, output_dir=directory, plan=plan, scratch_parent=out)
            (directory / 'render.json').write_bytes(manifest_bytes)

        with pin_output(out) as root:
            root.check_new_files(['render.json'])
            cached_dir = runner._cached_stage('render', render_subset, plan.names + ['render.json'], produce,
                                            verify_inputs=verify_render_inputs)
            with restored_entry(cached_dir, fingerprint(render_subset), plan.names + ['render.json'], scratch_parent=out) as verified:
                if fingerprint(json.loads((verified / 'render.json').read_text(encoding='utf-8'))) != fingerprint(render_subset):
                    raise ValueError('cached render manifest differs from current render identity')
                with pin_output(out / 'stems') as stem_root:
                    with publication_group() as publications:
                        stem_owners = publications.enter_context(stem_root.publication(
                            verified, plan.names + ['render.json', MANIFEST], replace=False))
                        owners = publications.enter_context(root.publication(verified, ['render.json'], replace=False))
                        publication_check(lambda: evidence.verify_published(root, owners, stem_root, stem_owners))
        return evidence
    return None


def _semantic_analysis(analysis: dict[str, Any] | None) -> dict[str, Any]:
    """Display source paths are not semantic identity."""
    return {k: v for k, v in (analysis or {}).items() if k != 'source_midi'}
