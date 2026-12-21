"""Stage DAG, content-hash cache, and budget guard (M1 deterministic spine).

Stages communicate only via files + JSON sidecars — never in-memory objects
across the DAG boundary. Native scoring is an opt-in post-render gate;
restyle uses its own private M3 graph; mixmaster remains gated off.
"""

from __future__ import annotations

import json
import shutil
import platform
from importlib import metadata
import tempfile
from contextlib import ExitStack
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from aimusic.audio.config import parse_yaml
from aimusic.audio.from_score import AudioPackageContext, ValidationReport, from_score, validate_package
from aimusic.audio.from_midi import ImportedMidiContext, from_midi
from aimusic.audio.manifest import content_hash_files
from aimusic.audio.inputs import InputSnapshot
from aimusic.audio.spine import RenderEvidence
from aimusic.audio.cache import MANIFEST, cached_stage
from aimusic.audio.publication import pin_output
from aimusic.audio.publication_transaction import publication_check, publication_group
from aimusic.core.render_package import ContractViolation


STAGE_ORDER = (
    "analysis",
    "expressivization",
    "render",
    "scoring",
    "prompts",
    "restyle",
    "mixmaster",
)


@dataclass
class BudgetGuard:
    max_endpoint_calls: int = 40
    max_usd_estimate: float = 10.0
    calls_used: int = 0
    usd_used: float = 0.0

    def can_spend(self, *, calls: int = 1, usd: float = 0.0) -> bool:
        return (
            self.calls_used + calls <= self.max_endpoint_calls
            and self.usd_used + usd <= self.max_usd_estimate
        )

    def record(self, *, calls: int = 1, usd: float = 0.0) -> None:
        if not self.can_spend(calls=calls, usd=usd):
            raise RuntimeError(
                f"budget exceeded: calls={self.calls_used}/{self.max_endpoint_calls}, "
                f"usd={self.usd_used:.2f}/{self.max_usd_estimate:.2f}"
            )
        self.calls_used += calls
        self.usd_used += usd


@dataclass
class Orchestrator:
    """Pipeline runner with content-addressed cache under cache_dir."""

    config: dict[str, Any]
    cache_dir: Path
    budget: BudgetGuard = field(default_factory=BudgetGuard)
    cache_hits: dict[str, int] = field(default_factory=dict)
    cache_misses: dict[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.config.get('stages', {}).get('restyle', False) or self.config.get('restyle', {}).get('mode') is not None:
            from aimusic.audio.restyle_stage import preflight
            preflight(self.config)
        self.cache_dir = Path(self.cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        budget_cfg = self.config.get("budget", {})
        self.budget = BudgetGuard(
            max_endpoint_calls=int(budget_cfg.get("max_endpoint_calls", 40)),
            max_usd_estimate=float(budget_cfg.get("max_usd_estimate", 10.0)),
        )

    def cache_key(self, stage: str, input_paths: list[Path | str], subset: dict[str, Any]) -> str:
        return content_hash_files(
            [Path(p) for p in input_paths],
            stage,
            json.dumps(subset, sort_keys=True),
            str(self.config.get("code_version", "0.1.0")),
        )

    def cached_path(self, stage: str, key: str, suffix: str) -> Path:
        return self.cache_dir / stage / f"{key[:16]}{suffix}"

    @staticmethod
    def _copy_stage_artifacts(
        cached: Path, dest: Path, *sidecar_suffixes: str, scratch_parent: Path | str | None = None
    ) -> None:
        """Exclusively publish the primary file and present sidecars as a bundle."""
        sources = {dest.name: cached}
        for suffix in sidecar_suffixes:
            source = Path(str(cached) + suffix)
            if source.is_symlink():
                raise ValueError('stage artifacts must not be symlinks')
            if source.is_file():
                sources[dest.name + suffix] = source
        with pin_output(dest.parent) as root:
            root.check_new_files(list(sources))
            with tempfile.TemporaryDirectory(prefix='.stage-', dir=scratch_parent) as tmp:
                staging = Path(tmp).resolve(strict=True)
                for name, source in sources.items():
                    shutil.copyfile(source, staging / name)
                root.publish(staging, list(sources), replace=False)

    def _cached_stage(self, stage: str, identity: dict[str, Any], names: list[str],
                      produce: Callable[[Path], Any], *, verify_inputs: Callable[[], None]) -> Path:
        directory, hit = cached_stage(self.cache_dir / stage, identity, names, produce, verify_inputs=verify_inputs)
        verify_inputs()
        counts = self.cache_hits if hit else self.cache_misses
        counts[stage] = counts.get(stage, 0) + 1
        return directory

    def _load_groove_spec(self) -> dict[str, Any]:
        groove_cfg = self.config.get("groove", {})
        spec_path = groove_cfg.get("spec_path") or groove_cfg.get("spec_file")
        if spec_path:
            p = Path(spec_path)
            if not p.is_file():
                repo_root = Path(__file__).resolve().parents[2]
                candidate = repo_root / spec_path
                if candidate.is_file():
                    p = candidate
            data = parse_yaml(p.read_text(encoding="utf-8"), p) or {}
            if not isinstance(data, dict):
                raise ValueError(f"groove spec must be a mapping: {p}")
            return data
        if "spec" in groove_cfg and isinstance(groove_cfg["spec"], dict):
            return groove_cfg["spec"]
        return {
            "swing": {
                "ratio": 0.58,
                "subdivision": 8,
                "applies_to": ["drums", "bass", "comp"],
            },
            "velocity": {
                "accent_map_16": [1.0, 0.7, 0.85, 0.7] * 4,
            },
        }

    def run(
        self, midi_path: Path | str | AudioPackageContext | ImportedMidiContext, *,
        output_dir: Path | str | None = None,
        scratch_parent: Path | str | None = None,
    ) -> Path:
        """Execute the native spine and optional scoring before run publication."""
        self.cache_hits.clear()
        self.cache_misses.clear()
        with ExitStack() as stack:
            scratch = Path(stack.enter_context(tempfile.TemporaryDirectory(
                prefix='.audio-run-', dir=scratch_parent))).resolve(strict=True)
            return self._run_snapshot(midi_path, output_dir, scratch, stack)

    def _run_snapshot(self, midi_path: Path | str | AudioPackageContext | ImportedMidiContext, output_dir: Path | str | None,
                      scratch: Path, stack: ExitStack) -> Path:
        context: AudioPackageContext | ImportedMidiContext | None = None
        validation = None
        is_package = isinstance(midi_path, AudioPackageContext)
        source = (midi_path.package.root if isinstance(midi_path, AudioPackageContext) else
                  midi_path.midi_path if isinstance(midi_path, ImportedMidiContext) else Path(midi_path))
        inputs = InputSnapshot.capture(source, scratch / 'inputs', package=is_package)
        if isinstance(midi_path, AudioPackageContext):
            # Parse, validate and reconcile one private, verified package snapshot.
            context = from_score(scratch / 'inputs')
            if context.package.content_hash != midi_path.package.content_hash:
                raise ContractViolation(
                    f"package identity changed since admission: expected={midi_path.package.content_hash}, "
                    f"actual={context.package.content_hash}; reload the context"
                )
            validation = validate_package(context)
            midi_path = context.package.midi_path
        elif isinstance(midi_path, ImportedMidiContext):
            context = from_midi(inputs.files[0].path)
            if context.source_sha256 != midi_path.source_sha256:
                raise ValueError('imported MIDI identity changed since admission; reload the context')
            midi_path = context.midi_path
        else:
            midi_path = inputs.files[0].path
        inputs.verify()
        midi_path = Path(midi_path)
        if not midi_path.is_file():
            raise FileNotFoundError(f"MIDI file not found: {midi_path}")

        out = (
            Path(output_dir)
            if output_dir
            else Path(self.config.get("paths", {}).get("output_dir", "outputs/audio"))
        )
        from aimusic.audio.midi_events import MidiEvents
        from aimusic.audio.render.stems import isolate_source_stems, stem_artifact_names
        stages = self.config.get('stages', {})
        restyle_enabled = stages.get('restyle', False)
        if restyle_enabled and not isinstance(context, AudioPackageContext):
            raise ValueError('M3 requires a verified RenderPackage, not event-only imported MIDI')
        if stages.get('scoring', False):
            from aimusic.audio.scoring.profile import load_fidelity_profile
            load_fidelity_profile(self.config.get('scoring'), enabled=True)
            if not stages.get('render', True):
                raise ValueError('native scoring requires successful rendering')
        names = []
        if context:
            names += [f'{midi_path.stem}.reconciliation.json', f'{midi_path.stem}.analysis.json']
            if isinstance(context, ImportedMidiContext):
                names += ['source.mid']
        elif stages.get('analysis', True):
            names += [f'{midi_path.stem}.analysis.json', f'{midi_path.stem}.analysis.json.json']
        if stages.get('expressivization', True):
            names += [f'{midi_path.stem}.expressive.mid{suffix}' for suffix in ('', '.diff.json', '.json')]
        if stages.get('render', True):
            names += ['render.json']
        if stages.get('scoring', False):
            names += ['score.targets.json', 'score.report.json', 'audio.run.json']
        if restyle_enabled:
            names += ['restyle.json']
        root = None
        stem_root = None
        restyle_root = None
        if restyle_enabled:
            # Read-only preflight: no public directory creation before private
            # source scoring, complete graph admission and receipt validation.
            from aimusic.audio.restyle_cache import _safe_directory
            _safe_directory(out)
            if out.exists() and any(out.iterdir()):
                raise FileExistsError('M3 publication requires an empty destination')
        else:
            root = stack.enter_context(pin_output(out))
            root.check_new_files(names)
            if stages.get('render', True):
                metadata = ({'tracks': list(validation.reconciliation.tracks)} if validation else
                            context.analysis_document() if context else None)
                logical = isolate_source_stems(MidiEvents.load(midi_path), analysis=metadata)
                stem_names = stem_artifact_names(logical) + ['render.json', MANIFEST]
                stem_root = stack.enter_context(pin_output(out / 'stems'))
                stem_root.check_new_files(stem_names)
        evidence = self._run_stages(midi_path, scratch, context, validation, inputs.verify)
        scoring_evidence = None
        if stages.get('scoring', False):
            from aimusic.audio.scoring.stage import run_scoring
            if evidence is None:
                raise ValueError('native scoring requires render evidence')
            scoring_evidence = run_scoring(self, midi_path, scratch, context, evidence, inputs.verify)
        restyle_evidence = None
        restyle_names = []
        if restyle_enabled:
            from aimusic.audio.restyle_stage import run_restyle
            from aimusic.audio.restyle_receipt import prepare_receipt
            if scoring_evidence is None or scoring_evidence.source_gate is None:
                raise ValueError('M3 requires complete private source scoring')
            assert isinstance(context, AudioPackageContext)
            runtime = self.config.get('restyle_runtime', {})
            if runtime.get('cassette_path'):
                from aimusic.audio.restyle_cassette import cassette_context
                from aimusic.audio.scoring.stage import _retain
                cassette = _retain(Path(runtime['cassette_path']))
                # Validate cassette exit before publication, retaining its exact identity
                # through the final shared transaction scan.
                with cassette_context(Path(runtime['cassette_path'])):
                    restyled = run_restyle(self, scoring_evidence.source_gate, scratch, context.structure.to_dict())
                cassette.verify()
            else:
                cassette = None
                restyled = run_restyle(self, scoring_evidence.source_gate, scratch, context.structure.to_dict())
            restyle_names = list(restyled.files)
        if evidence is not None:
            evidence.verify(scratch)
        inputs.verify()
        if stages.get('render', True):
            stem_names = sorted(p.name for p in (scratch / 'stems').iterdir() if p.name != MANIFEST) + [MANIFEST]
            if stem_root:
                stem_root.check_new_files(stem_names)
        if restyle_enabled:
            assert scoring_evidence is not None
            def verify_restyle_inputs() -> None:
                assert scoring_evidence is not None
                scoring_evidence.verify_config()
                if cassette is not None:
                    cassette.verify()
            restyle_evidence = prepare_receipt(self, scratch, names, stem_names, restyle_names,
                                              verify_inputs=verify_restyle_inputs)
        if restyle_enabled:
            root = stack.enter_context(pin_output(out))
            root.check_new_files(names)
            if root.backend.entries():
                raise FileExistsError('M3 publication destination changed during private work')
            stem_root = stack.enter_context(pin_output(out / 'stems'))
            stem_root.check_new_files(stem_names)
            restyle_root = stack.enter_context(pin_output(out / 'restyle'))
            restyle_root.check_new_files(restyle_names)
        assert root is not None
        with publication_group() as publications:
            owners = publications.enter_context(root.publication(scratch, names, replace=False))
            if stem_root:
                stem_owners = publications.enter_context(stem_root.publication(scratch / 'stems', stem_names, replace=False))
                if evidence is not None:
                    evidence.verify(scratch)
                    evidence.verify(root.path)
                if scoring_evidence is not None:
                    scoring_evidence.verify(scratch)
                    scoring_evidence.verify(root.path)
                    publication_check(lambda: scoring_evidence.verify_published(root, owners, stem_root, stem_owners))
                if restyle_evidence is not None and restyle_root is not None:
                    restyle_owners = publications.enter_context(restyle_root.publication(
                        scratch / 'restyle', restyle_names, replace=False))
                    restyle_evidence.verify(scratch)
                    restyle_evidence.verify(root.path)
                    publication_check(lambda: restyle_evidence.verify_published((
                        ('', root, owners), ('stems/', stem_root, stem_owners), ('restyle/', restyle_root, restyle_owners))))
                inputs.verify()
            else:
                inputs.verify()
        return out

    def _run_stages(self, midi_path: Path, out: Path, context: AudioPackageContext | ImportedMidiContext | None,
                    validation: ValidationReport | None, verify_inputs: Callable[[], None]) -> RenderEvidence | None:
        """Compute/restore privately; only run() may publish into the user tree."""
        from aimusic.audio.spine import run_spine
        return run_spine(self, midi_path, out, context, validation, verify_inputs,
                  runtime_identity=_runtime_identity)


# Versions are stage-specific: an unrelated validator change must not invalidate
# analysis or rendering when the expressive MIDI bytes remain identical.
_STAGE_DEPENDENCIES = {
    'analysis': ('mido', 'numpy', 'pretty_midi', 'six'),
    'expressivization': ('mido', 'pydantic', 'pydantic_core', 'annotated-types',
                        'typing_extensions', 'typing-inspection', 'PyYAML'),
    'render': ('mido', 'numpy', 'pretty_midi', 'six', 'soundfile', 'cffi', 'pycparser'),
}


def _runtime_identity(stage: str) -> dict[str, Any]:
    dependencies = {}
    for name in _STAGE_DEPENDENCIES[stage]:
        try:
            dependencies[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            dependencies[name] = 'not-installed'  # Optional/transitive across supported versions.
    return {'python': platform.python_version(), 'platform': platform.platform(), 'dependencies': dependencies}


def _semantic_analysis(analysis: dict[str, Any] | None) -> dict[str, Any]:
    """Source paths are display provenance, not semantic content identity."""
    return {k: v for k, v in (analysis or {}).items() if k != 'source_midi'}


def load_config(path: Path | str) -> dict[str, Any]:
    """Load YAML config (default.yaml or a profile)."""
    data = parse_yaml(Path(path).read_text(encoding="utf-8"), path) or {}
    if not isinstance(data, dict):
        raise TypeError(f"config root must be a mapping: {path}")
    return data


def merge_configs(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Retain the orchestrator API while sharing profile merge semantics."""
    from aimusic.audio.config import merge_configs as merge

    return merge(base, override)


def audio_config_to_dict(config: Any) -> dict[str, Any]:
    """Build orchestrator dict config from frozen AudioConfig (+ defaults)."""
    from aimusic.audio.config import AudioConfig

    if not isinstance(config, AudioConfig):
        raise TypeError("expected AudioConfig")
    return config.to_dict()
