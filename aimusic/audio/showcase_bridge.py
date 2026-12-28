"""Optional, installed-distribution-only m2a showcase capture.

The probe reads distribution metadata before resolving an import. No installation,
network discovery, global backend selection, native fallback, or directory export.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields
import hashlib
from importlib import metadata
from importlib.machinery import PathFinder
import os
from pathlib import Path
import re
import stat
import sys
from typing import TYPE_CHECKING, Any

from aimusic.audio.review_bundle import GraphRecord, load_json, read_relative
from aimusic.audio.showcase_archive import _names, _wav
from aimusic.audio.showcase_model import BridgeProvenance, BridgeRecord, ShowcaseFile, _public_json
from aimusic.audio.showcase_provenance import _public_midi, logical_invocation, runtime_identity

if TYPE_CHECKING:
    from aimusic.audio.showcase_matrix import ShowcaseInputs


DISTRIBUTION = 'midi2audio-generative'
EXPECTED_PIN = '46b3dfe'
EXPECTED_URL = 'https://github.com/arsenylosev/midi2audio_generative.git'
INSTALL_HINT = "pip install 'aimusic[audio-bridge]'"


@dataclass(frozen=True)
class BridgeLimits:
    max_files: int = 64
    max_member_bytes: int = 32 * 1024 * 1024
    max_total_bytes: int = 96 * 1024 * 1024
    max_wav_frames: int = 6_000_000
    max_total_wav_frames: int = 24_000_000

    def __post_init__(self) -> None:
        for field in fields(self):
            value = getattr(self, field.name)
            if type(value) is not int or not 0 < value <= getattr(BridgeLimits, field.name):
                raise ValueError('invalid bridge budget')


@dataclass(frozen=True)
class BridgeIdentity(GraphRecord):
    distribution: str
    version: str
    url: str
    commit_id: str
    code_sha256: str

    def validate(self) -> None:
        if (self.distribution != DISTRIBUTION or self.url != EXPECTED_URL
                or not re.fullmatch(EXPECTED_PIN + '[0-9a-f]{33}', self.commit_id)
                or not self.version):
            raise ValueError('unsupported bridge identity')
        ShowcaseFile('digest', self.code_sha256, 0)
        _public_json(self.to_dict())


@dataclass(frozen=True)
class BridgeProbe:
    identity: BridgeIdentity | None
    reason: str
    origin: Path | None = None  # Private; never serialized.


def probe_bridge() -> BridgeProbe:
    """Accept PEP 610 Git provenance and the distribution-owned import origin.

    The project intentionally pins a short Git revision. A full installed commit
    must match that prefix; a same-version PyPI build or editable tree is not proof.
    """
    try:
        distribution = metadata.distribution(DISTRIBUTION)
    except metadata.PackageNotFoundError:
        return BridgeProbe(None, 'not_installed')
    try:
        raw = distribution.read_text('direct_url.json')
        if raw is None or len(raw) > 16384:
            raise ValueError('missing bounded PEP 610 record')
        direct = load_json(raw.encode())
        vcs = direct['vcs_info']
        if (set(direct) != {'url', 'vcs_info'} or direct['url'] != EXPECTED_URL
                or vcs['vcs'] != 'git'
                or vcs.get('requested_revision') not in (EXPECTED_PIN, vcs['commit_id'])
                or not re.fullmatch(EXPECTED_PIN + '[0-9a-f]{33}', vcs['commit_id'])):
            raise ValueError('unsupported installed revision')
        entries = ('m2a/__init__.py', 'm2a/orchestrator.py')
        if distribution.files is None or not set(entries) <= {str(p) for p in distribution.files}:
            raise ValueError('missing distribution-owned bridge module or parent')
        root = Path(str(distribution.locate_file(''))).absolute()
        parent, origin = (root / entry for entry in entries)
        # Validate both owned regular files before looking up import paths. Unlike
        # util.find_spec('m2a.orchestrator'), PathFinder never imports the parent.
        read_relative(root, entries[0], limit=1024 * 1024)
        code = read_relative(root, entries[1], limit=1024 * 1024)
        package_path = [str(parent.parent)]
        for name, expected, paths in (('m2a', parent, sys.path),
                                      ('m2a.orchestrator', origin, package_path)):
            spec = PathFinder.find_spec(name, paths)
            if (spec is None or spec.origin is None
                    or Path(spec.origin).resolve() != expected.resolve()):
                raise ValueError('shadowed bridge module or parent')
            if name == 'm2a' and list(spec.submodule_search_locations or ()) != package_path:
                raise ValueError('shadowed bridge package path')
            # Normal import also consults sys.modules; a cached foreign module
            # must not bypass the distribution-owned path checks above.
            if name in sys.modules:
                cached = vars(sys.modules[name])
                if (cached.get('__file__') != str(expected)
                        or (name == 'm2a' and cached.get('__path__') != package_path)):
                    raise ValueError('shadowed cached bridge module or parent')
        identity = BridgeIdentity(DISTRIBUTION, distribution.version, EXPECTED_URL,
                                  vcs['commit_id'], hashlib.sha256(code).hexdigest())
        return BridgeProbe(identity, 'supported', origin)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, ImportError):
        return BridgeProbe(None, 'identity_mismatch')


@dataclass(frozen=True)
class BridgeCapture:
    record: BridgeRecord
    files: tuple[tuple[str, bytes], ...]


def _check_backend(value: Any) -> None:
    if isinstance(value, Mapping):
        if 'application_backend' in value:
            application = value['application_backend']
            if not isinstance(application, Mapping) or application.get('effective_backend') != 'm2a':
                raise ValueError('native substitution is not bridge evidence')
        for child in value.values():
            _check_backend(child)
    elif isinstance(value, list):
        for child in value:
            _check_backend(child)


def _inventory(root: Path, limits: BridgeLimits) -> tuple[tuple[str, bytes], ...]:
    """Bound counts/sizes before reading; never follow links or materialize rglob."""
    pending = [root]
    paths: list[tuple[str, int]] = []
    entries = total = 0
    while pending:
        directory = pending.pop()
        with os.scandir(directory) as stream:
            for entry in stream:
                entries += 1
                if entries > limits.max_files * 2:
                    raise ValueError('bridge directory budget exceeded')
                relative = Path(entry.path).relative_to(root).as_posix()
                ShowcaseFile(relative, '0' * 64, 0)
                info = entry.stat(follow_symlinks=False)
                if (stat.S_ISLNK(info.st_mode) or getattr(info, 'st_file_attributes', 0) & 0x400
                        or len(relative.split('/')) > 4):
                    raise ValueError('unsafe bridge output')
                if stat.S_ISDIR(info.st_mode):
                    pending.append(Path(entry.path))
                    continue
                if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1
                        or info.st_size > limits.max_member_bytes
                        or Path(relative).suffix not in ('.mid', '.wav', '.json')):
                    raise ValueError('nonregular, unallowlisted or over-budget bridge output')
                total += info.st_size
                paths.append((relative, info.st_size))
                if len(paths) > limits.max_files or total > limits.max_total_bytes:
                    raise ValueError('bridge count or total byte budget exceeded')
    _names([name for name, _ in paths])
    result = []
    total_frames = 0
    for name, size in sorted(paths):
        data = read_relative(root, name, limit=limits.max_member_bytes)
        if len(data) != size:
            raise ValueError('bridge output changed during capture')
        if name.endswith('.json'):
            # Backend sidecars remain private. Parse and inspect their execution
            # identity, but do not apply public-provenance path/secret rules to
            # data that is represented only by digest in the exported inventory.
            _check_backend(load_json(data))
        elif name.endswith('.wav'):
            # The supported pin emits FLOAT WAVs with libsndfile PEAK timestamps.
            # Preserve those original evidence bytes rather than rewriting them.
            _, frames = _wav(data, allow_peak_timestamp=True)
            if not 0 < frames <= limits.max_wav_frames:
                raise ValueError('bridge WAV frame budget exceeded')
            total_frames += frames
            if total_frames > limits.max_total_wav_frames:
                raise ValueError('bridge total WAV frame budget exceeded')
            # DSP loads only for an accepted, bounded execution, never probing.
            import io
            import numpy as np
            import soundfile as sf
            samples, _ = sf.read(io.BytesIO(data), always_2d=True)
            if not np.isfinite(samples).all():
                raise ValueError('nonfinite bridge WAV samples')
        else:
            _public_midi(data)
        result.append((name, data))
    if not total_frames:
        raise ValueError('supported bridge emitted no bounded WAV audio')
    return tuple(result)


def capture_bridge(inputs: ShowcaseInputs, *, output_name: str = 'bridge-run',
                   limits: BridgeLimits = BridgeLimits()) -> BridgeCapture:
    """Run only the accepted m2a backend against the snapshotted RenderPackage.

    Raw backend JSON is checked but never exported as public provenance. A bounded
    complete inventory of original digests binds it; only verified MIDI/WAV bytes
    and our allowlisted provenance projection cross into the showcase.
    """
    from aimusic.audio.showcase_matrix import ShowcaseInputs, _fresh

    if type(inputs) is not ShowcaseInputs:
        raise ValueError('prepared RenderPackage showcase inputs required')
    inputs.verify()
    limits.__post_init__()
    probe = probe_bridge()
    if probe.identity is None:
        return BridgeCapture(BridgeRecord('unavailable', probe.reason, EXPECTED_PIN, INSTALL_HINT, ()), ())
    ShowcaseFile(output_name, '0' * 64, 0)
    if '/' in output_name:
        raise ValueError('bridge output name must be a single private directory')
    output = _fresh(inputs.work_root / output_name)
    from aimusic.audio.bridge import _default_pipeline_config, _run_m2a
    from aimusic.core.render_package import load_render_package

    package = load_render_package(inputs.package_root)
    config = _default_pipeline_config()
    config['stages']['expressivization'] = False
    config['render']['allow_simple_fallback'] = False
    config['budget'] = {'max_endpoint_calls': 0, 'max_usd_estimate': 0}
    # The pin uses its own simple backend, never aimusic's native replacement.
    config['paths']['cache_dir'] = str(_fresh(inputs.work_root / (output_name + '-cache')))
    config['paths']['output_dir'] = str(output)
    before: tuple[tuple[str, bytes], ...] | None = None

    def validate(directory: Path) -> None:
        nonlocal before
        before = _inventory(directory, limits)
        contents = dict(before)
        for name in ('score.mid', 'structure.json'):
            if contents.get(name) != read_relative(inputs.package_root, name):
                raise ValueError('bridge source copy changed')

    # Calling the m2a-only bridge deliberately bypasses ambient backend selection.
    returned = _run_m2a(package, config, output, validate_output=validate)
    if returned != output or before is None:
        raise ValueError('bridge capture path or validation was substituted')
    inventory = _inventory(output, limits)
    if before != inventory:
        raise ValueError('bridge output changed after bounded validation')
    if probe_bridge() != probe:
        raise ValueError('installed bridge identity changed during execution')
    inputs.verify()
    files = {f'bridge/{name}': data for name, data in inventory if name.endswith(('.mid', '.wav'))}
    original_files = [{'path': name, 'sha256': hashlib.sha256(data).hexdigest(), 'size': len(data)}
                      for name, data in inventory]
    public_config = {key: value for key, value in config.items() if key != 'paths'}
    public_config['paths'] = {'soundfont': None, 'reference_corpus': []}
    provenance = {
        'schema': 'aimusic.showcase-bridge/1', 'backend': 'm2a',
        'distribution': probe.identity.to_dict(), 'config': public_config,
        'runtime': runtime_identity(), 'tuning_route': 'direct_12',
        'invocation': logical_invocation(inputs).to_dict(),
        'source': {'package_sha256': package.content_hash, 'source_sha256': package.source_hash,
                   'midi_sha256': hashlib.sha256(read_relative(inputs.package_root, 'score.mid')).hexdigest()},
        'inventory': original_files,
    }
    _public_json(provenance)
    files['bridge/provenance.json'] = BridgeProvenance.from_dict(provenance).to_bytes()
    references = tuple(ShowcaseFile(name, hashlib.sha256(data).hexdigest(), len(data))
                       for name, data in sorted(files.items()))
    record = BridgeRecord('demonstrated', 'supported_pinned_bridge', EXPECTED_PIN, INSTALL_HINT, references)
    return BridgeCapture(record, tuple(sorted(files.items())))


__all__ = ['EXPECTED_PIN', 'BridgeLimits', 'BridgeCapture', 'BridgeIdentity', 'BridgeProbe',
           'capture_bridge', 'probe_bridge']
