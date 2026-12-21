"""Strict, dependency-free records for transparent audio capability showcases."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields
import hashlib
import math
import re
from typing import Any, Final, Literal

from aimusic.audio.review_bundle import FileRef, GraphRecord, canonical_bytes
from aimusic.audio.review_identity import validate_render_identity


SCHEMA = 'aimusic.showcase/2'
MATRIX_REVISION: Final = 'aimusic.showcase-matrix/3'
REQUIRED_CONDITIONS = (
    'simple-12', 'fluidsynth-12', 'package-12', 'imported-12', 'groove-off',
    'groove-on', 'light-cleanup', 'reference-19', 'multitrack-19',
    'flattened-12-control',
)
REQUIRED_LIMITATIONS = (
    'mts', 'general_mpe', 'arbitrary_import_tuning', 'aesthetic_groove',
    'role_recognizability', 'rhythm_scorer', 'note_scorer', 'clap', 'fad',
    'restyle', 'mastering', 'paid_services', 'production_quality',
)
_OUTPUT_KINDS = (
    'rough_mix', 'role_stem', 'isolated_midi', 'click', 'expressive_midi',
    'groove_diff', 'tuning_report', 'bridge_output',
)
_SENSITIVE_KEYS = ('password', 'secret', 'token', 'credential', 'api_key', 'private_key',
                   'reviewer', 'assignment', 'finding', 'blind_map', 'soundfont_bytes')
_PRIVATE_NAMES = {'cache', 'caches', 'cache_dir', 'cache_manifest', 'license',
                  'reviewer', 'reviewers', 'assignments', 'findings', 'blind_map'}
_EVIDENCE_NAMES = (
    'integrity', 'source_identity', 'backend_asset', 'finite_audio', 'alignment',
    'bounded_peak', 'expected_signal', 'events', 'routing', 'reconciliation',
    'controlled_tuning', 'negative_control', 'expressive_midi_diff', 'mix_attenuation',
    'polyphonic_f0', 'rhythm_scorer', 'note_scorer', 'role_recognizability',
    'aesthetic_groove', 'clap', 'fad', 'restyle', 'mastering',
    'paid_services', 'production_quality',
)
_EXCLUDED_EVIDENCE = {
    'role_recognizability', 'aesthetic_groove', 'clap', 'fad', 'restyle',
    'mastering', 'paid_services', 'production_quality',
}
_UNMEASURED_EVIDENCE = {'polyphonic_f0', 'rhythm_scorer', 'note_scorer'}
_COMMON_PUBLIC_GATES = {
    'integrity', 'source_identity', 'backend_asset', 'finite_audio', 'alignment',
    'bounded_peak', 'expected_signal', 'events', 'routing',
}
_CONDITION_REQUIREMENTS = {
    'simple-12': ('fixture', 'simple', 'direct_12', 'none', {'rough_mix'}),
    'fluidsynth-12': ('fixture', 'fluidsynth', 'direct_12', 'none',
                      {'rough_mix', 'role_stem', 'click'}),
    'package-12': ('render_package', 'fluidsynth', 'direct_12', 'none', {'rough_mix'}),
    'imported-12': ('imported_midi', 'fluidsynth', 'direct_12', 'none', {'rough_mix'}),
    'groove-off': ('fixture', 'fluidsynth', 'direct_12', 'none', {'rough_mix'}),
    'groove-on': ('fixture', 'fluidsynth', 'direct_12', 'groove',
                  {'rough_mix', 'expressive_midi', 'groove_diff'}),
    'light-cleanup': ('fixture', 'fluidsynth', 'direct_12', 'light_cleanup',
                      {'rough_mix', 'expressive_midi', 'groove_diff'}),
    'reference-19': ('fixture', 'fluidsynth', 'channel_pitch', 'none',
                     {'rough_mix', 'tuning_report'}),
    'multitrack-19': ('fixture', 'fluidsynth', 'channel_pitch', 'none', {'rough_mix'}),
    'flattened-12-control': ('fixture', 'fluidsynth', 'direct_12', 'flattened_control',
                             {'rough_mix', 'tuning_report'}),
}
# Fixed presentation vocabulary is part of the graph, never page-only prose.
CONDITION_EXPLANATIONS = {
    'simple-12': ('Additive synthesis of the shared 12-EDO score.',
                  'Provides the renderer baseline.'),
    'fluidsynth-12': ('SoundFont rendering with separate instrument stems and a timing click.',
                      'Provides the full 12-EDO listening comparator.'),
    'package-12': ('Rendering a supplied composer score with planner reconciliation.',
                    'Exercises the RenderPackage input route, not the controlled tuning pair.'),
    'imported-12': ('Rendering the same supplied MIDI with inferred roles.',
                     'Exercises the imported MIDI input route without planner metadata.'),
    'groove-off': ('Untreated timing in the shared 12-EDO score.',
                   'Provides the timing-treatment baseline.'),
    'groove-on': ('Recorded groove changes to note timing.',
                  'Makes the timing transformation inspectable beside its untreated baseline.'),
    'light-cleanup': ('Recorded light cleanup following groove expression.',
                      'Separates cleanup from untreated and groove-only timing.'),
    'reference-19': ('The shared lead progression in 19-EDO with measured steady-note windows.',
                     'Checks bounded tuning preservation against intended frequencies.'),
    'multitrack-19': ('The shared full arrangement with independent channel pitch controls.',
                      'Provides the 19-EDO listening comparator and event checks.'),
    'flattened-12-control': ('The reference with pitch wheels zeroed, tested against original 19-EDO targets.',
                             'Checks that incorrect tuning is rejected rather than admitted.'),
}
SOURCE_CONDITIONS = {
    name: name if name in ('package-12', 'imported-12', 'reference-19', 'multitrack-19',
                          'flattened-12-control') else 'fixture-12'
    for name in REQUIRED_CONDITIONS
}

_DRIVE = re.compile(r'^[A-Za-z]:[\\/]')
_SAFE_PATH = re.compile(r'[A-Za-z0-9][A-Za-z0-9._/-]{0,255}')

_TUNING_REPORT_FIELDS = {
    'windows', 'sample_rate', 'config', 'controlled', 'passed', 'failures',
    'coverage', 'mean_abs_cents', 'p95_abs_cents', 'evidence',
    'polyphonic_accuracy', 'method', 'range_tolerance_bin_fraction',
}
_TUNING_CONFIG_FIELDS = {
    'min_hz', 'max_hz', 'min_confidence', 'min_rms', 'max_tone_cents',
    'max_mean_cents', 'max_p95_cents',
}
_TUNING_WINDOW_FIELDS = {
    'window', 'measured_hz', 'confidence', 'exclusion', 'coverage', 'absolute_cents',
}
_TONE_WINDOW_FIELDS = {'name', 'start_sample', 'stop_sample', 'expected_hz', 'percussion'}


def _finite_number(value: Any) -> bool:
    return (not isinstance(value, bool) and isinstance(value, (int, float))
            and math.isfinite(value))


def _linear_percentile(values: list[float], quantile: float) -> float:
    ordered = sorted(values)
    index = quantile * (len(ordered) - 1)
    lower = math.floor(index)
    upper = math.ceil(index)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (index - lower)


def _validate_tuning_observations(value: Any, *, expected_pass: bool) -> None:
    """Validate the dependency-free public projection of ``TuningReport.to_dict``."""
    if not isinstance(value, Mapping) or set(value) != _TUNING_REPORT_FIELDS:
        raise ValueError('controlled tuning report fields invalid')
    config = value['config']
    windows = value['windows']
    sample_rate = value['sample_rate']
    failures = value['failures']
    if (not isinstance(config, Mapping) or set(config) != _TUNING_CONFIG_FIELDS
            or type(sample_rate) is not int or sample_rate <= 0
            or not isinstance(windows, (list, tuple)) or not windows
            or not isinstance(failures, (list, tuple))
            or any(not isinstance(item, str) or not item.strip() for item in failures)
            or value['controlled'] is not True
            or value['evidence'] != 'controlled_monophonic_audio'
            or value['polyphonic_accuracy'] != 'unmeasured'
            or value['method'] != 'interpolated-autocorrelation+hann-fft-v2'
            or value['range_tolerance_bin_fraction'] != .002):
        raise ValueError('controlled tuning report structure invalid')
    for name in _TUNING_CONFIG_FIELDS:
        if not _finite_number(config[name]):
            raise ValueError('controlled tuning configuration invalid')
    minimum, maximum = float(config['min_hz']), float(config['max_hz'])
    confidence_floor, rms_floor = float(config['min_confidence']), float(config['min_rms'])
    tone_limit = float(config['max_tone_cents'])
    mean_limit, p95_limit = float(config['max_mean_cents']), float(config['max_p95_cents'])
    if (not 0 < minimum < maximum < sample_rate / 2
            or not 0 < confidence_floor <= 1 or rms_floor <= 0
            or not 0 <= tone_limit <= 5 or not 0 <= mean_limit <= 15
            or not 0 <= p95_limit <= 15):
        raise ValueError('controlled tuning configuration invalid')
    errors: list[float] = []
    tone_errors: list[tuple[str, float]] = []
    names: set[str] = set()
    previous_stop = -1
    for row in windows:
        if not isinstance(row, Mapping) or set(row) != _TUNING_WINDOW_FIELDS:
            raise ValueError('controlled tuning window fields invalid')
        window = row['window']
        if not isinstance(window, Mapping) or set(window) != _TONE_WINDOW_FIELDS:
            raise ValueError('controlled tuning target window invalid')
        name, start, stop = window['name'], window['start_sample'], window['stop_sample']
        expected, measured = window['expected_hz'], row['measured_hz']
        confidence = row['confidence']
        if (not isinstance(name, str) or not name or name in names
                or type(start) is not int or type(stop) is not int
                or not 0 <= start < stop or start < previous_stop
                or window['percussion'] is not False
                or not _finite_number(expected) or float(expected) <= 0
                or not _finite_number(measured) or float(measured) <= 0
                or not _finite_number(confidence) or not confidence_floor <= float(confidence) <= 1
                or row['exclusion'] is not None or row['coverage'] != 1):
            raise ValueError('controlled tuning window is ineligible')
        uncertainty = .002 * sample_rate / (stop - start)
        if not minimum - uncertainty <= float(measured) <= maximum + uncertainty:
            raise ValueError('controlled tuning window is out of range')
        calculated = abs(1200 * (math.log2(float(measured)) - math.log2(float(expected))))
        observed = row['absolute_cents']
        if (not _finite_number(observed)
                or not math.isclose(float(observed), calculated, rel_tol=0, abs_tol=1e-9)):
            raise ValueError('controlled tuning window cents disagree with frequencies')
        errors.append(calculated)
        tone_errors.append((name, calculated))
        names.add(name)
        previous_stop = stop
    mean = sum(errors) / len(errors)
    p95 = _linear_percentile(errors, .95)
    if (value['coverage'] != 1
            or not _finite_number(value['mean_abs_cents'])
            or not _finite_number(value['p95_abs_cents'])
            or not math.isclose(float(value['mean_abs_cents']), mean, rel_tol=0, abs_tol=1e-9)
            or not math.isclose(float(value['p95_abs_cents']), p95, rel_tol=0, abs_tol=1e-9)
            or value['passed'] is not (not failures)):
        raise ValueError('controlled tuning report aggregates disagree with windows')
    calculated_pass = (not any(error > tone_limit + 1e-9 for error in errors)
                       and mean <= mean_limit + 1e-9 and p95 <= p95_limit + 1e-9)
    calculated_failures = [f'tone {name}: {error:.9g} cents > {config["max_tone_cents"]}'
                           for name, error in tone_errors if error > tone_limit + 1e-9]
    if mean > mean_limit + 1e-9:
        calculated_failures.append(
            f'mean: {mean:.9g} cents > {config["max_mean_cents"]}')
    if p95 > p95_limit + 1e-9:
        calculated_failures.append(
            f'p95: {p95:.9g} cents > {config["max_p95_cents"]}')
    if list(failures) != calculated_failures:
        raise ValueError('controlled tuning failures disagree with window evidence')
    if expected_pass:
        if value['passed'] is not True or failures or not calculated_pass:
            raise ValueError('controlled tuning reference did not pass')
    elif (value['passed'] is not False or not failures or calculated_pass
          or p95 <= 15 + 1e-9):
        raise ValueError('controlled tuning negative control did not fail the fixed P95 floor')


DEPENDENCIES = ('mido', 'numpy', 'pretty_midi', 'six', 'soundfile', 'cffi', 'pycparser',
                'pydantic', 'pydantic_core', 'annotated-types', 'typing_extensions',
                'typing-inspection', 'PyYAML')
_CONFIG_KEYS = {'schema', 'render', 'stages', 'paths', 'version', 'mode', 'code_version', 'edo',
                'groove', 'restyle', 'scoring', 'search', 'budget', 'mixmaster', 'transformation'}


def _allow_keys(value: Mapping[str, Any], allowed: set[str]) -> None:
    if not set(value) <= allowed:
        raise ValueError('unknown public provenance fields')


def _runtime(value: Mapping[str, Any]) -> None:
    _allow_keys(value, {'python', 'platform', 'dependencies'})
    if 'dependencies' in value:
        _allow_keys(value['dependencies'], set(DEPENDENCIES))
        for version in value['dependencies'].values():
            _text(version)


def _text(value: str, *, empty: bool = False) -> None:
    if (type(value) is not str or (not empty and not value.strip())
            or len(value) > 4096 or any(ord(c) < 32 for c in value)):
        raise ValueError('expected bounded text without controls')


def _sha(value: str) -> None:
    if type(value) is not str or not re.fullmatch(r'[0-9a-f]{64}', value):
        raise ValueError('expected lowercase SHA-256 digest')


def _unique(values: Any, label: str) -> None:
    rows = list(values)
    if len(rows) != len(set(rows)):
        raise ValueError(f'duplicate {label}')


def _public_json(value: Any, *, key: str = '') -> None:
    """Reject path/secret-shaped public metadata after Record has frozen JSON."""
    if isinstance(value, Mapping):
        for name, child in value.items():
            lowered = name.casefold()
            if any(word in lowered for word in _SENSITIVE_KEYS) or lowered in _PRIVATE_NAMES:
                raise ValueError('credential-like public metadata key')
            _public_json(name)
            _public_json(child, key=name)
    elif isinstance(value, (tuple, list)):
        for child in value:
            _public_json(child, key=key)
    elif isinstance(value, str):
        _text(value, empty=True)
        lowered = value.casefold()
        if (value.startswith(('/', '~', '\\')) or _DRIVE.match(value)
                or re.search(r'(?:^|[=\s])(?:/|~[/\\]|[A-Za-z]:[/\\]|\\\\)', value)):
            raise ValueError('absolute local path in public metadata')
        if re.search(r'(?i)(?:bearer\s+|(?:api[_-]?key|token|password|secret)\s*[=:])', value):
            raise ValueError('credential-bearing public text')
        if ('://' in value and ('@' in value.split('://', 1)[1].split('/', 1)[0]
                                or any(mark in lowered for mark in ('token=', 'key=', 'secret=')))):
            raise ValueError('credential-bearing public reference')


@dataclass(frozen=True)
class ShowcaseFile(FileRef):
    def validate(self) -> None:
        super().validate()
        if (not _SAFE_PATH.fullmatch(self.path) or any(c in self.path for c in '#?%:')
                or any(part in ('', '.', '..') for part in self.path.split('/'))):
            raise ValueError('showcase requires conservative portable member path')
        parts = self.path.casefold().split('/')
        if (parts[-1].endswith(('.sf2', '.sf3', '.sfb', '.dls'))
                or any(part.split('.')[0] in _PRIVATE_NAMES for part in parts)
                or any(word in part for part in parts for word in _SENSITIVE_KEYS)):
            raise ValueError('private or asset member forbidden in showcase')


@dataclass(frozen=True)
class AssetRecord(GraphRecord):
    name: str
    approval_reference: str
    soundfont_sha256: str
    soundfont_size: int
    license_sha256: str

    def validate(self) -> None:
        _text(self.name)
        _text(self.approval_reference)
        _sha(self.soundfont_sha256)
        _sha(self.license_sha256)
        if not 0 < self.soundfont_size <= 2 * 1024 * 1024 * 1024:
            raise ValueError('invalid bounded SoundFont size')
        _public_json(self.to_dict())


@dataclass(frozen=True)
class InvocationRecord(GraphRecord):
    module: str
    arguments: tuple[str, ...]
    variables: Mapping[str, Any]

    def validate(self) -> None:
        _text(self.module)
        if not self.arguments or len(self.arguments) > 128:
            raise ValueError('bounded command arguments required')
        for argument in self.arguments:
            _text(argument)
        if set(self.variables) != {'PACKAGE', 'SOUNDFONT', 'SOUNDFONT_LICENSE', 'WORK_ROOT', 'ARCHIVE'}:
            raise ValueError('complete fixed invocation bindings required')
        for name, digest in self.variables.items():
            if not re.fullmatch(r'[A-Z][A-Z0-9_]{0,31}', name):
                raise ValueError('invalid semantic variable')
            _sha(digest)
        used = set(re.findall(r'\$([A-Z][A-Z0-9_]*)', ' '.join(self.arguments)))
        if used != set(self.variables):
            raise ValueError('logical command variables must be exactly digest-bound')
        _public_json(self.to_dict())

    def validate_bindings(self, asset: AssetRecord, package_sha256: str,
                          matrix_revision: str = MATRIX_REVISION) -> None:
        """Bind every command variable to public inputs, including destination recipe."""
        recipe = hashlib.sha256(canonical_bytes({'matrix_revision': matrix_revision,
                                                'package_sha256': package_sha256, 'asset': asset})).hexdigest()
        expected = {'PACKAGE': package_sha256, 'SOUNDFONT': asset.soundfont_sha256,
                    'SOUNDFONT_LICENSE': asset.license_sha256, 'WORK_ROOT': recipe, 'ARCHIVE': recipe}
        if self.variables != expected:
            raise ValueError('invocation variables differ from source/asset records or recipe')


@dataclass(frozen=True)
class EvidenceRecord(GraphRecord):
    name: str
    state: Literal['passed', 'failed', 'event_only', 'unmeasured', 'excluded', 'not_applicable']
    reason: str
    method: str | None
    files: tuple[ShowcaseFile, ...]
    observations: Mapping[str, Any]

    def validate(self) -> None:
        _text(self.name)
        _text(self.reason)
        if self.name not in _EVIDENCE_NAMES:
            raise ValueError('unsupported evidence name')
        if self.name in _EXCLUDED_EVIDENCE and self.state != 'excluded':
            raise ValueError('unsupported evidence claim must remain excluded')
        if self.name in _UNMEASURED_EVIDENCE and self.state not in ('unmeasured', 'excluded'):
            raise ValueError('unsupported metric must remain unmeasured or excluded')
        if self.state in ('passed', 'failed', 'event_only'):
            if self.method is None or not self.files:
                raise ValueError('measured evidence requires method and files')
            _text(self.method)
        elif self.method is not None or self.files or self.observations:
            raise ValueError('unmeasured evidence cannot carry measurements')
        _unique((item.path.casefold() for item in self.files), 'evidence path')
        _public_json(self.observations)


@dataclass(frozen=True)
class OutputRecord(GraphRecord):
    kind: Literal['rough_mix', 'role_stem', 'isolated_midi', 'click', 'expressive_midi',
                  'groove_diff', 'tuning_report', 'bridge_output']
    file: ShowcaseFile
    role: str | None
    sample_rate: int | None
    frames: int | None

    def validate(self) -> None:
        if self.kind not in _OUTPUT_KINDS:
            raise ValueError('invalid output kind')
        if self.role is not None:
            _text(self.role)
        audio = self.file.path.endswith('.wav')
        if audio != (self.sample_rate is not None and self.frames is not None):
            raise ValueError('audio outputs require rate and frame count')
        for value in (self.sample_rate, self.frames):
            if value is not None and (type(value) is not int or not 0 < value <= 2**31 - 1):
                raise ValueError('invalid bounded audio dimensions')


@dataclass(frozen=True)
class SourceRecord(GraphRecord):
    id: str
    kind: Literal['fixture', 'render_package', 'imported_midi']
    files: tuple[ShowcaseFile, ...]
    identity: Mapping[str, Any]

    def validate(self) -> None:
        _text(self.id)
        if not self.files or not self.identity:
            raise ValueError('source files and identity required')
        _unique((item.path.casefold() for item in self.files), 'source path')
        midi = [item for item in self.files if item.path.endswith('.mid')]
        _sha(self.identity.get('midi_sha256', ''))
        if len(midi) != 1 or midi[0].sha256 != self.identity['midi_sha256']:
            raise ValueError('source MIDI identity differs from referenced bytes')
        if self.kind == 'render_package':
            _sha(self.identity.get('package_sha256', ''))
        if self.kind == 'fixture':
            if self.identity.get('source_schema') != 'aimusic.listening-sources/3':
                raise ValueError('fixture requires current source schema')
            _sha(self.identity.get('composition_id', ''))
            intents = [item for item in self.files if item.path.endswith('/expected.json')]
            _sha(self.identity.get('intent_sha256', ''))
            if len(intents) != 1 or intents[0].sha256 != self.identity['intent_sha256']:
                raise ValueError('source intent identity differs from referenced bytes')
        _allow_keys(self.identity, {'midi_sha256', 'source_hash', 'package_hash', 'package_sha256',
                                    'structure_sha256', 'tuning_sha256', 'input_kind', 'edo',
                                    'intent_sha256', 'original_midi_sha256', 'package_members',
                                    'source_schema', 'composition_id'})
        _public_json(self.identity)


@dataclass(frozen=True)
class RenderRecord(GraphRecord):
    id: str
    source_id: str
    classification: Literal['admitted', 'rejected_control']
    invocation: InvocationRecord
    config: Mapping[str, Any]
    runtime: Mapping[str, Any]
    backend: Mapping[str, Any]
    tuning_route: Literal['direct_12', 'channel_pitch']
    outputs: tuple[OutputRecord, ...]
    evidence: tuple[EvidenceRecord, ...]

    def validate(self) -> None:
        _text(self.id)
        _text(self.source_id)
        if not self.outputs or not self.evidence:
            raise ValueError('render outputs and evidence required')
        _unique((output.file.path.casefold() for output in self.outputs), 'output path')
        _unique((item.name for item in self.evidence), 'evidence')
        renderer = self.backend.get('renderer')
        if renderer not in ('simple', 'fluidsynth') or self.backend.get('application') != 'native':
            raise ValueError('unsupported native backend identity')
        if self.backend.get('fallback') is not False:
            raise ValueError('showcase renderer fallback forbidden')
        configured = self.config.get('render', {}).get('backend')
        if configured != renderer:
            raise ValueError('configured and effective renderer differ')
        states = {item.name: item.state for item in self.evidence}
        if states.get('polyphonic_f0') != 'unmeasured':
            raise ValueError('polyphonic f0 must remain explicitly unmeasured')
        if states.get('production_quality') != 'excluded':
            raise ValueError('production quality must remain explicitly excluded')
        if set(states) != set(_EVIDENCE_NAMES):
            raise ValueError('complete fixed showcase evidence vocabulary required')
        for name in _COMMON_PUBLIC_GATES - {'events'}:
            if states[name] != 'passed':
                raise ValueError(f'public admission gate must pass: {name}')
        if states['events'] != 'event_only':
            raise ValueError('events must remain event-only public evidence')
        event = next(item for item in self.evidence if item.name == 'events')
        stems = event.observations.get('stems')
        if (not isinstance(stems, tuple) or not stems
                or any(not isinstance(row, Mapping)
                       or row.get('required_tuning') != ('direct_12' if row.get('role') == 'drums'
                                                       else self.tuning_route) for row in stems)):
            raise ValueError('event evidence must bind every stem to the tuning route')
        if states['mix_attenuation'] != 'passed':
            raise ValueError('attenuation-only mix evidence must pass')
        _allow_keys(self.config, _CONFIG_KEYS)
        _runtime(self.runtime)
        if set(self.backend) != {'application', 'renderer', 'fallback', 'code_revision', 'code', 'renderers'}:
            raise ValueError('complete native code and renderer provenance required')
        _text(self.backend['code_revision'])
        if not isinstance(self.backend['code'], tuple) or not self.backend['code']:
            raise ValueError('nonempty native code provenance required')
        for row in self.backend['code']:
            if not isinstance(row, Mapping) or set(row) != {'module', 'sha256'}:
                raise ValueError('unknown native code provenance fields')
            FileRef(row['module'], row['sha256'], 0)
            if not row['module'].endswith('.py'):
                raise ValueError('non-code native provenance')
        effective = {k: v for k, v in self.config.items() if k != 'transformation'}
        validate_render_identity(effective, {'requested_backend': 'native',
                                 'effective_backend': 'native', 'fallback_reason': None},
                                 self.runtime, self.backend['renderers'])
        _public_json((self.config, self.runtime, self.backend))


@dataclass(frozen=True)
class ConditionRecord(GraphRecord):
    id: str
    status: Literal['admitted', 'rejected_control']
    render_id: str
    demonstrates: str
    included_because: str

    @classmethod
    def fixed(cls, id: str, status: Literal['admitted', 'rejected_control'],
              render_id: str) -> ConditionRecord:
        if id not in CONDITION_EXPLANATIONS:
            raise ValueError('unknown showcase condition')
        return cls(id, status, render_id, *CONDITION_EXPLANATIONS[id])

    def validate(self) -> None:
        if self.id not in REQUIRED_CONDITIONS:
            raise ValueError('unknown showcase condition')
        _text(self.render_id)
        for value in (self.demonstrates, self.included_because):
            _text(value)
            if len(value) > 160 or len(value.split()) > 20:
                raise ValueError('condition explanation exceeds presentation budget')
        if (self.demonstrates, self.included_because) != CONDITION_EXPLANATIONS[self.id]:
            raise ValueError('condition explanations must match fixed vocabulary')


@dataclass(frozen=True)
class BridgeRecord(GraphRecord):
    status: Literal['demonstrated', 'unavailable']
    reason: str
    expected_pin: str
    install_hint: str
    outputs: tuple[ShowcaseFile, ...]

    def validate(self) -> None:
        for value in (self.reason, self.expected_pin, self.install_hint):
            _text(value)
        if (self.status == 'demonstrated') != bool(self.outputs):
            raise ValueError('bridge demonstrated status must match outputs')
        _unique((item.path.casefold() for item in self.outputs), 'bridge output')
        if self.status == 'demonstrated':
            names = {ref.path for ref in self.outputs}
            if ('bridge/provenance.json' not in names or not any(n.endswith('.wav') for n in names)
                    or not all(n.startswith('bridge/') for n in names)):
                raise ValueError('bridge demonstration requires public provenance and audio')
        _public_json(self.to_dict())


@dataclass(frozen=True)
class BridgeProvenance(GraphRecord):
    schema: Literal['aimusic.showcase-bridge/1']
    backend: Literal['m2a']
    distribution: Mapping[str, Any]
    config: Mapping[str, Any]
    runtime: Mapping[str, Any]
    tuning_route: Literal['direct_12']
    invocation: InvocationRecord
    source: Mapping[str, Any]
    inventory: tuple[ShowcaseFile, ...]

    def validate(self) -> None:
        identity = self.distribution
        if (set(identity) != {'distribution', 'version', 'url', 'commit_id', 'code_sha256'}
                or identity['distribution'] != 'midi2audio-generative'
                or identity['url'] != 'https://github.com/arsenylosev/midi2audio_generative.git'
                or not re.fullmatch('46b3dfe[0-9a-f]{33}', identity['commit_id'])):
            raise ValueError('unsupported bridge distribution identity')
        _text(identity['version'])
        _sha(identity['code_sha256'])
        if set(self.source) != {'package_sha256', 'source_sha256', 'midi_sha256'}:
            raise ValueError('unknown bridge source identity')
        for digest in self.source.values():
            _sha(digest)
        if self.invocation.variables.get('PACKAGE') != self.source['package_sha256']:
            raise ValueError('bridge invocation/source identity mismatch')
        _allow_keys(self.config, {'code_version', 'paths', 'stages', 'render', 'budget', 'clearml', 'groove'})
        stages = self.config.get('stages', {})
        if (dict(stages) != {'analysis': True, 'expressivization': False, 'render': True,
                            'prompts': False, 'restyle': False, 'scoring': False, 'mixmaster': False}
                or self.config.get('render', {}).get('backend') != 'simple'
                or self.config['render'].get('allow_simple_fallback') is not False):
            raise ValueError('unsupported bridge effective configuration')
        _runtime(self.runtime)
        if set(self.runtime) != {'python', 'platform', 'dependencies'}:
            raise ValueError('missing bridge runtime identity')
        _unique((ref.path.casefold() for ref in self.inventory), 'bridge inventory')
        if not self.inventory:
            raise ValueError('empty bridge inventory')
        midi = next((ref for ref in self.inventory if ref.path == 'score.mid'), None)
        if midi is None or midi.sha256 != self.source['midi_sha256']:
            raise ValueError('bridge source MIDI inventory mismatch')
        _public_json(self.to_dict())


@dataclass(frozen=True)
class Showcase(GraphRecord):
    schema: Literal['aimusic.showcase/2']
    matrix_revision: Literal['aimusic.showcase-matrix/3']
    code_revision: str
    asset: AssetRecord
    sources: tuple[SourceRecord, ...]
    renders: tuple[RenderRecord, ...]
    conditions: tuple[ConditionRecord, ...]
    bridge: BridgeRecord
    limitations: tuple[str, ...]

    def validate(self) -> None:
        _text(self.code_revision)
        _public_json(self.code_revision)
        if tuple(item.id for item in self.conditions) != REQUIRED_CONDITIONS:
            raise ValueError('conditions must match fixed ordered matrix')
        if self.limitations != REQUIRED_LIMITATIONS:
            raise ValueError('limitations must be complete and ordered')
        _unique((source.id for source in self.sources), 'source')
        _unique((render.id for render in self.renders), 'render')
        source_ids = {source.id for source in self.sources}
        sources = {source.id: source for source in self.sources}
        renders = {render.id: render for render in self.renders}
        if any(render.source_id not in source_ids for render in self.renders):
            raise ValueError('unknown source identity')
        package = self.package_source()
        if (len({c.render_id for c in self.conditions}) != len(self.conditions)
                or {c.render_id for c in self.conditions} != set(renders)):
            raise ValueError('complete one-to-one condition/render mapping required')
        if {r.source_id for r in self.renders} != source_ids:
            raise ValueError('unreferenced source outside required mapping')
        fixtures = [source for source in self.sources if source.kind == 'fixture']
        if len({source.identity['composition_id'] for source in fixtures}) != 1:
            raise ValueError('controlled sources must share composition identity')
        for render in self.renders:
            if render.backend['code_revision'] != self.code_revision:
                raise ValueError('root and render code revisions differ')
            render.invocation.validate_bindings(self.asset, package.identity['package_sha256'], self.matrix_revision)
            for row in render.backend['renderers']:
                if (row['effective_backend'] == 'fluidsynth'
                        and row['soundfont_sha256'] != self.asset.soundfont_sha256):
                    raise ValueError('renderer asset differs from public SoundFont identity')
        control = next(item for item in self.conditions if item.id == 'flattened-12-control')
        if control.status != 'rejected_control' or any(item.status == 'rejected_control'
                                                       for item in self.conditions[:-1]):
            raise ValueError('control classification invalid')
        for condition in self.conditions:
            if condition.render_id not in renders:
                raise ValueError('unknown render identity')
            render = renders[condition.render_id]
            if condition.status != render.classification:
                raise ValueError('condition/render classification mismatch')
            source_kind, renderer, tuning, transform, output_kinds = _CONDITION_REQUIREMENTS[condition.id]
            source = sources[render.source_id]
            render_config = render.config.get('render')
            stages = render.config.get('stages')
            if not isinstance(render_config, Mapping) or not isinstance(stages, Mapping):
                raise ValueError('condition lacks effective render/stage configuration')
            routing = render_config.get('routing')
            expected_route = {'default': renderer, 'microtonal': renderer}
            if (render_config.get('backend') != renderer
                    or render_config.get('allow_simple_fallback') is not False
                    or render_config.get('allow_environment_soundfont') is not False
                    or not isinstance(routing, Mapping)
                    or set(routing) != {'drums', 'bass', 'comping', 'lead'}
                    or any(route != expected_route for route in routing.values())
                    or render.backend.get('fallback') is not False
                    or any(row['requested_backend'] != renderer
                           or row['effective_backend'] != renderer
                           or row['fallback_reason'] is not None
                           for row in render.backend['renderers'])):
                raise ValueError(f'condition effective renderer configuration mismatch: {condition.id}')
            expressive = condition.id in ('groove-on', 'light-cleanup')
            if stages.get('expressivization') is not expressive:
                raise ValueError(f'condition expressivization configuration mismatch: {condition.id}')
            render_only_off = (condition.id == 'groove-off'
                               and render.config.get('schema') == 'aimusic.render-config/2')
            if condition.id in ('groove-off', 'groove-on', 'light-cleanup') and not render_only_off:
                groove = render.config.get('groove')
                cleanup = condition.id == 'light-cleanup'
                if not isinstance(groove, Mapping) or groove.get('light_cleanup') is not cleanup:
                    raise ValueError(f'condition cleanup configuration mismatch: {condition.id}')
            if source_kind == 'fixture':
                if source.id != SOURCE_CONDITIONS[condition.id]:
                    raise ValueError('condition source differs from fixed source mapping')
                expected_edo = 12 if source.id == 'fixture-12' else 19
                if source.identity.get('edo') != expected_edo:
                    raise ValueError('condition source temperament differs from intent')
            actual_outputs = {output.kind for output in render.outputs}
            if (sources[render.source_id].kind != source_kind
                    or render.backend.get('renderer') != renderer
                    or render.tuning_route != tuning
                    or render.config.get('transformation') != transform
                    or not output_kinds <= actual_outputs):
                raise ValueError(f'condition capability identity mismatch: {condition.id}')
            if (condition.id == 'imported-12'
                    and source.identity['midi_sha256'] != package.identity['midi_sha256']):
                raise ValueError('package-12 and imported-12 must use the same supplied MIDI')
            states = {item.name: item.state for item in render.evidence}
            expected_reconciliation = ('passed' if condition.id == 'package-12'
                                       else 'not_applicable')
            expected_expressive = ('passed' if condition.id in ('groove-on', 'light-cleanup')
                                   else 'not_applicable')
            expected_tuning = ('passed' if condition.id == 'reference-19' else
                               'failed' if condition.id == 'flattened-12-control' else
                               'not_applicable')
            expected_control = ('passed' if condition.id == 'flattened-12-control'
                                else 'not_applicable')
            if states['reconciliation'] != expected_reconciliation:
                raise ValueError('reconciliation evidence differs from condition')
            if states['expressive_midi_diff'] != expected_expressive:
                raise ValueError('expressive MIDI evidence differs from condition')
            if (states['controlled_tuning'] != expected_tuning
                    or states['negative_control'] != expected_control):
                raise ValueError('controlled tuning evidence differs from condition')
            if condition.id in ('reference-19', 'multitrack-19', 'flattened-12-control'):
                source = sources[render.source_id]
                intents = [item for item in source.files if item.path.endswith('/expected.json')]
                if (len(intents) != 1
                        or source.identity.get('intent_sha256') != intents[0].sha256):
                    raise ValueError('tuning condition lacks digest-bound source intent')
            if condition.id in ('reference-19', 'flattened-12-control'):
                tuning_evidence = next(item for item in render.evidence
                                        if item.name == 'controlled_tuning')
                expected_pass = condition.id == 'reference-19'
                _validate_tuning_observations(tuning_evidence.observations,
                                              expected_pass=expected_pass)
        refs = self.references()
        seen: dict[str, ShowcaseFile] = {}
        for ref in refs:
            if ref.sha256 in (self.asset.soundfont_sha256, self.asset.license_sha256):
                raise ValueError('SoundFont or license bytes cannot be archive members')
            key = ref.path.casefold()
            if key in seen and seen[key] != ref:
                raise ValueError('conflicting file references')
            seen[key] = ref

    def package_source(self) -> SourceRecord:
        """Resolve the sole supplied package through the authoritative condition."""
        try:
            condition = next(item for item in self.conditions if item.id == 'package-12')
            render = next(item for item in self.renders if item.id == condition.render_id)
            source = next(item for item in self.sources if item.id == render.source_id)
        except StopIteration as exc:
            raise ValueError('package-12 condition/render/source link required') from exc
        if (source.kind != 'render_package'
                or sum(item.kind == 'render_package' for item in self.sources) != 1):
            raise ValueError('package-12 must reference the sole render_package source')
        return source

    def references(self) -> tuple[ShowcaseFile, ...]:
        def walk(value: Any) -> list[ShowcaseFile]:
            if isinstance(value, ShowcaseFile):
                return [value]
            if isinstance(value, GraphRecord):
                return [item for field in fields(value) for item in walk(getattr(value, field.name))]
            if isinstance(value, tuple):
                return [item for child in value for item in walk(child)]
            return []
        return tuple(walk(self))


__all__ = [
    'SCHEMA', 'MATRIX_REVISION', 'REQUIRED_CONDITIONS', 'REQUIRED_LIMITATIONS',
    'CONDITION_EXPLANATIONS', 'SOURCE_CONDITIONS',
    'AssetRecord', 'BridgeProvenance', 'BridgeRecord', 'ConditionRecord', 'EvidenceRecord',
    'InvocationRecord', 'OutputRecord', 'RenderRecord', 'Showcase', 'ShowcaseFile',
    'SourceRecord', 'canonical_bytes',
]
