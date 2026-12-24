"""Transparent showcase graph contracts; synthetic metadata and media only."""
from __future__ import annotations

import hashlib
import io
import struct
from typing import Any, Literal
import wave

from aimusic.audio.showcase_model_v1 import (
    MATRIX_REVISION, REQUIRED_CONDITIONS, REQUIRED_LIMITATIONS, AssetRecord, BridgeRecord,
    ConditionRecord, EvidenceRecord, InvocationRecord, OutputRecord,
    RenderRecord, Showcase, ShowcaseFile, SourceRecord, canonical_bytes,
)


MatrixRevision = Literal['aimusic.showcase-matrix/1', 'aimusic.showcase-matrix/2']
OutputKind = Literal['rough_mix', 'role_stem', 'click', 'expressive_midi',
                     'groove_diff', 'tuning_report']
EvidenceState = Literal['passed', 'failed', 'event_only', 'unmeasured', 'excluded',
                        'not_applicable']


def file(path: str = 'a', data: bytes = b'x') -> ShowcaseFile:
    return ShowcaseFile(path, hashlib.sha256(data).hexdigest(), len(data))


def wav_bytes() -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, 'wb') as stream:
        stream.setparams((1, 2, 8000, 80, 'NONE', 'not compressed'))
        stream.writeframes(struct.pack('<80h', *([1024] * 80)))
    return buffer.getvalue()


CODE_REVISION = 'audio-sha256:' + 'e' * 64


def invocation(asset: AssetRecord, package: str = 'd' * 64,
               matrix_revision: str = MATRIX_REVISION) -> InvocationRecord:
    recipe = hashlib.sha256(canonical_bytes({'matrix_revision': matrix_revision,
                                            'package_sha256': package, 'asset': asset})).hexdigest()
    return InvocationRecord('aimusic.audio.showcase', (
        'generate', '--package', '$PACKAGE', '--soundfont', '$SOUNDFONT',
        '--soundfont-license', '$SOUNDFONT_LICENSE', '--asset-name', asset.name,
        '--asset-approval-reference', asset.approval_reference,
        '--work-root', '$WORK_ROOT', '--out', '$ARCHIVE',
    ), {'PACKAGE': package, 'SOUNDFONT': asset.soundfont_sha256,
        'SOUNDFONT_LICENSE': asset.license_sha256, 'WORK_ROOT': recipe, 'ARCHIVE': recipe})


def render_provenance(renderer: str, tuning: str, transform: str, asset: AssetRecord) -> dict[str, Any]:
    """Complete synthetic identities; never import the optional renderer to fake them."""
    config = {
        'render': {'backend': renderer, 'sample_rate': 8000, 'allow_simple_fallback': False,
                   'routing': {}, 'release_tail_sec': .25, 'mix_peak': .9},
        'stages': {name: name in ('analysis', 'render') for name in
                   ('analysis', 'expressivization', 'render', 'prompts', 'restyle', 'scoring', 'mixmaster')},
        'paths': {}, 'transformation': transform,
    }
    pitch = ({'subset': 'rpn0-2-semitones-v1', 'audio_pitch_accuracy': 'unmeasured',
              'notes': [{'track': 1, 'channel': 1, 'tick': 0, 'midi_note': 69, 'wheel': 0, 'hz': 440}]}
             if tuning == 'channel_pitch' else None)
    backend = {
        'application': 'native', 'renderer': renderer, 'fallback': False, 'code_revision': CODE_REVISION,
        'code': [{'module': 'orchestrator.py', 'sha256': 'e' * 64}],
        'renderers': [{
            'requested_backend': renderer, 'effective_backend': renderer, 'fallback_reason': None,
            'required_tuning': tuning, 'soundfont_sha256': asset.soundfont_sha256 if renderer == 'fluidsynth' else None,
            'source_track_index': 1, 'role': 'bass', 'role_source': 'inferred', 'tuning_evidence': pitch,
            'backend': {'name': renderer, 'version': 'synthetic-test', 'code_digest': 'e' * 64,
                        'native_versions': [['engine', 'synthetic-test']], 'settings': [],
                        'capabilities': {'tuning_modes': ['direct_12', 'channel_pitch'],
                                         'revision': 'synthetic-test/1', 'instrument_fidelity': True}},
        }],
    }
    return {'config': config, 'backend': backend,
            'runtime': {'python': '3.12', 'platform': 'test', 'dependencies': {'numpy': 'synthetic-test'}}}


def example(matrix_revision: MatrixRevision = MATRIX_REVISION) -> Showcase:
    asset = AssetRecord('Approved Synth', 'approved-local-manifest', 'a' * 64, 100, 'b' * 64)
    sources = tuple(SourceRecord(name, ('render_package' if name == 'package-12' else
                                        'imported_midi' if name == 'imported-12' else 'fixture'),
                                 (file(f'sources/{name}/source.mid'),
                                  *((file(f'sources/{name}/expected.json'),)
                                    if name in ('reference-19', 'multitrack-19') else ())),
                                 {'midi_sha256': file().sha256,
                                  **({'package_sha256': 'd' * 64} if name == 'package-12' else {}),
                                  **({'intent_sha256': file().sha256}
                                     if name in ('reference-19', 'multitrack-19') else {}),
                                  'edo': 19 if '19' in name else 12})
                    for name in ('fixture-12', 'package-12', 'imported-12',
                                 'reference-19', 'multitrack-19'))
    renders = []
    conditions = []
    for name in REQUIRED_CONDITIONS:
        source = ('package-12' if name == 'package-12' else
                  'imported-12' if name == 'imported-12' else
                  'reference-19' if name in ('reference-19', 'flattened-12-control') else
                  'multitrack-19' if name == 'multitrack-19' else 'fixture-12')
        classification: Literal['admitted', 'rejected_control'] = (
            'rejected_control' if name == 'flattened-12-control' else 'admitted')
        wav = file(f'media/{name}/rough_mix.wav', wav_bytes())
        event_tuning = ('channel_pitch' if name in ('reference-19', 'multitrack-19')
                        else 'direct_12')
        evidence = []
        for gate in ('integrity', 'source_identity', 'backend_asset', 'finite_audio',
                     'alignment', 'bounded_peak', 'expected_signal', 'events', 'routing'):
            observations = ({'stems': [{'required_tuning': event_tuning}]}
                            if gate == 'events' else {})
            evidence.append(EvidenceRecord(gate, 'event_only' if gate == 'events' else 'passed',
                                           'recomputed', 'showcase-test/1', (wav,), observations))
        evidence_states: tuple[tuple[str, EvidenceState], ...] = (
            ('reconciliation', 'passed' if name == 'package-12' else 'not_applicable'),
            ('controlled_tuning', 'passed' if name == 'reference-19' else
             'failed' if name == 'flattened-12-control' else 'not_applicable'),
            ('negative_control', 'passed' if name == 'flattened-12-control'
             else 'not_applicable'),
            ('expressive_midi_diff', 'passed' if name in ('groove-on', 'light-cleanup')
             else 'not_applicable'),
            ('mix_attenuation', 'passed'),
        )
        for gate, state in evidence_states:
            measured = state in ('passed', 'failed')
            gate_observations: dict[str, Any] = (
                {'coverage': 1, 'p95_abs_cents': 2 if name == 'reference-19' else 30}
                if gate == 'controlled_tuning' and measured else {})
            evidence.append(EvidenceRecord(gate, state, 'recomputed',
                                           'showcase-test/1' if measured else None,
                                           (wav,) if measured else (), gate_observations))
        for metric in ('polyphonic_f0', 'rhythm_scorer', 'note_scorer'):
            evidence.append(EvidenceRecord(metric, 'unmeasured', 'not implemented', None, (), {}))
        for metric in ('role_recognizability', 'aesthetic_groove', 'clap', 'fad', 'restyle',
                       'mastering', 'paid_services', 'production_quality'):
            evidence.append(EvidenceRecord(metric, 'excluded', 'not claimed', None, (), {}))
        output_kinds: list[OutputKind] = ['rough_mix']
        if name == 'fluidsynth-12':
            output_kinds += ['role_stem', 'click']
        if name in ('groove-on', 'light-cleanup'):
            output_kinds += ['expressive_midi', 'groove_diff']
        if name in ('reference-19', 'flattened-12-control'):
            output_kinds += ['tuning_report']
        outputs = []
        for kind in output_kinds:
            if kind == 'rough_mix':
                outputs.append(OutputRecord(kind, wav, None, 8000, 80))
            elif kind in ('role_stem', 'click'):
                output_wav = file(f'media/{name}/{kind}.wav', wav_bytes())
                outputs.append(OutputRecord(kind, output_wav,
                                            'bass' if kind == 'role_stem' else None, 8000, 80))
            else:
                suffix = 'mid' if kind == 'expressive_midi' else 'json'
                outputs.append(OutputRecord(kind, file(f'evidence/{name}/{kind}.{suffix}'),
                                            None, None, None))
        transformation = ('groove' if name == 'groove-on' else
                          'light_cleanup' if name == 'light-cleanup' else
                          'flattened_control' if name == 'flattened-12-control' else 'none')
        provenance = render_provenance('simple' if name == 'simple-12' else 'fluidsynth',
                                       event_tuning, transformation, asset)
        render = RenderRecord(name, source, classification, invocation(asset, matrix_revision=matrix_revision),
                              provenance['config'], provenance['runtime'], provenance['backend'],
                              'channel_pitch' if name in ('reference-19', 'multitrack-19') else 'direct_12',
                              tuple(outputs), tuple(evidence))
        renders.append(render)
        conditions.append(ConditionRecord(name, classification, name))
    return Showcase('aimusic.showcase/1', matrix_revision, CODE_REVISION, asset,
                    sources, tuple(renders), tuple(conditions),
                    BridgeRecord('unavailable', 'not_installed', '46b3dfe',
                                 "pip install -e '.[audio-bridge]'", ()), REQUIRED_LIMITATIONS)
