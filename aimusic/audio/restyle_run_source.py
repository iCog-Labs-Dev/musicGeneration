"""Independent run source/chunk derivation from retained native evidence.

No material, prompt or chunk producer is called. PCM conversion here is a byte
custody check, not a scorer DSP or provider invocation.
"""
from __future__ import annotations

import json
import struct
from typing import Any, Mapping

from aimusic.audio.midi_events import MidiEvents
from aimusic.audio.render.tuning import required_tuning
from aimusic.audio.restyle_cache_reconstruction import encode_wave, wave_evidence
from aimusic.audio.restyle_cache_validation import canonical, digest


def validate_run_source(row: dict[str, Any], source: Any, targets: bytes,
                        inputs: Mapping[str, bytes], structure: dict[str, Any]) -> None:
    graph, plan = row['graph'], row['plan']
    ref = graph['source']
    path = ref['path']
    analysis = source.graph['analyses'][path]
    index = analysis['source_track_index']
    if index is None:
        raise ValueError('M3 graph source must be an isolated original stem')
    artifact = next(a for a in source.artifacts if a.path == path)
    tuning = next(m.to_dict() for m in artifact.metrics if m.name == 'tuning')
    renderer = json.loads(inputs[source.request.render_manifest.path])
    modes = {r['required_tuning'] for r in renderer['renderers'] if r['source_track_index'] == index}
    # Independently apply the established strongest MIDI requirement classifier
    # to both original and renderer bytes; prompt facts cannot downgrade it.
    for name in ('original/source.mid', source.request.reference.path):
        isolated = MidiEvents.from_bytes(inputs[name]).isolate_tracks()[index]
        modes.add(required_tuning(isolated, {}, source_track_index=index, drums=ref['role'] == 'drums'))
    if modes - {'direct_12', 'channel_pitch'}:
        raise ValueError('unsupported retained source tuning requirement')
    pcm = analysis['pcm']
    base = {'role': ref['role'], 'source_sha256': ref['sha256'], 'sample_rate': pcm['sample_rate'],
            'total_frames': pcm['frames']}
    if tuning['observations']['intent'] is not None:
        report = tuning['observations']['report']
        if tuning['state'] != 'passed' or not tuning['required'] or report is None:
            raise ValueError('controlled source requires complete measured tuning')
        windows = [w['window'] for w in report['windows']]
        material = {**base, 'tuning_requirement': 'channel_pitch', 'frequency_evidence': 'controlled_monophonic_audio',
                    'required_windows': windows, 'tuning_config': report['config'], 'tuning_report': report,
                    'tuning_source_sha256': ref['sha256']}
    else:
        notes = json.loads(targets)['notes']
        if 'channel_pitch' in modes or any(n['pitch_mode'] not in ('direct_12', 'percussion')
                                           for n in notes if n['source_track_index'] == index):
            raise ValueError('uncontrolled source cannot be relabeled direct-12')
        material = {**base, 'tuning_requirement': 'direct_12', 'frequency_evidence': 'unmeasured',
                    'required_windows': [], 'tuning_config': {'min_hz': 40., 'max_hz': 2000., 'min_confidence': .9,
                                                            'min_rms': 1e-5, 'max_tone_cents': 5.,
                                                            'max_mean_cents': 15., 'max_p95_cents': 15.},
                    'tuning_report': None, 'tuning_source_sha256': None}
    if canonical(row['source_evidence']) != canonical(material):
        raise ValueError('submitted material differs from independently derived source evidence')
    wav = inputs[path]
    native, samples = wave_evidence(wav, {'sample_rate': pcm['sample_rate'], 'channels': pcm['channels'],
                                        'expected_frames': pcm['frames']}, native=True)
    width = pcm['channels'] * native['sample_width']
    for chunk, request, prompt in zip(plan['chunks'], row['requests'], row['prompts']):
        start, end = chunk['source_start_frame'], chunk['source_end_frame']
        sliced = samples[start * width:end * width]
        if native['sample_width'] == 4:
            quantized = bytearray()
            for (value,) in struct.iter_unpack('<f', sliced):
                quantized.extend(struct.pack('<h', min(32767, max(-32768, round(value * 32768)))))
            submitted = encode_wave(bytes(quantized), pcm['sample_rate'], pcm['channels'])
        else:
            submitted = wav if start == 0 and end == pcm['frames'] else encode_wave(sliced, pcm['sample_rate'], pcm['channels'])
        if (request['source_sha256'] != digest(submitted) or request['source_size'] != len(submitted)
                or request['sample_rate'] != pcm['sample_rate'] or request['channels'] != pcm['channels']
                or request['expected_frames'] != end - start or request['output_format'] != 'wav'
                or request['duration_seconds'] != (end - start) / pcm['sample_rate']):
            raise ValueError('submitted request differs from exact original source chunk bytes/range/format')
        lo, hi = start / pcm['sample_rate'], end / pcm['sample_rate']
        tempos = [r for r in structure['tempo_map'] if r[0] <= lo]
        meters = [r for r in structure['meter'] if r[0] <= chunk['start_bar']]
        if (not tempos or not meters or any(lo < r[0] < hi for r in structure['tempo_map'])
                or any(chunk['start_bar'] < r[0] < chunk['end_bar'] for r in structure['meter'])):
            raise ValueError('prompt crosses ambiguous original tempo/meter')
        sections = [r for r in structure['sections'] if r['bars'][0] <= chunk['start_bar'] and chunk['end_bar'] <= r['bars'][1]]
        section = sections[0] if len(sections) == 1 else {}
        keys = [r for r in structure.get('key', []) if r[0] <= chunk['start_bar']]
        facts = prompt['facts']
        expected = {'tempo_bpm': float(tempos[-1][1]), 'meter': meters[-1][1], 'key': str(keys[-1][1]) if keys else None,
                    'section': section.get('label'), 'tension': section.get('tension')}
        if any(facts[k] != value for k, value in expected.items()):
            raise ValueError('prompt facts differ from original source structure')
