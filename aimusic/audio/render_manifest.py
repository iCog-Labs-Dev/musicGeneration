"""Render-only manifest projection and explicit legacy read compatibility.

Neither current scoring settings nor execution/cache observations belong here.
Legacy manifests are read-only evidence, never upgraded in place or cache hits.
"""
from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
import math
from typing import Any

RENDER_SCHEMA = 'aimusic.render/2'
RENDER_CONFIG_SCHEMA = 'aimusic.render-config/2'
LEGACY_RENDER_SCHEMA = 'aimusic.render/1'  # Historical documents have no schema field.


def render_config_projection(config: dict[str, Any], *,
                             groove_spec: dict[str, Any] | None = None) -> dict[str, Any]:
    from aimusic.audio.config import normalize_routing
    render = normalize_routing(deepcopy(config.get('render', {})))
    for key, default in (('backend', 'simple'), ('sample_rate', 48000),
                         ('allow_simple_fallback', True), ('release_tail_sec', .25), ('mix_peak', .95)):
        render.setdefault(key, default)
    # Asset paths are display/selection inputs; resolved content is in renderers.
    render.pop('headless_palette', None)
    expressive = bool(config.get('stages', {}).get('expressivization', True))
    result: dict[str, Any] = {'schema': RENDER_CONFIG_SCHEMA, 'render': render,
                              'stages': {'render': True, 'expressivization': expressive}}
    if expressive:
        result['groove'] = {'spec': deepcopy(groove_spec if groove_spec is not None
                                           else config.get('groove', {}).get('spec', {})),
                            'light_cleanup': bool(config.get('groove', {}).get('light_cleanup', False))}
    return result


def validate_render_manifest(document: Any, *, allow_legacy: bool = True) -> str:
    """Validate an explicit wire version; return its identity, without mutation."""
    from aimusic.audio.review_identity import _sha, validate_render_identity
    if not isinstance(document, Mapping):
        raise ValueError('render manifest must be a mapping')
    schema = document.get('schema')
    legacy = schema is None
    if legacy and not allow_legacy:
        raise ValueError('legacy render manifest is not a migrated cache candidate')
    if not legacy and schema != RENDER_SCHEMA:
        raise ValueError('unknown render manifest schema')
    required = {'stem_layout_version', 'source', 'expressive_midi_sha256', 'analysis',
                'effective_config', 'application_backend', 'renderers', 'duration_sec',
                'release_tail_sec', 'code', 'runtime'}
    if not legacy:
        required |= {'schema', 'stage_identity_version', 'transformation'}
    if set(document) != required:
        raise ValueError('missing or unknown render manifest fields')
    config = document['effective_config']
    if not isinstance(config, Mapping) or (config.get('schema') == RENDER_CONFIG_SCHEMA) == legacy:
        raise ValueError('render manifest/config schema mismatch')
    validate_render_identity(config, document['application_backend'], document['runtime'], document['renderers'])
    if type(document['stem_layout_version']) is not int or document['stem_layout_version'] <= 0:
        raise ValueError('invalid stem layout version')
    source = document['source']
    if not isinstance(source, Mapping) or 'midi_sha256' not in source:
        raise ValueError('missing original source identity')
    for key, value in source.items():
        if key == 'input_kind':
            if value not in ('imported_midi', 'render_package'):
                raise ValueError('invalid original source kind')
        elif key in ('midi_sha256', 'source_hash', 'package_hash', 'structure_sha256', 'tuning_sha256'):
            _sha(value)
        else:
            raise ValueError('unknown original source identity')
    _sha(document['expressive_midi_sha256'])
    if not isinstance(document['analysis'], Mapping):
        raise ValueError('missing render analysis')
    for key in ('duration_sec', 'release_tail_sec'):
        value = document[key]
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError('invalid render duration/release tail')
    code = document['code']
    if not isinstance(code, Mapping) or not code:
        raise ValueError('missing render code identity')
    for name, digest in code.items():
        if (type(name) is not str or not name.endswith('.py') or name.startswith('/')
                or any(part in ('', '.', '..') for part in name.split('/')) or '\\' in name):
            raise ValueError('invalid code identity name')
        _sha(digest)
    if not legacy:
        if type(document['stage_identity_version']) is not int or document['stage_identity_version'] != 2:
            raise ValueError('unknown render stage identity version')
        transform = document['transformation']
        if not isinstance(transform, Mapping) or set(transform) != {
                'kind', 'original_midi_sha256', 'renderer_midi_sha256', 'diff_sha256'}:
            raise ValueError('invalid transformation identity')
        expected = ('light_cleanup' if config.get('groove', {}).get('light_cleanup') else 'groove') \
            if config['stages']['expressivization'] else 'none'
        if (transform['kind'] != expected or transform['original_midi_sha256'] != source['midi_sha256']
                or transform['renderer_midi_sha256'] != document['expressive_midi_sha256']):
            raise ValueError('transformation identities disagree')
        if expected == 'none':
            if transform['diff_sha256'] is not None or document['expressive_midi_sha256'] != source['midi_sha256']:
                raise ValueError('untransformed MIDI identity differs')
        else:
            _sha(transform['diff_sha256'])
    return LEGACY_RENDER_SCHEMA if legacy else RENDER_SCHEMA
