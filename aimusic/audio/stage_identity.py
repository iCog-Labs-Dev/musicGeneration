"""Versioned, declared stage dependencies, never a recursive audio-tree hash.

Shared configuration code is projected by owned definitions: adding scorer
validation to the loader must not invalidate upstream entries. Input/config
values are bound separately. Changes to stage wiring belong in spine.py.
"""
from __future__ import annotations

import ast
from copy import deepcopy
import hashlib
from pathlib import Path
from typing import Any

from aimusic.audio.render.registry import file_digest

SOURCE_ROOT = Path(__file__).resolve().parents[1]
STAGE_IDENTITY_VERSION = 2
_SHARED = (
    'audio/cache.py', 'audio/inputs.py', 'audio/manifest.py', 'audio/midi_events.py',
    'audio/spine.py', 'audio/from_midi.py', 'audio/from_score.py',
    'audio/analysis/reconcile.py', 'audio/analysis/from_midi.py',
    'audio/publication.py', 'audio/publication_records.py', 'audio/publication_bytes.py',
    'audio/publication_transaction.py', 'audio/publication_posix.py',
    'audio/publication_windows.py', 'audio/windows_native.py',
    'core/core_types.py', 'core/render_package.py', 'core/diagnostics.py',
)
STAGE_FILES = {
    'analysis': _SHARED,
    'expressivization': _SHARED + ('audio/groove/apply.py', 'audio/groove/spec.py',
                                 'audio/groove/publication.py'),
    'render': _SHARED + (
        'audio/render_manifest.py', 'audio/render/stems.py', 'audio/render/registry.py',
        'audio/render/simple_r.py', 'audio/render/fluidsynth_r.py',
        'audio/render/portable.py', 'audio/render/headless_r.py',
        'audio/render/socal.py', 'audio/render/woodwinds.py',
        'audio/render/tuning.py', 'audio/render/util.py', 'core/woodwinds.py',
    ),
}
_CONFIG_SYMBOLS = {
    'analysis': (),
    'expressivization': ('parse_yaml',),
    'render': ('_require_mapping', 'normalize_routing', '_absolute_path', 'resolve_soundfont'),
}


def _symbols_digest(path: Path, names: tuple[str, ...]) -> str:
    """Hash exact declared definitions, not unrelated loader/scorer branches."""
    text = path.read_text(encoding='utf-8')
    tree = ast.parse(text)
    nodes = {node.name: node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.ClassDef))}
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            nodes.update({node.name + '.' + method.name: method for method in node.body
                          if isinstance(method, ast.FunctionDef)})
    pieces: list[str] = []
    for name in names:
        node = nodes[name]
        pieces.extend(ast.get_source_segment(text, decorator) or '' for decorator in node.decorator_list)
        pieces.append(ast.get_source_segment(text, node) or '')
    source = '\n'.join(pieces)
    return hashlib.sha256(source.encode()).hexdigest()


def stage_code_identity(stage: str) -> dict[str, str]:
    result = {name: file_digest(SOURCE_ROOT / name) for name in STAGE_FILES[stage]}
    if _CONFIG_SYMBOLS[stage]:
        result['audio/config.py'] = _symbols_digest(SOURCE_ROOT / 'audio/config.py', _CONFIG_SYMBOLS[stage])
    helpers: tuple[str, ...] = ('Orchestrator._cached_stage', '_runtime_identity')
    if stage != 'render':
        helpers += ('Orchestrator._copy_stage_artifacts',)
    if stage == 'expressivization':
        helpers += ('Orchestrator._load_groove_spec',)
    result['audio/orchestrator.py'] = _symbols_digest(SOURCE_ROOT / 'audio/orchestrator.py', helpers)
    # The algorithm itself is shared; dependency declarations are reflected by
    # their exact resulting keys/digests rather than hashing unrelated tables.
    result['audio/stage_identity.py'] = _symbols_digest(Path(__file__), (
        '_symbols_digest', 'stage_code_identity', 'stage_config_projection', 'stage_identity'))
    return result


def stage_config_projection(stage: str, config: dict[str, Any], *,
                            groove_spec: dict[str, Any] | None = None) -> dict[str, Any]:
    if stage == 'analysis':
        return {'code_version': str(config.get('code_version', '0.1.0'))}
    if stage == 'expressivization':
        return {'code_version': str(config.get('code_version', '0.1.0')),
                'groove': deepcopy(groove_spec if groove_spec is not None else config.get('groove', {}).get('spec', {})),
                'light_cleanup': bool(config.get('groove', {}).get('light_cleanup', False))}
    if stage == 'render':
        from aimusic.audio.render_manifest import render_config_projection
        return render_config_projection(config, groove_spec=groove_spec)
    raise ValueError(f'unknown stage identity: {stage}')


def stage_identity(stage: str, config: dict[str, Any], *,
                   groove_spec: dict[str, Any] | None = None) -> dict[str, Any]:
    return {'stage_identity_version': STAGE_IDENTITY_VERSION, 'stage': stage,
            'code': stage_code_identity(stage),
            'config': stage_config_projection(stage, config, groove_spec=groove_spec)}
