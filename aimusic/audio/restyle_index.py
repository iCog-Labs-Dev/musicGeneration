"""Create-only lookup pointers to response-bound cache envelopes.

The request-side identity cannot contain the as-yet unknown response digest.
A separate immutable pointer resolves it only after a complete cache commit.
Missing or damaged targets never trigger provider repair.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

from aimusic.audio.byte_publication import publish_bytes
from aimusic.audio.restyle_cache import (
    RestyleCacheEntry, RestyleCacheIdentity, _capture, _safe_directory,
    restore_entry, store_entry,
)
from aimusic.audio.restyle_cache_validation import canonical, digest, document, fields


def lookup(root: Path, stage: str, bindings: Mapping[str, Any], *,
           dependencies: Sequence[RestyleCacheEntry] = ()) -> RestyleCacheEntry | None:
    path = _safe_directory(root / 'restyle-index-v1') / (digest(canonical(bindings)) + '.json')
    if not path.exists() and not path.is_symlink():
        return None
    value = fields(document(_capture(path, 65536)), ('schema', 'stage', 'bindings', 'identity'))
    if value['schema'] != 'aimusic.audio.restyle-index/1' or value['stage'] != stage or value['bindings'] != bindings:
        raise ValueError('restyle lookup pointer identity changed')
    identity = RestyleCacheIdentity.from_dict(value['identity'])
    if identity.stage != stage:
        raise ValueError('restyle lookup pointer changed stage')
    entry = restore_entry(root, identity, dependencies=dependencies)
    if entry is None:
        raise ValueError('restyle lookup target is missing; automatic repair is forbidden')
    return entry


def store(root: Path, bindings: Mapping[str, Any], entry: RestyleCacheEntry) -> None:
    store_entry(root, entry)
    directory = _safe_directory(root / 'restyle-index-v1')
    directory.mkdir(mode=0o700, exist_ok=True)
    payload = canonical({'schema': 'aimusic.audio.restyle-index/1', 'stage': entry.envelope.identity.stage,
                         'bindings': dict(bindings), 'identity': entry.envelope.identity.to_dict()})
    path = directory / (digest(canonical(bindings)) + '.json')
    if path.exists() or path.is_symlink():
        if _capture(path, len(payload)) != payload:
            raise ValueError('restyle lookup pointer collision')
    else:
        publish_bytes(path, payload)


def store_result(root: Path, payload: bytes) -> None:
    """Retain the exact adapter result bound by the durable reservation journal."""
    directory = _safe_directory(root / 'restyle-results-v1')
    directory.mkdir(mode=0o700, exist_ok=True)
    path = directory / (digest(payload) + '.json')
    if path.exists() or path.is_symlink():
        if _capture(path, 65536) != payload:
            raise ValueError('restyle completed result changed')
    else:
        publish_bytes(path, payload)


def load_result(root: Path, identity: str) -> bytes:
    from aimusic.audio.restyle_cache_validation import sha
    sha(identity)
    directory = _safe_directory(root / 'restyle-results-v1')
    payload = _capture(directory / (identity + '.json'), 65536)
    if digest(payload) != identity:
        raise ValueError('restyle completed result changed')
    return payload


def store_assessment(root: Path, payload: bytes) -> None:
    """Only a bounded digest-only failed assessment; never report/audio bytes."""
    if len(payload) > 65536 or document(payload).get('state') not in ('failed', 'invalid'):
        raise ValueError('invalid private failed assessment')
    directory = _safe_directory(root / 'restyle-assessments-v1')
    directory.mkdir(mode=0o700, exist_ok=True)
    path = directory / (digest(payload) + '.json')
    if path.exists() or path.is_symlink():
        if _capture(path, 65536) != payload:
            raise ValueError('private failed assessment changed')
    else:
        publish_bytes(path, payload)
