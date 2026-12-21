"""Declared producer runtime context; verification never imports its DSP stack."""
from __future__ import annotations

from contextvars import ContextVar, Token
import re
from typing import Any

_RUNTIME: ContextVar[dict[str, Any]] = ContextVar('fidelity_producer_runtime')


def producer_runtime() -> dict[str, Any]:
    return _RUNTIME.get()


def bind_runtime(value: Any) -> Token[dict[str, Any]]:
    fields = {'numpy', 'python', 'system', 'machine', 'implementation', 'dtype', 'soundfile', 'libsndfile'}
    if (not isinstance(value, dict) or set(value) != fields or value['dtype'] != 'float64'
            or any(not isinstance(v, str) or not v or any(ord(c) < 32 for c in v) for v in value.values())):
        raise ValueError('invalid declared producer runtime')
    for field in ('numpy', 'python', 'soundfile', 'libsndfile'):
        if re.fullmatch(r'[0-9]+(?:\.[0-9]+)+(?:[a-zA-Z0-9.+_-]*)', value[field]) is None:
            raise ValueError('invalid declared producer version')
    return _RUNTIME.set(dict(value))


def reset_runtime(token: Token[dict[str, Any]]) -> None:
    _RUNTIME.reset(token)
