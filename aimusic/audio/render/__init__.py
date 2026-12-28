"""Deterministic stem rendering; policy imports do not load a renderer or DSP."""
from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from aimusic.audio.render.simple_r import render_stem
    from aimusic.audio.render.stems import render_role_stems

__all__ = ['render_role_stems', 'render_stem']


def __getattr__(name: str) -> Any:
    modules = {'render_stem': 'simple_r', 'render_role_stems': 'stems'}
    if name not in modules:
        raise AttributeError(name)
    return getattr(importlib.import_module(f'aimusic.audio.render.{modules[name]}'), name)
