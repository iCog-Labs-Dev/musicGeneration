"""Default decoder internals: spec structures, track generators and humanization."""

from aimusic.decoding.humanize import humanize_events
from aimusic.decoding.natural import (
    DecodeContext,
    build_decode_context,
    gen_bass,
    gen_comping,
    gen_drums,
    gen_lead,
)
from aimusic.decoding.structure import (
    DecodeWindow,
    GrooveGrid,
    beat_tension,
    groove_grid,
    tension_curve,
)

__all__ = [
    "DecodeContext",
    "DecodeWindow",
    "GrooveGrid",
    "beat_tension",
    "build_decode_context",
    "gen_bass",
    "gen_comping",
    "gen_drums",
    "gen_lead",
    "groove_grid",
    "humanize_events",
    "tension_curve",
]
