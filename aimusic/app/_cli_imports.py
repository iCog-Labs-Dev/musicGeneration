"""Symbolic command dependencies, loaded only when a symbolic handler runs."""
from aimusic.app.components import ComponentConfig, create_components, load_component_config
from aimusic.app.generation import (
    METER_CHOICES,
    GenerateRequest,
    GenerationError,
    _build_edo,
    _build_track_instruments,
    generate,
    load_json_object,
    render_rough_mix,
)
from aimusic.core.component_types import RenderRequest
from aimusic.core.config import MicrotonalRendering
from aimusic.core.core_types import Score, ScoreValidationError
from aimusic.core.protocols import ScoreDecoder, ScoreRenderer, TonalMetric
from aimusic.core.vocab import DEFAULT_GROOVE_FAMILIES
from aimusic.fusion_prog import FUSION_BASS_KICK_MODES
from aimusic.harmony import HARMONY_CHARTS
from aimusic.planning.fusion_pentatonic import FUSION_PENTATONIC_MODES
from aimusic.planning.fusion_vocabulary import FUSION_VOCABULARY_MODES
from aimusic.planning.protocols import CandidateGenerator
from aimusic.progressive_rock import PROG_RHYTHM_MODES
from aimusic.render.midi_adapter import MidiRenderSettings

__all__ = [
    "CandidateGenerator",
    "ComponentConfig",
    "DEFAULT_GROOVE_FAMILIES",
    "FUSION_BASS_KICK_MODES",
    "FUSION_PENTATONIC_MODES",
    "FUSION_VOCABULARY_MODES",
    "GenerateRequest",
    "GenerationError",
    "HARMONY_CHARTS",
    "METER_CHOICES",
    "MicrotonalRendering",
    "MidiRenderSettings",
    "PROG_RHYTHM_MODES",
    "RenderRequest",
    "Score",
    "ScoreDecoder",
    "ScoreRenderer",
    "ScoreValidationError",
    "TonalMetric",
    "_build_edo",
    "_build_track_instruments",
    "create_components",
    "generate",
    "load_component_config",
    "load_json_object",
    "render_rough_mix",
]
