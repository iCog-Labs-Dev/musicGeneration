"""Symbolic command dependencies, loaded only when a symbolic handler runs."""
from aimusic.core.diagnostics import (
    RunManifest,
    SBDiagnostics,
    StructuralDiagnostics,
    TimelineEvent,
)
from aimusic.core.config import (
    DecodeConfig,
    EDOConfig,
    MicrotonalRendering,
    PlanConfig, PlanMethod,
    PriorWeights,
    SBConfig,
    SectioningStrategy,
    StyleConfig,
)
from aimusic.core.core_types import BeatState, Score, ScoreSection, ScoreValidationError
from aimusic.core.rng import RNGKey
from aimusic.core.vocab import (
    DEFAULT_GROOVE_FAMILIES, DEFAULT_METER_SIGNATURES, Vocabularies, build_default_vocabularies,
)
from aimusic.performance import audit_performance
from aimusic.planning.performance import Performance, performance_form
from aimusic.fusion_prog import FUSION_BASS_KICK_MODES, arrange_fusion_prog, fusion_track_mix
from aimusic.planning.plans import MethodARunConfig, MethodBRunConfig, PlanningSection, run_method_a, run_method_b
from aimusic.harmony import HARMONY_CHARTS, HarmonyChord, harmony_pulses
from aimusic.planning.fusion_comping import apply_fusion_comping_response
from aimusic.planning.fusion_development import (
    FUSION_FINALE_CHORD, FUSION_FINALE_FORM, develop_fusion_bass, develop_fusion_comping,
    develop_fusion_lead, resolve_fusion_finale,
)
from aimusic.planning.fusion_lead_form import (
    FusionLeadSection, apply_fusion_lead_form, parse_lead_form, schedule_lead_form,
)
from aimusic.planning.fusion_pentatonic import FUSION_PENTATONIC_MODES, apply_fusion_pentatonic
from aimusic.planning.fusion_vocabulary import FUSION_VOCABULARY_MODES, apply_fusion_vocabulary
from aimusic.planning.melodic_rules import MELODIC_RULE_CHARTS, apply_melodic_rules
from aimusic.progressive_rock import (
    DEFAULT_TEMPO, FORM_BEATS, METERS, MIX, PROG_FORMS, PROG_HARMONY,
    PROG_RHYTHM_MODES, compose_progressive_rock,
)
from aimusic.core.component_types import TrackInstrumentConfig
from aimusic.scoring.priors import NullPrior, Prior, validate_prior_compatibility
from aimusic.scoring.projected_prior import ProjectedCountPrior
from aimusic.core.protocols import ScoreRenderer, ScoreDecoder, TonalMetric
from aimusic.core.component_types import RenderRequest
from aimusic.app.components import ComponentConfig, create_components, decode_path, load_component_config
from aimusic.render.midi_adapter import MidiRenderSettings
from aimusic.planning.protocols import CandidateGenerator
from aimusic.scoring.tension import (
    compare_tension_curves,
    realized_tension_curve,
    target_tension_curve,
)
from aimusic.theory.edo import EDO


__all__ = ['RunManifest', 'SBDiagnostics', 'StructuralDiagnostics', 'TimelineEvent', 'DecodeConfig', 'EDOConfig', 'MicrotonalRendering', 'PlanConfig', 'PlanMethod', 'PriorWeights', 'SBConfig', 'SectioningStrategy', 'StyleConfig', 'BeatState', 'Score', 'ScoreSection', 'ScoreValidationError', 'RNGKey', 'DEFAULT_GROOVE_FAMILIES', 'DEFAULT_METER_SIGNATURES', 'Vocabularies', 'build_default_vocabularies', 'audit_performance', 'Performance', 'performance_form', 'FUSION_BASS_KICK_MODES', 'arrange_fusion_prog', 'fusion_track_mix', 'MethodARunConfig', 'MethodBRunConfig', 'PlanningSection', 'run_method_a', 'run_method_b', 'HARMONY_CHARTS', 'HarmonyChord', 'harmony_pulses', 'apply_fusion_comping_response', 'FUSION_FINALE_CHORD', 'FUSION_FINALE_FORM', 'develop_fusion_bass', 'develop_fusion_comping', 'develop_fusion_lead', 'resolve_fusion_finale', 'FusionLeadSection', 'apply_fusion_lead_form', 'parse_lead_form', 'schedule_lead_form', 'FUSION_PENTATONIC_MODES', 'apply_fusion_pentatonic', 'FUSION_VOCABULARY_MODES', 'apply_fusion_vocabulary', 'MELODIC_RULE_CHARTS', 'apply_melodic_rules', 'DEFAULT_TEMPO', 'FORM_BEATS', 'METERS', 'MIX', 'PROG_FORMS', 'PROG_HARMONY', 'PROG_RHYTHM_MODES', 'compose_progressive_rock', 'TrackInstrumentConfig', 'NullPrior', 'Prior', 'validate_prior_compatibility', 'ProjectedCountPrior', 'ScoreRenderer', 'ScoreDecoder', 'TonalMetric', 'RenderRequest', 'ComponentConfig', 'create_components', 'decode_path', 'load_component_config', 'MidiRenderSettings', 'CandidateGenerator', 'compare_tension_curves', 'realized_tension_curve', 'target_tension_curve', 'EDO']
