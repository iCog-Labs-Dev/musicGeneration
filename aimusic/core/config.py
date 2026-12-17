from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from math import isfinite
from typing import Optional, Sequence, Tuple


RegisterRange = Tuple[int, int]
ValueRange = Tuple[float, float]


def _require_int(name: str, value: int, *, minimum: Optional[int] = None) -> None:
    """Validate that *value* is an integer and optionally above a floor."""
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an int.")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}.")


def _require_real(name: str, value: float, *, minimum: Optional[float] = None) -> None:
    """Validate that *value* is a finite real number."""
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise TypeError(f"{name} must be a real number.")
    if not isfinite(float(value)):
        raise ValueError(f"{name} must be finite.")
    if minimum is not None and float(value) < minimum:
        raise ValueError(f"{name} must be >= {minimum}.")


def _coerce_non_empty_str_tuple(name: str, values: Sequence[str]) -> Tuple[str, ...]:
    items = tuple(values)
    if not items:
        raise ValueError(f"{name} must not be empty.")
    if any(not isinstance(item, str) or not item.strip() for item in items):
        raise ValueError(f"{name} entries must be non-empty strings.")
    return items


def _coerce_positive_int_tuple(name: str, values: Sequence[int]) -> Tuple[int, ...]:
    items = tuple(values)
    if not items:
        raise ValueError(f"{name} must not be empty.")
    for item in items:
        _require_int(name, item, minimum=1)
    return items


def _coerce_register_range(name: str, values: Sequence[int]) -> RegisterRange:
    items = tuple(values)
    if len(items) != 2:
        raise ValueError(f"{name} must contain exactly two integer bounds.")
    low, high = items
    _require_int(f"{name}[0]", low)
    _require_int(f"{name}[1]", high)
    if low >= high:
        raise ValueError(f"{name} lower bound must be < upper bound.")
    return int(low), int(high)


def _coerce_unit_range(name: str, values: Sequence[float]) -> ValueRange:
    items = tuple(values)
    if len(items) != 2:
        raise ValueError(f"{name} must contain exactly two numeric bounds.")
    low, high = float(items[0]), float(items[1])
    _require_real(f"{name}[0]", low, minimum=0.0)
    _require_real(f"{name}[1]", high, minimum=0.0)
    if high > 1.0:
        raise ValueError(f"{name} upper bound must be <= 1.0.")
    if low > high:
        raise ValueError(f"{name} lower bound must be <= upper bound.")
    return low, high


class MicrotonalRendering(Enum):
    """How to render non-12-EDO pitches to MIDI."""

    MPE = "mpe"
    MTS = "mts"


class SBBackend(Enum):
    """Numerical backend used by the Schrödinger Bridge solver."""

    NUMPY = "numpy"
    JAX = "jax"


class PlanMethod(Enum):
    """High-level generation plan selection."""

    METHOD_A = "method_a"
    METHOD_B = "method_b"


class SectioningStrategy(Enum):
    """Whether planning runs as one pass or in explicit sections."""

    SINGLE_PASS = "single_pass"
    SECTION_WISE = "section_wise"


class PriorFactorization(Enum):
    """How a learned prior consumes structural tokens.

    `FACTORIZED` is the default contract for EPIC 3 because it keeps the interface stable
    across vocabulary growth and avoids an exploding whole-state token space.
    """

    WHOLE_STATE = "whole_state"
    FACTORIZED = "factorized"
    MIXED = "mixed"


class PlaceholderPriorMode(Enum):
    """How the placeholder neural prior behaves before a real model is integrated."""

    NEUTRAL = "neutral"
    STRUCTURED = "structured"


@dataclass(frozen=True)
class EDOConfig:
    """Configuration for an Equal Division of the Octave (EDO) system."""

    n: int
    base_tuning: float = 60.0
    microtonal_rendering_method: MicrotonalRendering = MicrotonalRendering.MPE
    pitch_bend_range: int = 48

    def __post_init__(self) -> None:
        _require_int("n", self.n, minimum=1)
        _require_real("base_tuning", self.base_tuning)
        _require_int("pitch_bend_range", self.pitch_bend_range, minimum=1)
        if not isinstance(self.microtonal_rendering_method, MicrotonalRendering):
            raise TypeError("microtonal_rendering_method must be a MicrotonalRendering value.")


@dataclass(frozen=True)
class StyleConfig:
    """Style-specific vocabulary and register constraints."""

    allowed_meters: Tuple[str, ...] = ("4/4", "5/4", "7/4")
    subdivision_patterns: Tuple[int, ...] = (3, 4)
    groove_families: Tuple[str, ...] = ("straight", "syncopated")
    # ``None`` means "derive from the run EDO". Explicit sizes are accepted
    # only when they describe the same pitch-class space as that EDO.
    chord_vocabulary_size: Optional[int] = None
    key_vocabulary_size: Optional[int] = None
    bass_register: RegisterRange = (28, 52)
    comping_register: RegisterRange = (45, 72)
    lead_register: RegisterRange = (60, 88)
    typical_density_range: ValueRange = (0.25, 0.85)

    strict_phrase_grid: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.strict_phrase_grid, bool):
            raise TypeError("strict_phrase_grid must be a bool")
        object.__setattr__(
            self, "allowed_meters", _coerce_non_empty_str_tuple("allowed_meters", self.allowed_meters)
        )
        object.__setattr__(
            self,
            "subdivision_patterns",
            _coerce_positive_int_tuple("subdivision_patterns", self.subdivision_patterns),
        )
        object.__setattr__(
            self, "groove_families", _coerce_non_empty_str_tuple("groove_families", self.groove_families)
        )
        if self.chord_vocabulary_size is not None:
            _require_int("chord_vocabulary_size", self.chord_vocabulary_size, minimum=1)
        if self.key_vocabulary_size is not None:
            _require_int("key_vocabulary_size", self.key_vocabulary_size, minimum=1)
        object.__setattr__(
            self, "bass_register", _coerce_register_range("bass_register", self.bass_register)
        )
        object.__setattr__(
            self, "comping_register", _coerce_register_range("comping_register", self.comping_register)
        )
        object.__setattr__(
            self, "lead_register", _coerce_register_range("lead_register", self.lead_register)
        )
        object.__setattr__(
            self,
            "typical_density_range",
            _coerce_unit_range("typical_density_range", self.typical_density_range),
        )


@dataclass(frozen=True)
class SectionStyleWeights:
    """Component weights for section style energies (all non-negative)."""

    meter: float = 1.0
    key_region: float = 0.5
    groove_family: float = 0.3
    role: float = 0.2
    boundary: float = 1.5
    start_alignment: float = 1.0

    def __post_init__(self) -> None:
        for name in (
            "meter",
            "key_region",
            "groove_family",
            "role",
            "boundary",
            "start_alignment",
        ):
            _require_real(name, getattr(self, name), minimum=0.0)


@dataclass(frozen=True)
class PriorWeights:
    """Relative weighting for corpus priors and GTTM feature families."""

    lambda_data: float = 1.0
    lambda_gttm: float = 1.0
    lambda_target_tension: float = 0.0
    lambda_section_style: float = 0.0
    style_weights: SectionStyleWeights = field(default_factory=SectionStyleWeights)
    multi_meter_alignment_factor: float = 3.0
    sigma_tension: float = 0.1
    meter: float = 1.0
    grouping: float = 1.0
    harmonic: float = 1.0
    prolongational_role: float = 1.0
    melodic_head: float = 1.0
    groove: float = 1.0
    lambda_groove_energy: float = 0.0
    phrase_periodicity: float = 0.0
    harmonic_rhythm: float = 0.0
    head_motion: float = 0.0

    def __post_init__(self) -> None:
        for name in (
            "lambda_data",
            "lambda_gttm",
            "lambda_target_tension",
            "lambda_section_style",
            "lambda_groove_energy",
            "phrase_periodicity",
            "harmonic_rhythm",
            "head_motion",
            "multi_meter_alignment_factor",
            "sigma_tension",
            "meter",
            "grouping",
            "harmonic",
            "prolongational_role",
            "melodic_head",
            "groove",
        ):
            _require_real(name, getattr(self, name), minimum=0.0)
        if not isinstance(self.style_weights, SectionStyleWeights):
            raise TypeError("style_weights must be a SectionStyleWeights instance.")
        if self.sigma_tension <= 0.0:
            raise ValueError("sigma_tension must be > 0.")
        if self.lambda_data == 0.0 and self.lambda_gttm == 0.0:
            raise ValueError("At least one of lambda_data or lambda_gttm must be > 0.")


@dataclass(frozen=True)
class NeuralPriorConfig:
    """Runtime configuration and artifact metadata for an external neural prior."""

    model_family: str = "external_neural_prior"
    model_version: str = "placeholder-v1"
    factorization_mode: PriorFactorization = PriorFactorization.FACTORIZED
    checkpoint_path: Optional[str] = None
    tokenizer_path: Optional[str] = None
    manifest_path: Optional[str] = None
    supports_batch_scoring: bool = True
    batch_size: int = 32
    placeholder_mode: PlaceholderPriorMode = PlaceholderPriorMode.STRUCTURED
    default_logp: float = 0.0
    memory_order: Optional[int] = None  # None: any order >= required_history_order

    def __post_init__(self) -> None:
        for name in ("model_family", "model_version"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string.")

        if not isinstance(self.factorization_mode, PriorFactorization):
            raise TypeError("factorization_mode must be a PriorFactorization value.")

        for name in ("checkpoint_path", "tokenizer_path", "manifest_path"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"{name} must be None or a non-empty string.")

        if not isinstance(self.supports_batch_scoring, bool):
            raise TypeError("supports_batch_scoring must be a bool.")
        _require_int("batch_size", self.batch_size, minimum=1)
        if self.memory_order is not None:
            _require_int("memory_order", self.memory_order, minimum=1)

        if not isinstance(self.placeholder_mode, PlaceholderPriorMode):
            raise TypeError("placeholder_mode must be a PlaceholderPriorMode value.")
        _require_real("default_logp", self.default_logp)


@dataclass(frozen=True)
class SBConfig:
    """Numerical controls and sparsity limits for SB inference."""

    horizon_t: int = 64
    max_iterations: int = 1000
    tolerance: float = 1e-6
    temperature: float = 1.0
    k_max: int = 64
    d_max: int = 8
    # REQ-13: proposal budget is a beam width over *raw proposals*, tracked
    # independently of d_max. It must not be derived from d_max -- d_max
    # controls retained outgoing edges only (see aimusic/planning/candidates.py
    # and aimusic/planning/graph.py).
    proposal_budget: int = 256
    prior_guided_proposals: bool = False
    memory_order: int = 1  # last k states, including the current state
    section_guided_proposals: bool = False
    log_underflow_floor: float = -745.0
    raise_on_non_convergence: bool = False
    backend_selection: SBBackend = SBBackend.NUMPY
    max_histories_per_state: Optional[int] = None
    max_horizon_per_solve: Optional[int] = None

    def __post_init__(self) -> None:
        _require_int("horizon_t", self.horizon_t, minimum=1)
        if self.max_horizon_per_solve is not None:
            _require_int("max_horizon_per_solve", self.max_horizon_per_solve, minimum=1)
        _require_int("max_iterations", self.max_iterations, minimum=1)
        _require_real("tolerance", self.tolerance, minimum=0.0)
        if self.tolerance == 0.0:
            raise ValueError("tolerance must be > 0.")
        _require_real("temperature", self.temperature, minimum=0.0)
        if self.temperature == 0.0:
            raise ValueError("temperature must be > 0.")
        _require_int("k_max", self.k_max, minimum=1)
        _require_int("d_max", self.d_max, minimum=1)
        _require_int("proposal_budget", self.proposal_budget, minimum=1)
        _require_int("memory_order", self.memory_order, minimum=1)
        if self.max_histories_per_state is not None:
            _require_int("max_histories_per_state", self.max_histories_per_state, minimum=1)
        if not isinstance(self.prior_guided_proposals, bool):
            raise TypeError("prior_guided_proposals must be a bool.")
        if not isinstance(self.section_guided_proposals, bool):
            raise TypeError("section_guided_proposals must be a bool.")
        _require_real("log_underflow_floor", self.log_underflow_floor)
        if self.log_underflow_floor > 0.0:
            raise ValueError(
                "log_underflow_floor must be <= 0.0; it is applied to "
                "relative logsumexp shifts (value - max)."
            )
        if not isinstance(self.raise_on_non_convergence, bool):
            raise TypeError("raise_on_non_convergence must be a bool.")
        if not isinstance(self.backend_selection, SBBackend):
            raise TypeError("backend_selection must be an SBBackend value.")


@dataclass(frozen=True)
class DecodeConfig:
    """Decoder controls for sub-beat realization and expressive mapping."""

    subbeats_per_beat: int = 4
    drum_density: float = 0.75
    bass_density: float = 0.60
    comping_density: float = 0.55
    lead_density: float = 0.45
    # Target density scaling baseline: effective_density = base * target / reference.
    reference_density: float = 0.5
    # Blend between local tension expression and target tension expression in [0, 1].
    target_expression_blend: float = 0.0
    bass_register: RegisterRange = (28, 52)
    comping_register: RegisterRange = (45, 72)
    lead_register: RegisterRange = (60, 88)
    min_comping_voices: int = 3
    max_comping_voices: int = 5
    max_lead_leap_steps: int = 7
    tension_velocity_range: ValueRange = (0.55, 1.0)
    tension_expression_range: ValueRange = (0.0, 1.0)
    # REQ-11: per-beat activation policy. True (default) reproduces the
    # original beat-index-hash activation exactly -- a fixed, RNG-independent
    # policy. False draws a genuine random unit from the per-beat RNG key
    # instead, so a probabilistic activation policy can be swapped in without
    # touching gen_bass/gen_comping/gen_lead/gen_drums.
    deterministic_activation: bool = True

    # Tension-to-microtiming map (spec notes 8.4), in beats: relaxed beats are
    # placed up to this much behind the grid, tense beats up to this much ahead.
    tension_microtiming: float = 0.02
    # Comping voicing cost weights (beta1 voice-leading, beta2 spacing, beta3 register),
    # spec notes 8.3: C = b1 * sum|h_t - h_t-1| + b2 * spacing + b3 * register.
    voicing_cost_weights: Tuple[float, float, float] = (1.0, 1.0, 0.12)
    # "natural": optional phrase/motif-aware groove-template decoder.
    # "basic": the original one-event-per-beat rule decoder.
    decoder_style: str = "basic"
    # Apply performance humanization (microtiming, velocity variation, chord roll).
    humanize: bool = True
    # Position of the swung off-beat eighth as a fraction of the beat (0.5 = straight).
    swing_ratio: float = 0.64
    # Standard deviation (ms) of the per-note timing jitter used by humanization.
    timing_jitter_ms: float = 8.0
    # Standard deviation of per-note velocity noise in [0, 1] velocity units.
    velocity_jitter: float = 0.05
    # Let comping voicings add the chord token's optional tensions Ten(c)
    # (spec notes 8.2/8.3); False voices Core(c) only.
    harmonic_extensions: bool = True
    # Form reduction of the beat-level boundary tokens (GTTM grouping, notes 6.3):
    # phrases span min..max bars; a new section needs at least ``min_section_bars``
    # bars since the previous one.  Section starts (and the piece start / end) are
    # where the drums play their signal sounds: crash cymbal, long fills.
    min_phrase_bars: int = 4
    max_phrase_bars: int = 8
    min_section_bars: int = 16
    # Chance of an extra crash at the middle of a long section (>= 2 * min_section_bars).
    mid_section_crash_prob: float = 0.5

    def __post_init__(self) -> None:
        if self.decoder_style not in ("natural", "basic"):
            raise ValueError("decoder_style must be 'natural' or 'basic'.")
        if not isinstance(self.humanize, bool):
            raise TypeError("humanize must be a bool.")
        if not isinstance(self.harmonic_extensions, bool):
            raise TypeError("harmonic_extensions must be a bool.")
        _require_real("swing_ratio", self.swing_ratio, minimum=0.5)
        if self.swing_ratio > 0.75:
            raise ValueError("swing_ratio must be <= 0.75.")
        _require_real("timing_jitter_ms", self.timing_jitter_ms, minimum=0.0)
        _require_real("velocity_jitter", self.velocity_jitter, minimum=0.0)
        if self.velocity_jitter > 0.5:
            raise ValueError("velocity_jitter must be <= 0.5.")
        _require_real("tension_microtiming", self.tension_microtiming, minimum=0.0)
        if self.tension_microtiming > 0.1:
            raise ValueError("tension_microtiming must be <= 0.1 beats.")
        weights = tuple(self.voicing_cost_weights)
        if len(weights) != 3:
            raise ValueError("voicing_cost_weights must have exactly three entries.")
        for idx, weight in enumerate(weights):
            _require_real(f"voicing_cost_weights[{idx}]", weight, minimum=0.0)
        object.__setattr__(self, "voicing_cost_weights", tuple(float(w) for w in weights))
        _require_int("subbeats_per_beat", self.subbeats_per_beat, minimum=1)
        _require_int("min_phrase_bars", self.min_phrase_bars, minimum=1)
        _require_int("max_phrase_bars", self.max_phrase_bars, minimum=1)
        if self.max_phrase_bars < self.min_phrase_bars:
            raise ValueError("max_phrase_bars must be >= min_phrase_bars.")
        _require_int("min_section_bars", self.min_section_bars, minimum=1)
        _require_real("mid_section_crash_prob", self.mid_section_crash_prob, minimum=0.0)
        if self.mid_section_crash_prob > 1.0:
            raise ValueError("mid_section_crash_prob must be <= 1.")
        for name in ("drum_density", "bass_density", "comping_density", "lead_density"):
            value = getattr(self, name)
            _require_real(name, value, minimum=0.0)
            if value > 1.0:
                raise ValueError(f"{name} must be <= 1.0.")
        _require_real("reference_density", self.reference_density, minimum=0.0)
        if self.reference_density <= 0.0 or self.reference_density > 1.0:
            raise ValueError("reference_density must be in (0, 1].")
        _require_real("target_expression_blend", self.target_expression_blend, minimum=0.0)
        if self.target_expression_blend > 1.0:
            raise ValueError("target_expression_blend must be in [0, 1].")
        object.__setattr__(
            self, "bass_register", _coerce_register_range("bass_register", self.bass_register)
        )
        object.__setattr__(
            self, "comping_register", _coerce_register_range("comping_register", self.comping_register)
        )
        object.__setattr__(
            self, "lead_register", _coerce_register_range("lead_register", self.lead_register)
        )
        _require_int("min_comping_voices", self.min_comping_voices, minimum=1)
        _require_int("max_comping_voices", self.max_comping_voices, minimum=1)
        if self.min_comping_voices > self.max_comping_voices:
            raise ValueError("min_comping_voices must be <= max_comping_voices.")
        _require_int("max_lead_leap_steps", self.max_lead_leap_steps, minimum=1)
        object.__setattr__(
            self,
            "tension_velocity_range",
            _coerce_unit_range("tension_velocity_range", self.tension_velocity_range),
        )
        object.__setattr__(
            self,
            "tension_expression_range",
            _coerce_unit_range("tension_expression_range", self.tension_expression_range),
        )
        if not isinstance(self.deterministic_activation, bool):
            raise TypeError("deterministic_activation must be a bool.")


@dataclass(frozen=True)
class StitchingConfig:
    """Normalized boundary-transition distances, weighted in log-score units.

    max_cost is an acceptance limit on each transition entering/leaving a
    shared endpoint. Costs below that limit remain soft preferences.
    """

    key_weight: float = 1.0
    chord_weight: float = 1.0
    meter_weight: float = 1.0
    groove_weight: float = 1.0
    role_weight: float = 1.0
    head_weight: float = 1.0
    boundary_weight: float = 1.0
    max_cost: float = 7.0

    def __post_init__(self) -> None:
        for name in (
            "key_weight", "chord_weight", "meter_weight", "groove_weight",
            "role_weight", "head_weight", "boundary_weight", "max_cost",
        ):
            _require_real(name, getattr(self, name), minimum=0.0)


@dataclass(frozen=True)
class PlanConfig:
    """High-level generation-plan controls."""

    method: PlanMethod = PlanMethod.METHOD_A
    sectioning_strategy: SectioningStrategy = SectioningStrategy.SINGLE_PASS
    loop_midpoint: Optional[int] = None
    endpoint_top_k: int = 8
    endpoint_temperature: float = 1.0
    start_anchor_weight: float = 1.0
    end_anchor_weight: float = 1.0
    section_names: Tuple[str, ...] = ()
    section_guided_proposals: bool = False
    stitching: StitchingConfig = field(default_factory=StitchingConfig)

    def __post_init__(self) -> None:
        if not isinstance(self.method, PlanMethod):
            raise TypeError("method must be a PlanMethod value.")
        if not isinstance(self.stitching, StitchingConfig):
            raise TypeError("stitching must be a StitchingConfig value.")
        if not isinstance(self.sectioning_strategy, SectioningStrategy):
            raise TypeError("sectioning_strategy must be a SectioningStrategy value.")
        if self.loop_midpoint is not None:
            _require_int("loop_midpoint", self.loop_midpoint, minimum=1)
        _require_int("endpoint_top_k", self.endpoint_top_k, minimum=1)
        _require_real("endpoint_temperature", self.endpoint_temperature, minimum=0.0)
        if self.endpoint_temperature == 0.0:
            raise ValueError("endpoint_temperature must be > 0.")
        _require_real("start_anchor_weight", self.start_anchor_weight, minimum=0.0)
        _require_real("end_anchor_weight", self.end_anchor_weight, minimum=0.0)
        if self.start_anchor_weight == 0.0 and self.end_anchor_weight == 0.0:
            raise ValueError("At least one endpoint anchor weight must be > 0.")
        if not isinstance(self.section_guided_proposals, bool):
            raise TypeError("section_guided_proposals must be a bool.")

        section_names = tuple(self.section_names)
        if any(not isinstance(name, str) or not name.strip() for name in section_names):
            raise ValueError("section_names entries must be non-empty strings.")
        object.__setattr__(self, "section_names", section_names)

        if self.method is PlanMethod.METHOD_B and self.loop_midpoint is None:
            raise ValueError("loop_midpoint is required when method is METHOD_B.")
        if self.method is PlanMethod.METHOD_A and self.loop_midpoint is not None:
            raise ValueError("loop_midpoint is only valid when method is METHOD_B.")

        if self.sectioning_strategy is SectioningStrategy.SECTION_WISE and not self.section_names:
            raise ValueError("section_names are required for SECTION_WISE planning.")
