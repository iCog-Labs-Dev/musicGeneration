from __future__ import annotations

import logging
from dataclasses import dataclass, field, replace
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

_logger = logging.getLogger(__name__)

from aimusic.core.config import (
    DecodeConfig,
    NeuralPriorConfig,
    PlanConfig,
    PlanMethod,
    PriorWeights,
    SBConfig,
    SectionStyleWeights,
    SectioningStrategy,
    StyleConfig,
)
from aimusic.core.core_types import BeatState, EndpointDistribution, Layer, Score
from aimusic.core.rng import RNGKey, allocate_named_keys, random_unit
from aimusic.core.protocols import ScoreRenderer, ScoreDecoder, TonalMetric
from aimusic.core.component_types import RenderResult
from aimusic.planning.protocols import CandidateGenerator
from aimusic.planning.performance import Performance, PlayingState, expand_performance
from aimusic.core.vocab import TonalContext, Vocabularies, build_tonal_context
from aimusic.planning.graph import EdgeScoreDiagnostics, SparseGraph, build_sparse_graph
from aimusic.planning.endpoint_feasibility import (  # noqa: F401  (re-exported)
    EndpointFallbackPolicy,
    EndpointFeasibilityError,
    EndpointMarginalError,
    EndpointMassInfeasibleError,
    EndpointMassReport,
    EndpointMode,
    EndpointReachabilityError,
    EndpointResolution,
    EndpointSolveResult,
    EndpointSolverNonConvergenceError,
    EndpointTolerances,
    EndpointValidationError,
    UnreachablePolicy,
    positive_mass_distribution as _positive_mass_distribution,
    resolve_endpoint_distributions,
    resolve_endpoint_support,
    solve_endpoint_bridge,
    validate_solution_marginals,
)
from aimusic.planning.sb import (
    SBProblem,
    SBSolution,
    SampledBridgePath,
    SolvedBridge,
    map_bridge_path,
    sample_bridge_path,
)
from aimusic.scoring.priors import NullPrior, Prior, PriorContext
from aimusic.planning.stitching import (
    SectionJoinDiagnostics, StitchPolicy, concatenate_section_paths, stitch_cost,
    map_section_paths, section_path_score, shared_boundary_distribution,
)
from aimusic.theory.tonal import get_fifth_steps


def _require_int(name: str, value: int, *, minimum: int = 0) -> None:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an int.")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}.")


def _require_real(name: str, value: float, *, minimum: float = 0.0) -> None:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise TypeError(f"{name} must be a real number.")
    if float(value) < minimum:
        raise ValueError(f"{name} must be >= {minimum}.")


def _state_sort_key(state: BeatState) -> tuple[int, int, int, int, int, int, int, int]:
    return (
        state.meter_id,
        state.beat_in_bar,
        state.boundary_lvl,
        state.key_id,
        state.chord_id,
        state.role_id,
        state.head_id,
        state.groove_id,
    )


from aimusic.planning.sections import (
    PlanningSection,
    SectionPlanError,
    SectionTimeline,
    interpolate_arc,
    key_ids_for_pcs,
)


def get_section_at_time(
    sections: Sequence[PlanningSection] | SectionTimeline, t: int
) -> Optional[PlanningSection]:
    """Find the PlanningSection governing state index t.

    .. deprecated::
        Use :class:`SectionTimeline` and ``timeline.at_state(k)`` instead.
        This is a STATE lookup (beat state s_t belongs to section(t)).
    """
    import warnings
    warnings.warn(
        "get_section_at_time is deprecated; use SectionTimeline.at_state instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    if isinstance(sections, SectionTimeline):
        try:
            return sections.at_state(t)
        except (IndexError, SectionPlanError):
            return None
    try:
        total_beats = max(s.end_time for s in sections) if sections else 0
        timeline = SectionTimeline(tuple(sections), total_beats=total_beats)
        return timeline.at_state(t)
    except Exception:
        for section in sections:
            if section.start_time <= t < section.end_time:
                return section
        return None



@dataclass(frozen=True)
class MethodARunConfig:
    """Pure run configuration bundle for EPIC 6 Method A orchestration."""

    total_beats: int
    seed: int = 0
    use_sampling: bool = False
    style_config: StyleConfig = field(default_factory=StyleConfig)
    prior_weights: PriorWeights = field(default_factory=PriorWeights)
    sb_config: Optional[SBConfig] = None
    decode_config: DecodeConfig = field(default_factory=DecodeConfig)
    plan_config: PlanConfig = field(default_factory=PlanConfig)
    neural_prior_config: NeuralPriorConfig = field(default_factory=NeuralPriorConfig)
    edo: int = 12
    sections: Optional[Tuple[PlanningSection, ...]] = None
    endpoint_mode: EndpointMode = EndpointMode.DISTRIBUTION
    unreachable_policy: EndpointFallbackPolicy = EndpointFallbackPolicy.DROP_UNREACHABLE_ONLY
    endpoint_flow_tolerance: float = 1e-9
    endpoint_capacity_epsilon: float = 1e-14
    max_fallback_iterations: int = 100
    endpoint_interior_margin: float = 1e-2
    endpoint_marginal_tolerance: float = 1e-6

    def __post_init__(self) -> None:
        # Validates positivity and the tolerance relations in one place.
        EndpointTolerances(
            flow_tolerance=self.endpoint_flow_tolerance,
            marginal_tolerance=self.endpoint_marginal_tolerance,
            capacity_epsilon=self.endpoint_capacity_epsilon,
        )
        _require_real("endpoint_interior_margin", self.endpoint_interior_margin)
        if not 0.0 <= self.endpoint_interior_margin < 1.0:
            raise ValueError("endpoint_interior_margin must be in [0, 1).")
        _require_int("max_fallback_iterations", self.max_fallback_iterations, minimum=0)
        if not isinstance(self.endpoint_mode, EndpointMode):
            raise TypeError("endpoint_mode must be an EndpointMode value.")
        if not isinstance(self.unreachable_policy, EndpointFallbackPolicy):
            raise TypeError("unreachable_policy must be an EndpointFallbackPolicy value.")
        _require_int("total_beats", self.total_beats, minimum=1)
        _require_int("seed", self.seed, minimum=0)
        if not isinstance(self.use_sampling, bool):
            raise TypeError("use_sampling must be a bool.")
        if isinstance(self, MethodBRunConfig):
            self.validate_loop()
        elif self.plan_config.method is not PlanMethod.METHOD_A:
            raise ValueError("MethodARunConfig requires plan_config.method == METHOD_A.")
        _require_int("edo", self.edo, minimum=1)
        if self.sb_config is not None and self.sb_config.horizon_t != self.total_beats:
            raise ValueError("sb_config.horizon_t must equal total_beats for Method A runs.")
        if (
            self.plan_config.sectioning_strategy is SectioningStrategy.SECTION_WISE
            and len(self.plan_config.section_names) > self.total_beats
        ):
            raise ValueError(
                "SECTION_WISE planning requires total_beats >= len(section_names)."
            )
        if self.sections is not None:
            secs = tuple(self.sections)
            if not secs:
                raise ValueError("sections tuple cannot be empty.")
            if any(not isinstance(s, PlanningSection) for s in secs):
                raise TypeError("sections must contain only PlanningSection instances.")
            object.__setattr__(self, "sections", secs)


@dataclass(frozen=True)
class MethodBRunConfig(MethodARunConfig):
    """Two bridges sharing a midpoint and returning to the starting marginal."""

    style_config: StyleConfig = field(default_factory=lambda: StyleConfig(
        allowed_meters=("4/4",), groove_families=("straight",)))
    plan_config: PlanConfig = field(default_factory=lambda: PlanConfig(
        method=PlanMethod.METHOD_B, loop_midpoint=1))
    unreachable_policy: EndpointFallbackPolicy = EndpointFallbackPolicy.STRICT

    def validate_loop(self) -> None:
        if self.plan_config.method is not PlanMethod.METHOD_B:
            raise ValueError("Method B requires METHOD_B")
        if not 1 <= self.loop_midpoint < self.total_beats:
            raise ValueError("loop_midpoint must satisfy 1 <= midpoint < total_beats")
        if self.sections is not None or self.plan_config.section_names:
            raise ValueError("Method B defines its own two sections")
        if self.unreachable_policy is not EndpointFallbackPolicy.STRICT:
            raise ValueError("Method B requires strict shared endpoint feasibility")

    @property
    def loop_midpoint(self) -> int:
        mid = self.plan_config.loop_midpoint
        if mid is None:
            raise ValueError("Method B requires loop_midpoint")
        return mid


@dataclass(frozen=True)
class EndpointChoice:
    """Explicit chosen endpoint state plus provenance within a candidate distribution."""

    state: BeatState
    source_distribution: EndpointDistribution
    selected_index: int
    selected_probability: float
    selection_mode: str

    def __post_init__(self) -> None:
        if self.state not in self.source_distribution.layer.states:
            raise ValueError("state must belong to source_distribution.layer.")
        _require_int("selected_index", self.selected_index, minimum=0)
        if self.selected_index >= len(self.source_distribution.layer.states):
            raise ValueError("selected_index must be within source_distribution support.")
        _require_real("selected_probability", self.selected_probability)
        if not isinstance(self.selection_mode, str) or not self.selection_mode.strip():
            raise ValueError("selection_mode must be a non-empty string.")


@dataclass(frozen=True)
class MethodAEndpoints:
    """Endpoint distributions and section metadata for a Method A run."""

    pi0: EndpointDistribution
    piT: EndpointDistribution
    sections: Tuple[PlanningSection, ...]


@dataclass(frozen=True)
class ChosenMethodAEndpoints(MethodAEndpoints):
    """Endpoints with selected singleton start and terminal choices."""

    start_choice: EndpointChoice
    end_choice: EndpointChoice


def _parse_beat_state(val: Any) -> BeatState:
    if isinstance(val, BeatState):
        return val
    if isinstance(val, dict):
        state = BeatState(
            meter_id=int(val["meter_id"]),
            beat_in_bar=int(val["beat_in_bar"]),
            boundary_lvl=int(val["boundary_lvl"]),
            key_id=int(val["key_id"]),
            chord_id=int(val["chord_id"]),
            role_id=int(val["role_id"]),
            head_id=int(val["head_id"]),
            groove_id=int(val["groove_id"]),
        )
        return PlayingState(**vars(state), motif=val["motif"]) if "motif" in val else state
    raise TypeError(f"Cannot parse BeatState from {val!r}")


@dataclass(frozen=True)
class TransitionDiagnostic:
    """Per-transition diagnostic metrics for a selected path."""

    time_index: int
    arrival_time: int
    section_name: str
    section_index: int
    is_section_start: bool
    source_state: BeatState
    target_state: BeatState
    data_logp: float
    data_contribution: float
    gttm_raw_features: Mapping[str, float]
    gttm_weighted_features: Mapping[str, float]
    gttm_family_breakdown: Mapping[str, float]
    gttm_contribution: float
    target_tension: float
    realized_tension: float
    tension_deviation: float
    target_tension_energy: float
    target_tension_contribution: float
    section_style_components: Mapping[str, float]
    section_style_energy: float
    section_style_contribution: float
    stitch_cost: float = 0.0
    final_log_weight: float = 0.0
    right_context_states: Tuple[BeatState, ...] = ()
    performance_contribution: float = 0.0
    groove_energy_contribution: float = 0.0
    target_groove_energy: float | None = None
    realized_groove_energy: float | None = None
    groove_energy_deviation: float | None = field(init=False, default=None)

    def __post_init__(self) -> None:
        if self.target_groove_energy is not None and self.realized_groove_energy is not None:
            object.__setattr__(
                self, "groove_energy_deviation",
                self.realized_groove_energy - self.target_groove_energy,
            )
        _require_int("time_index", self.time_index, minimum=0)
        _require_int("arrival_time", self.arrival_time, minimum=0)
        if not isinstance(self.section_name, str) or not self.section_name.strip():
            raise ValueError("section_name must be a non-empty string.")
        _require_int("section_index", self.section_index, minimum=0)
        if not isinstance(self.is_section_start, bool):
            raise TypeError("is_section_start must be a bool.")
        if not isinstance(self.source_state, BeatState):
            raise TypeError("source_state must be a BeatState.")
        if not isinstance(self.target_state, BeatState):
            raise TypeError("target_state must be a BeatState.")
        for name in (
            "data_logp",
            "data_contribution",
            "gttm_contribution",
            "target_tension",
            "realized_tension",
            "tension_deviation",
            "target_tension_energy",
            "target_tension_contribution",
            "section_style_energy",
            "section_style_contribution",
            "stitch_cost",
            "final_log_weight",
            "groove_energy_contribution", "performance_contribution",
        ):
            val = getattr(self, name)
            if not isinstance(val, (int, float)) or isinstance(val, bool) or not np.isfinite(val):
                raise ValueError(f"{name} must be a finite real number, got {val!r}")
        if not isinstance(self.gttm_raw_features, (dict, Mapping)):
            raise TypeError("gttm_raw_features must be a Mapping.")
        if not isinstance(self.gttm_weighted_features, (dict, Mapping)):
            raise TypeError("gttm_weighted_features must be a Mapping.")
        if not isinstance(self.gttm_family_breakdown, (dict, Mapping)):
            raise TypeError("gttm_family_breakdown must be a Mapping.")
        if not isinstance(self.section_style_components, (dict, Mapping)):
            raise TypeError("section_style_components must be a Mapping.")
        if not isinstance(self.right_context_states, tuple):
            object.__setattr__(self, "right_context_states", tuple(self.right_context_states))
        for state in self.right_context_states:
            if not isinstance(state, BeatState):
                raise TypeError("All items in right_context_states must be BeatState instances.")

    def verify_decomposition(self, tol: float = 1e-9) -> bool:
        """Check that the final log weight equals the sum of its signed contributions."""
        if not isinstance(tol, (int, float)) or tol <= 0.0 or not np.isfinite(tol):
            raise ValueError(f"Tolerance tol must be a positive finite real number, got {tol!r}")
        expected = (
            self.data_contribution
            + self.gttm_contribution
            - self.target_tension_contribution
            - self.section_style_contribution
            - self.stitch_cost
            + self.groove_energy_contribution + self.performance_contribution
        )
        diff = abs(self.final_log_weight - expected)
        if diff > tol:
            raise ValueError(
                f"Transition {self.time_index} (arrival beat {self.arrival_time}, section '{self.section_name}') "
                f"decomposition failure: final_log_weight={self.final_log_weight:.10f} != "
                f"sum_of_contributions={expected:.10f} (diff={diff:.2e} > tol={tol:.2e}). "
                f"Components: data_contribution={self.data_contribution:.6f}, "
                f"gttm_contribution={self.gttm_contribution:.6f}, "
                f"-target_tension_contribution={-self.target_tension_contribution:.6f}, "
                f"-section_style_contribution={-self.section_style_contribution:.6f}, "
                f"-stitch_cost={-self.stitch_cost:.6f}, "
                f"groove_energy_contribution={self.groove_energy_contribution:.6f}"
            )
        return True

    def to_dict(self, vocabularies: Optional[Vocabularies] = None) -> Dict[str, Any]:
        """Serialize transition diagnostic record to JSON-compatible dictionary."""
        return {
            "time_index": self.time_index,
            "arrival_time": self.arrival_time,
            "section_name": self.section_name,
            "section_index": self.section_index,
            "is_section_start": self.is_section_start,
            "source_state": self.source_state.to_dict(vocabularies),
            "target_state": self.target_state.to_dict(vocabularies),
            "data_logp": self.data_logp,
            "data_contribution": self.data_contribution,
            "gttm_raw_features": dict(self.gttm_raw_features),
            "gttm_weighted_features": dict(self.gttm_weighted_features),
            "gttm_family_breakdown": dict(self.gttm_family_breakdown),
            "gttm_contribution": self.gttm_contribution,
            "target_tension": self.target_tension,
            "realized_tension": self.realized_tension,
            "tension_deviation": self.tension_deviation,
            "target_tension_energy": self.target_tension_energy,
            "target_tension_contribution": self.target_tension_contribution,
            "section_style_components": dict(self.section_style_components),
            "section_style_energy": self.section_style_energy,
            "section_style_contribution": self.section_style_contribution,
            "stitch_cost": self.stitch_cost,
            **({
                "target_groove_energy": self.target_groove_energy,
                "realized_groove_energy": self.realized_groove_energy,
                "groove_energy_deviation": self.groove_energy_deviation,
                "groove_energy_contribution": self.groove_energy_contribution,
            } if self.target_groove_energy is not None or self.groove_energy_contribution else {}),
            **({"performance_contribution": self.performance_contribution} if self.performance_contribution else {}),
            "final_log_weight": self.final_log_weight,
            "right_context_states": [s.to_dict(vocabularies) for s in self.right_context_states],
            # Legacy fields for backward compatibility
            "gttm_energy": self.gttm_energy,
            "target_tension_penalty": self.target_tension_contribution,
            "section_style_penalty": self.section_style_contribution,
            "section_style_breakdown": dict(self.section_style_components),
            "total_log_weight": self.final_log_weight,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "TransitionDiagnostic":
        """Deserialize transition diagnostic record, supporting new and legacy schemas."""
        t = int(data["time_index"])
        arrival_time = int(data.get("arrival_time", t + 1))
        section_name = str(data.get("section_name", "A"))
        section_index = int(data.get("section_index", 0))
        is_section_start = bool(data.get("is_section_start", False))
        source_state = _parse_beat_state(data["source_state"])
        target_state = _parse_beat_state(data["target_state"])

        data_logp = float(data.get("data_logp", 0.0))
        data_contribution = float(data.get("data_contribution", data_logp))

        gttm_raw = dict(data.get("gttm_raw_features", {}))
        gttm_weighted = dict(data.get("gttm_weighted_features", {}))
        gttm_family = dict(data.get("gttm_family_breakdown", {}))

        if "gttm_contribution" in data:
            gttm_contribution = float(data["gttm_contribution"])
        elif "gttm_energy" in data:
            gttm_contribution = -float(data["gttm_energy"])
        elif gttm_weighted:
            gttm_contribution = float(sum(gttm_weighted.values()))
        else:
            gttm_contribution = 0.0

        target_tension = float(data.get("target_tension", 0.0))
        realized_tension = float(data.get("realized_tension", 0.0))
        tension_deviation = float(data.get("tension_deviation", realized_tension - target_tension))

        if "target_tension_contribution" in data:
            t_contrib = float(data["target_tension_contribution"])
            t_energy = float(data.get("target_tension_energy", t_contrib))
        else:
            t_contrib = float(data.get("target_tension_penalty", 0.0))
            t_energy = float(data.get("target_tension_energy", t_contrib))

        if "section_style_contribution" in data:
            s_contrib = float(data["section_style_contribution"])
            s_energy = float(data.get("section_style_energy", s_contrib))
        else:
            s_contrib = float(data.get("section_style_penalty", 0.0))
            s_energy = float(data.get("section_style_energy", s_contrib))

        style_components = dict(data.get("section_style_components", data.get("section_style_breakdown", {})))
        stitch_cost = float(data.get("stitch_cost", 0.0))
        # Older A/B manifests used this slot for the combined local penalty.
        groove_energy_contribution = float(data.get(
            "groove_energy_contribution", data.get("section_target_contribution", 0.0),
        ))
        target_groove_energy = data.get("target_groove_energy")
        realized_groove_energy = data.get("realized_groove_energy")

        if "final_log_weight" in data:
            final_log_weight = float(data["final_log_weight"])
        elif "total_log_weight" in data:
            final_log_weight = float(data["total_log_weight"])
        else:
            final_log_weight = float(
                data_contribution + gttm_contribution - t_contrib - s_contrib - stitch_cost
                + groove_energy_contribution + float(data.get("performance_contribution", 0.0))
            )

        right_contexts_raw = data.get("right_context_states", ())
        right_contexts = tuple(_parse_beat_state(s) for s in right_contexts_raw)

        return cls(
            time_index=t,
            arrival_time=arrival_time,
            section_name=section_name,
            section_index=section_index,
            is_section_start=is_section_start,
            source_state=source_state,
            target_state=target_state,
            data_logp=data_logp,
            data_contribution=data_contribution,
            gttm_raw_features=gttm_raw,
            gttm_weighted_features=gttm_weighted,
            gttm_family_breakdown=gttm_family,
            gttm_contribution=gttm_contribution,
            target_tension=target_tension,
            realized_tension=realized_tension,
            tension_deviation=tension_deviation,
            target_tension_energy=t_energy,
            target_tension_contribution=t_contrib,
            section_style_components=style_components,
            section_style_energy=s_energy,
            section_style_contribution=s_contrib,
            stitch_cost=stitch_cost,
            performance_contribution=float(data.get("performance_contribution", 0.0)),
            groove_energy_contribution=groove_energy_contribution,
            target_groove_energy=None if target_groove_energy is None else float(target_groove_energy),
            realized_groove_energy=None if realized_groove_energy is None else float(realized_groove_energy),
            final_log_weight=final_log_weight,
            right_context_states=right_contexts,
        )

    @property
    def total_log_weight(self) -> float:
        return self.final_log_weight

    @property
    def target_tension_penalty(self) -> float:
        return self.target_tension_contribution

    @property
    def section_style_penalty(self) -> float:
        return self.section_style_contribution

    @property
    def section_style_breakdown(self) -> Mapping[str, float]:
        return self.section_style_components

    @property
    def gttm_energy(self) -> float:
        return -float(sum(self.gttm_weighted_features.values())) if self.gttm_weighted_features else 0.0



@dataclass(frozen=True)
class MethodAPlanDiagnostics:
    """Inspectable diagnostics emitted by Method A orchestration."""

    section_tags: Tuple[str, ...]
    target_tension_arcs: Tuple[Tuple[float, ...], ...]
    # Populated only in SINGLETON mode; None in DISTRIBUTION mode, where no
    # endpoint choice is made.
    chosen_start_state: Optional[BeatState]
    chosen_end_state: Optional[BeatState]
    endpoint_selection_mode: str
    chosen_start_probability: Optional[float]
    chosen_end_probability: Optional[float]
    path_mode: str
    graph_layer_sizes: Tuple[int, ...]
    bridge_iterations: int
    bridge_converged: bool
    rng_stream_ids: Tuple[str, ...]
    transition_diagnostics: Tuple[TransitionDiagnostic, ...] = ()
    timeline: Optional[SectionTimeline] = None
    endpoint_mode: str = "distribution"
    endpoint_request_modified: bool = False
    endpoint_modifications: Tuple[str, ...] = ()
    endpoint_start_feasible_mass: Optional[float] = None
    endpoint_end_feasible_mass: Optional[float] = None


@dataclass(frozen=True)
class MethodAPlanResult:
    """Full output of a Method A planning pass."""

    run_config: MethodARunConfig
    tonal_context: TonalContext
    vocabularies: Vocabularies
    endpoints: MethodAEndpoints
    graph: SparseGraph
    sb_problem: SBProblem
    sb_solution: SBSolution
    bridge: SolvedBridge
    path: Tuple[BeatState, ...]
    path_score: Optional[float]
    sampled_path: Optional[SampledBridgePath]
    diagnostics: MethodAPlanDiagnostics
    path_edge_diagnostics: Tuple[EdgeScoreDiagnostics, ...] = ()
    timeline: Optional[SectionTimeline] = None
    start_mass: Optional[EndpointMassReport] = None
    end_mass: Optional[EndpointMassReport] = None
    endpoint_resolution: Optional[EndpointResolution] = None

    @property
    def solutions(self) -> Tuple[SBSolution, ...]:
        return (self.sb_solution,)


@dataclass(frozen=True)
class SectionRunResult:
    section: PlanningSection
    graph: SparseGraph
    sb_solution: SBSolution
    bridge: SolvedBridge
    start_mass: EndpointMassReport
    end_mass: EndpointMassReport
    endpoint_resolution: EndpointResolution
    path: Tuple[BeatState, ...]
    path_score: Optional[float]
    sampled_path: Optional[SampledBridgePath]
    rng_stream_id: str


@dataclass(frozen=True)
class SectionWisePlanResult:
    """Local solver artifacts plus a global path; no fictitious whole-song solve."""

    run_config: MethodARunConfig
    tonal_context: TonalContext
    vocabularies: Vocabularies
    endpoints: MethodAEndpoints
    section_results: Tuple[SectionRunResult, ...]
    boundary_choices: Tuple[EndpointChoice, ...]
    joins: Tuple[SectionJoinDiagnostics, ...]
    path: Tuple[BeatState, ...]
    path_score: Optional[float]
    diagnostics: MethodAPlanDiagnostics
    path_edge_diagnostics: Tuple[EdgeScoreDiagnostics, ...]

    @property
    def solutions(self) -> Tuple[SBSolution, ...]:
        return tuple(section.sb_solution for section in self.section_results)


class SectionPlanningError(ValueError):
    """Failure annotated with the section and stage, retaining the cause."""

    def __init__(self, index: int, section: PlanningSection, stage: str, cause: Exception):
        self.section_index = index
        self.section = section
        self.stage = stage
        super().__init__(
            f"Section {index} '{section.name}' [{section.start_time}, {section.end_time}) "
            f"failed during {stage}: {cause}"
        )


@dataclass(frozen=True)
class ExactBridgeDemoResult:
    """Compatibility wrapper for legacy bridge-demo scripts."""

    plan_result: MethodAPlanResult | SectionWisePlanResult
    score: Score
    output_path: str
    render_result: RenderResult | None = None


def _resolved_vocabs(
    vocabularies: Optional[Vocabularies],
    style_config: StyleConfig,
    edo: int,
) -> Vocabularies:
    return build_tonal_context(
        edo,
        style_config,
        vocabularies=vocabularies,
    ).vocabularies


def _resolved_sb_config(run_config: MethodARunConfig) -> SBConfig:
    if run_config.sb_config is not None:
        return run_config.sb_config
    return SBConfig(horizon_t=run_config.total_beats)


def _softmax(scores: Sequence[float], temperature: float) -> Tuple[float, ...]:
    logits = np.asarray(tuple(float(score) for score in scores), dtype=float)
    if logits.ndim != 1 or logits.size == 0:
        raise ValueError("scores must be a non-empty 1D sequence.")
    scaled = logits / temperature
    scaled -= np.max(scaled)
    weights = np.exp(scaled)
    normalized = weights / np.sum(weights)
    return tuple(float(value) for value in normalized)


def _align_endpoint_distribution(
    endpoint: EndpointDistribution,
    layer: Layer,
) -> EndpointDistribution:
    masses = [endpoint.probability_of(state) for state in layer.states]
    total = float(sum(masses))
    if total <= 0.0:
        raise ValueError("Endpoint support vanished after graph construction.")
    return EndpointDistribution(
        layer=layer,
        probabilities=tuple(mass / total for mass in masses),
    )


def _singleton_endpoint_distribution(state: BeatState, *, time_index: int) -> EndpointDistribution:
    return EndpointDistribution(
        layer=Layer(time_index=time_index, states=(state,)),
        probabilities=(1.0,),
    )


def _sorted_endpoint_distribution(
    endpoint: EndpointDistribution,
) -> EndpointDistribution:
    """Canonicalize support order without changing support or state masses."""
    pairs = sorted(
        zip(endpoint.layer.states, endpoint.probabilities),
        key=lambda item: _state_sort_key(item[0]),
    )
    return EndpointDistribution(
        layer=replace(endpoint.layer, states=tuple(state for state, _ in pairs)),
        probabilities=tuple(probability for _, probability in pairs),
    )


def _sample_index_from_distribution(
    endpoint: EndpointDistribution,
    key: RNGKey,
) -> tuple[int, RNGKey]:
    threshold, next_key = random_unit(key)
    running = 0.0
    last_positive = -1
    for idx, probability in enumerate(endpoint.probabilities):
        running += probability
        if probability > 0.0:
            last_positive = idx
            if threshold < running:
                return idx, next_key
    # Round-off fallback: the last outcome with positive mass, never a zero-mass one.
    return last_positive, next_key


def _choose_endpoint_state(
    endpoint: EndpointDistribution,
    *,
    key: RNGKey,
    sample: bool,
) -> tuple[EndpointChoice, RNGKey]:
    if sample:
        selected_index, next_key = _sample_index_from_distribution(endpoint, key)
        selection_mode = "sample"
    else:
        selected_index = max(
            range(len(endpoint.probabilities)),
            key=lambda idx: (endpoint.probabilities[idx], -idx),
        )
        next_key = key
        selection_mode = "argmax"
    return (
        EndpointChoice(
            state=endpoint.layer.states[selected_index],
            source_distribution=endpoint,
            selected_index=selected_index,
            selected_probability=endpoint.probabilities[selected_index],
            selection_mode=selection_mode,
        ),
        next_key,
    )


def build_section_plan(run_config: MethodARunConfig) -> Tuple[PlanningSection, ...]:
    is_multi_meter = len(run_config.style_config.allowed_meters) > 1
    if run_config.sections is not None:
        SectionTimeline(
            run_config.sections,
            run_config.total_beats,
            edo=run_config.edo,
            multi_meter=is_multi_meter,
        )
        return run_config.sections

    plan_config = run_config.plan_config
    if plan_config.sectioning_strategy is SectioningStrategy.SINGLE_PASS:
        name = (
            plan_config.section_names[0]
            if plan_config.section_names
            else "method_a_single_pass"
        )
        sections = (
            PlanningSection(
                name=name,
                start_time=0,
                end_time=run_config.total_beats,
                boundary_level=3,
                allowed_meters=run_config.style_config.allowed_meters,
                groove_family=None,
            ),
        )
        SectionTimeline(
            sections,
            run_config.total_beats,
            edo=run_config.edo,
            multi_meter=is_multi_meter,
        )
        return sections

    section_names = plan_config.section_names
    section_count = len(section_names)
    if section_count > run_config.total_beats:
        raise ValueError(
            "SECTION_WISE planning requires total_beats >= len(section_names)."
        )
    chunk = run_config.total_beats // section_count
    remainder = run_config.total_beats % section_count
    sections_list = []
    cursor = 0
    for idx, name in enumerate(section_names):
        length = chunk + (1 if idx < remainder else 0)
        next_cursor = cursor + max(1, length)
        start_tension = min(0.9, 0.2 + (0.1 * idx))
        sections_list.append(
            PlanningSection(
                name=name,
                start_time=cursor,
                end_time=next_cursor,
                boundary_level=3 if idx == section_count - 1 else 2,
                target_tension_arc=(start_tension, 0.8, 0.25),
                allowed_meters=run_config.style_config.allowed_meters,
                groove_family=None,
            )
        )
        cursor = next_cursor
    last = sections_list[-1]
    if last.end_time != run_config.total_beats:
        sections_list[-1] = replace(last, end_time=run_config.total_beats)
    plan = tuple(sections_list)
    SectionTimeline(
        plan,
        run_config.total_beats,
        edo=run_config.edo,
        multi_meter=is_multi_meter,
    )
    return plan


def build_executable_section_timeline(
    run_config: MethodARunConfig,
    vocabularies: Vocabularies,
) -> tuple[SectionTimeline, Tuple[str, ...]]:
    """Build and validate the section timeline used by production planning.

    Authored section boundaries must already align with a single-meter plan.
    Automatically partitioned sections are snapped to downbeats. Multi-meter
    alignment remains a soft target because its bar positions depend on the
    selected path.
    """
    sections = (
        run_config.sections
        if run_config.sections is not None
        else build_section_plan(run_config)
    )
    timeline = SectionTimeline(
        sections=sections,
        total_beats=run_config.total_beats,
        edo=run_config.edo,
        multi_meter=len(run_config.style_config.allowed_meters) > 1,
    )
    validation = timeline.validate_executable(
        run_config.style_config,
        vocabularies,
        snap_to_bars=run_config.sections is None,
    )
    if run_config.sections is None:
        timeline, messages = validation
    else:
        messages = validation
    return timeline, tuple(messages)


def _meter_ids(style_config: StyleConfig, vocabularies: Vocabularies) -> Tuple[int, ...]:
    ids = []
    for signature in style_config.allowed_meters:
        if signature in vocabularies.meters.label_map:
            ids.append(vocabularies.meters.token_for_label(signature).id)
    if not ids:
        ids.append(vocabularies.meters.token_for_id(0).id)
    return tuple(dict.fromkeys(ids))


def _key_anchor_ids(
    run_config: MethodARunConfig,
    vocabularies: Vocabularies,
    edo: Optional[int] = None,
) -> Tuple[int, ...]:
    fifth = get_fifth_steps(run_config.edo) % len(vocabularies.keys)
    anchors = (0, fifth, len(vocabularies.keys) // 2)
    return tuple(dict.fromkeys(anchor % len(vocabularies.keys) for anchor in anchors))


def _chord_id_for(key_id: int, quality: str, vocabularies: Vocabularies) -> int:
    for chord in vocabularies.chords:
        if chord.root_pc == key_id and chord.quality == quality:
            return chord.id
    return vocabularies.chords.token_for_id(0).id


def _groove_anchor_ids(style_config: StyleConfig, vocabularies: Vocabularies) -> Tuple[int, ...]:
    ids = []
    for groove in vocabularies.grooves:
        if groove.family in style_config.groove_families:
            ids.append(groove.id)
    return tuple(dict.fromkeys(ids[: max(1, min(4, len(ids)))]))


def _is_legal_boundary_level(
    level: int,
    beat_in_bar: int,
    strong_beats: Sequence[int],
) -> bool:
    """Check whether a boundary level is legal at the given beat position.

    In GTTM / candidates:
      - Level 0 (none): legal anywhere.
      - Level 1 (local): requires a strong beat (beat_in_bar in strong_beats).
      - Level 2 (phrase) and Level 3 (section): require a downbeat (beat_in_bar == 0).
    """
    if level <= 0:
        return True
    if level == 1:
        return beat_in_bar in strong_beats
    return beat_in_bar == 0


def _highest_legal_boundary_level(
    beat_in_bar: int,
    strong_beats: Sequence[int],
    max_level: int = 3,
) -> int:
    """Return the highest legal boundary level for the given beat position."""
    for lvl in range(max_level, -1, -1):
        if _is_legal_boundary_level(lvl, beat_in_bar, strong_beats):
            return lvl
    return 0


def _endpoint_boundary_level(*, is_start: bool, beat_in_bar: int, strong_beats: Tuple[int, ...]) -> int:
    if beat_in_bar not in strong_beats:
        return 0
    if is_start:
        return 3
    return 2 if beat_in_bar == 0 else 1


def _candidate_score(
    state: BeatState,
    *,
    is_start: bool,
    boundary_level: int,
    primary_key_id: int,
    section: Optional[PlanningSection] = None,
    vocabularies: Optional[Vocabularies] = None,
    weights: Optional[PriorWeights] = None,
    target_tension: Optional[float] = None,
    edo: int = 12,
) -> float:
    """Score an endpoint candidate state against priors, boundary levels, and section targets.

    Mapping from SectionStyleWeights (scaled by lambda_section_style):
      - Meter: + sw.meter * lambda_section_style when state.meter is in section.allowed_meters.
      - Key region: + key_affinity * sw.key_region * lambda_section_style, where key_affinity
        is 1.0 / (1.0 + d_min) with d_min = min(tonal_distance(state_root, r, edo) for r in key_region)
        (or 1.0 if state.key_id == section.target_key_id).
      - Groove family: + sw.groove_family * lambda_section_style when state.groove matches section.groove_family.
      - Role: + sw.role * lambda_section_style when state.role is in section.preferred_roles.

    Target tension deviation (scaled by lambda_target_tension):
      - Gaussian energy: (tau_hat - tau_star)^2 / (2 * sigma_tension^2)
        evaluated via transition_target_tension_energy(rel_t, target_tension, weights.sigma_tension),
        subtracted as: - lambda_target_tension * e_tau.
    """
    score = 0.0
    score += 2.0 if state.beat_in_bar == 0 else 0.4
    score += 1.5 if state.boundary_lvl == boundary_level else 0.0
    score += 1.2 if state.key_id == primary_key_id else 0.5
    if is_start:
        score += 1.1 if state.role_id == 0 else 0.0
        score += 0.8 if state.head_id == 1 else 0.2
    else:
        score += 1.1 if state.role_id == 3 else 0.4
        score += 0.8 if state.head_id == 1 else 0.3

    if weights is not None and section is not None and vocabularies is not None:
        if weights.lambda_section_style > 0.0:
            sw = weights.style_weights
            if section.allowed_meters and vocabularies.meters.has_id(state.meter_id):
                meter_label = vocabularies.meters.token_for_id(state.meter_id).label
                if meter_label in section.allowed_meters:
                    score += sw.meter * weights.lambda_section_style
            if section.key_region and vocabularies.keys.has_id(state.key_id):
                state_root = vocabularies.keys.token_for_id(state.key_id).root_pc
                from aimusic.theory.tonal import tonal_distance
                d_min = min(tonal_distance(state_root, r, edo) for r in section.key_region)
                key_affinity = 1.0 / (1.0 + float(d_min))
                score += key_affinity * sw.key_region * weights.lambda_section_style
            elif section.target_key_id is not None and vocabularies.keys.has_id(state.key_id):
                state_root = vocabularies.keys.token_for_id(state.key_id).root_pc
                if state_root == section.target_key_id:
                    score += sw.key_region * weights.lambda_section_style
            if section.groove_family and vocabularies.grooves.has_id(state.groove_id):
                groove_tok = vocabularies.grooves.token_for_id(state.groove_id)
                if groove_tok.family == section.groove_family:
                    score += sw.groove_family * weights.lambda_section_style
            if section.preferred_roles and vocabularies.roles.has_id(state.role_id):
                role_label = vocabularies.roles.token_for_id(state.role_id).label
                if role_label in section.preferred_roles:
                    score += sw.role * weights.lambda_section_style
            if section.boundary_level > 0 and state.boundary_lvl != section.boundary_level:
                score -= sw.boundary * weights.lambda_section_style * abs(state.boundary_lvl - section.boundary_level)
            if is_start and state.beat_in_bar != 0:
                is_multi = vocabularies.meters is not None and len(vocabularies.meters) > 1
                align_factor = weights.multi_meter_alignment_factor if is_multi else 1.0
                score -= sw.start_alignment * weights.lambda_section_style * align_factor

        if weights.lambda_target_tension > 0.0 and target_tension is not None:
            from aimusic.scoring.tension import beat_tension, transition_target_tension_energy
            rel_t = beat_tension(None, state, vocabularies, edo)
            e_tau = transition_target_tension_energy(rel_t, target_tension, weights.sigma_tension)
            score -= weights.lambda_target_tension * e_tau

    return score


def _build_endpoint_distribution(
    *,
    time_index: int,
    beat_in_bar_by_meter: dict[int, int],
    is_start: bool,
    run_config: MethodARunConfig,
    vocabularies: Vocabularies,
    sections: Optional[Sequence[PlanningSection]] = None,
    timeline: Optional[SectionTimeline] = None,
    edo: Optional[int] = None,
    form_meter_id: int | None = None,
) -> EndpointDistribution:
    resolved_edo = run_config.edo if edo is None else edo
    plan_config = run_config.plan_config

    if timeline is not None:
        resolved_timeline = timeline
    elif sections is not None:
        resolved_timeline = SectionTimeline(
            tuple(sections),
            total_beats=run_config.total_beats,
            edo=resolved_edo,
            multi_meter=len(run_config.style_config.allowed_meters) > 1,
        )
    else:
        sec_plan = build_section_plan(run_config)
        resolved_timeline = SectionTimeline(
            tuple(sec_plan),
            total_beats=run_config.total_beats,
            edo=resolved_edo,
            multi_meter=len(run_config.style_config.allowed_meters) > 1,
        )

    if is_start:
        sec = resolved_timeline.at_state(time_index)
        target_tension = float(resolved_timeline.target_tension(time_index))
    else:
        sec = (
            next((s for s in resolved_timeline.sections if s.end_time == time_index), None)
            or resolved_timeline.at_state(time_index)
        )
        offset = time_index - sec.start_time
        length = max(1, sec.end_time - sec.start_time)
        target_tension = float(interpolate_arc(sec.target_tension_arc, offset, length))

    has_style_guidance = (
        sec is not None
        and run_config.prior_weights is not None
        and run_config.prior_weights.lambda_section_style > 0.0
    )
    sw = run_config.prior_weights.style_weights if run_config.prior_weights else SectionStyleWeights()

    groove_ids = list(_groove_anchor_ids(run_config.style_config, vocabularies))
    if has_style_guidance and sec is not None and sec.groove_family and sw.groove_family > 0.0:
        sec_grooves = [g.id for g in vocabularies.grooves if g.family == sec.groove_family]
        if sec_grooves:
            groove_ids = list(dict.fromkeys(sec_grooves + groove_ids))

    key_ids = list(_key_anchor_ids(run_config, vocabularies, edo=resolved_edo))
    if has_style_guidance and sec is not None and sw.key_region > 0.0:
        if sec.key_region:
            sec_keys = key_ids_for_pcs(sec.key_region, vocabularies)
            if sec_keys:
                key_ids = list(dict.fromkeys(list(sec_keys) + key_ids))
        elif sec.target_key_id is not None:
            sec_keys = key_ids_for_pcs((sec.target_key_id,), vocabularies)
            if sec_keys:
                key_ids = list(dict.fromkeys(list(sec_keys) + key_ids))

    head_ids = (1, 2)
    chord_qualities = ("maj", "min")

    scored_candidates: list[tuple[float, BeatState]] = []
    allowed_meter_ids = _meter_ids(run_config.style_config, vocabularies)
    if has_style_guidance and sec is not None and sec.allowed_meters and sw.meter > 0.0:
        sec_meters = [
            vocabularies.meters.token_for_label(m).id
            for m in sec.allowed_meters
            if m in vocabularies.meters.label_map
        ]
        if sec_meters:
            allowed_meter_ids = tuple(dict.fromkeys(sec_meters + list(allowed_meter_ids)))

    if form_meter_id is not None:
        allowed_meter_ids = (form_meter_id,)

    for meter_id in allowed_meter_ids:
        beat_in_bar = beat_in_bar_by_meter[meter_id]
        strong_beats = vocabularies.meters.token_for_id(meter_id).strong_beats

        if is_start:
            base_lvl = _endpoint_boundary_level(is_start=True, beat_in_bar=beat_in_bar, strong_beats=strong_beats)
            if has_style_guidance and sec is not None and sw.boundary > 0.0:
                desired_level = sec.boundary_level
                if _is_legal_boundary_level(desired_level, beat_in_bar, strong_beats):
                    boundary_level = desired_level
                else:
                    boundary_level = _highest_legal_boundary_level(beat_in_bar, strong_beats)
                    sec_name = sec.name if sec is not None else "start"
                    _logger.info(
                        "Start endpoint boundary_level %d for section '%s' is illegal at beat_in_bar=%d; "
                        "falling back to highest legal level %d",
                        desired_level,
                        sec_name,
                        beat_in_bar,
                        boundary_level,
                    )
            else:
                boundary_level = base_lvl
        else:
            base_lvl = _endpoint_boundary_level(is_start=False, beat_in_bar=beat_in_bar, strong_beats=strong_beats)
            if has_style_guidance and sec is not None and sw.boundary > 0.0:
                desired_level = sec.boundary_level
                if _is_legal_boundary_level(desired_level, beat_in_bar, strong_beats):
                    boundary_level = desired_level
                else:
                    boundary_level = _highest_legal_boundary_level(beat_in_bar, strong_beats)
                    sec_name = sec.name if sec is not None else "end"
                    _logger.info(
                        "End endpoint boundary_level %d for section '%s' is illegal at beat_in_bar=%d; "
                        "falling back to highest legal level %d",
                        desired_level,
                        sec_name,
                        beat_in_bar,
                        boundary_level,
                    )
            else:
                boundary_level = base_lvl

        role_ids: tuple[int, ...]
        if is_start or boundary_level > 0:
            role_ids = (0, 1) if is_start else (3, 2)
        else:
            role_ids = (0, 1)

        if has_style_guidance and sec is not None and sec.preferred_roles and sw.role > 0.0:
            pref_roles = [
                vocabularies.roles.token_for_label(r).id
                for r in sec.preferred_roles
                if r in vocabularies.roles.label_map
                and not (not is_start and boundary_level >= 2 and r == "hold")
            ]
            if pref_roles:
                role_ids = tuple(dict.fromkeys(pref_roles + list(role_ids)))
        if has_style_guidance and not is_start and boundary_level >= 2 and hasattr(vocabularies, "roles") and vocabularies.roles:
            hold_token = vocabularies.roles.label_map.get("hold")
            if hold_token is not None:
                role_ids = tuple(r for r in role_ids if r != hold_token.id)


        for key_id in key_ids:
            for quality in chord_qualities:
                chord_id = _chord_id_for(key_id, quality, vocabularies)
                for role_id in role_ids:
                    for head_id in head_ids:
                        for groove_id in groove_ids:
                            state = BeatState(
                                meter_id=meter_id,
                                beat_in_bar=beat_in_bar,
                                boundary_lvl=boundary_level,
                                key_id=key_id,
                                chord_id=chord_id,
                                role_id=role_id,
                                head_id=head_id,
                                groove_id=groove_id,
                            )
                            score = _candidate_score(
                                state,
                                is_start=is_start,
                                boundary_level=boundary_level,
                                primary_key_id=key_ids[0],
                                section=sec,
                                vocabularies=vocabularies,
                                weights=run_config.prior_weights,
                                target_tension=target_tension,
                                edo=resolved_edo,
                            )
                            score += (
                                run_config.plan_config.start_anchor_weight
                                if is_start
                                else run_config.plan_config.end_anchor_weight
                            )
                            scored_candidates.append((score, state))

    scored_candidates.sort(key=lambda item: (-item[0], _state_sort_key(item[1])))
    unique_states: list[BeatState] = []
    unique_scores: list[float] = []
    seen = set()
    for score, state in scored_candidates:
        if state in seen:
            continue
        seen.add(state)
        unique_states.append(state)
        unique_scores.append(score)
        if len(unique_states) >= plan_config.endpoint_top_k:
            break

    layer = Layer(time_index=time_index, states=tuple(unique_states))
    return EndpointDistribution(
        layer=layer,
        probabilities=_softmax(unique_scores, plan_config.endpoint_temperature),
    )



def generate_start_endpoint_distribution(
    run_config: MethodARunConfig,
    *,
    vocabularies: Optional[Vocabularies] = None,
    sections: Optional[Sequence[PlanningSection]] = None,
    timeline: Optional[SectionTimeline] = None,
    edo: Optional[int] = None,
) -> EndpointDistribution:
    resolved_edo = run_config.edo if edo is None else edo
    resolved_vocabs = _resolved_vocabs(
        vocabularies, run_config.style_config, resolved_edo
    )
    beat_positions = {meter_id: 0 for meter_id in _meter_ids(run_config.style_config, resolved_vocabs)}
    return _build_endpoint_distribution(
        time_index=0,
        beat_in_bar_by_meter=beat_positions,
        is_start=True,
        run_config=run_config,
        vocabularies=resolved_vocabs,
        sections=sections,
        timeline=timeline,
        edo=resolved_edo,
    )


def generate_end_endpoint_distribution(
    run_config: MethodARunConfig,
    *,
    vocabularies: Optional[Vocabularies] = None,
    sections: Optional[Sequence[PlanningSection]] = None,
    timeline: Optional[SectionTimeline] = None,
    edo: Optional[int] = None,
) -> EndpointDistribution:
    resolved_edo = run_config.edo if edo is None else edo
    resolved_vocabs = _resolved_vocabs(
        vocabularies, run_config.style_config, resolved_edo
    )
    beat_positions = {}
    for meter_id in _meter_ids(run_config.style_config, resolved_vocabs):
        beats_per_bar = resolved_vocabs.meters.token_for_id(meter_id).beats_per_bar
        beat_positions[meter_id] = run_config.total_beats % beats_per_bar
    return _build_endpoint_distribution(
        time_index=run_config.total_beats,
        beat_in_bar_by_meter=beat_positions,
        is_start=False,
        run_config=run_config,
        vocabularies=resolved_vocabs,
        sections=sections,
        timeline=timeline,
        edo=resolved_edo,
    )


def generate_method_a_endpoints(
    run_config: MethodARunConfig,
    *,
    vocabularies: Optional[Vocabularies] = None,
    key: Optional[RNGKey] = None,
    sample_endpoints: bool = False,
    sections: Optional[Sequence[PlanningSection]] = None,
    timeline: Optional[SectionTimeline] = None,
    edo: Optional[int] = None,
) -> MethodAEndpoints | tuple[MethodAEndpoints, RNGKey]:
    """Generate endpoint distributions and section metadata.

    When key is omitted, returns MethodAEndpoints without selecting singleton states.
    When key is provided, selects start and terminal states and returns (MethodAEndpoints, next_key).
    """
    resolved_edo = run_config.edo if edo is None else edo
    resolved_vocabs = _resolved_vocabs(
        vocabularies, run_config.style_config, resolved_edo
    )
    resolved_sections = (
        tuple(sections)
        if sections is not None
        else (run_config.sections if run_config.sections is not None else build_section_plan(run_config))
    )
    resolved_timeline = (
        timeline
        if timeline is not None
        else SectionTimeline(
            resolved_sections,
            total_beats=run_config.total_beats,
            edo=resolved_edo,
            multi_meter=len(run_config.style_config.allowed_meters) > 1,
        )
    )
    pi0 = generate_start_endpoint_distribution(
        run_config,
        vocabularies=resolved_vocabs,
        sections=resolved_sections,
        timeline=resolved_timeline,
        edo=resolved_edo,
    )
    piT = generate_end_endpoint_distribution(
        run_config,
        vocabularies=resolved_vocabs,
        sections=resolved_sections,
        timeline=resolved_timeline,
        edo=resolved_edo,
    )
    if key is None:
        return MethodAEndpoints(
            pi0=pi0,
            piT=piT,
            sections=resolved_sections,
        )
    start_choice, next_key = _choose_endpoint_state(
        pi0,
        key=key,
        sample=sample_endpoints,
    )
    end_choice, next_key = _choose_endpoint_state(
        piT,
        key=next_key,
        sample=sample_endpoints,
    )
    return ChosenMethodAEndpoints(
        pi0=pi0,
        piT=piT,
        sections=resolved_sections,
        start_choice=start_choice,
        end_choice=end_choice,
    ), next_key


def select_singleton_endpoints(
    endpoints: MethodAEndpoints,
    *,
    key: RNGKey,
    sample: bool = False,
) -> tuple[EndpointChoice, EndpointChoice, RNGKey]:
    """SINGLETON-mode only: choose one start and one terminal state (argmax or sample)."""
    if not isinstance(key, RNGKey):
        raise TypeError("key must be an RNGKey.")
    start_choice, next_key = _choose_endpoint_state(endpoints.pi0, key=key, sample=sample)
    end_choice, next_key = _choose_endpoint_state(endpoints.piT, key=next_key, sample=sample)
    return start_choice, end_choice, next_key


def _with_endpoint_chord(endpoint: EndpointDistribution, chord_id: int) -> EndpointDistribution:
    masses: dict[BeatState, float] = {}
    for state, mass in zip(endpoint.layer.states, endpoint.probabilities):
        state = replace(state, chord_id=chord_id)
        masses[state] = masses.get(state, 0.0) + mass
    return EndpointDistribution(
        layer=replace(endpoint.layer, states=tuple(masses)),
        probabilities=tuple(masses.values()),
    )


@dataclass(frozen=True)
class MethodAGraphStage:
    """Everything Method A builds before the Schrodinger-bridge solve (shared graph stage)."""

    tonal_context: TonalContext
    vocabularies: Vocabularies
    sb_config: SBConfig
    stream_ids: Tuple[str, ...]
    streams: Mapping[str, RNGKey]
    next_key: RNGKey
    endpoints: MethodAEndpoints
    timeline: SectionTimeline
    start_choice: Optional[EndpointChoice]
    end_choice: Optional[EndpointChoice]
    start_endpoint: Any
    end_endpoint: Any
    graph: SparseGraph


def build_method_a_graph(
    run_config: MethodARunConfig,
    *,
    key: RNGKey,
    prior: Optional[Prior] = None,
    vocabularies: Optional[Vocabularies] = None,
    meter_form: tuple[tuple[str, int], ...] = (),
    harmony_form: tuple[tuple[int, str], ...] = (),
    performance: Performance | None = None,
    stitch_policy: Optional[StitchPolicy] = None,
    tonal_metric: TonalMetric | None = None,
    candidate_generator: CandidateGenerator | None = None,
) -> MethodAGraphStage:
    """Single-pass Method A up to and including the sparse graph; never touches the SB solver.

    ``run_method_a`` calls this and then solves the bridge, so a caller that must not pay for the
    solve (the evaluation ``no_sb`` baseline) gets exactly the same graph by calling it directly.
    """
    _logger.info(f"Method A: {run_config.total_beats} beats, seed={run_config.seed}")
    tonal_context = build_tonal_context(
        run_config.edo,
        run_config.style_config,
        vocabularies=vocabularies,
    )
    resolved_vocabs = tonal_context.vocabularies
    resolved_sb = _resolved_sb_config(run_config)
    if not isinstance(key, RNGKey):
        raise TypeError("key must be an RNGKey.")
    stream_ids = (
        "endpoint_choice", "candidate_proposal", "bridge_sampling",
        "decoder.comping", "decoder.bass", "decoder.lead", "decoder.drums",
    )
    streams, next_key = allocate_named_keys(key, stream_ids)
    timeline, validation_messages = build_executable_section_timeline(
        run_config,
        resolved_vocabs,
    )
    resolved_sections = timeline.sections
    for message in validation_messages:
        _logger.warning(message)
    endpoints = generate_method_a_endpoints(
        run_config,
        vocabularies=resolved_vocabs,
        sections=resolved_sections,
        timeline=timeline,
        edo=run_config.edo,
    )
    assert isinstance(endpoints, MethodAEndpoints)
    meter_schedule: tuple[int, ...] = ()
    section_starts: set[int] = set()
    if meter_form:
        schedule: list[int] = []
        for meter, pulses in meter_form:
            if pulses < 1:
                raise ValueError("Meter form sections must contain at least one pulse.")
            if schedule:
                section_starts.add(len(schedule))
            schedule.extend([resolved_vocabs.meters.token_for_label(meter).id] * pulses)
        start_config = replace(run_config, style_config=replace(
            run_config.style_config, allowed_meters=(meter_form[0][0],),
        ))
        end_config = replace(
            run_config, total_beats=meter_form[-1][1], sb_config=None,
            style_config=replace(run_config.style_config, allowed_meters=(meter_form[-1][0],)),
            sections=(replace(resolved_sections[-1], start_time=0, end_time=meter_form[-1][1]),)
            if run_config.sections is not None else None,
        )
        terminal = generate_end_endpoint_distribution(end_config, vocabularies=resolved_vocabs)
        endpoints = replace(
            endpoints,
            pi0=generate_start_endpoint_distribution(start_config, vocabularies=resolved_vocabs),
            piT=replace(terminal, layer=replace(terminal.layer, time_index=run_config.total_beats)),
        )
        meter_schedule = (*schedule, schedule[-1])
    chord_schedule: tuple[int, ...] = ()
    if harmony_form:
        if len(harmony_form) != run_config.total_beats:
            raise ValueError("Harmony form must cover every sounding pulse.")
        chord_ids = {(token.root_pc, token.quality): token.id for token in resolved_vocabs.chords}
        chord_schedule = tuple(chord_ids[chord] for chord in harmony_form)
        endpoints = replace(
            endpoints,
            pi0=_with_endpoint_chord(endpoints.pi0, chord_schedule[0]),
            piT=_with_endpoint_chord(endpoints.piT, chord_schedule[-1]),
        )
    start_choice: Optional[EndpointChoice] = None
    end_choice: Optional[EndpointChoice] = None
    if run_config.endpoint_mode is EndpointMode.SINGLETON:
        # Selection lives only in this branch: pick one state per side, then
        # collapse to delta distributions.
        start_choice, end_choice, _ = select_singleton_endpoints(
            endpoints,
            key=streams["endpoint_choice"],
            sample=run_config.use_sampling,
        )
        start_endpoint = _singleton_endpoint_distribution(start_choice.state, time_index=0)
        end_endpoint = _singleton_endpoint_distribution(
            end_choice.state, time_index=run_config.total_beats
        )
    else:
        # DISTRIBUTION: no choice. Keep every positive-mass start/terminal state.
        start_endpoint = _positive_mass_distribution(endpoints.pi0)
        end_endpoint = _positive_mass_distribution(endpoints.piT)
    _logger.info(
        f"Endpoints ({run_config.endpoint_mode.value}): "
        f"{len(start_endpoint.layer)} start states, {len(end_endpoint.layer)} terminal states"
    )
    graph, _ = build_sparse_graph(
        start_layer=start_endpoint.layer,
        end_layer=end_endpoint.layer,
        total_beats=run_config.total_beats,
        sb_config=resolved_sb,
        style_config=run_config.style_config,
        vocabularies=resolved_vocabs,
        prior=NullPrior() if prior is None else prior,
        weights=run_config.prior_weights,
        edo=run_config.edo,
        key=streams["candidate_proposal"],
        d_max=resolved_sb.d_max,
        meter_schedule=meter_schedule,
        chord_schedule=chord_schedule,
        section_starts=frozenset(section_starts),
        sections=endpoints.sections,
        timeline=timeline,
        section_guided_proposals=(
            run_config.plan_config.section_guided_proposals
            or resolved_sb.section_guided_proposals
        ),
        stitch_policy=stitch_policy,
        tonal_metric=tonal_metric,
        candidate_generator=candidate_generator,
    )
    if performance is not None:
        graph = expand_performance(graph, performance, resolved_vocabs)
    _logger.info(f"Graph built: {len(graph.layers)} layers, {sum(len(l.states) for l in graph.layers)} states")
    return MethodAGraphStage(
        tonal_context=tonal_context,
        vocabularies=resolved_vocabs,
        sb_config=resolved_sb,
        stream_ids=stream_ids,
        streams=streams,
        next_key=next_key,
        endpoints=endpoints,
        timeline=timeline,
        start_choice=start_choice,
        end_choice=end_choice,
        start_endpoint=start_endpoint,
        end_endpoint=end_endpoint,
        graph=graph,
    )


def run_method_a(
    run_config: MethodARunConfig,
    *,
    key: RNGKey,
    prior: Optional[Prior] = None,
    vocabularies: Optional[Vocabularies] = None,
    meter_form: tuple[tuple[str, int], ...] = (),
    harmony_form: tuple[tuple[int, str], ...] = (),
    performance: Performance | None = None,
    stitch_policy: Optional[StitchPolicy] = None,
    tonal_metric: TonalMetric | None = None,
    candidate_generator: CandidateGenerator | None = None,
) -> tuple[MethodAPlanResult | SectionWisePlanResult, RNGKey]:
    """Run Method A from endpoint planning through SB path extraction."""
    if isinstance(run_config, MethodBRunConfig):
        raise ValueError("Use run_method_b for MethodBRunConfig")
    if run_config.plan_config.sectioning_strategy is SectioningStrategy.SECTION_WISE:
        if meter_form or harmony_form or performance:
            raise ValueError("Meter and harmony forms require a single bridge across all sections.")
        return run_section_wise(
            run_config, key=key, prior=prior, vocabularies=vocabularies,
            tonal_metric=tonal_metric, candidate_generator=candidate_generator,
        )
    stage = build_method_a_graph(
        run_config, key=key, prior=prior, vocabularies=vocabularies,
        meter_form=meter_form, harmony_form=harmony_form, performance=performance,
        stitch_policy=stitch_policy, tonal_metric=tonal_metric, candidate_generator=candidate_generator,
    )
    tonal_context, resolved_vocabs, resolved_sb = stage.tonal_context, stage.vocabularies, stage.sb_config
    stream_ids, streams, next_key = stage.stream_ids, stage.streams, stage.next_key
    endpoints, start_choice, end_choice = stage.endpoints, stage.start_choice, stage.end_choice
    timeline = stage.timeline
    start_endpoint, end_endpoint, graph = stage.start_endpoint, stage.end_endpoint, stage.graph
    # feasibility (L1 + L2 max-flow) -> fallback by policy -> build_sb_problem ->
    # solve_sb -> convergence + marginal validation. Raises on any failure, so path
    # extraction below only ever sees a validated bridge.
    solved = solve_endpoint_bridge(
        graph,
        start_endpoint,
        end_endpoint,
        sb_config=resolved_sb,
        policy=run_config.unreachable_policy,
        flow_tolerance=run_config.endpoint_flow_tolerance,
        max_fallback_iterations=run_config.max_fallback_iterations,
        marginal_tolerance=run_config.endpoint_marginal_tolerance,
        capacity_epsilon=run_config.endpoint_capacity_epsilon,
        interior_margin=run_config.endpoint_interior_margin,
    )
    graph = solved.graph  # restricted: zero-mass boundary states and dead paths pruned
    resolution = solved.resolution
    problem, solution, bridge = solved.problem, solved.solution, solved.bridge
    start_mass, end_mass = solved.start_mass, solved.end_mass
    if resolution.request_modified:
        _logger.warning(
            f"Endpoint distributions modified {list(resolution.modifications)} "
            f"({resolution.termination_reason}): "
            f"start removed={start_mass.removed_state_mass:.6f} "
            f"trimmed={start_mass.trimmed_mass:.6f}, "
            f"terminal removed={end_mass.removed_state_mass:.6f} "
            f"trimmed={end_mass.trimmed_mass:.6f}"
        )
    aligned_endpoints = MethodAEndpoints(
        pi0=start_mass.effective,
        piT=end_mass.effective,
        sections=endpoints.sections,
    )
    _logger.info(f"SB solved: converged={solution.trace.converged}, iterations={solution.trace.iterations}")

    if run_config.use_sampling:
        sampled_path, _ = sample_bridge_path(bridge, streams["bridge_sampling"], include_edges=True, include_debug=True)
        path = sampled_path.path
        path_score = None
        _logger.info(f"Sampled path: {len(path) - 1} beats")
    else:
        path, path_score = map_bridge_path(bridge)
        sampled_path = None
        _logger.info(f"MAP path: {len(path) - 1} beats")

    from aimusic.scoring.gttm_features import FEATURE_REGISTRY
    trans_diags: list[TransitionDiagnostic] = []
    for t in range(len(path) - 1):
        source = path[t]
        target = path[t + 1]

        edge = None
        if t < len(graph.edges_by_time):
            for e in graph.edges_by_time[t]:
                if e.source == source and e.target == target:
                    edge = e
                    break
        if edge is None:
            raise ValueError(
                f"No matching edge in graph at time {t} for path transition {source} -> {target}"
            )

        edge_diag = None
        if graph.edge_diagnostics_by_time and t < len(graph.edge_diagnostics_by_time):
            for item in graph.edge_diagnostics_by_time[t]:
                if item.source == source and item.target == target:
                    edge_diag = item
                    break
        if edge_diag is None:
            raise ValueError(
                f"No matching edge score breakdown in graph at time {t} for path transition {source} -> {target}"
            )

        arrival_time = t + 1
        sec = timeline.at_state(arrival_time)
        sec_idx = timeline.section_index(arrival_time)
        is_start = timeline.is_section_start(arrival_time)

        family_breakdown: dict[str, float] = {
            "meter": 0.0,
            "grouping": 0.0,
            "harmonic": 0.0,
            "prolongational_role": 0.0,
            "melodic_head": 0.0,
            "groove": 0.0,
        }
        for fname, val in edge_diag.raw_feature_contributions.items():
            if fname in FEATURE_REGISTRY:
                family_breakdown[FEATURE_REGISTRY[fname].family] += float(val)

        target_tension_val = (
            float(edge_diag.target_tension)
            if edge_diag.target_tension is not None
            else float(timeline.target_tension(arrival_time))
        )
        realized_tension_val = (
            float(edge_diag.realized_tension)
            if edge_diag.realized_tension is not None
            else 0.0
        )

        diag = TransitionDiagnostic(
            time_index=t,
            arrival_time=arrival_time,
            section_name=sec.name,
            section_index=sec_idx,
            is_section_start=is_start,
            source_state=edge.source,
            target_state=edge.target,
            data_logp=float(edge_diag.data_logp),
            data_contribution=float(edge_diag.data_contribution),
            gttm_raw_features=dict(edge_diag.raw_feature_contributions),
            gttm_weighted_features=dict(edge_diag.weighted_feature_contributions),
            gttm_family_breakdown=family_breakdown,
            gttm_contribution=float(edge_diag.gttm_contribution),
            target_tension=target_tension_val,
            realized_tension=realized_tension_val,
            tension_deviation=float(edge_diag.tension_deviation),
            target_tension_energy=float(edge_diag.target_tension_energy),
            target_tension_contribution=float(edge_diag.target_tension_contribution),
            section_style_components=dict(edge_diag.section_style_components),
            section_style_energy=float(edge_diag.section_style_energy),
            section_style_contribution=float(edge_diag.section_style_contribution),
            stitch_cost=float(getattr(edge_diag, "stitch_cost", 0.0)),
            performance_contribution=edge_diag.performance_contribution,
            groove_energy_contribution=edge_diag.groove_energy_contribution,
            target_groove_energy=edge_diag.target_groove_energy,
            realized_groove_energy=edge_diag.realized_groove_energy,
            final_log_weight=float(edge.log_weight),
            right_context_states=tuple(edge_diag.right_contexts),
        )
        try:
            diag.verify_decomposition(tol=1e-9)
        except Exception as exc:
            raise ValueError(
                f"Transition decomposition verification failed at time {t} (arrival {arrival_time}): {exc}"
            ) from exc
        trans_diags.append(diag)


    diagnostics = MethodAPlanDiagnostics(
        section_tags=tuple(section.name for section in endpoints.sections),
        target_tension_arcs=tuple(section.target_tension_arc for section in endpoints.sections),
        chosen_start_state=None if start_choice is None else start_choice.state,
        chosen_end_state=None if end_choice is None else end_choice.state,
        endpoint_selection_mode=(
            "distribution" if start_choice is None else start_choice.selection_mode
        ),
        chosen_start_probability=(
            None if start_choice is None else start_choice.selected_probability
        ),
        chosen_end_probability=(
            None if end_choice is None else end_choice.selected_probability
        ),
        path_mode="sample" if run_config.use_sampling else "map",
        graph_layer_sizes=graph.diagnostics.layer_sizes,
        bridge_iterations=solution.trace.iterations,
        bridge_converged=solution.trace.converged,
        rng_stream_ids=stream_ids,
        transition_diagnostics=tuple(trans_diags),
        timeline=timeline,
        endpoint_mode=run_config.endpoint_mode.value,
        endpoint_request_modified=resolution.request_modified,
        endpoint_modifications=resolution.modifications,
        endpoint_start_feasible_mass=start_mass.feasible_mass,
        endpoint_end_feasible_mass=end_mass.feasible_mass,
    )
    return MethodAPlanResult(
        run_config=run_config,
        tonal_context=tonal_context,
        vocabularies=resolved_vocabs,
        endpoints=aligned_endpoints,
        graph=graph,
        sb_problem=problem,
        sb_solution=solution,
        bridge=bridge,
        path=path,
        path_score=path_score,
        sampled_path=sampled_path,
        diagnostics=diagnostics,
        path_edge_diagnostics=graph.diagnostics_for_path(path),
        timeline=timeline,
        start_mass=start_mass,
        end_mass=end_mass,
        endpoint_resolution=resolution,
    ), next_key


@dataclass(frozen=True)
class _LoopForm:
    """Global pulse coordinates, independent of the two solver windows."""

    meter_form: tuple[tuple[str, int], ...]
    harmony_form: tuple[tuple[int, str], ...]
    performance: Performance | None
    targets: tuple[PlanningSection, ...] | None


def _loop_schedule(
    form: _LoopForm, config: MethodARunConfig, vocab: Vocabularies, midpoint: int,
) -> tuple[tuple[int, ...], tuple[int, ...], frozenset[int], int]:
    meters: list[int] = []
    downbeats: list[int] = []
    joins: set[int] = set()
    for label, count in form.meter_form:
        if label not in config.style_config.allowed_meters or label not in vocab.meters.label_map:
            raise ValueError(f"Unsupported Method B meter {label!r}.")
        meter = vocab.meters.token_for_label(label)
        if count <= 0 or count % meter.beats_per_bar:
            raise ValueError("Method B requires whole bars of an allowed meter in each form segment.")
        downbeats.extend(range(len(meters), len(meters) + count, meter.beats_per_bar))
        meters.extend([meter.id] * count)
        joins.add(len(meters))
    if len(meters) != config.total_beats:
        raise ValueError("Method B meter form must cover every sounding pulse.")
    if midpoint not in downbeats:
        raise ValueError("Genre Method B midpoint must be a downbeat in native pulses.")
    for target in form.targets or ():
        if target.start_time not in downbeats:
            raise ValueError(f"Section {target.name!r} must start on a downbeat.")
    chords: tuple[int, ...] = ()
    if form.harmony_form:
        if len(form.harmony_form) != config.total_beats:
            raise ValueError("Harmony form must cover every sounding pulse.")
        chord_ids = {(token.root_pc, token.quality): token.id for token in vocab.chords}
        try:
            chords = tuple(chord_ids[chord] for chord in form.harmony_form)
        except KeyError as exc:
            raise ValueError(f"Missing Method B chord in vocabulary: {exc}") from exc
    return (*meters, meters[0]), chords, frozenset(joins), downbeats.index(midpoint)


def _loop_boundary(
    pulse: int, config: MethodARunConfig, vocab: Vocabularies, timeline: SectionTimeline,
    meters: tuple[int, ...], chords: tuple[int, ...], joins: frozenset[int],
) -> EndpointDistribution:
    """Choose on the destination downbeat, before truncating the candidate set."""
    def side(start: bool) -> EndpointDistribution:
        distribution = _build_endpoint_distribution(
            time_index=config.total_beats if not start and pulse == 0 else pulse,
            beat_in_bar_by_meter={meters[pulse]: 0}, form_meter_id=meters[pulse],
            is_start=start, run_config=config, vocabularies=vocab, timeline=timeline,
        )
        if chords:
            distribution = _with_endpoint_chord(distribution, chords[pulse])
        return distribution

    left = side(False)
    states = left.layer.states
    if pulse == 0 or pulse in joins:
        level = vocab.boundaries.token_for_label("section").id
        states = tuple(replace(state, boundary_lvl=level) for state in states)
    left = replace(left, layer=Layer(time_index=pulse, states=states))
    return shared_boundary_distribution(left, side(True), config.plan_config.stitching, vocab, config.edo)


def run_method_b(
    run_config: MethodBRunConfig, *, key: RNGKey, prior: Optional[Prior] = None,
    vocabularies: Optional[Vocabularies] = None, tonal_metric: TonalMetric | None = None,
    candidate_generator: CandidateGenerator | None = None,
    meter_form: tuple[tuple[str, int], ...] = (),
    harmony_form: tuple[tuple[int, str], ...] = (),
    performance: Performance | None = None,
    section_targets: tuple[PlanningSection, ...] | None = None,
) -> tuple[SectionWisePlanResult, RNGKey]:
    """Compose two solved kernels. Only singleton mode pins the exact return state."""
    if not isinstance(run_config, MethodBRunConfig):
        raise TypeError("Method B requires MethodBRunConfig")
    mid = run_config.loop_midpoint
    sections = (
        PlanningSection("leg1", 0, mid, 2, (0.2, 0.85, 0.5)),
        PlanningSection("leg2", mid, run_config.total_beats, 3, (0.5, 0.85, 0.2)),
    )
    # The midpoint is a beat landmark and need not start a new bar.
    config = MethodARunConfig(**{
        **vars(run_config), "sections": sections,
        "plan_config": replace(run_config.plan_config, method=PlanMethod.METHOD_A,
                               loop_midpoint=None, sectioning_strategy=SectioningStrategy.SECTION_WISE,
                               section_names=("leg1", "leg2")),
    })
    form = None
    if meter_form or harmony_form or performance is not None or section_targets is not None:
        if performance is not None:
            if len(performance.pulses) != run_config.total_beats:
                raise ValueError("Performance form and bridge horizon disagree.")
            if section_targets is None:
                section_targets = performance.sections()
        if not meter_form:
            if len(config.style_config.allowed_meters) != 1:
                raise ValueError("Mixed-meter Method B requires an explicit meter form.")
            meter_form = ((config.style_config.allowed_meters[0], config.total_beats),)
        form = _LoopForm(meter_form, harmony_form, performance, section_targets)
    result, next_key = run_section_wise(
        config, key=key, prior=prior, vocabularies=vocabularies,
        tonal_metric=tonal_metric, candidate_generator=candidate_generator, _loop=True, _form=form,
    )
    return replace(result, run_config=run_config), next_key


def run_section_wise(
    run_config: MethodARunConfig,
    *,
    key: RNGKey,
    prior: Optional[Prior] = None,
    vocabularies: Optional[Vocabularies] = None,
    tonal_metric: TonalMetric | None = None,
    candidate_generator: CandidateGenerator | None = None,
    _loop: bool = False,
    _form: _LoopForm | None = None,
) -> tuple[SectionWisePlanResult, RNGKey]:
    """Solve once per section with shared multi-state boundary marginals."""
    if not isinstance(key, RNGKey):
        raise TypeError("key must be an RNGKey.")
    tonal_context = build_tonal_context(run_config.edo, run_config.style_config, vocabularies=vocabularies)
    vocabs = tonal_context.vocabularies
    sections = (
        run_config.sections
        if run_config.sections is not None
        else build_section_plan(run_config)
    )
    target_sections = _form.targets if _form and _form.targets is not None else sections
    meters: tuple[int, ...] = ()
    chords: tuple[int, ...] = ()
    joins_at: frozenset[int] = frozenset()
    midpoint_bar = 0
    timeline = SectionTimeline(
        sections=target_sections,
        total_beats=run_config.total_beats,
        edo=run_config.edo,
        multi_meter=len(run_config.style_config.allowed_meters) > 1,
    )
    if run_config.sections is not None and not _loop:
        validation_messages = timeline.validate_executable(
            run_config.style_config,
            vocabs,
            snap_to_bars=False,
        )
        for message in validation_messages:
            _logger.warning(message)
    sb_config = _resolved_sb_config(run_config)
    if _form:
        meters, chords, joins_at, midpoint_bar = _loop_schedule(
            _form, run_config, vocabs, sections[0].end_time,
        )
        seam = _loop_boundary(0, run_config, vocabs, timeline, meters, chords, joins_at)
        endpoints = MethodAEndpoints(
            pi0=seam, piT=replace(seam, layer=replace(seam.layer, time_index=run_config.total_beats)),
            sections=target_sections,
        )
    else:
        generated = generate_method_a_endpoints(
            run_config,
            vocabularies=vocabs,
            sections=sections,
            timeline=timeline,
            edo=run_config.edo,
        )
        assert isinstance(generated, MethodAEndpoints)
        endpoints = generated
    if _loop and not _form:
        # A start-only hold cannot legally close a phrase. Use legal arrival
        # candidates weighted by departure preferences at the loop seam.
        start = shared_boundary_distribution(
            replace(endpoints.piT, layer=replace(endpoints.piT.layer, time_index=0)),
            endpoints.pi0, run_config.plan_config.stitching, vocabs, run_config.edo,
        )
        compatible = tuple(state for state in start.layer.states
                           if state.beat_in_bar == 0 and run_config.total_beats % vocabs.meters.token_for_id(state.meter_id).beats_per_bar == 0)
        if not compatible:
            raise ValueError("Method B requires a whole number of bars in a starting meter")
        start = _align_endpoint_distribution(start, Layer(time_index=0, states=compatible))
        endpoints = replace(endpoints, pi0=start, piT=replace(
            start, layer=replace(start.layer, time_index=run_config.total_beats)))
    start_choice: Optional[EndpointChoice] = None
    end_choice: Optional[EndpointChoice] = None
    if run_config.endpoint_mode is EndpointMode.SINGLETON:
        start_choice, end_choice, _ = select_singleton_endpoints(
            endpoints,
            key=key.derive("endpoint_choice"),
            sample=run_config.use_sampling,
        )
        if _loop:
            end_choice = replace(start_choice, source_distribution=endpoints.piT)
        start_endpoint = _singleton_endpoint_distribution(start_choice.state, time_index=0)
        end_endpoint = _singleton_endpoint_distribution(
            end_choice.state, time_index=run_config.total_beats
        )
    else:
        start_endpoint = _positive_mass_distribution(endpoints.pi0)
        end_endpoint = _positive_mass_distribution(endpoints.piT)
    boundaries = [_sorted_endpoint_distribution(start_endpoint)]
    for index, section in enumerate(sections[:-1]):
        try:
            if _form:
                midpoint = _loop_boundary(section.end_time, run_config, vocabs, timeline, meters, chords, joins_at)
                boundaries.append(_sorted_endpoint_distribution(midpoint))
                continue
            # Use cumulative time for metrical phase, even though solves use local time.
            boundary_run = replace(
                run_config, total_beats=section.end_time, sb_config=None,
                sections=sections[: index + 1],
                plan_config=replace(run_config.plan_config,
                                    sectioning_strategy=SectioningStrategy.SINGLE_PASS),
            )
            distribution = generate_end_endpoint_distribution(
                boundary_run, vocabularies=vocabs, timeline=timeline
            )
            # Respect the authored boundary level where the meter permits it.
            distribution = replace(distribution, layer=replace(
                distribution.layer, states=tuple(
                    replace(state, boundary_lvl=section.boundary_level)
                    if state.beat_in_bar == 0 else state
                    for state in distribution.layer.states
                ),
            ))
            # Start preferences use the same global metrical phase as the end.
            following_start = _build_endpoint_distribution(
                time_index=section.end_time,
                beat_in_bar_by_meter={meter_id: section.end_time % vocabs.meters.token_for_id(meter_id).beats_per_bar
                                      for meter_id in _meter_ids(run_config.style_config, vocabs)},
                is_start=True, run_config=run_config, vocabularies=vocabs, timeline=timeline,
            )
            boundaries.append(_sorted_endpoint_distribution(
                shared_boundary_distribution(
                    distribution,
                    following_start,
                    run_config.plan_config.stitching,
                    vocabs,
                    run_config.edo,
                )
            ))
        except (ValueError, RuntimeError) as exc:
            raise SectionPlanningError(index, section, "boundary planning", exc) from exc
    if _loop and run_config.endpoint_mode is EndpointMode.SINGLETON:
        choice, _ = _choose_endpoint_state(boundaries[1], key=key.derive("midpoint_choice"),
                                           sample=run_config.use_sampling)
        boundaries[1] = _singleton_endpoint_distribution(choice.state, time_index=sections[0].end_time)
    boundaries.append(_sorted_endpoint_distribution(end_endpoint))
    results: list[SectionRunResult] = []
    pending = []
    for index, section in enumerate(sections):
        stage = "graph construction"
        try:
            horizon = section.end_time - section.start_time
            local_sb = replace(sb_config, horizon_t=horizon)
            start = replace(boundaries[index], layer=replace(boundaries[index].layer, time_index=0))
            end = replace(boundaries[index + 1], layer=replace(boundaries[index + 1].layer, time_index=horizon))
            edge_times = tuple(sorted(set(
                ([0] if index > 0 else []) + ([horizon - 1] if index < len(sections) - 1 else [])
            )))
            context = PriorContext(section_name=section.name, metadata=(
                ("section_index", str(index)), ("section_start", str(section.start_time)),
                ("section_end", str(section.end_time)),
                ("boundary_level", str(section.boundary_level)),
                ("target_tension_arc", repr(section.target_tension_arc)),
            ))
            stream_id = f"section.{index}.{section.name}"
            graph, _ = build_sparse_graph(
                start.layer, end.layer, horizon, sb_config=local_sb,
                style_config=run_config.style_config, vocabularies=vocabs,
                prior=prior, weights=run_config.prior_weights, edo=run_config.edo,
                key=key.derive(stream_id).derive("candidate_proposal"), d_max=local_sb.d_max,
                timeline=timeline,
                bar_offset=midpoint_bar if index else 0,
                meter_schedule=meters[section.start_time:section.end_time + 1],
                chord_schedule=chords[section.start_time:section.end_time],
                section_starts=frozenset(t - section.start_time for t in joins_at
                                         if section.start_time < t <= section.end_time),
                time_offset=section.start_time,
                section_guided_proposals=(
                    run_config.plan_config.section_guided_proposals
                    or local_sb.section_guided_proposals
                ),
                section_context=context,
                tonal_metric=tonal_metric, candidate_generator=candidate_generator,
                stitch_policy=StitchPolicy(run_config.plan_config.stitching, vocabs,
                                          run_config.edo, edge_times),
                preserve_start_support=True,
            )
            if _form and _form.performance is not None:
                graph = expand_performance(graph, _form.performance, vocabs, offset=section.start_time)
            pending.append((section, graph, local_sb, stream_id))
        except (ValueError, RuntimeError) as exc:
            raise SectionPlanningError(index, section, stage, exc) from exc
    for index, (section, graph, local_sb, stream_id) in enumerate(pending):
        stage = "endpoint bridge solve"
        try:
            start = replace(
                boundaries[index],
                layer=replace(boundaries[index].layer, time_index=0),
            )
            end = replace(
                boundaries[index + 1],
                layer=replace(boundaries[index + 1].layer, time_index=local_sb.horizon_t),
            )
            solved = solve_endpoint_bridge(
                graph,
                start,
                end,
                sb_config=local_sb,
                policy=run_config.unreachable_policy,
                flow_tolerance=run_config.endpoint_flow_tolerance,
                max_fallback_iterations=run_config.max_fallback_iterations,
                marginal_tolerance=run_config.endpoint_marginal_tolerance,
                capacity_epsilon=run_config.endpoint_capacity_epsilon,
                interior_margin=run_config.endpoint_interior_margin,
            )
            # An internal boundary is one authored distribution shared by both
            # neighbors.  A section may not independently trim, drop, blend or
            # renormalize that request: if it is infeasible, report the section
            # whose constraints rejected it.
            if (_loop or index > 0) and solved.start_mass.modified:
                raise EndpointValidationError(
                    "Shared start-boundary distribution would be modified by "
                    f"section {section.name!r}; use compatible section constraints."
                )
            if (_loop or index < len(sections) - 1) and solved.end_mass.modified:
                raise EndpointValidationError(
                    "Shared terminal-boundary distribution would be modified by "
                    f"section {section.name!r}; use compatible section constraints."
                )
            results.append(SectionRunResult(
                section=section,
                graph=solved.graph,
                sb_solution=solved.solution,
                bridge=solved.bridge,
                start_mass=solved.start_mass,
                end_mass=solved.end_mass,
                endpoint_resolution=replace(
                    solved.resolution, start=solved.start_mass, end=solved.end_mass,
                ),
                path=(),
                path_score=None,
                sampled_path=None,
                rng_stream_id=stream_id,
            ))
        except (EndpointFeasibilityError, ValueError, RuntimeError) as exc:
            raise SectionPlanningError(index, section, stage, exc) from exc

    for index in range(1, len(results)):
        left_boundary = results[index - 1].end_mass.effective
        right_boundary = results[index].start_mass.effective
        if (left_boundary.layer.states != right_boundary.layer.states
                or left_boundary.probabilities != right_boundary.probabilities):
            cause = EndpointValidationError(
                "Adjacent section solves did not preserve the identical shared "
                "boundary support and probabilities."
            )
            raise SectionPlanningError(
                index, results[index].section, "shared boundary validation", cause
            ) from cause

    if not run_config.use_sampling:
        try:
            paths = map_section_paths(tuple(result.bridge for result in results))
        except ValueError as exc:
            raise SectionPlanningError(0, sections[0], "joint path extraction", exc) from exc
    for index, result in enumerate(results):
        try:
            if run_config.use_sampling:
                sampled_path, _ = sample_bridge_path(
                    result.bridge, key.derive(result.rng_stream_id).derive("bridge_sampling"),
                    start_state=None if index == 0 else results[index - 1].path[-1],
                    include_edges=True, include_debug=True,
                )
                results[index] = replace(result, path=sampled_path.path, sampled_path=sampled_path)
            else:
                results[index] = replace(result, path=paths[index], path_score=section_path_score(
                    result.bridge, paths[index], include_initial=index == 0))
        except (ValueError, RuntimeError) as exc:
            raise SectionPlanningError(index, result.section, "path extraction", exc) from exc
    if _loop and run_config.use_sampling:
        results = [replace(item, path_score=section_path_score(
            item.bridge, item.path, include_initial=i == 0)) for i, item in enumerate(results)]
    choices = []
    if start_choice is not None:
        choices.append(start_choice)
    else:
        distribution = results[0].start_mass.effective
        selected = distribution.layer.states.index(results[0].path[0])
        choices.append(EndpointChoice(
            results[0].path[0], distribution, selected,
            distribution.probabilities[selected],
            "sample" if run_config.use_sampling else "joint_map",
        ))
    for index, result in enumerate(results[:-1]):
        distribution = boundaries[index + 1]
        selected = distribution.layer.states.index(result.path[-1])
        choices.append(EndpointChoice(result.path[-1], distribution, selected,
                                      distribution.probabilities[selected],
                                      "sample" if run_config.use_sampling else "joint_map"))
    if end_choice is not None:
        choices.append(end_choice)
    else:
        distribution = results[-1].end_mass.effective
        selected = distribution.layer.states.index(results[-1].path[-1])
        choices.append(EndpointChoice(
            results[-1].path[-1], distribution, selected,
            distribution.probabilities[selected],
            "sample" if run_config.use_sampling else "joint_map",
        ))
    combined = concatenate_section_paths(tuple(result.path for result in results))
    joins = []
    config = run_config.plan_config.stitching
    for index, (left, right) in enumerate(zip(results, results[1:])):
        incoming = stitch_cost(left.path[-2], left.path[-1], config, vocabs, run_config.edo)
        outgoing = stitch_cost(right.path[0], right.path[1], config, vocabs, run_config.edo)
        if max(incoming.total, outgoing.total) > config.max_cost:
            join_error = ValueError("Selected join exceeds stitching tolerance.")
            raise SectionPlanningError(index + 1, right.section, "join validation", join_error) from join_error
        joins.append(SectionJoinDiagnostics(
            left.section.name, right.section.name, right.section.start_time,
            right.path[0], incoming, outgoing, config.max_cost,
            len(boundaries[index + 1].layer), boundaries[index + 1].layer.states,
            boundaries[index + 1].probabilities,
        ))
    layer_sizes = results[0].graph.diagnostics.layer_sizes + tuple(
        size for result in results[1:] for size in result.graph.diagnostics.layer_sizes[1:]
    )
    from aimusic.scoring.gttm_features import FEATURE_REGISTRY
    trans_diags: list[TransitionDiagnostic] = []
    for result in results:
        for t in range(len(result.path) - 1):
            source = result.path[t]
            target = result.path[t + 1]

            edge = None
            if t < len(result.graph.edges_by_time):
                for e in result.graph.edges_by_time[t]:
                    if e.source == source and e.target == target:
                        edge = e
                        break
            if edge is None:
                raise ValueError(
                    f"No matching edge in graph at local time {t} for path transition {source} -> {target}"
                )

            edge_diag = None
            if result.graph.edge_diagnostics_by_time and t < len(result.graph.edge_diagnostics_by_time):
                for item in result.graph.edge_diagnostics_by_time[t]:
                    if item.source == source and item.target == target:
                        edge_diag = item
                        break
            if edge_diag is None:
                raise ValueError(
                    f"No matching edge score breakdown in graph at local time {t} for path transition {source} -> {target}"
                )

            global_t = t + result.section.start_time
            global_arrival_time = global_t + 1
            sec = timeline.at_state(global_arrival_time)
            sec_idx = timeline.section_index(global_arrival_time)
            is_start = timeline.is_section_start(global_arrival_time)

            family_breakdown: dict[str, float] = {
                "meter": 0.0,
                "grouping": 0.0,
                "harmonic": 0.0,
                "prolongational_role": 0.0,
                "melodic_head": 0.0,
                "groove": 0.0,
            }
            for fname, val in edge_diag.raw_feature_contributions.items():
                if fname in FEATURE_REGISTRY:
                    family_breakdown[FEATURE_REGISTRY[fname].family] += float(val)

            target_tension_val = (
                float(edge_diag.target_tension)
                if edge_diag.target_tension is not None
                else float(timeline.target_tension(global_arrival_time))
            )
            realized_tension_val = (
                float(edge_diag.realized_tension)
                if edge_diag.realized_tension is not None
                else 0.0
            )

            diag = TransitionDiagnostic(
                time_index=global_t,
                arrival_time=global_arrival_time,
                section_name=sec.name,
                section_index=sec_idx,
                is_section_start=is_start,
                source_state=edge.source,
                target_state=edge.target,
                data_logp=float(edge_diag.data_logp),
                data_contribution=float(edge_diag.data_contribution),
                gttm_raw_features=dict(edge_diag.raw_feature_contributions),
                gttm_weighted_features=dict(edge_diag.weighted_feature_contributions),
                gttm_family_breakdown=family_breakdown,
                gttm_contribution=float(edge_diag.gttm_contribution),
                target_tension=target_tension_val,
                realized_tension=realized_tension_val,
                tension_deviation=float(edge_diag.tension_deviation),
                target_tension_energy=float(edge_diag.target_tension_energy),
                target_tension_contribution=float(edge_diag.target_tension_contribution),
                section_style_components=dict(edge_diag.section_style_components),
                section_style_energy=float(edge_diag.section_style_energy),
                section_style_contribution=float(edge_diag.section_style_contribution),
                stitch_cost=float(getattr(edge_diag, "stitch_cost", 0.0)),
                performance_contribution=edge_diag.performance_contribution,
                groove_energy_contribution=edge_diag.groove_energy_contribution,
                target_groove_energy=edge_diag.target_groove_energy,
                realized_groove_energy=edge_diag.realized_groove_energy,
                final_log_weight=float(edge.log_weight),
                right_context_states=tuple(edge_diag.right_contexts),
            )
            try:
                diag.verify_decomposition(tol=1e-9)
            except Exception as exc:
                raise ValueError(
                    f"Transition decomposition verification failed at global time {global_t} (arrival {global_arrival_time}): {exc}"
                ) from exc
            trans_diags.append(diag)

    diagnostics = MethodAPlanDiagnostics(
        section_tags=tuple(section.name for section in target_sections),
        target_tension_arcs=tuple(section.target_tension_arc for section in target_sections),
        chosen_start_state=None if start_choice is None else start_choice.state,
        chosen_end_state=None if end_choice is None else end_choice.state,
        endpoint_selection_mode=(
            "distribution" if start_choice is None else start_choice.selection_mode
        ),
        chosen_start_probability=(
            None if start_choice is None else start_choice.selected_probability
        ),
        chosen_end_probability=(
            None if end_choice is None else end_choice.selected_probability
        ),
        path_mode="sample" if run_config.use_sampling else "map", graph_layer_sizes=layer_sizes,
        bridge_iterations=sum(result.sb_solution.trace.iterations for result in results),
        bridge_converged=all(result.sb_solution.trace.converged for result in results),
        rng_stream_ids=("endpoint_choice",) + tuple(result.rng_stream_id for result in results),
        transition_diagnostics=tuple(trans_diags),
        timeline=timeline,
        endpoint_mode=run_config.endpoint_mode.value,
        endpoint_request_modified=any(
            result.endpoint_resolution.request_modified for result in results
        ),
        endpoint_modifications=tuple(
            f"section.{index}.{modification}"
            for index, result in enumerate(results)
            for modification in result.endpoint_resolution.modifications
        ),
        endpoint_start_feasible_mass=results[0].start_mass.feasible_mass,
        endpoint_end_feasible_mass=results[-1].end_mass.feasible_mass,
    )
    edge_diagnostics = tuple(
        replace(item, time_index=item.time_index + result.section.start_time)
        for result in results for item in result.graph.diagnostics_for_path(result.path)
    )
    effective_endpoints = MethodAEndpoints(
        pi0=results[0].start_mass.effective,
        piT=replace(
            results[-1].end_mass.effective,
            layer=replace(results[-1].end_mass.effective.layer, time_index=run_config.total_beats),
        ),
        sections=endpoints.sections,
    )
    return SectionWisePlanResult(
        run_config, tonal_context, vocabs, effective_endpoints, tuple(results), tuple(choices), tuple(joins),
        combined, None if run_config.use_sampling and not _loop else sum(result.path_score or 0.0 for result in results),
        diagnostics, edge_diagnostics,
    ), key.next_key()


def render_exact_bridge_demo(
    *,
    start_chord: str,
    end_chord: str,
    output_path: str,
    total_beats: int,
    seed: int = 0,
    meter: str = "4/4",
    groove: str = "straight_8ths",
    style_config: Optional[StyleConfig] = None,
    decode_config: Optional[DecodeConfig] = None,
    tempo_bpm: float = 120.0,
    edo: int = 12,
    tonal_metric: TonalMetric | None = None,
    candidate_generator: CandidateGenerator | None = None,
    decoder: ScoreDecoder | None = None,
    renderer: ScoreRenderer | None = None,
) -> ExactBridgeDemoResult:
    """Compatibility entry point; application composition lives in app.demos."""
    from aimusic.app.demos import render_exact_bridge_demo as render_demo

    return render_demo(
        start_chord=start_chord, end_chord=end_chord, output_path=output_path,
        total_beats=total_beats, seed=seed, meter=meter, groove=groove,
        style_config=style_config, decode_config=decode_config, tempo_bpm=tempo_bpm, edo=edo,
        tonal_metric=tonal_metric, candidate_generator=candidate_generator,
        decoder=decoder, renderer=renderer,
    )


@dataclass(frozen=True)
class SectionSummary:
    """Normalised per-section diagnostic record."""

    label: str
    start_time: int
    end_time: int
    beat_count: int
    graph_layer_sizes: Tuple[int, ...]
    mean_layer_size: float
    min_layer_size: int
    max_layer_size: int
    bridge_iterations: int
    bridge_converged: bool
    final_max_delta: float
    path_mode: str
    neighbor_cache_hit_rate: float = 0.0

    def to_dict(self) -> dict[str, object]:
        return {
            "label": self.label,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "beat_count": self.beat_count,
            "graph_layer_sizes": self.graph_layer_sizes,
            "mean_layer_size": round(self.mean_layer_size, 2),
            "min_layer_size": self.min_layer_size,
            "max_layer_size": self.max_layer_size,
            "bridge_iterations": self.bridge_iterations,
            "bridge_converged": self.bridge_converged,
            "final_max_delta": self.final_max_delta,
            "path_mode": self.path_mode,
            "neighbor_cache_hit_rate": round(self.neighbor_cache_hit_rate, 4),
        }


@dataclass(frozen=True)
class LongFormDiagnostics:
    """Top-level diagnostics for any long-form planning run."""

    method: str
    total_beats: int
    total_sections: int
    sections: Tuple[SectionSummary, ...]
    all_sections_converged: bool
    total_bridge_iterations: int
    mean_bridge_iterations: float
    total_graph_states: int
    mean_neighbor_cache_hit_rate: float
    path_length: int

    @property
    def converged_section_count(self) -> int:
        return sum(1 for s in self.sections if s.bridge_converged)

    @property
    def slowest_section(self) -> Optional[SectionSummary]:
        """Section with the most bridge iterations."""
        return max(self.sections, key=lambda s: s.bridge_iterations) if self.sections else None

    @property
    def largest_section(self) -> Optional[SectionSummary]:
        """Section with the highest max_layer_size."""
        return max(self.sections, key=lambda s: s.max_layer_size) if self.sections else None

    def to_dict(self) -> dict[str, object]:
        return {
            "method": self.method,
            "total_beats": self.total_beats,
            "total_sections": self.total_sections,
            "all_sections_converged": self.all_sections_converged,
            "total_bridge_iterations": self.total_bridge_iterations,
            "mean_bridge_iterations": round(self.mean_bridge_iterations, 1),
            "total_graph_states": self.total_graph_states,
            "mean_neighbor_cache_hit_rate": round(self.mean_neighbor_cache_hit_rate, 4),
            "path_length": self.path_length,
            "sections": [s.to_dict() for s in self.sections],
        }

    def format_summary(self) -> str:
        """Return a human-readable multi-line summary."""
        lines = [
            f"Method:             {self.method}",
            f"Total beats:        {self.total_beats}",
            f"Sections:           {self.total_sections}",
            f"Path length:        {self.path_length}",
            f"All converged:      {self.all_sections_converged}",
            f"Total SB iters:     {self.total_bridge_iterations}",
            f"Mean SB iters:      {self.mean_bridge_iterations:.1f}",
            f"Total graph states: {self.total_graph_states}",
            f"Cache hit rate:     {self.mean_neighbor_cache_hit_rate:.1%}",
            "",
            "Section breakdown:",
        ]
        for sec in self.sections:
            conv = "✓" if sec.bridge_converged else "✗"
            lines.append(
                f"  [{conv}] {sec.label:20s}  "
                f"beats={sec.beat_count:4d}  "
                f"iters={sec.bridge_iterations:4d}  "
                f"layers={sec.mean_layer_size:5.1f}avg  "
                f"cache={sec.neighbor_cache_hit_rate:.0%}"
            )
        return "\n".join(lines)


def _long_form_diagnostics_from_summaries(
    method: str,
    total_beats: int,
    path_length: int,
    sections: Tuple[SectionSummary, ...],
) -> LongFormDiagnostics:
    """Shared constructor for all three run paths."""
    all_converged = all(s.bridge_converged for s in sections)
    total_iters = sum(s.bridge_iterations for s in sections)
    mean_iters = total_iters / len(sections) if sections else 0.0
    total_states = sum(sum(s.graph_layer_sizes) for s in sections)
    mean_cache = (
        sum(s.neighbor_cache_hit_rate for s in sections) / len(sections)
        if sections else 0.0
    )
    return LongFormDiagnostics(
        method=method,
        total_beats=total_beats,
        total_sections=len(sections),
        sections=sections,
        all_sections_converged=all_converged,
        total_bridge_iterations=total_iters,
        mean_bridge_iterations=mean_iters,
        total_graph_states=total_states,
        mean_neighbor_cache_hit_rate=mean_cache,
        path_length=path_length,
    )


def extract_long_form_diagnostics(result: MethodAPlanResult | SectionWisePlanResult) -> LongFormDiagnostics:
    """Summarize the real solves, including each loop leg and its own local graph."""
    runs: Sequence[MethodAPlanResult | SectionRunResult] = (
        (result,) if isinstance(result, MethodAPlanResult) else result.section_results
    )
    summaries = []
    for run in runs:
        sizes = tuple(len(layer) for layer in run.graph.layers)
        graph = run.graph.diagnostics
        hits = graph.neighbor_cache_hits
        trace = run.sb_solution.trace
        label, start = (run.section.name, run.section.start_time) if isinstance(run, SectionRunResult) else ("global", 0)
        beats = len(run.path) - 1
        summaries.append(SectionSummary(
            label, start, start + beats, beats, sizes, sum(sizes) / len(sizes), min(sizes), max(sizes),
            trace.iterations, trace.converged, trace.final_max_delta, result.diagnostics.path_mode,
            hits / max(1, hits + graph.neighbor_cache_misses),
        ))
    return _long_form_diagnostics_from_summaries(
        result.run_config.plan_config.method.value, result.run_config.total_beats, len(result.path), tuple(summaries),
    )


@dataclass(frozen=True)
class ComparisonRunSpec:
    label: str
    run_config: MethodARunConfig
    prior: Prior | None = None
    vocabularies: Vocabularies | None = None

    def __post_init__(self) -> None:
        if not self.label.strip():
            raise ValueError("A comparison arm needs a label.")
        if not isinstance(self.run_config, MethodARunConfig):
            raise TypeError("Expected a Method A or B run config.")


@dataclass(frozen=True)
class ComparisonArmResult:
    spec: ComparisonRunSpec
    result: MethodAPlanResult | SectionWisePlanResult | None
    wall_seconds: float
    error: str | None = None

    @property
    def succeeded(self) -> bool:
        return self.result is not None

    @property
    def diagnostics(self) -> LongFormDiagnostics | None:
        return extract_long_form_diagnostics(self.result) if self.result is not None else None


@dataclass(frozen=True)
class ComparisonReport:
    arms: tuple[ComparisonArmResult, ...]

    @property
    def successful_arms(self) -> tuple[ComparisonArmResult, ...]:
        return tuple(arm for arm in self.arms if arm.succeeded)

    @property
    def failed_arms(self) -> tuple[ComparisonArmResult, ...]:
        return tuple(arm for arm in self.arms if not arm.succeeded)

    def format_summary(self) -> str:
        blocks = []
        for arm in self.arms:
            diag = arm.diagnostics
            blocks.append(f"{arm.spec.label}\n{diag.format_summary() if diag else arm.error}")
        return "\n\n".join(blocks)

    def to_dict(self) -> dict[str, Any]:
        rows = []
        for arm in self.arms:
            result = arm.result
            rows.append({
                "label": arm.spec.label,
                "seed": arm.spec.run_config.seed,
                "succeeded": arm.succeeded,
                "error": arm.error,
                "wall_seconds": arm.wall_seconds,
                "diagnostics": None if result is None else {
                    **extract_long_form_diagnostics(result).to_dict(),
                    "path_mode": result.diagnostics.path_mode,
                    "path_score": result.path_score,
                    "beats": len(result.path) - 1,
                    "layer_sizes": result.diagnostics.graph_layer_sizes,
                    "solves": [
                        {"iterations": s.trace.iterations, "converged": s.trace.converged}
                        for s in result.solutions
                    ],
                },
            })
        return {"arms": rows}


def run_comparison(
    specs: Sequence[ComparisonRunSpec], *, raise_on_arm_error: bool = False,
) -> ComparisonReport:
    """Run global A, section-wise A or loop B independently from each config's seed."""
    from time import perf_counter

    if not specs:
        raise ValueError("At least one comparison arm is required.")
    if any(not isinstance(spec, ComparisonRunSpec) for spec in specs):
        raise TypeError("Expected ComparisonRunSpec instances.")
    arms = []
    for spec in specs:
        cfg = spec.run_config
        start = perf_counter()
        try:
            key = RNGKey(cfg.seed)
            result: MethodAPlanResult | SectionWisePlanResult
            if isinstance(cfg, MethodBRunConfig):
                result, _ = run_method_b(cfg, key=key, prior=spec.prior, vocabularies=spec.vocabularies)
            else:
                result, _ = run_method_a(cfg, key=key, prior=spec.prior, vocabularies=spec.vocabularies)
        except Exception as exc:
            if raise_on_arm_error:
                raise
            arms.append(ComparisonArmResult(spec, None, perf_counter() - start, f"{type(exc).__name__}: {exc}"))
        else:
            arms.append(ComparisonArmResult(spec, result, perf_counter() - start))
    return ComparisonReport(tuple(arms))
