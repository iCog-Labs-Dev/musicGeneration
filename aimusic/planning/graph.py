from __future__ import annotations

import logging
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Dict, FrozenSet, Hashable, Mapping, Optional, Sequence, Tuple, TypeVar, Union

if TYPE_CHECKING:
    from aimusic.planning.sections import EdgeSectionView, SectionTimeline

_logger = logging.getLogger(__name__)

from aimusic.planning.candidates import (
    LEGAL_ROLE_SUCCESSORS,
    MetricBoundCandidates,
    NeighborCache,
    is_legal_transition,
)
from aimusic.core.component_types import CandidateGenerationResult, CandidateRejection
from aimusic.core.protocols import TonalMetric
from aimusic.planning.protocols import CandidateGenerator
from aimusic.core.config import PriorWeights, SBConfig, StyleConfig
from aimusic.core.core_types import (
    AugmentedBeatState, BeatState, Edge, Layer, StateSortKey, augment_state, musical_state,
)
from aimusic.core.rng import RNGKey
from aimusic.planning.sections import interpolate_arc
from aimusic.planning.stitching import StitchPolicy
from aimusic.scoring.priors import (
    APPROVED_CONTEXT_METADATA_KEYS,
    NeuralPrior,
    NeuralPriorSession,
    NeuralPriorScoringStats,
    NullPrior,
    Prior,
    PriorContext,
    PriorQuery,
    SectionSpan,
    TransitionScoreBreakdown,
    build_prior_context,
    calculate_transition_log_weights,
    calculate_transition_score_breakdowns,
    validate_prior_compatibility,
    section_spans_from,
    with_section_terms,
)
from aimusic.scoring.gttm_features import FEATURE_REGISTRY, MeterSpec, TransitionWindow
from aimusic.scoring.gttm_features import PHRASE_BARS, SECTION_BARS
from aimusic.theory.tonal import (
    ExistingTonalMetric, basic_space_distance, chord_distance, root_distance, tonal_distance,
)
from aimusic.core.vocab import (
    DEFAULT_VOCABULARIES,
    Vocabularies,
    validate_vocabulary_compatibility,
)

MetricalPosition = Tuple[int, int, str, int]  # (meter_id, beat_in_bar, role label, bar % PHRASE_BARS)


def next_bar_index(state: BeatState, bar: int, vocabularies: Vocabularies) -> int:
    """Bar count of the beat after ``state``, which lies in bar ``bar``."""
    bar_length = max(1, vocabularies.meters.token_for_id(state.meter_id).beats_per_bar)
    return bar + 1 if state.beat_in_bar == bar_length - 1 else bar


def max_boundary_level(bar: int) -> int:
    """Largest boundary level allowed on the downbeat of bar ``bar`` (phrase / section grid)."""
    if bar % SECTION_BARS == 0:
        return 3
    return 2 if bar % PHRASE_BARS == 0 else 1


def metrical_feasibility(
    start_layer: Layer,
    end_layer: Layer,
    meter_ids: Tuple[int, ...],
    vocabularies: Vocabularies,
) -> Dict[int, FrozenSet[MetricalPosition]]:
    """Per time index, the positions that can still land on ``end_layer`` exactly.

    Mirrors the gating: the meter changes only between bars and only where a
    phrase may start (the ``PHRASE_BARS`` grid, or the endpoint itself), roles
    follow ``LEGAL_ROLE_SUCCESSORS``, and a cadence needs a strong beat.  It is
    optimistic about harmony and about which boundary a legal beat carries.

    The distance-to-go heuristic ignores time, so without this check K_max
    pruning can keep only states that cannot reach the endpoint at exactly T.
    """
    meters = tuple(
        dict.fromkeys(
            tuple(meter_ids)
            + tuple(state.meter_id for state in start_layer.states)
            + tuple(state.meter_id for state in end_layer.states)
        )
    )
    bars = {meter: max(1, vocabularies.meters.token_for_id(meter).beats_per_bar) for meter in meters}
    positions = tuple(
        (meter, beat, role, phase)
        for meter in meters
        for beat in range(bars[meter])
        for role in LEGAL_ROLE_SUCCESSORS
        for phase in range(PHRASE_BARS)
    )

    def successors(position: MetricalPosition, final: bool) -> Tuple[MetricalPosition, ...]:
        meter, beat, role, phase = position
        bar_end = beat == bars[meter] - 1
        next_phase = (phase + 1) % PHRASE_BARS if bar_end else phase
        targets = [(meter, (beat + 1) % bars[meter])]
        if bar_end and (final or next_phase == 0):
            targets += [(other, 0) for other in meters if other != meter]
        return tuple(
            (next_meter, next_beat, next_role, next_phase)
            for next_meter, next_beat in targets
            for next_role in sorted(LEGAL_ROLE_SUCCESSORS[role])
            if next_role != "cad" or next_beat in vocabularies.meters.token_for_id(next_meter).strong_beats
        )

    end_time = end_layer.time_index
    feasible: Dict[int, FrozenSet[MetricalPosition]] = {
        end_time: frozenset(
            _position(state, phase, vocabularies) for state in end_layer.states for phase in range(PHRASE_BARS)
        )
    }
    inner = {position: successors(position, False) for position in positions}
    last = {position: successors(position, True) for position in positions}
    for time in range(end_time - 1, start_layer.time_index - 1, -1):
        ahead = feasible[time + 1]
        following = last if time == end_time - 1 else inner
        feasible[time] = frozenset(
            position for position in positions if any(nxt in ahead for nxt in following[position])
        )
    return feasible


def _position(state: BeatState, bar: int, vocabularies: Vocabularies) -> MetricalPosition:
    role = vocabularies.roles.token_for_id(state.role_id).label
    return (state.meter_id, state.beat_in_bar, role, bar % PHRASE_BARS)


# Fraction (1 / divisor) of K_max reserved for the states nearest the endpoint.
ENDPOINT_RESERVE_DIVISOR = 4


def _edge_sort_key(edge: Edge) -> tuple[float, StateSortKey]:
    return (-edge.log_weight, edge.target.sort_key())


def _resolved_vocabs(vocabularies: Optional[Vocabularies]) -> Vocabularies:
    return DEFAULT_VOCABULARIES if vocabularies is None else vocabularies


def _resolved_prior(prior: Optional[Prior]) -> Prior:
    return NullPrior() if prior is None else prior


def _edo_size(vocabularies: Vocabularies) -> int:
    return len(vocabularies.keys)


def _estimate_endpoint_distance(
    state: BeatState,
    end_layer: Layer,
    vocabularies: Vocabularies,
    edo: Optional[int] = None,
    *,
    tonal_metric: TonalMetric | None = None,
) -> float:
    """Cheap distance-to-go heuristic used for K_max pruning."""
    if len(end_layer) == 0:
        return 0.0

    resolved_edo = _edo_size(vocabularies) if edo is None else edo
    source_key = vocabularies.keys.token_for_id(state.key_id)
    source_chord = vocabularies.chords.token_for_id(state.chord_id)

    distances = []
    for target in end_layer:
        target_key = vocabularies.keys.token_for_id(target.key_id)
        target_chord = vocabularies.chords.token_for_id(target.chord_id)
        chord_args = (
            source_chord.root_pc, source_chord.quality,
            target_chord.root_pc, target_chord.quality, resolved_edo,
        )
        if tonal_metric is None:
            harmonic = basic_space_distance(*chord_args)
            tonal = tonal_distance(source_key.root_pc, target_key.root_pc, resolved_edo)
        else:
            harmonic = chord_distance(*chord_args, tonal_metric=tonal_metric)
            tonal = root_distance(
                source_key.root_pc, target_key.root_pc, resolved_edo,
                tonal_metric=tonal_metric,
            )
        structural = (
            abs(state.boundary_lvl - target.boundary_lvl)
            + abs(state.beat_in_bar - target.beat_in_bar) * 0.25
            + (0.5 if state.meter_id != target.meter_id else 0.0)
            + (0.25 if state.role_id != target.role_id else 0.0)
            + (0.15 if state.groove_id != target.groove_id else 0.0)
        )
        distances.append(float(harmonic + tonal + structural))
    return min(distances)


def _remaining_endpoint_cost(
    state: BeatState,
    steps_remaining: int,
    end_layer: Layer,
    vocabularies: Vocabularies,
    style_config: StyleConfig,
    edo: Optional[int] = None,
    *,
    tonal_metric: TonalMetric | None = None,
) -> float:
    if steps_remaining == 1 and not any(
        is_legal_transition(
            state,
            endpoint,
            style_config=style_config,
            vocabularies=vocabularies,
        )[0]
        for endpoint in end_layer.states
    ):
        return float("inf")
    endpoint_distance = _estimate_endpoint_distance(
        state,
        end_layer,
        vocabularies,
        edo=edo,
        tonal_metric=tonal_metric,
    )
    horizon_scale = max(1, steps_remaining)
    return float(endpoint_distance / horizon_scale)


def _pruning_score(
    state: BeatState,
    best_incoming_log_mass: float,
    steps_remaining: int,
    end_layer: Layer,
    vocabularies: Vocabularies,
    style_config: StyleConfig,
    edo: Optional[int] = None,
    *,
    tonal_metric: TonalMetric | None = None,
    cached_remaining_cost: float | None = None,
) -> float:
    if cached_remaining_cost is None:
        cached_remaining_cost = _remaining_endpoint_cost(
            state, steps_remaining, end_layer, vocabularies, style_config,
            edo=edo, tonal_metric=tonal_metric,
        )
    return best_incoming_log_mass - cached_remaining_cost


@dataclass(frozen=True)
class PrunedState:
    """Record of why a state was removed during graph construction."""

    time_index: int
    state: BeatState
    reason: str
    heuristic_score: float

    def __post_init__(self) -> None:
        if not isinstance(self.state, BeatState):
            raise TypeError("state must be a BeatState.")
        if not isinstance(self.reason, str) or not self.reason.strip():
            raise ValueError("reason must be a non-empty string.")


@dataclass(frozen=True)
class LayerBuildDiagnostics:
    """Per-layer diagnostics for sparse graph expansion.

    REQ-13: proposed / legal / unique / scored / retained are tracked as
    separate counters end-to-end. ``raw_candidate_count`` is the sum of each
    source state's proposal-budget-bounded raw count (proposed);
    ``legal_candidate_count`` sums post-legality-check candidates per source
    (legal); ``unique_candidate_count`` is the layer-wide merged support
    (unique); ``scored_candidate_count`` sums prior-guided-ranking scores
    when enabled (scored, 0 otherwise); ``kept_edge_count`` is what D_max
    actually retains (retained) -- the only count D_max controls.
    """

    time_index: int
    source_state_count: int
    raw_candidate_count: int
    unique_candidate_count: int
    kept_candidate_count: int
    raw_edge_count: int
    kept_edge_count: int
    outdegree_pruned_count: int = 0
    legal_candidate_count: int = 0
    scored_candidate_count: int = 0
    rejected_proposals: Tuple[CandidateRejection, ...] = ()
    pruned_states: Tuple[PrunedState, ...] = ()

    @property
    def pruned_candidate_count(self) -> int:
        return len(self.pruned_states)

    @property
    def scored_edge_count(self) -> int:
        """Alias: every raw edge is batch-scored via calculate_transition_log_weights."""
        return self.raw_edge_count

    @property
    def retained_edge_count(self) -> int:
        """Alias: the only count D_max controls."""
        return self.kept_edge_count


@dataclass(frozen=True)
class GraphDiagnostics:
    """Aggregate diagnostics for the full sparse graph."""

    layer_sizes: Tuple[int, ...]
    layer_diagnostics: Tuple[LayerBuildDiagnostics, ...]
    prior_stats: NeuralPriorScoringStats | None = None
    neighbor_cache_hits: int = 0
    neighbor_cache_misses: int = 0

    @property
    def total_rejections(self) -> int:
        return sum(len(item.rejected_proposals) for item in self.layer_diagnostics)


@dataclass(frozen=True)
class EdgeScoreDiagnostics:
    """GTTM and prior contributions aligned with one retained graph edge."""

    time_index: int
    source: BeatState
    target: BeatState
    raw_feature_contributions: Mapping[str, float]
    weighted_feature_contributions: Mapping[str, float]
    data_logp: float
    data_contribution: float
    gttm_score: float
    gttm_energy: float
    gttm_contribution: float
    final_log_weight: float
    right_contexts: Tuple[BeatState, ...] = ()
    context_strategy: str = "two_pass_successor_mean"
    target_tension: Optional[float] = None
    realized_tension: Optional[float] = None
    tension_deviation: float = 0.0
    target_tension_energy: float = 0.0
    target_tension_contribution: float = 0.0
    section_style_components: Mapping[str, float] = field(default_factory=dict)
    section_style_energy: float = 0.0
    section_style_contribution: float = 0.0
    stitch_cost: float = 0.0
    target_groove_energy: float | None = None
    realized_groove_energy: float | None = None
    performance_contribution: float = 0.0
    groove_energy_contribution: float = 0.0

    @property
    def right_context_count(self) -> int:
        return len(self.right_contexts)

    def to_dict(self, vocabularies: Optional[Vocabularies] = None) -> dict[str, object]:
        return {
            "time_index": self.time_index,
            "source": self.source.to_dict(vocabularies),
            "target": self.target.to_dict(vocabularies),
            "raw_feature_contributions": dict(self.raw_feature_contributions),
            "weighted_feature_contributions": dict(self.weighted_feature_contributions),
            "data_logp": self.data_logp,
            "data_contribution": self.data_contribution,
            "gttm_score": self.gttm_score,
            "gttm_energy": self.gttm_energy,
            "gttm_contribution": self.gttm_contribution,
            "final_log_weight": self.final_log_weight,
            "right_context_count": self.right_context_count,
            "right_contexts": [state.to_dict(vocabularies) for state in self.right_contexts],
            "context_strategy": self.context_strategy,
            "target_tension": self.target_tension,
            "realized_tension": self.realized_tension,
            "tension_deviation": self.tension_deviation,
            "target_tension_energy": self.target_tension_energy,
            "target_tension_contribution": self.target_tension_contribution,
            "section_style_components": dict(self.section_style_components),
            "section_style_energy": self.section_style_energy,
            "section_style_contribution": self.section_style_contribution,
            "stitch_cost": self.stitch_cost,
            "target_groove_energy": self.target_groove_energy,
            "realized_groove_energy": self.realized_groove_energy,
            "groove_energy_contribution": self.groove_energy_contribution,
            "performance_contribution": self.performance_contribution,
        }


@dataclass(frozen=True)
class SparseGraph:
    """Sparse layered graph plus diagnostics for later SB inference."""

    layers: Tuple[Layer, ...]
    edges_by_time: Tuple[Tuple[Edge, ...], ...]
    diagnostics: GraphDiagnostics
    edge_diagnostics_by_time: Tuple[Tuple[EdgeScoreDiagnostics, ...], ...] = ()

    def __post_init__(self) -> None:
        if not self.edge_diagnostics_by_time:
            return
        if len(self.edge_diagnostics_by_time) != len(self.edges_by_time):
            raise ValueError("edge_diagnostics_by_time must align with edges_by_time.")
        for time_index, (edges, diagnostics) in enumerate(
            zip(self.edges_by_time, self.edge_diagnostics_by_time)
        ):
            if len(edges) != len(diagnostics):
                raise ValueError(
                    f"edge_diagnostics_by_time[{time_index}] must align 1:1 with edges."
                )
            for edge, item in zip(edges, diagnostics):
                if (
                    item.time_index != edge.time_index
                    or item.source != edge.source
                    or item.target != edge.target
                ):
                    raise ValueError("edge diagnostics must describe the aligned edge.")
                if abs(item.final_log_weight - edge.log_weight) > 1e-12:
                    raise ValueError("edge diagnostic final_log_weight must match the edge.")

    def diagnostics_for_path(
        self,
        path: Sequence[BeatState],
    ) -> Tuple[EdgeScoreDiagnostics, ...]:
        """Return retained-edge diagnostics for consecutive states on a path."""
        path_items = tuple(path)
        if len(path_items) < 2 or not self.edge_diagnostics_by_time:
            return ()
        if len(path_items) != len(self.layers):
            raise ValueError("path must contain one state per graph layer.")
        selected = []
        for time_index, (source, target) in enumerate(zip(path_items, path_items[1:])):
            matches = tuple(
                item
                for edge, item in zip(
                    self.edges_by_time[time_index],
                    self.edge_diagnostics_by_time[time_index],
                )
                if edge.source == source and edge.target == target
            )
            if len(matches) != 1:
                raise ValueError(
                    f"Expected one retained edge for selected path transition {time_index}."
                )
            selected.append(matches[0])
        return tuple(selected)

    def inactive_feature_names(self, *, epsilon: float = 1e-12) -> Tuple[str, ...]:
        """List registered features with no non-zero retained-edge activation."""
        active = {
            name
            for layer in self.edge_diagnostics_by_time
            for item in layer
            for name, value in item.raw_feature_contributions.items()
            if abs(float(value)) > epsilon
        }
        return tuple(name for name in FEATURE_REGISTRY if name not in active)


def _build_prior_context(
    source_state: BeatState,
    end_layer: Layer,
    time_index: int,
    sections: Sequence[object] = (),
    memory_order: int = 1,
    section_metadata: tuple[tuple[str, str], ...] = (),
    section=None,
    target_tension: Optional[float] = None,
    section_view: Optional[EdgeSectionView] = None,
    section_context: Optional[PriorContext] = None,
    section_guided_proposals: bool = False,
    genre: Optional[str] = None,
) -> PriorContext:
    # A distribution over multiple terminals does not identify one known endpoint.
    future_hints = end_layer.states if len(end_layer) == 1 else ()
    source = musical_state(source_state)
    context = build_prior_context(
        source,
        time_index=time_index,
        end_time=end_layer.time_index,
        future_hints=future_hints,
        sections=sections,
        history=(source_state.history if isinstance(source_state, AugmentedBeatState)
                 else ((source,) if memory_order > 1 else None)),
        memory_order=memory_order,
        genre=genre,
    )
    resolved_view = section_view
    if resolved_view is None and (section is not None or target_tension is not None):
        from aimusic.planning.sections import EdgeSectionView, PlanningSection

        if isinstance(section, PlanningSection):
            resolved_view = EdgeSectionView(
                section=section,
                section_index=0,
                offset_in_section=0,
                is_section_start=False,
                target_tension=float(target_tension) if target_tension is not None else 0.5,
                arrival_time=time_index + 1,
            )
    resolved_section_name = context.section_name
    if resolved_section_name is None:
        if resolved_view is not None:
            resolved_section_name = resolved_view.section.name
        elif section is not None:
            resolved_section_name = getattr(section, "name", None)
        elif section_context is not None:
            resolved_section_name = section_context.section_name
    metadata = dict(context.metadata)
    if section_metadata:
        supplied = dict(section_metadata)
        if "section_index" in supplied and "section_count" not in supplied:
            metadata.pop("section_count", None)
        metadata.update(supplied)
    return replace(
        context,
        section_name=resolved_section_name,
        section_view=resolved_view,
        section_guided_proposals=section_guided_proposals,
        metadata=tuple(metadata.items()),
    )


def _resolve_graph_sections(
    sections: Sequence[object],
    section_context: Optional[PriorContext],
    start_layer: Layer,
    end_layer: Layer,
) -> tuple[tuple[SectionSpan, ...], tuple[tuple[str, str], ...]]:
    """Adapt a single-section caller to the graph's time and metadata contract."""
    if sections or section_context is None or section_context.section_name is None:
        return section_spans_from(sections), ()
    metadata = dict(section_context.metadata)
    boundary_level = int(metadata.get("section_boundary_level", metadata.get("boundary_level", "0")))
    span = SectionSpan(
        section_context.section_name, start_layer.time_index, end_layer.time_index, boundary_level,
    )
    identity_metadata = tuple(
        (name, metadata[name])
        for name in APPROVED_CONTEXT_METADATA_KEYS
        if name in ("section_index", "section_count") and name in metadata
    )
    return (span,), identity_metadata


def _mean_score_breakdowns(
    items: Sequence[TransitionScoreBreakdown],
    *,
    edge: Edge,
    right_contexts: Sequence[BeatState],
) -> EdgeScoreDiagnostics:
    """Collapse bounded successor-specific scores into one first-order edge score."""
    breakdowns = tuple(items)
    if not breakdowns:
        raise ValueError("At least one transition score breakdown is required.")
    scale = 1.0 / len(breakdowns)
    raw = {
        name: float(sum(item.raw_feature_contributions[name] for item in breakdowns) * scale)
        for name in FEATURE_REGISTRY
    }
    weighted = {
        name: float(
            sum(item.weighted_feature_contributions[name] for item in breakdowns) * scale
        )
        for name in FEATURE_REGISTRY
    }
    data_logp = float(sum(item.data_logp for item in breakdowns) * scale)
    data_contribution = float(sum(item.data_contribution for item in breakdowns) * scale)
    gttm_score = float(sum(weighted.values()))
    gttm_energy = -gttm_score
    gttm_contribution = float(sum(item.gttm_contribution for item in breakdowns) * scale)
    final_log_weight = float(data_contribution + gttm_contribution)
    return EdgeScoreDiagnostics(
        time_index=edge.time_index,
        source=edge.source,
        target=edge.target,
        raw_feature_contributions=raw,
        weighted_feature_contributions=weighted,
        data_logp=data_logp,
        data_contribution=data_contribution,
        gttm_score=gttm_score,
        gttm_energy=gttm_energy,
        gttm_contribution=gttm_contribution,
        final_log_weight=final_log_weight,
        right_contexts=tuple(right_contexts),
    )


def _rescore_retained_edges_with_windows(
    edge_layers: Sequence[Sequence[Edge]],
    *,
    end_layer: Layer,
    prior: Prior,
    weights: Optional[PriorWeights],
    vocabularies: Vocabularies,
    edo: int,
    timeline: Optional[SectionTimeline] = None,
    sections: Optional[Union[SectionTimeline, Sequence[object]]] = None,
    memory_order: int = 1,
    section_metadata: tuple[tuple[str, str], ...] = (),
    tonal_metric: TonalMetric | None = None,
    section_context: Optional[PriorContext] = None,
    stitch_costs: Mapping[tuple[int, BeatState, BeatState], float] | None = None,
    meters: Mapping[int, MeterSpec] | None = None,
    time_offset: int = 0,
    genre: Optional[str] = None,
    bar_indices: tuple[int, ...] = (),
    state_bars: Sequence[Mapping[BeatState, int]] = (),
) -> tuple[Tuple[Tuple[Edge, ...], ...], Tuple[Tuple[EdgeScoreDiagnostics, ...], ...]]:
    """Second pass: score retained edges against their bounded retained successors.

    For an edge A->B, every retained B->C target supplies one right-context
    window. Their scores are averaged uniformly. Since B has at most d_max
    retained successors, this remains O(E * d_max) and does not alter support.

    Per Decision D1 & D2: window-dependent terms (data + GTTM) are averaged over
    windows. Then with_section_terms is called ONCE per edge with arrival state section_view.
    """
    resolved_timeline = timeline
    if resolved_timeline is None and sections is not None:
        from aimusic.planning.sections import PlanningSection, SectionTimeline
        if isinstance(sections, SectionTimeline):
            resolved_timeline = sections
        elif sections and all(isinstance(s, PlanningSection) for s in sections):
            resolved_timeline = SectionTimeline(
                tuple(s for s in sections if isinstance(s, PlanningSection)),
                total_beats=len(edge_layers),
            )

    resolved_weights = PriorWeights() if weights is None else weights
    provisional_layers = tuple(tuple(layer) for layer in edge_layers)
    rescored_layers: list[Tuple[Edge, ...]] = []
    diagnostic_layers: list[Tuple[EdgeScoreDiagnostics, ...]] = []

    for time_index, edges in enumerate(provisional_layers):
        bar = bar_indices[time_index] if bar_indices else None
        successor_targets: dict[BeatState, Tuple[BeatState, ...]] = {}
        if time_index + 1 < len(provisional_layers):
            grouped: dict[BeatState, set[BeatState]] = {}
            for successor_edge in provisional_layers[time_index + 1]:
                grouped.setdefault(successor_edge.source, set()).add(successor_edge.target)
            successor_targets = {
                source: tuple(sorted(targets, key=BeatState.sort_key))
                for source, targets in grouped.items()
            }

        flattened_queries: list[PriorQuery] = []
        flattened_windows: list[TransitionWindow | None] = []
        group_sizes: list[int] = []
        contexts_by_edge: list[Tuple[BeatState, ...]] = []
        # One context per source state in this layer (it depends only on source + time).
        prior_contexts: dict[BeatState, PriorContext] = {}
        edge_views: list[Optional[EdgeSectionView]] = []
        for edge in edges:
            if state_bars:
                bar = state_bars[time_index][edge.target]
            right_contexts = successor_targets.get(edge.target, ())
            contexts_by_edge.append(right_contexts)
            sec_view = (
                resolved_timeline.edge_view(edge.time_index + time_offset)
                if resolved_timeline is not None
                else None
            )
            edge_views.append(sec_view)
            if edge.source not in prior_contexts:
                prior_contexts[edge.source] = _build_prior_context(
                    edge.source, end_layer, edge.time_index,
                    sections=sections if isinstance(sections, Sequence) else (),
                    memory_order=memory_order, section_metadata=section_metadata,
                    section_view=sec_view, section_context=section_context,
                    genre=genre,
                )
            windows: tuple[TransitionWindow | None, ...]
            if right_contexts:
                windows = tuple(
                    TransitionWindow(right_state=right_state, bar_index=bar)
                    for right_state in right_contexts
                )
            else:
                windows = (None if bar is None else TransitionWindow(bar_index=bar),)
            group_sizes.append(len(windows))

            query = PriorQuery(
                prev_state=edge.source,
                next_state=edge.target,
                time_index=edge.time_index,
                context=prior_contexts[edge.source],
            )
            flattened_queries.extend(query for _ in windows)
            flattened_windows.extend(windows)

        batch_breakdowns = calculate_transition_score_breakdowns(
            flattened_queries,
            prior=prior,
            windows=flattened_windows,
            weights=weights,
            vocabularies=vocabularies,
            edo=edo,
            meters=meters,
            include_section_terms=False,
            tonal_metric=tonal_metric,
        )
        offset = 0
        rescored_pairs: list[tuple[Edge, EdgeScoreDiagnostics]] = []
        for edge, group_size, right_contexts, sec_view in zip(
            edges, group_sizes, contexts_by_edge, edge_views
        ):
            edge_breakdowns = batch_breakdowns[offset : offset + group_size]
            offset += group_size
            mean_diag = _mean_score_breakdowns(
                edge_breakdowns,
                edge=edge,
                right_contexts=right_contexts,
            )
            # Decision D2: add tension and section style ONCE per edge after window average
            mean_breakdown = TransitionScoreBreakdown(
                raw_feature_contributions=mean_diag.raw_feature_contributions,
                weighted_feature_contributions=mean_diag.weighted_feature_contributions,
                data_logp=mean_diag.data_logp,
                data_contribution=mean_diag.data_contribution,
                gttm_score=mean_diag.gttm_score,
                gttm_energy=mean_diag.gttm_energy,
                gttm_contribution=mean_diag.gttm_contribution,
                final_log_weight=mean_diag.final_log_weight,
                prev_state=edge.source,
                next_state=edge.target,
            )
            final_breakdown = with_section_terms(
                mean_breakdown,
                sec_view,
                resolved_weights,
                vocabularies,
                edo,
                prev_state=edge.source,
                next_state=edge.target,
            )
            final_breakdown.check_decomposition()

            diagnostic = EdgeScoreDiagnostics(
                time_index=edge.time_index,
                source=edge.source,
                target=edge.target,
                raw_feature_contributions=final_breakdown.raw_feature_contributions,
                weighted_feature_contributions=final_breakdown.weighted_feature_contributions,
                data_logp=final_breakdown.data_logp,
                data_contribution=final_breakdown.data_contribution,
                gttm_score=final_breakdown.gttm_score,
                gttm_energy=final_breakdown.gttm_energy,
                gttm_contribution=final_breakdown.gttm_contribution,
                final_log_weight=final_breakdown.final_log_weight,
                right_contexts=tuple(right_contexts),
                context_strategy="two_pass_successor_mean",
                target_tension=final_breakdown.target_tension,
                realized_tension=final_breakdown.realized_tension,
                tension_deviation=final_breakdown.tension_deviation,
                target_tension_energy=final_breakdown.target_tension_energy,
                target_tension_contribution=final_breakdown.target_tension_contribution,
                section_style_components=dict(final_breakdown.section_style_components),
                section_style_energy=final_breakdown.section_style_energy,
                section_style_contribution=final_breakdown.section_style_contribution,
            )
            if stitch_costs is not None:
                cost = stitch_costs[(edge.time_index, edge.source, edge.target)]
                diagnostic = replace(
                    diagnostic, stitch_cost=cost,
                    final_log_weight=diagnostic.final_log_weight - cost,
                )
            # Score groove energy after pruning so weight-only A/Bs share graph support.
            # The terminal endpoint is outside the sounding energy curve.
            if (resolved_timeline is not None and sec_view is not None
                    and sec_view.arrival_time < resolved_timeline.total_beats):
                section = sec_view.section
                if section.target_groove_energy_arc is not None:
                    target_energy = interpolate_arc(
                        section.target_groove_energy_arc, sec_view.offset_in_section,
                        section.end_time - section.start_time,
                    )
                    groove = vocabularies.grooves.token_for_id(edge.target.groove_id)
                    realized_energy = min(
                        1.0, groove.subdivision / 20 + 0.2 * (groove.family == "syncopated"),
                    )
                    contribution = -resolved_weights.lambda_groove_energy * (realized_energy - target_energy)**2
                    diagnostic = replace(
                        diagnostic, target_groove_energy=target_energy,
                        realized_groove_energy=realized_energy, groove_energy_contribution=contribution,
                        final_log_weight=diagnostic.final_log_weight + contribution,
                    )
            rescored_pairs.append(
                (
                    Edge(
                        time_index=edge.time_index,
                        source=edge.source,
                        target=edge.target,
                        log_weight=diagnostic.final_log_weight,
                    ),
                    diagnostic,
                )
            )
        rescored_pairs.sort(key=lambda pair: _edge_sort_key(pair[0]))
        rescored_layers.append(tuple(pair[0] for pair in rescored_pairs))
        diagnostic_layers.append(tuple(pair[1] for pair in rescored_pairs))

    return tuple(rescored_layers), tuple(diagnostic_layers)


def _candidate_result_for_target_layer(
    prev_state: BeatState,
    target_layer: Layer,
    time_index: int,
    *,
    style_config: StyleConfig,
    vocabularies: Vocabularies,
) -> CandidateGenerationResult:
    accepted = []
    rejections = []
    for candidate in target_layer.states:
        legal, reason = is_legal_transition(
            prev_state,
            candidate,
            style_config=style_config,
            vocabularies=vocabularies,
        )
        if legal:
            accepted.append(candidate)
        else:
            rejections.append(
                CandidateRejection(
                    time_index=time_index,
                    source_state=prev_state,
                    candidate_state=candidate,
                    reason=reason or "illegal_endpoint_transition",
                )
            )
    return CandidateGenerationResult(
        time_index=time_index,
        source_state=prev_state,
        states=tuple(accepted),
        rejections=tuple(rejections),
        proposed_count=len(target_layer.states),
        unique_count=len(target_layer.states),
    )


def _validate_supplied_candidates(
    result: CandidateGenerationResult,
    key: RNGKey,
    source: BeatState,
    time_index: int,
    style: StyleConfig,
    vocabularies: Vocabularies,
    proposal_budget: int,
) -> None:
    if not isinstance(result, CandidateGenerationResult):
        raise TypeError("candidate_generator must return a CandidateGenerationResult.")
    if not isinstance(key, RNGKey):
        raise TypeError("candidate_generator must return an RNGKey.")
    validate = getattr(result, "validate", None)
    if validate is not None:
        validate()
    if result.source_state != source or result.time_index != time_index:
        raise ValueError("candidate_generator result must match the requested source and time.")
    if result.proposed_count > proposal_budget:
        raise ValueError(
            f"candidate_generator proposed_count ({result.proposed_count}) "
            f"exceeds proposal_budget ({proposal_budget})."
        )
    for candidate in result.states:
        if isinstance(candidate, AugmentedBeatState):
            raise ValueError("candidate_generator must return plain musical states.")
        identifiers = (
            (vocabularies.meters, candidate.meter_id),
            (vocabularies.keys, candidate.key_id),
            (vocabularies.chords, candidate.chord_id),
            (vocabularies.roles, candidate.role_id),
            (vocabularies.heads, candidate.head_id),
            (vocabularies.grooves, candidate.groove_id),
            (vocabularies.boundaries, candidate.boundary_lvl),
            (vocabularies.beat_positions, candidate.beat_in_bar),
        )
        if any(not vocabulary.has_id(identifier) for vocabulary, identifier in identifiers):
            raise ValueError("candidate_generator returned an unknown vocabulary identifier.")
        legal, reason = is_legal_transition(source, candidate, style, vocabularies)
        if not legal:
            raise ValueError(f"candidate_generator returned an illegal transition: {reason}")


_S = TypeVar("_S", bound=Hashable)


def _keep_every_start_lineage(
    ranked: Sequence[_S],
    k_max: int,
    lineage: Mapping[_S, frozenset[int]],
) -> Tuple[_S, ...]:
    """Top-``k_max`` of ``ranked``, swapping in states so no start lineage is lost.

    A start lineage missing from the top ``k_max`` gets its best-ranked state;
    the evicted state is the lowest-ranked one whose removal uncovers no
    lineage.  Such a state always exists while the start layer has at most
    ``k_max`` states (pigeonhole), which ``build_sparse_graph`` enforces.
    """
    chosen = list(ranked[:k_max])
    counts: dict[int, int] = {}
    for state in chosen:
        for origin in lineage[state]:
            counts[origin] = counts.get(origin, 0) + 1
    for candidate in ranked[k_max:]:
        missing = [origin for origin in lineage[candidate] if counts.get(origin, 0) == 0]
        if not missing:
            continue
        for position in range(len(chosen) - 1, -1, -1):
            if all(counts[origin] > 1 for origin in lineage[chosen[position]]):
                evicted = chosen.pop(position)
                for origin in lineage[evicted]:
                    counts[origin] -= 1
                break
        else:  # pragma: no cover - excluded by the pigeonhole argument above
            continue
        chosen.append(candidate)
        for origin in lineage[candidate]:
            counts[origin] = counts.get(origin, 0) + 1
    return tuple(chosen)


def build_sparse_graph(
    start_layer: Layer,
    end_layer: Layer,
    total_beats: int,
    *,
    sb_config: Optional[SBConfig] = None,
    style_config: Optional[StyleConfig] = None,
    vocabularies: Optional[Vocabularies] = None,
    prior: Optional[Prior] = None,
    weights: Optional[PriorWeights] = None,
    edo: Optional[int] = None,
    key: RNGKey,
    d_max: int,
    proposal_budget: Optional[int] = None,
    prior_guided_proposals: Optional[bool] = None,
    section_guided_proposals: Optional[bool] = None,
    sections: Optional[Union[SectionTimeline, Sequence[object]]] = None,
    timeline: Optional[SectionTimeline] = None,
    tonal_metric: TonalMetric | None = None,
    candidate_generator: CandidateGenerator | None = None,
    section_context: Optional[PriorContext] = None,
    stitch_policy: Optional[StitchPolicy] = None,
    meter_schedule: Tuple[int, ...] = (),
    chord_schedule: Tuple[int, ...] = (),
    section_starts: frozenset[int] = frozenset(),
    preserve_start_support: bool = False,
    time_offset: int = 0,
    genre: Optional[str] = None,
) -> tuple[SparseGraph, RNGKey]:
    """Build a bounded sparse graph of BeatState transitions.

    ``preserve_start_support`` (default off, so existing graphs are unchanged)
    makes ``k_max`` pruning lineage-aware: every start-layer state keeps at
    least one retained descendant in every layer.  Section-wise planning needs
    this because an interior boundary is one authored distribution shared by
    two sections; a start state whose descendants were all pruned would have
    to be dropped, which the shared-boundary contract forbids.

    ``d_max`` controls retained outgoing edges only (REQ-13): candidate
    proposal is bounded separately by ``proposal_budget`` (falls back to
    ``sb_config.proposal_budget``). The full budgeted, deduplicated, legal
    candidate pool is batch-scored here via ``calculate_transition_log_weights``
    and only *then* trimmed to ``d_max`` by score, with deterministic
    tie-breaking. For fixed-order interiors, an optional per-musical-state
    quota limits how many histories can occupy the global ``k_max`` slots.
    """
    if not isinstance(start_layer, Layer):
        raise TypeError("start_layer must be a Layer.")
    if not isinstance(end_layer, Layer):
        raise TypeError("end_layer must be a Layer.")
    if any(isinstance(state, AugmentedBeatState) for state in start_layer):
        raise ValueError("start_layer must contain plain BeatState values.")
    if any(isinstance(state, AugmentedBeatState) for state in end_layer):
        raise ValueError("end_layer must contain plain BeatState values.")
    if isinstance(total_beats, bool) or not isinstance(total_beats, int) or total_beats < 1:
        raise ValueError("total_beats must be >= 1.")
    if not isinstance(key, RNGKey):
        raise TypeError("key must be an RNGKey.")

    if isinstance(d_max, bool) or not isinstance(d_max, int) or d_max < 1:
        raise ValueError("d_max must be a positive integer.")
    resolved_sb = SBConfig(d_max=d_max) if sb_config is None else sb_config
    if d_max != resolved_sb.d_max:
        raise ValueError("d_max must equal sb_config.d_max; proposal_budget controls proposals separately.")
    max_horizon = resolved_sb.max_horizon_per_solve
    if max_horizon is not None and total_beats > max_horizon:
        raise ValueError(f"Graph horizon {total_beats} exceeds max_horizon_per_solve={max_horizon}.")
    history_quota = resolved_sb.max_histories_per_state if resolved_sb.memory_order > 1 else None
    resolved_style = StyleConfig() if style_config is None else style_config
    resolved_vocabs = _resolved_vocabs(vocabularies)
    resolved_prior = _resolved_prior(prior)
    resolved_edo = _edo_size(resolved_vocabs) if edo is None else edo
    validate_vocabulary_compatibility(resolved_vocabs, resolved_edo)
    validate_prior_compatibility(
        resolved_prior, resolved_sb.memory_order, resolved_edo, resolved_vocabs,
    )
    session = NeuralPriorSession(resolved_prior) if isinstance(resolved_prior, NeuralPrior) else None
    if session is not None:
        resolved_prior = session
    cache = NeighborCache(resolved_vocabs) if candidate_generator is None else None
    resolved_proposal_budget = (
        resolved_sb.proposal_budget if proposal_budget is None else proposal_budget
    )
    if (
        isinstance(resolved_proposal_budget, bool)
        or not isinstance(resolved_proposal_budget, int)
        or resolved_proposal_budget < 1
    ):
        raise ValueError("proposal_budget must be a positive integer.")
    resolved_prior_guided_proposals = (
        resolved_sb.prior_guided_proposals
        if prior_guided_proposals is None
        else prior_guided_proposals
    )
    resolved_section_guided_proposals = (
        resolved_sb.section_guided_proposals
        if section_guided_proposals is None
        else section_guided_proposals
    )

    resolved_timeline = timeline
    if resolved_timeline is None and sections is not None:
        from aimusic.planning.sections import PlanningSection, SectionTimeline
        if isinstance(sections, SectionTimeline):
            resolved_timeline = sections
        elif sections and all(isinstance(s, PlanningSection) for s in sections):
            resolved_timeline = SectionTimeline(
                tuple(s for s in sections if isinstance(s, PlanningSection)),
                total_beats=total_beats + time_offset,
            )

    if meter_schedule and len(meter_schedule) != total_beats + 1:
        raise ValueError("Meter schedule must specify a meter for every layer.")
    if chord_schedule and len(chord_schedule) != total_beats:
        raise ValueError("Chord schedule must specify a chord for every sounding pulse.")
    meters = resolved_vocabs.meters.id_map if meter_schedule else None
    # Arrival bar numbers on an explicit form, including a truncated bar at a join.
    bars: list[int] = []
    bar_start = 0
    bar_index = 0
    for arrival, meter_id in enumerate(meter_schedule[:-1], 1):
        length = resolved_vocabs.meters.token_for_id(meter_id).beats_per_bar
        if arrival in section_starts or arrival - bar_start == length:
            bar_start = arrival
            bar_index += 1
        bars.append(bar_index)
    expected_end_time = start_layer.time_index + total_beats
    if end_layer.time_index != expected_end_time:
        raise ValueError("end_layer.time_index must equal start_layer.time_index + total_beats.")
    if len(start_layer) > resolved_sb.k_max:
        raise ValueError("start_layer size must be <= sb_config.k_max.")
    if len(end_layer) > resolved_sb.k_max:
        raise ValueError("end_layer size must be <= sb_config.k_max.")

    section_seq: Sequence[object] = (
        sections if isinstance(sections, Sequence)
        else (resolved_timeline.sections if (resolved_timeline is not None and section_context is None) else ())
    )
    resolved_sections, section_metadata = _resolve_graph_sections(
        section_seq, section_context, start_layer, end_layer,
    )
    if candidate_generator is not None:
        resolved_candidates: CandidateGenerator = candidate_generator
    else:
        resolved_candidates = MetricBoundCandidates(tonal_metric, cache)
    # The app layer always injects the built-in generator. It already filters for
    # legality, so only third-party generators need their output re-validated.
    builtin_candidates = type(resolved_candidates) is MetricBoundCandidates
    if (
        candidate_generator is not None
        and isinstance(resolved_candidates, MetricBoundCandidates)
        and builtin_candidates
        and resolved_candidates.neighbor_cache is None
    ):
        resolved_candidates = replace(
            resolved_candidates, neighbor_cache=NeighborCache(resolved_vocabs)
        )
    # Transition scores repeat across layers. Cache them for this build only, and
    # only for the built-in metric, which is known to be pure.
    gttm_cache: Optional[dict] = (
        {} if tonal_metric is None or type(tonal_metric) is ExistingTonalMetric else None
    )
    stitch_costs: dict[tuple[int, BeatState, BeatState], float] | None = (
        {} if stitch_policy is not None else None
    )
    layers = [start_layer]
    # Start-state lineage of each state in the current layer (guard only).
    lineage: dict[BeatState, frozenset[int]] = {
        state: frozenset((index,)) for index, state in enumerate(start_layer.states)
    }
    edge_layers: list[Tuple[Edge, ...]] = []
    diagnostics: list[LayerBuildDiagnostics] = []
    current_key = key

    strict = resolved_style.strict_phrase_grid and not meter_schedule
    current_bars = {state: 0 for state in start_layer.states}
    state_bars: list[dict[BeatState, int]] = []
    feasible = metrical_feasibility(
        start_layer, end_layer,
        tuple(resolved_vocabs.meters.token_for_label(m).id for m in resolved_style.allowed_meters),
        resolved_vocabs,
    ) if strict else {}

    for step in range(total_beats):
        arrivals: dict[BeatState, int] = {}
        current_layer = layers[-1]
        current_time = current_layer.time_index
        next_time = current_time + 1
        final_step = next_time == end_layer.time_index
        steps_remaining = end_layer.time_index - next_time

        edge_sec_view: Optional[EdgeSectionView] = (
            resolved_timeline.edge_view(current_time + time_offset) if resolved_timeline is not None else None
        )
        current_section = edge_sec_view.section if edge_sec_view is not None else None
        current_target_tension = edge_sec_view.target_tension if edge_sec_view is not None else None

        # Many sources propose the same target. Its distance/legality relative
        # to the fixed endpoint layer is identical for every incoming edge.
        # Cache only within this layer so multi-state endpoints do not multiply
        # repeated tonal-distance work or retain an unbounded song-wide cache.
        remaining_costs: dict[BeatState, float] = {}

        def remaining_cost(state: BeatState) -> float:
            current = state.history[-1] if isinstance(state, AugmentedBeatState) else state
            if current not in remaining_costs:
                remaining_costs[current] = _remaining_endpoint_cost(
                    current, steps_remaining, end_layer, resolved_vocabs,
                    resolved_style, edo=resolved_edo, tonal_metric=tonal_metric,
                )
            return remaining_costs[current]

        raw_candidate_count = 0
        raw_edge_count = 0
        outdegree_pruned_count = 0
        rejected: list[CandidateRejection] = []
        kept_edges: list[Edge] = []
        best_incoming: dict[BeatState, float] = {}
        legal_candidate_count = 0
        scored_candidate_count = 0

        for source_state in current_layer.states:
            bar = next_bar_index(source_state, current_bars[source_state], resolved_vocabs) if strict else None
            source_context = _build_prior_context(
                source_state, end_layer, current_time, sections=resolved_sections,
                memory_order=resolved_sb.memory_order, section_metadata=section_metadata,
                section=current_section, target_tension=current_target_tension,
                section_view=edge_sec_view, section_context=section_context,
                section_guided_proposals=resolved_section_guided_proposals,
                genre=genre,
            )
            if final_step:
                candidate_result = _candidate_result_for_target_layer(
                    source_state,
                    end_layer,
                    current_time,
                    style_config=resolved_style,
                    vocabularies=resolved_vocabs,
                )
            else:
                candidate_result, current_key = resolved_candidates(
                    source_state,
                    current_time,
                    style_config=resolved_style,
                    vocabularies=resolved_vocabs,
                    prior=resolved_prior,
                    context=source_context,
                    edo=resolved_edo,
                    key=current_key,
                    d_max=d_max,
                    proposal_budget=resolved_proposal_budget,
                    prior_guided_proposals=resolved_prior_guided_proposals,
                    **({
                        "boundary_cap": max_boundary_level(bar) if bar is not None else 3,
                        "form_meter_id": (meter_schedule[step + 1] if meter_schedule else
                                          source_state.meter_id if bar is not None and bar % PHRASE_BARS else None),
                        "form_join": step + 1 in section_starts,
                        "form_chord_id": chord_schedule[step + 1] if chord_schedule else None,
                    } if isinstance(resolved_candidates, MetricBoundCandidates) and
                         (strict or meter_schedule or chord_schedule) else {}),
                )

                if candidate_generator is not None and not builtin_candidates:
                    _validate_supplied_candidates(
                        candidate_result, current_key, source_state, current_time,
                        resolved_style, resolved_vocabs, resolved_proposal_budget,
                    )
                raw_candidate_count += candidate_result.proposed_count
            legal_candidate_count += candidate_result.legal_count
            scored_candidate_count += candidate_result.scored_count
            rejected.extend(candidate_result.rejections)
            candidates = candidate_result.states
            if bar is not None:
                # Keep one unambiguous phase per retained state. Endpoint boundaries
                # are prescribed, so only interior states are gated.
                candidates = tuple(
                    c for c in candidates
                    if (final_step or c.boundary_lvl <= max_boundary_level(bar))
                    and arrivals.get(c, bar) == bar
                )
            queries = tuple(
                PriorQuery(
                    prev_state=source_state,
                    next_state=candidate_state,
                    time_index=current_time,
                    context=source_context,
                )
                for candidate_state in candidates
            )
            raw_edge_count += len(queries)
            # Skip the batch call entirely when there is nothing to score --
            # a source with zero surviving candidates should never trigger a
            # wasteful zero-item call into the (possibly expensive) prior.
            pass1_weights = weights

            log_weights: Tuple[float, ...] = (
                calculate_transition_log_weights(
                    queries,
                    prior=resolved_prior,
                    weights=pass1_weights,
                    windows=((TransitionWindow(bar_index=bars[step] if bars else bar),) * len(queries)
                             if bars or bar is not None else None),
                    vocabularies=resolved_vocabs,
                    edo=resolved_edo,
                    meters=meters,
                    tonal_metric=tonal_metric,
                    gttm_cache=gttm_cache,
                )
                if queries
                else ()
            )
            source_edges: list[Edge] = []
            costs_by_target: dict[BeatState, float] = {}
            for query, log_weight in zip(queries, log_weights):
                target = query.next_state
                if stitch_policy is not None:
                    cost = stitch_policy.cost(query.prev_state, target, current_time)
                    if cost > stitch_policy.config.max_cost:
                        continue
                else:
                    cost = 0.0

                if not final_step and resolved_sb.memory_order > 1:
                    if isinstance(source_state, AugmentedBeatState):
                        target = source_state.advance(target, resolved_sb.memory_order)
                    else:
                        target = augment_state(
                            (query.prev_state, target), memory_order=resolved_sb.memory_order,
                        )
                source_edges.append(Edge(current_time, source_state, target, log_weight - cost))
                if stitch_costs is not None:
                    costs_by_target[target] = cost

            source_edges.sort(
                key=lambda edge: (
                    strict and _position(edge.target, bar or 0, resolved_vocabs) not in feasible[next_time],
                    -(edge.log_weight - remaining_cost(edge.target)),
                    edge.target.sort_key(),
                )
            )
            if len(source_edges) > resolved_sb.d_max:
                outdegree_pruned_count += len(source_edges) - resolved_sb.d_max
            if (
                resolved_section_guided_proposals
                and edge_sec_view is not None
                and edge_sec_view.is_section_start
                and getattr(edge_sec_view.section, "boundary_level", 0) > 0
            ):
                target_bnd = edge_sec_view.section.boundary_level
                matching = [e for e in source_edges if e.target.boundary_lvl == target_bnd]
                non_matching = [e for e in source_edges if e.target.boundary_lvl != target_bnd]
                trimmed_edges = (matching + non_matching)[: resolved_sb.d_max]
            else:
                trimmed_edges = source_edges[: resolved_sb.d_max]
            kept_edges.extend(trimmed_edges)
            for edge in trimmed_edges:
                if stitch_costs is not None:
                    stitch_costs[(current_time, source_state, edge.target)] = costs_by_target[edge.target]
                if bar is not None:
                    arrivals[edge.target] = bar
                if edge.target not in best_incoming or edge.log_weight > best_incoming[edge.target]:
                    best_incoming[edge.target] = edge.log_weight

        next_lineage: dict[BeatState, frozenset[int]] = {}
        if preserve_start_support:
            collected: dict[BeatState, set[int]] = {}
            for edge in kept_edges:
                collected.setdefault(edge.target, set()).update(lineage[edge.source])
            next_lineage = {state: frozenset(ids) for state, ids in collected.items()}
        unique_candidates = tuple(sorted(best_incoming.keys(), key=lambda state: state.sort_key()))
        pruned_states: list[PrunedState] = []

        if final_step:
            kept_states = unique_candidates
            unreachable_endpoints = [
                state for state in end_layer.states if state not in best_incoming
            ]
            for state in unreachable_endpoints:
                pruned_states.append(
                    PrunedState(
                        time_index=next_time,
                        state=state,
                        reason="unreachable_endpoint",
                        heuristic_score=float("-inf"),
                    )
                )
        elif len(unique_candidates) > resolved_sb.k_max or history_quota is not None:
            scored_candidates = [
                (
                    _pruning_score(
                        state, best_incoming[state], steps_remaining, end_layer, resolved_vocabs,
                        resolved_style, edo=resolved_edo, tonal_metric=tonal_metric,
                        cached_remaining_cost=remaining_cost(state),
                    ),
                    state,
                )
                for state in unique_candidates
            ]
            scored_candidates.sort(key=lambda item: (-item[0], item[1].sort_key()))
            score_by_state = {state: score for score, state in scored_candidates}
            ranked_candidates = [state for _, state in scored_candidates]
            if (
                resolved_section_guided_proposals
                and edge_sec_view is not None
                and edge_sec_view.is_section_start
                and getattr(edge_sec_view.section, "boundary_level", 0) > 0
            ):
                target_bnd = edge_sec_view.section.boundary_level
                matching_cands = [s for s in ranked_candidates if s.boundary_lvl == target_bnd]
                non_matching_cands = [s for s in ranked_candidates if s.boundary_lvl != target_bnd]
                ordered_candidates = matching_cands + non_matching_cands
            else:
                ordered_candidates = ranked_candidates
            if strict:
                def unreachable(state: BeatState) -> bool:
                    return _position(state, arrivals[state], resolved_vocabs) not in feasible[next_time]

                quota = resolved_sb.k_max // ENDPOINT_RESERVE_DIVISOR
                nearest = sorted(ordered_candidates, key=lambda c: (unreachable(c), remaining_cost(c)))
                reserve = set(nearest[:quota])
                ordered_candidates.sort(key=lambda c: (unreachable(c), c not in reserve))
            if preserve_start_support:
                if history_quota is None:
                    kept_states = _keep_every_start_lineage(
                        ordered_candidates, resolved_sb.k_max, next_lineage
                    )
                    kept_state_set = set(kept_states)
                    for state in ordered_candidates:
                        if state in kept_state_set:
                            continue
                        pruned_states.append(
                            PrunedState(
                                time_index=next_time,
                                state=state,
                                reason="k_max_prune",
                                heuristic_score=score_by_state[state],
                            )
                        )
                else:
                    quota_filtered: list[BeatState] = []
                    quota_histories_per_state: dict[BeatState, int] = {}
                    quota_pruned: set[BeatState] = set()
                    for state in ordered_candidates:
                        if isinstance(state, AugmentedBeatState):
                            current_state = state.history[-1]
                            history_count = quota_histories_per_state.get(current_state, 0)
                            if history_count < history_quota:
                                quota_histories_per_state[current_state] = history_count + 1
                                quota_filtered.append(state)
                            else:
                                quota_pruned.add(state)
                        else:
                            quota_filtered.append(state)
                    # Ensure every start lineage has at least one candidate before k_max pruning.
                    covered = {origin for s in quota_filtered for origin in next_lineage[s]}
                    for state in ordered_candidates:
                        if state in quota_pruned and any(o not in covered for o in next_lineage[state]):
                            quota_filtered.append(state)
                            quota_pruned.remove(state)
                            covered.update(next_lineage[state])
                    kept_states = _keep_every_start_lineage(
                        quota_filtered, resolved_sb.k_max, next_lineage
                    )
                    kept_state_set = set(kept_states)
                    for state in ordered_candidates:
                        if state in kept_state_set:
                            continue
                        reason = "history_quota_prune" if state in quota_pruned else "k_max_prune"
                        pruned_states.append(
                            PrunedState(
                                time_index=next_time,
                                state=state,
                                reason=reason,
                                heuristic_score=score_by_state[state],
                            )
                        )
                kept_edges = [edge for edge in kept_edges if edge.target in kept_state_set]
            else:
                retained: set[BeatState] = set()
                histories_per_state: dict[BeatState, int] = {}
                for state in ordered_candidates:
                    score = score_by_state[state]
                    if len(retained) >= resolved_sb.k_max:
                        reason = "k_max_prune"
                    elif history_quota is not None and isinstance(state, AugmentedBeatState):
                        current_state = state.history[-1]
                        history_count = histories_per_state.get(current_state, 0)
                        if history_count < history_quota:
                            histories_per_state[current_state] = history_count + 1
                            retained.add(state)
                            continue
                        reason = "history_quota_prune"
                    else:
                        retained.add(state)
                        continue
                    pruned_states.append(PrunedState(next_time, state, reason, score))
                kept_states = tuple(retained)
                kept_edges = [edge for edge in kept_edges if edge.target in retained]
        else:
            kept_states = unique_candidates

        next_layer = Layer(time_index=next_time, states=tuple(sorted(kept_states, key=BeatState.sort_key)))
        if strict:
            current_bars = {state: arrivals[state] for state in next_layer.states}
            state_bars.append(current_bars)
        layers.append(next_layer)
        if preserve_start_support:
            lineage = {state: next_lineage[state] for state in next_layer.states}
        edge_layers.append(tuple(sorted(kept_edges, key=_edge_sort_key)))
        diagnostics.append(
            LayerBuildDiagnostics(
                time_index=next_time,
                source_state_count=len(current_layer),
                raw_candidate_count=raw_candidate_count,
                unique_candidate_count=len(unique_candidates),
                kept_candidate_count=len(next_layer),
                raw_edge_count=raw_edge_count,
                kept_edge_count=len(edge_layers[-1]),
                outdegree_pruned_count=outdegree_pruned_count,
                legal_candidate_count=legal_candidate_count,
                scored_candidate_count=scored_candidate_count,
                rejected_proposals=tuple(rejected),
                pruned_states=tuple(pruned_states),
            )
        )
        _logger.debug(f"Layer {next_time}: {len(current_layer)} sources, {raw_candidate_count} candidates, {len(next_layer)} kept, {len(edge_layers[-1])} edges")

    rescored_edge_layers, edge_diagnostics = _rescore_retained_edges_with_windows(
        edge_layers,
        end_layer=end_layer,
        prior=resolved_prior,
        weights=weights,
        vocabularies=resolved_vocabs,
        edo=resolved_edo,
        timeline=resolved_timeline,
        sections=resolved_sections,
        memory_order=resolved_sb.memory_order,
        section_metadata=section_metadata,
        tonal_metric=tonal_metric,
        section_context=section_context,
        stitch_costs=stitch_costs,
        meters=meters,
        time_offset=time_offset,
        genre=genre,
        bar_indices=tuple(bars),
        state_bars=state_bars,
    )
    return SparseGraph(
        layers=tuple(layers),
        edges_by_time=rescored_edge_layers,
        diagnostics=GraphDiagnostics(
            layer_sizes=tuple(len(layer) for layer in layers),
            layer_diagnostics=tuple(diagnostics),
            prior_stats=session.finalize() if session else None,
            neighbor_cache_hits=cache.head_ids.cache_info().hits if cache else 0,
            neighbor_cache_misses=cache.head_ids.cache_info().misses if cache else 0,
        ),
        edge_diagnostics_by_time=edge_diagnostics,
    ), current_key
