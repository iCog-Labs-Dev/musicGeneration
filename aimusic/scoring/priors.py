from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from math import isfinite
from pathlib import Path
from typing import Any, Mapping, Optional, Protocol, Sequence, Tuple, cast, runtime_checkable

from aimusic.core.config import (
    NeuralPriorConfig,
    PlaceholderPriorMode,
    PriorFactorization,
    PriorWeights,
)
from aimusic.core.core_types import AugmentedBeatState, BeatState, musical_state
from aimusic.core.protocols import TonalMetric
from aimusic.core.vocab import Vocabularies
from aimusic.planning.sections import EdgeSectionView, PlanningSection
from aimusic.scoring.gttm_features import (
    TransitionWindow,
    transition_feature_vector,
    weight_feature_vector,
)


STRUCTURAL_STREAM_NAMES: Tuple[str, ...] = (
    "meter",
    "beat_position",
    "boundary",
    "key",
    "chord",
    "role",
    "head",
    "groove",
)

SUPPORTED_STREAM_NAMES: Tuple[str, ...] = STRUCTURAL_STREAM_NAMES + ("section",)


_VOCABULARY_FIELDS = (
    "meters", "beat_positions", "boundaries", "keys",
    "chords", "roles", "heads", "grooves",
)

MetadataPairs = Tuple[Tuple[str, str], ...]

# --------------------------------------------------------------------------- #
# REQ-08: prior time, context and memory semantics
#
# TIME.   ``PriorQuery.time_index`` (and ``logp_next(..., t, ...)``) is the ABSOLUTE graph
#         time of the transition's SOURCE layer: the query scores prev_state (layer t) ->
#         next_state (layer t + 1). Every prior query -- candidate-proposal guidance,
#         prior-guided ranking, batch edge scoring and windowed rescoring -- uses the
#         same convention. No query may use a placeholder time.
#
# MEMORY. In first-order mode, nodes merge by their musical BeatState and
#         history_semantics="merged_first_order"; the prior sees the source only.
#         In fixed-order mode, graph nodes are AugmentedBeatState values with an
#         inclusive window of at most k musical states. Distinct windows have
#         distinct graph identities. At sequence start, missing older states are
#         represented by bos_padding (NOT duplicated source states).
#         history_semantics="fixed_order_augmented" even while the initial
#         history window has fewer than k real states. Both proposal guidance
#         and edge scoring use the same source context.
#
# CONTEXT. Structural information beyond the state pair is passed ONLY through the fixed
#         vocabulary below (``APPROVED_CONTEXT_METADATA_KEYS``) plus
#         ``PriorContext.section_name``; ``build_prior_context`` is the single producer.
# --------------------------------------------------------------------------- #
HISTORY_SEMANTICS = "merged_first_order"
FIXED_ORDER_HISTORY_SEMANTICS = "fixed_order_augmented"

APPROVED_CONTEXT_METADATA_KEYS: Tuple[str, ...] = (
    "graph_time",  # == time_index of the query (absolute graph time of the source layer)
    "horizon_end_time",  # absolute time of the terminal layer
    "transitions_remaining",  # horizon_end_time - graph_time (this transition included)
    "section_index",  # 0-based index of the section containing graph_time
    "section_count",
    "section_beat_offset",  # graph_time - section start
    "section_length_beats",
    "section_progress",  # section_beat_offset / section_length_beats, "%.6f"
    "section_boundary_level",
    "history_semantics",  # first-order or fixed-order augmented
    "memory_order",  # configured inclusive history-window length
    "history_bos_padding",  # missing leading states at beginning of sequence
    "genre",  # optional style/genre conditioning label (e.g. jazz_fusion, progressive_rock)
)


def _require_int(name: str, value: int, *, minimum: int | None = None) -> None:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an int.")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}.")


def _require_real(name: str, value: float) -> None:
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise TypeError(f"{name} must be a real number.")
    if not isfinite(float(value)):
        raise ValueError(f"{name} must be finite.")


def _require_non_empty_str(name: str, value: str) -> None:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be a string.")
    if not value.strip():
        raise ValueError(f"{name} must not be empty.")


def _require_optional_path_str(name: str, value: Optional[str]) -> None:
    if value is None:
        return
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be None or a non-empty string.")


def _coerce_state_tuple(name: str, states: Sequence[BeatState]) -> Tuple[BeatState, ...]:
    items = tuple(states)
    if any(not isinstance(state, BeatState) for state in items):
        raise TypeError(f"{name} must contain only BeatState instances.")
    return items


def _coerce_metadata(name: str, metadata: Sequence[Tuple[str, str]]) -> MetadataPairs:
    items = tuple(metadata)
    normalized: list[Tuple[str, str]] = []
    for idx, item in enumerate(items):
        if not isinstance(item, tuple) or len(item) != 2:
            raise ValueError(f"{name}[{idx}] must be a 2-item (key, value) tuple.")
        key, value = item
        _require_non_empty_str(f"{name}[{idx}][0]", key)
        _require_non_empty_str(f"{name}[{idx}][1]", value)
        normalized.append((key, value))
    return tuple(normalized)


def _coerce_token_streams(
    streams: Sequence[str], *, allow_empty: bool = False,
) -> Tuple[str, ...]:
    items = tuple(streams)
    if not items and not allow_empty:
        raise ValueError("token_streams must not be empty.")
    for idx, stream in enumerate(items):
        _require_non_empty_str(f"token_streams[{idx}]", stream)
        if stream not in SUPPORTED_STREAM_NAMES:
            raise ValueError(f"Unsupported token stream: {stream!r}")
    if len(items) != len(set(items)):
        raise ValueError("token_streams must not contain duplicates.")
    return items


@dataclass(frozen=True)
class SectionSpan:
    """Section interval in absolute graph time: covers ``start_time <= t < end_time``.

    Duck-compatible with ``aimusic.planning.plans.PlanningSection`` (see
    ``section_spans_from``); defined here so the scoring layer and the graph builder need
    no import from the planner.
    """

    name: str
    start_time: int
    end_time: int
    boundary_level: int = 0

    def __post_init__(self) -> None:
        _require_non_empty_str("name", self.name)
        _require_int("start_time", self.start_time, minimum=0)
        _require_int("end_time", self.end_time, minimum=1)
        if self.end_time <= self.start_time:
            raise ValueError("end_time must be > start_time.")
        _require_int("boundary_level", self.boundary_level, minimum=0)

    @property
    def length(self) -> int:
        return self.end_time - self.start_time


def section_spans_from(sections: Sequence[object]) -> Tuple[SectionSpan, ...]:
    """Convert section-like objects (name/start_time/end_time/boundary_level) to spans.

    Spans must be ordered and non-overlapping; gaps are allowed (times in a gap have no
    section).
    """
    spans = tuple(
        item
        if isinstance(item, SectionSpan)
        else SectionSpan(
            name=item.name,  # type: ignore[attr-defined]
            start_time=item.start_time,  # type: ignore[attr-defined]
            end_time=item.end_time,  # type: ignore[attr-defined]
            boundary_level=getattr(item, "boundary_level", 0),
        )
        for item in sections
    )
    for previous, current in zip(spans, spans[1:]):
        if current.start_time < previous.end_time:
            raise ValueError("sections must be ordered and non-overlapping.")
    return spans


def locate_section(
    sections: Sequence[object], time_index: int
) -> Optional[Tuple[int, SectionSpan]]:
    """Section containing ``time_index``; the terminal time (== last end_time) belongs to
    the last section; anything else outside every section has none."""
    spans = section_spans_from(sections)
    for index, section in enumerate(spans):
        if section.start_time <= time_index < section.end_time:
            return index, section
    if spans and time_index == spans[-1].end_time:
        return len(spans) - 1, spans[-1]
    return None


@dataclass(frozen=True)
class SectionTokens:
    """Factorized section context tokens derived from an EdgeSectionView.

    Encapsulates timeline and section guidance for transition queries,
    following the arrival-state convention where edge t scores arrival state t + 1.
    """

    section_index: int
    section_name: str
    offset_in_section: int
    section_length: int
    is_section_start: bool
    target_tension: float
    groove_family: Optional[str] = None
    allowed_meters: Tuple[str, ...] = ()
    key_region: Optional[Tuple[int, ...]] = None
    boundary_level: Optional[int] = None
    target_density: Optional[float] = None
    preferred_roles: Optional[Tuple[str, ...]] = None
    target_key_id: Optional[int] = None

    def __post_init__(self) -> None:
        _require_int("section_index", self.section_index, minimum=0)
        _require_non_empty_str("section_name", self.section_name)
        _require_int("offset_in_section", self.offset_in_section, minimum=0)
        _require_int("section_length", self.section_length, minimum=1)
        if not isinstance(self.is_section_start, bool):
            raise TypeError("is_section_start must be a bool.")
        _require_real("target_tension", self.target_tension)
        if self.target_tension < 0.0 or self.target_tension > 1.0:
            raise ValueError("target_tension must be in [0, 1].")
        if self.groove_family is not None:
            _require_non_empty_str("groove_family", self.groove_family)
        if self.allowed_meters is not None:
            meters = tuple(self.allowed_meters)
            for idx, m in enumerate(meters):
                _require_non_empty_str(f"allowed_meters[{idx}]", m)
            object.__setattr__(self, "allowed_meters", meters)
        else:
            object.__setattr__(self, "allowed_meters", ())
        if self.key_region is not None:
            kr = tuple(self.key_region)
            for idx, k in enumerate(kr):
                _require_int(f"key_region[{idx}]", k, minimum=0)
            object.__setattr__(self, "key_region", kr)
        if self.boundary_level is not None:
            _require_int("boundary_level", self.boundary_level, minimum=0)
        if self.target_density is not None:
            _require_real("target_density", self.target_density)
        if self.preferred_roles is not None:
            roles = tuple(self.preferred_roles)
            for idx, r in enumerate(roles):
                _require_non_empty_str(f"preferred_roles[{idx}]", r)
            object.__setattr__(self, "preferred_roles", roles)
        if self.target_key_id is not None:
            _require_int("target_key_id", self.target_key_id, minimum=0)

    @classmethod
    def from_section_view(cls, view: EdgeSectionView) -> "SectionTokens":
        if not isinstance(view, EdgeSectionView):
            raise TypeError("view must be an EdgeSectionView.")
        sec = view.section
        sec_len = sec.end_time - sec.start_time
        return cls(
            section_index=view.section_index,
            section_name=sec.name,
            offset_in_section=view.offset_in_section,
            section_length=sec_len,
            is_section_start=view.is_section_start,
            target_tension=float(view.target_tension),
            groove_family=sec.groove_family,
            allowed_meters=tuple(sec.allowed_meters) if sec.allowed_meters is not None else (),
            key_region=tuple(sec.key_region) if sec.key_region is not None else None,
            boundary_level=sec.boundary_level,
            target_density=sec.target_density,
            preferred_roles=tuple(sec.preferred_roles) if sec.preferred_roles is not None else None,
            target_key_id=sec.target_key_id,
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "section_index": self.section_index,
            "section_name": self.section_name,
            "offset_in_section": self.offset_in_section,
            "section_length": self.section_length,
            "is_section_start": self.is_section_start,
            "target_tension": float(self.target_tension),
            "groove_family": self.groove_family,
            "allowed_meters": list(self.allowed_meters),
            "key_region": list(self.key_region) if self.key_region is not None else None,
            "boundary_level": self.boundary_level,
            "target_density": self.target_density,
            "preferred_roles": list(self.preferred_roles) if self.preferred_roles is not None else None,
            "target_key_id": self.target_key_id,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SectionTokens":
        allowed = data.get("allowed_meters")
        key_reg = data.get("key_region")
        roles = data.get("preferred_roles")
        return cls(
            section_index=int(data["section_index"]),
            section_name=str(data["section_name"]),
            offset_in_section=int(data["offset_in_section"]),
            section_length=int(data["section_length"]),
            is_section_start=bool(data["is_section_start"]),
            target_tension=float(data["target_tension"]),
            groove_family=str(data["groove_family"]) if data.get("groove_family") is not None else None,
            allowed_meters=tuple(str(m) for m in allowed) if allowed is not None else (),
            key_region=tuple(int(k) for k in key_reg) if key_reg is not None else None,
            boundary_level=int(data["boundary_level"]) if data.get("boundary_level") is not None else None,
            target_density=float(data["target_density"]) if data.get("target_density") is not None else None,
            preferred_roles=tuple(str(r) for r in roles) if roles is not None else None,
            target_key_id=int(data["target_key_id"]) if data.get("target_key_id") is not None else None,
        )


@dataclass(frozen=True)
class StructuralEventTokens:
    """Factorized token ids for one BeatState event."""

    meter_id: int
    beat_position: int
    boundary_level: int
    key_id: int
    chord_id: int
    role_id: int
    head_id: int
    groove_id: int

    def __post_init__(self) -> None:
        for name in (
            "meter_id",
            "beat_position",
            "boundary_level",
            "key_id",
            "chord_id",
            "role_id",
            "head_id",
            "groove_id",
        ):
            _require_int(name, getattr(self, name), minimum=0)

    @classmethod
    def from_state(cls, state: BeatState) -> "StructuralEventTokens":
        return cls(
            meter_id=state.meter_id,
            beat_position=state.beat_in_bar,
            boundary_level=state.boundary_lvl,
            key_id=state.key_id,
            chord_id=state.chord_id,
            role_id=state.role_id,
            head_id=state.head_id,
            groove_id=state.groove_id,
        )

    def as_tuple(self) -> Tuple[int, ...]:
        return (
            self.meter_id,
            self.beat_position,
            self.boundary_level,
            self.key_id,
            self.chord_id,
            self.role_id,
            self.head_id,
            self.groove_id,
        )

    def to_dict(self) -> dict[str, int]:
        return {
            "meter_id": self.meter_id,
            "beat_position": self.beat_position,
            "boundary_level": self.boundary_level,
            "key_id": self.key_id,
            "chord_id": self.chord_id,
            "role_id": self.role_id,
            "head_id": self.head_id,
            "groove_id": self.groove_id,
        }


@dataclass(frozen=True)
class StructuralTokenSequence:
    """Factorized token streams derived from BeatState sequences.

    EPIC 3 standardizes on explicit per-dimension streams instead of one whole-state token
    so an external neural prior can consume stable vocabularies without combinatorial
    whole-state explosion.
    """

    meter_ids: Tuple[int, ...] = ()
    beat_positions: Tuple[int, ...] = ()
    boundary_levels: Tuple[int, ...] = ()
    key_ids: Tuple[int, ...] = ()
    chord_ids: Tuple[int, ...] = ()
    role_ids: Tuple[int, ...] = ()
    head_ids: Tuple[int, ...] = ()
    groove_ids: Tuple[int, ...] = ()

    def __post_init__(self) -> None:
        fields = (
            "meter_ids",
            "beat_positions",
            "boundary_levels",
            "key_ids",
            "chord_ids",
            "role_ids",
            "head_ids",
            "groove_ids",
        )
        lengths = set()
        for name in fields:
            values = tuple(getattr(self, name))
            for idx, value in enumerate(values):
                _require_int(f"{name}[{idx}]", value, minimum=0)
            object.__setattr__(self, name, values)
            lengths.add(len(values))

        if len(lengths) > 1:
            raise ValueError("All token streams must have the same length.")

    @classmethod
    def from_states(cls, states: Sequence[BeatState]) -> "StructuralTokenSequence":
        items = _coerce_state_tuple("states", states)
        return cls(
            meter_ids=tuple(state.meter_id for state in items),
            beat_positions=tuple(state.beat_in_bar for state in items),
            boundary_levels=tuple(state.boundary_lvl for state in items),
            key_ids=tuple(state.key_id for state in items),
            chord_ids=tuple(state.chord_id for state in items),
            role_ids=tuple(state.role_id for state in items),
            head_ids=tuple(state.head_id for state in items),
            groove_ids=tuple(state.groove_id for state in items),
        )

    def __len__(self) -> int:
        return len(self.meter_ids)

    def event_at(self, index: int) -> StructuralEventTokens:
        _require_int("index", index, minimum=0)
        if index >= len(self):
            raise IndexError("index out of range for token sequence.")
        return StructuralEventTokens(
            meter_id=self.meter_ids[index],
            beat_position=self.beat_positions[index],
            boundary_level=self.boundary_levels[index],
            key_id=self.key_ids[index],
            chord_id=self.chord_ids[index],
            role_id=self.role_ids[index],
            head_id=self.head_ids[index],
            groove_id=self.groove_ids[index],
        )

    def to_dict(self) -> dict[str, list[int]]:
        return {
            "meter_ids": list(self.meter_ids),
            "beat_positions": list(self.beat_positions),
            "boundary_levels": list(self.boundary_levels),
            "key_ids": list(self.key_ids),
            "chord_ids": list(self.chord_ids),
            "role_ids": list(self.role_ids),
            "head_ids": list(self.head_ids),
            "groove_ids": list(self.groove_ids),
        }


@dataclass(frozen=True, init=False)
class PriorContext:
    """Optional transition-scoring context for external priors."""

    history: Tuple[BeatState, ...] = ()
    future_hints: Tuple[BeatState, ...] = ()
    section_name: Optional[str] = None
    section_view: Optional[EdgeSectionView] = None
    metadata: MetadataPairs = ()
    history_tokens: Optional[StructuralTokenSequence] = None
    memory_order: Optional[int] = None
    bos_padding: int = 0
    future_hint_tokens: Optional[StructuralTokenSequence] = None
    section_guided_proposals: bool = False

    def history_window(self) -> Tuple[Optional[BeatState], ...]:
        """The inclusive k-token history, with None denoting a BOS token."""
        return (None,) * self.bos_padding + self.history

    def __init__(
        self,
        history: Sequence[BeatState] = (),
        future_hints: Sequence[BeatState] = (),
        section_name: Optional[str] = None,
        section_view: Optional[EdgeSectionView] = None,
        metadata: Sequence[Tuple[str, str]] = (),
        history_tokens: Optional[StructuralTokenSequence] = None,
        future_hint_tokens: Optional[StructuralTokenSequence] = None,
        *,
        memory_order: Optional[int] = None,
        bos_padding: int = 0,
        section: Optional[object] = None,
        target_tension: Optional[float] = None,
        section_guided_proposals: bool = False,
    ) -> None:
        if not isinstance(section_guided_proposals, bool):
            raise TypeError("section_guided_proposals must be a bool.")
        object.__setattr__(self, "section_guided_proposals", section_guided_proposals)
        _require_int("bos_padding", bos_padding, minimum=0)
        history_coerced = _coerce_state_tuple("history", history)
        if any(isinstance(state, AugmentedBeatState) for state in history_coerced):
            raise ValueError("prior history must contain plain BeatState values.")
        order = memory_order if memory_order is not None else max(1, len(history_coerced) + bos_padding)
        _require_int("memory_order", order, minimum=1)
        if (history_coerced or bos_padding) and len(history_coerced) + bos_padding != order:
            raise ValueError("history plus BOS padding must equal memory_order")
        future_hints_coerced = _coerce_state_tuple("future_hints", future_hints)
        if len(future_hints_coerced) > 1 or any(isinstance(hint, AugmentedBeatState) for hint in future_hints_coerced):
            raise ValueError("future_hints must contain at most one plain terminal BeatState.")
        object.__setattr__(self, "history", history_coerced)
        object.__setattr__(self, "future_hints", future_hints_coerced)
        object.__setattr__(self, "memory_order", order)
        object.__setattr__(self, "bos_padding", bos_padding)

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
                    arrival_time=1,
                )

        resolved_sec_name = section_name
        if resolved_sec_name is None and resolved_view is not None:
            resolved_sec_name = resolved_view.section.name
        if resolved_sec_name is not None:
            _require_non_empty_str("section_name", resolved_sec_name)

        object.__setattr__(self, "section_name", resolved_sec_name)
        object.__setattr__(self, "section_view", resolved_view)

        meta_coerced = _coerce_metadata("metadata", metadata)
        object.__setattr__(self, "metadata", meta_coerced)

        expected_hist_tokens = StructuralTokenSequence.from_states(history_coerced)
        expected_fut_tokens = StructuralTokenSequence.from_states(future_hints_coerced)
        if history_tokens is not None:
            if not isinstance(history_tokens, StructuralTokenSequence):
                raise TypeError("history_tokens must be a StructuralTokenSequence.")
            if history_tokens != expected_hist_tokens:
                raise ValueError("history_tokens must match history.")
        if future_hint_tokens is not None:
            if not isinstance(future_hint_tokens, StructuralTokenSequence):
                raise TypeError("future_hint_tokens must be a StructuralTokenSequence.")
            if future_hint_tokens != expected_fut_tokens:
                raise ValueError("future_hint_tokens must match the terminal hint.")
        hist_tokens = expected_hist_tokens
        fut_tokens = expected_fut_tokens

        object.__setattr__(self, "history_tokens", hist_tokens)
        object.__setattr__(self, "future_hint_tokens", fut_tokens)

    @property
    def section(self) -> Optional[PlanningSection]:
        return self.section_view.section if self.section_view is not None else None

    @property
    def target_tension(self) -> Optional[float]:
        return self.section_view.target_tension if self.section_view is not None else None

    @property
    def section_tokens(self) -> Optional[SectionTokens]:
        return (
            SectionTokens.from_section_view(self.section_view)
            if self.section_view is not None
            else None
        )

    def to_dict(self) -> dict[str, object]:
        assert self.history_tokens is not None
        assert self.future_hint_tokens is not None
        return {
            "history_length": len(self.history),
            "memory_order": self.memory_order,
            "bos_padding": self.bos_padding,
            "future_hint_length": len(self.future_hints),
            "section_name": self.section_name,
            "metadata": list(self.metadata),
            "history_tokens": self.history_tokens.to_dict(),
            "future_hint_tokens": self.future_hint_tokens.to_dict(),
        }


def build_prior_context(
    source_state: BeatState,
    *,
    time_index: int,
    end_time: int,
    future_hints: Sequence[BeatState] = (),
    sections: Sequence[object] = (),
    history: Optional[Sequence[BeatState]] = None,
    memory_order: Optional[int] = None,
    genre: Optional[str] = None,
) -> PriorContext:
    """The single producer of production prior contexts (see the REQ-08 contract above).

    ``time_index`` is the absolute graph time of the transition's source layer and
    ``end_time`` the absolute time of the terminal layer. Section information is included
    only when ``sections`` covers ``time_index``.
    """
    _require_int("time_index", time_index, minimum=0)
    _require_int("end_time", end_time, minimum=0)
    if time_index >= end_time:
        raise ValueError("prior source time must precede the terminal time.")
    spans = section_spans_from(sections)
    metadata = [
        ("graph_time", str(time_index)),
        ("horizon_end_time", str(end_time)),
        ("transitions_remaining", str(end_time - time_index)),
    ]
    section_name: Optional[str] = None
    located = locate_section(spans, time_index)
    if located is not None:
        index, section = located
        offset = time_index - section.start_time
        section_name = section.name
        metadata.extend(
            [
                ("section_index", str(index)),
                ("section_count", str(len(spans))),
                ("section_beat_offset", str(offset)),
                ("section_length_beats", str(section.length)),
                ("section_progress", f"{offset / section.length:.6f}"),
                ("section_boundary_level", str(section.boundary_level)),
            ]
        )
    retained = (source_state,) if history is None else _coerce_state_tuple("history", history)
    if not retained or retained[-1] != source_state:
        raise ValueError("prior history must end with source_state")
    if memory_order is None:
        memory_order = len(retained) if history is not None else 1
    _require_int("memory_order", memory_order, minimum=1)
    if len(retained) > memory_order:
        raise ValueError("prior history exceeds configured memory_order")
    if history is None and memory_order != 1:
        raise ValueError("fixed-order context requires explicit source history")
    bos_padding = memory_order - len(retained)
    semantics = (FIXED_ORDER_HISTORY_SEMANTICS if history is not None
                 else HISTORY_SEMANTICS)
    metadata.extend((("history_semantics", semantics),
                     ("memory_order", str(memory_order)),
                     ("history_bos_padding", str(bos_padding))))
    if genre is not None:
        _require_non_empty_str("genre", genre)
        metadata.append(("genre", genre))
    unapproved = [key for key, _ in metadata if key not in APPROVED_CONTEXT_METADATA_KEYS]
    if unapproved:
        raise ValueError(f"Unapproved prior context metadata keys: {unapproved}")
    return PriorContext(
        history=retained,
        memory_order=memory_order,
        bos_padding=bos_padding,
        future_hints=tuple(future_hints),
        section_name=section_name,
        metadata=tuple(metadata),
    )


@dataclass(frozen=True)
class PriorQuery:
    """One transition query against a data prior."""

    prev_state: BeatState
    next_state: BeatState
    time_index: int
    context: Optional[PriorContext] = None
    target_streams: Tuple[str, ...] = STRUCTURAL_STREAM_NAMES

    def __post_init__(self) -> None:
        if not isinstance(self.prev_state, BeatState):
            raise TypeError("prev_state must be a BeatState.")
        if not isinstance(self.next_state, BeatState):
            raise TypeError("next_state must be a BeatState.")
        _require_int("time_index", self.time_index, minimum=0)
        if isinstance(self.prev_state, AugmentedBeatState):
            object.__setattr__(self, "prev_state", musical_state(self.prev_state))
        if isinstance(self.next_state, AugmentedBeatState):
            object.__setattr__(self, "next_state", musical_state(self.next_state))
        if self.target_streams != STRUCTURAL_STREAM_NAMES:
            object.__setattr__(self, "target_streams", _coerce_token_streams(self.target_streams))
        if self.context is None:
            return
        if not isinstance(self.context, PriorContext):
            raise TypeError("context must be a PriorContext or None.")
        if self.context.history and self.context.history[-1] != self.prev_state:
            raise ValueError("prior history must end with prev_state.")
        for name, value in self.context.metadata:
            if name == "graph_time" and value != str(self.time_index):
                raise ValueError(
                    f"context graph_time {value!r} must match query time_index {self.time_index}."
                )

    def tokenize(
        self,
        factorization_mode: PriorFactorization = PriorFactorization.FACTORIZED,
    ) -> "TokenizedPriorQuery":
        return TokenizedPriorQuery.from_query(self, factorization_mode=factorization_mode)


@dataclass(frozen=True)
class TokenizedPriorQuery:
    """Stable model-facing payload for a neural prior wrapper."""

    prev_event: StructuralEventTokens
    next_event: StructuralEventTokens
    time_index: int
    history_tokens: StructuralTokenSequence = field(default_factory=StructuralTokenSequence)
    future_hint_tokens: StructuralTokenSequence = field(default_factory=StructuralTokenSequence)
    section_name: Optional[str] = None
    section_tokens: Optional[SectionTokens] = None
    metadata: MetadataPairs = ()
    factorization_mode: PriorFactorization = PriorFactorization.FACTORIZED
    target_streams: Tuple[str, ...] = STRUCTURAL_STREAM_NAMES
    bos_padding: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.prev_event, StructuralEventTokens):
            raise TypeError("prev_event must be a StructuralEventTokens.")
        if not isinstance(self.next_event, StructuralEventTokens):
            raise TypeError("next_event must be a StructuralEventTokens.")
        _require_int("time_index", self.time_index, minimum=0)
        if not isinstance(self.history_tokens, StructuralTokenSequence):
            raise TypeError("history_tokens must be a StructuralTokenSequence.")
        if not isinstance(self.future_hint_tokens, StructuralTokenSequence):
            raise TypeError("future_hint_tokens must be a StructuralTokenSequence.")
        if len(self.future_hint_tokens) > 1:
            raise ValueError("future_hint_tokens must contain at most one terminal event.")
        _require_int("bos_padding", self.bos_padding, minimum=0)
        object.__setattr__(
            self, "target_streams", _coerce_token_streams(self.target_streams, allow_empty=True),
        )
        if self.section_name is not None:
            _require_non_empty_str("section_name", self.section_name)
        if self.section_tokens is not None and not isinstance(self.section_tokens, SectionTokens):
            raise TypeError("section_tokens must be a SectionTokens or None.")
        metadata = _coerce_metadata("metadata", self.metadata)
        object.__setattr__(self, "metadata", metadata)
        if not isinstance(self.factorization_mode, PriorFactorization):
            raise TypeError("factorization_mode must be a PriorFactorization value.")

    @classmethod
    def from_query(
        cls,
        query: PriorQuery,
        factorization_mode: PriorFactorization = PriorFactorization.FACTORIZED,
        token_streams: Tuple[str, ...] = STRUCTURAL_STREAM_NAMES,
    ) -> "TokenizedPriorQuery":
        if not isinstance(factorization_mode, PriorFactorization):
            raise TypeError("factorization_mode must be a PriorFactorization value.")

        context = query.context or PriorContext()
        assert context.history_tokens is not None
        assert context.future_hint_tokens is not None
        section_tokens = (
            SectionTokens.from_section_view(context.section_view)
            if context.section_view is not None
            else None
        )
        return cls(
            prev_event=StructuralEventTokens.from_state(query.prev_state),
            next_event=StructuralEventTokens.from_state(query.next_state),
            time_index=query.time_index,
            history_tokens=context.history_tokens,
            future_hint_tokens=context.future_hint_tokens,
            section_name=context.section_name,
            section_tokens=section_tokens,
            metadata=context.metadata,
            factorization_mode=factorization_mode,
            target_streams=tuple(stream for stream in query.target_streams if stream in token_streams),
            bos_padding=context.bos_padding,
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "factorization_mode": self.factorization_mode.value,
            "target_streams": list(self.target_streams),
            "bos_padding": self.bos_padding,
            "prev_event": self.prev_event.to_dict(),
            "next_event": self.next_event.to_dict(),
            "time_index": self.time_index,
            "history_tokens": self.history_tokens.to_dict(),
            "future_hint_tokens": self.future_hint_tokens.to_dict(),
            "section_name": self.section_name,
            "section_tokens": self.section_tokens.to_dict() if self.section_tokens is not None else None,
            "metadata": list(self.metadata),
        }


@runtime_checkable
class Prior(Protocol):
    """Deterministic transition-prior contract consumed by the planner.

    ``t`` is the absolute graph time of the SOURCE layer of ``prev_state -> next_state``
    and ``context`` is built by ``build_prior_context``. Graph nodes are projected
    to plain events before scoring. A prior that opts into partial targets supplies
    ``supports_partial_targets = True`` and ``logp_query(PriorQuery)`` for scalar dispatch.
    """

    def logp_next(
        self,
        prev_state: BeatState,
        next_state: BeatState,
        t: int,
        context: Optional[PriorContext] = None,
    ) -> float:
        ...


@runtime_checkable
class BatchedPrior(Prior, Protocol):
    """Optional batch-scoring contract for priors."""

    def logp_next_batch(self, queries: Sequence[PriorQuery]) -> Tuple[float, ...]:
        ...


@runtime_checkable
class NeuralPriorModel(Protocol):
    """External neural-model contract used by the wrapper."""

    def score_transition(self, query: TokenizedPriorQuery) -> float:
        ...


@runtime_checkable
class BatchedNeuralPriorModel(NeuralPriorModel, Protocol):
    """Optional batched extension for external neural models."""

    def score_transition_batch(
        self,
        queries: Sequence[TokenizedPriorQuery],
    ) -> Tuple[float, ...]:
        ...


@dataclass(frozen=True)
class NeuralPriorManifest:
    """Serializable artifact manifest for an external neural prior bundle."""

    manifest_version: int = 2
    model_family: str = "external_neural_prior"
    model_version: str = "placeholder-v1"
    factorization_mode: PriorFactorization = PriorFactorization.FACTORIZED
    token_streams: Tuple[str, ...] = STRUCTURAL_STREAM_NAMES
    checkpoint_path: Optional[str] = None
    tokenizer_path: Optional[str] = None
    supports_batch_scoring: bool = True
    expected_edo: Optional[int] = None
    metadata: MetadataPairs = ()
    memory_order: Optional[int] = None
    genres: Tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require_int("manifest_version", self.manifest_version, minimum=1)
        _require_non_empty_str("model_family", self.model_family)
        _require_non_empty_str("model_version", self.model_version)
        if not isinstance(self.factorization_mode, PriorFactorization):
            raise TypeError("factorization_mode must be a PriorFactorization value.")
        object.__setattr__(self, "token_streams", _coerce_token_streams(self.token_streams))
        _require_optional_path_str("checkpoint_path", self.checkpoint_path)
        _require_optional_path_str("tokenizer_path", self.tokenizer_path)
        if not isinstance(self.supports_batch_scoring, bool):
            raise TypeError("supports_batch_scoring must be a bool.")
        if self.expected_edo is not None:
            _require_int("expected_edo", self.expected_edo, minimum=1)
        if self.memory_order is not None:
            _require_int("memory_order", self.memory_order, minimum=1)
        genres_tuple = tuple(self.genres)
        for idx, g in enumerate(genres_tuple):
            _require_non_empty_str(f"genres[{idx}]", g)
        if len(genres_tuple) != len(set(genres_tuple)):
            raise ValueError("genres must not contain duplicates.")
        object.__setattr__(self, "genres", genres_tuple)
        object.__setattr__(self, "metadata", _coerce_metadata("metadata", self.metadata))

    def to_dict(self) -> dict[str, object]:
        result: dict[str, object] = {
            "manifest_version": self.manifest_version,
            "model_family": self.model_family,
            "model_version": self.model_version,
            "factorization_mode": self.factorization_mode.value,
            "token_streams": list(self.token_streams),
            "checkpoint_path": self.checkpoint_path,
            "tokenizer_path": self.tokenizer_path,
            "supports_batch_scoring": self.supports_batch_scoring,
            "expected_edo": self.expected_edo,
            "memory_order": self.memory_order,
            "metadata": [list(item) for item in self.metadata],
        }
        if self.genres:
            result["genres"] = list(self.genres)
        return result

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> "NeuralPriorManifest":
        raw_genres = data.get("genres", ())
        if raw_genres is None:
            genres_val: Tuple[str, ...] = ()
        elif isinstance(raw_genres, (list, tuple)):
            if any(not isinstance(g, str) for g in raw_genres):
                raise ValueError("genres entries must be non-empty strings.")
            genres_val = tuple(raw_genres)
        else:
            raise ValueError("genres must be a list of strings.")
        return cls(
            manifest_version=int(cast(int, data.get("manifest_version", 1))),
            model_family=str(data.get("model_family", "external_neural_prior")),
            model_version=str(data.get("model_version", "placeholder-v1")),
            factorization_mode=PriorFactorization(
                data.get("factorization_mode", PriorFactorization.FACTORIZED.value)
            ),
            token_streams=tuple(cast(Sequence[str], data.get("token_streams", STRUCTURAL_STREAM_NAMES))),
            checkpoint_path=data.get("checkpoint_path"),  # type: ignore[arg-type]
            tokenizer_path=data.get("tokenizer_path"),  # type: ignore[arg-type]
            supports_batch_scoring=bool(data.get("supports_batch_scoring", True)),
            expected_edo=cast(Optional[int], data.get("expected_edo")),
            memory_order=cast(Optional[int], data.get("memory_order")),
            genres=genres_val,
            metadata=cast(MetadataPairs, tuple(tuple(item) for item in cast(Sequence[Tuple[str, str]], data.get("metadata", ())))),
        )


def build_neural_prior_manifest(config: NeuralPriorConfig) -> NeuralPriorManifest:
    """Build a manifest shell from runtime prior configuration."""
    if not isinstance(config, NeuralPriorConfig):
        raise TypeError("config must be a NeuralPriorConfig.")
    return NeuralPriorManifest(
        model_family=config.model_family,
        model_version=config.model_version,
        factorization_mode=config.factorization_mode,
        checkpoint_path=config.checkpoint_path,
        tokenizer_path=config.tokenizer_path,
        supports_batch_scoring=config.supports_batch_scoring,
        memory_order=config.memory_order,
    )


def save_neural_prior_manifest(manifest: NeuralPriorManifest, path: str) -> None:
    """Persist a neural-prior manifest as JSON."""
    if not isinstance(manifest, NeuralPriorManifest):
        raise TypeError("manifest must be a NeuralPriorManifest.")
    _require_non_empty_str("path", path)

    manifest_path = Path(path)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(manifest.to_dict(), indent=2, sort_keys=True),
        encoding="utf-8",
    )


def load_neural_prior_manifest(path: str) -> NeuralPriorManifest:
    """Load a neural-prior manifest from JSON."""
    _require_non_empty_str("path", path)
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("Manifest JSON must decode to an object.")
    return NeuralPriorManifest.from_dict(data)


@dataclass(frozen=True)
class NullPrior:
    """Algorithmic-only prior that contributes a constant neutral log-probability.

    Note: This prior contributes a static neutral log-probability and does not consume
    or use SectionTokens or section context to influence its output.
    """

    neutral_logp: float = 0.0

    def __post_init__(self) -> None:
        _require_real("neutral_logp", self.neutral_logp)

    def logp_next(
        self,
        prev_state: BeatState,
        next_state: BeatState,
        t: int,
        context: Optional[PriorContext] = None,
    ) -> float:
        del prev_state, next_state, t, context
        return float(self.neutral_logp)

    def logp_next_batch(self, queries: Sequence[PriorQuery]) -> Tuple[float, ...]:
        return tuple(self.neutral_logp for _ in tuple(queries))


@dataclass(frozen=True)
class NeuralPrior:
    """Wrapper around an external neural prior or a deterministic placeholder.

    Note: The built-in deterministic placeholder mode does not consume or use
    SectionTokens to alter scoring behavior, preserving baseline transitions. External
    models supplied via the `model` argument receive full TokenizedPriorQuery objects
    and may consume section_tokens if supported.
    """

    config: NeuralPriorConfig = field(default_factory=NeuralPriorConfig)
    manifest: Optional[NeuralPriorManifest] = None
    model: Optional[NeuralPriorModel] = field(default=None, repr=False, compare=False)
    expected_vocabularies: Optional[Vocabularies] = field(default=None, repr=False)
    artifact_provenance: Mapping[str, object] = field(default_factory=dict, repr=False, compare=False)

    def __post_init__(self) -> None:
        if not isinstance(self.config, NeuralPriorConfig):
            raise TypeError("config must be a NeuralPriorConfig.")

        manifest = build_neural_prior_manifest(self.config) if self.manifest is None else self.manifest
        if not isinstance(manifest, NeuralPriorManifest):
            raise TypeError("manifest must be a NeuralPriorManifest.")
        if manifest.factorization_mode is not self.config.factorization_mode:
            raise ValueError("config and manifest factorization_mode must match.")
        if (
            self.config.memory_order is not None
            and manifest.memory_order is not None
            and self.config.memory_order != manifest.memory_order
        ):
            raise ValueError("config and manifest memory_order must match.")
        object.__setattr__(self, "manifest", manifest)

        if self.model is not None and not isinstance(self.model, NeuralPriorModel):
            raise TypeError("model must satisfy the NeuralPriorModel protocol.")

    @property
    def supports_partial_targets(self) -> bool:
        assert self.manifest is not None
        return (
            self.manifest.factorization_mode is PriorFactorization.FACTORIZED
            and (self.model is None or getattr(self.model, "supports_partial_targets", False) is True)
        )

    def _score_placeholder(self, query: TokenizedPriorQuery) -> float:
        """Deterministic placeholder scoring based on factorized token agreements.

        Note: Section tokens (query.section_tokens) are explicitly ignored by this
        placeholder to preserve existing graph weights and baseline transitions.
        """
        assert self.manifest is not None
        score = float(self.config.default_logp)
        if self.config.placeholder_mode is PlaceholderPriorMode.NEUTRAL:
            return score

        active_streams = query.target_streams
        prev_event = query.prev_event
        next_event = query.next_event

        if "meter" in active_streams:
            score += 0.04 if prev_event.meter_id == next_event.meter_id else -0.04
        if "beat_position" in active_streams:
            score += 0.002 * float(next_event.beat_position % 4)
        if "boundary" in active_streams:
            score += 0.015 * float(next_event.boundary_level)
        if "key" in active_streams:
            score += 0.06 if prev_event.key_id == next_event.key_id else -0.03
        if "chord" in active_streams:
            score += 0.08 if prev_event.chord_id == next_event.chord_id else -0.02
        if "role" in active_streams:
            score += 0.03 if prev_event.role_id == next_event.role_id else 0.01
        if "head" in active_streams:
            score += 0.02 if next_event.head_id != 0 else -0.01
        if "groove" in active_streams:
            score += 0.02 if prev_event.groove_id == next_event.groove_id else -0.01

        if len(query.history_tokens) > 0:
            history_tail = query.history_tokens.event_at(len(query.history_tokens) - 1)
            if "chord" in active_streams and history_tail.chord_id == next_event.chord_id:
                score += 0.015
            if "key" in active_streams and history_tail.key_id == next_event.key_id:
                score += 0.01

        if query.section_name is not None:
            score += (sum(ord(char) for char in query.section_name) % 5) * 0.001

        if query.factorization_mode is PriorFactorization.MIXED:
            score += 0.005
        elif query.factorization_mode is PriorFactorization.WHOLE_STATE:
            score -= 0.005

        return float(score)

    def _tokenize(self, query: PriorQuery) -> TokenizedPriorQuery:
        assert self.manifest is not None
        if query.target_streams != STRUCTURAL_STREAM_NAMES and not self.supports_partial_targets:
            raise ValueError("prior model does not support partial targets.")
        return TokenizedPriorQuery.from_query(
            query, self.manifest.factorization_mode, self.manifest.token_streams,
        )

    def _score_streams(self, query: TokenizedPriorQuery, allow_fallback: bool) -> tuple[float, int]:
        """Score tagged streams only for models explicitly configured for that protocol."""
        assert self.model is not None and self.manifest is not None
        model = self.model
        failures = 0

        def evaluate(item: TokenizedPriorQuery, stream: str | None = None) -> float:
            nonlocal failures
            try:
                value = float(model.score_transition(item))
                if not isfinite(value):
                    raise ValueError("Non-finite model score")
                return value
            except Exception:
                if not allow_fallback:
                    raise
                failures += 1
                if stream is None:
                    return self._score_placeholder(item)
                assert self.manifest is not None
                single = replace(self, manifest=replace(self.manifest, token_streams=(stream,)), model=None)
                return single._score_placeholder(item)

        if query.factorization_mode is PriorFactorization.WHOLE_STATE:
            return evaluate(query), failures
        mixed = query.factorization_mode is PriorFactorization.MIXED
        base = evaluate(replace(query, factorization_mode=PriorFactorization.WHOLE_STATE)) if mixed else 0.0
        metadata = tuple(pair for pair in query.metadata if pair[0] != "stream")
        delta = sum(evaluate(replace(
            query, metadata=(("stream", stream),) + metadata,
            factorization_mode=PriorFactorization.FACTORIZED,
        ), stream) for stream in self.manifest.token_streams)
        return base + (0.25 if mixed else 1.0) * delta, failures

    def _score_tokenized_query(self, query: TokenizedPriorQuery) -> float:
        if self.model is not None:
            return float(self.model.score_transition(query))
        return self._score_placeholder(query)

    def logp_query(self, query: PriorQuery) -> float:
        return _checked_scores((self._score_tokenized_query(self._tokenize(query)),), 1)[0]

    def logp_next(
        self,
        prev_state: BeatState,
        next_state: BeatState,
        t: int,
        context: Optional[PriorContext] = None,
    ) -> float:
        return self.logp_query(PriorQuery(prev_state, next_state, t, context))

    def logp_next_batch(self, queries: Sequence[PriorQuery]) -> Tuple[float, ...]:
        assert self.manifest is not None
        items = tuple(queries)
        if any(not isinstance(query, PriorQuery) for query in items):
            raise TypeError("queries must contain only PriorQuery instances.")

        if self._uses_batch_model():
            scores: list[float] = []
            size = self.config.batch_size
            model = cast(BatchedNeuralPriorModel, self.model)
            for start in range(0, len(items), size):
                chunk = tuple(self._tokenize(query) for query in items[start:start + size])
                scores.extend(_checked_scores(model.score_transition_batch(chunk), len(chunk)))
            return tuple(scores)
        return tuple(self.logp_query(query) for query in items)

    def _uses_batch_model(self) -> bool:
        assert self.manifest is not None
        return (self.config.supports_batch_scoring and self.manifest.supports_batch_scoring
                and isinstance(self.model, BatchedNeuralPriorModel))


def supports_prior_target(prior: Prior, stream: str) -> bool:
    """Check whether a prior can score one proposed target stream."""
    if isinstance(prior, NeuralPriorSession):
        return prior.supports_target(stream)
    if not getattr(prior, "supports_partial_targets", False):
        return False
    if isinstance(prior, NeuralPrior):
        assert prior.manifest is not None
        return stream in prior.manifest.token_streams
    return True


def _checked_scores(scores: Sequence[float], expected: int) -> Tuple[float, ...]:
    values = tuple(float(score) for score in scores)
    if len(values) != expected:
        raise ValueError("prior scoring must return one score per query.")
    if any(not isfinite(score) for score in values):
        raise ValueError("prior scoring must return finite scores.")
    return values

@dataclass(frozen=True)
class NeuralPriorScoringStats:
    total_queries: int
    model_calls: int  # queries routed to a model, including batched queries
    placeholder_calls: int
    batch_count: int
    fallback_count: int
    factorization_mode: PriorFactorization


class NeuralPriorSession:
    """One scoring pass. Propagate model failures unless fallback is explicitly enabled."""

    def __init__(self, prior: NeuralPrior, *, allow_fallback: bool = False,
                 per_stream: bool = False) -> None:
        self._per_stream = per_stream
        if not isinstance(prior, NeuralPrior):
            raise TypeError("Expected a NeuralPrior")
        self._prior = prior
        self._fallback = NeuralPrior(prior.config, prior.manifest) if allow_fallback else None
        self._total = self._batches = self._fallbacks = 0
        self._closed = False

    @property
    def supports_partial_targets(self) -> bool:
        return self._prior.supports_partial_targets

    def supports_target(self, stream: str) -> bool:
        return supports_prior_target(self._prior, stream)
    def _score(self, queries: Sequence[PriorQuery], batch: bool) -> Tuple[float, ...]:
        if self._closed:
            raise RuntimeError("Session already finalized.")
        if any(not isinstance(q, PriorQuery) for q in queries):
            raise TypeError("Expected PriorQuery instances")
        if self._per_stream and self._prior.model is not None:
            values_by_query = []
            for query in queries:
                self._total += 1
                value, failed = self._prior._score_streams(
                    query.tokenize(self._prior.config.factorization_mode), self._fallback is not None,
                )
                self._fallbacks += int(failed > 0)
                values_by_query.append(value)
            return tuple(values_by_query)
        use_batch = batch and self._prior._uses_batch_model()
        size = self._prior.config.batch_size if use_batch else 1
        out: list[float] = []
        for i in range(0, len(queries), size):
            chunk = queries[i:i + size]
            self._total += len(chunk)
            self._batches += int(use_batch)
            try:
                if use_batch:
                    values = self._prior.logp_next_batch(chunk)
                else:
                    values = (self._prior.logp_query(chunk[0]),)
                if not all(isfinite(v) for v in values):
                    raise ValueError("Non-finite model score")
            except Exception:
                if self._fallback is None or self._prior.model is None:
                    raise
                values = self._fallback.logp_next_batch(chunk)
                self._fallbacks += len(chunk)
            out.extend(values)
        return tuple(out)

    def logp_query(self, query: PriorQuery) -> float:
        return self._score((query,), False)[0]

    def logp_next(self, prev_state: BeatState, next_state: BeatState, t: int,
                  context: Optional[PriorContext] = None) -> float:
        return self._score((PriorQuery(prev_state, next_state, t, context),), False)[0]

    def logp_next_batch(self, queries: Sequence[PriorQuery]) -> Tuple[float, ...]:
        return self._score(queries, True)

    score = logp_next
    score_batch = logp_next_batch

    def finalize(self) -> NeuralPriorScoringStats:
        self._closed = True
        modeled = self._total if self._prior.model is not None else 0
        return NeuralPriorScoringStats(
            self._total, modeled, self._total - modeled + self._fallbacks,
            self._batches, self._fallbacks, self._prior.config.factorization_mode,
        )


def load_neural_prior(
    config: NeuralPriorConfig,
    *,
    model: Optional[NeuralPriorModel] = None,
    manifest_override: Optional[NeuralPriorManifest] = None,
) -> NeuralPrior:
    """Factory: build a ready-to-use ``NeuralPrior`` from config + optional model."""
    if not isinstance(config, NeuralPriorConfig):
        raise TypeError("config must be a NeuralPriorConfig.")
    if model is not None and not isinstance(model, NeuralPriorModel):
        raise TypeError("model must satisfy the NeuralPriorModel protocol or be None.")
    if manifest_override is not None and not isinstance(manifest_override, NeuralPriorManifest):
        raise TypeError("manifest_override must be a NeuralPriorManifest or None.")

    if manifest_override is not None:
        manifest = manifest_override
    elif config.manifest_path is not None:
        manifest = load_neural_prior_manifest(config.manifest_path)
        # Validate alignment
        if manifest.factorization_mode is not config.factorization_mode:
            raise ValueError(
                f"Loaded manifest factorization_mode={manifest.factorization_mode.value!r} "
                f"does not match config factorization_mode={config.factorization_mode.value!r}."
            )
    else:
        manifest = build_neural_prior_manifest(config)

    return NeuralPrior(config=config, manifest=manifest, model=model)


def open_neural_prior_session(
    prior: NeuralPrior, *, allow_fallback: bool = False, per_stream: bool = False,
) -> NeuralPriorSession:
    return NeuralPriorSession(prior, allow_fallback=allow_fallback, per_stream=per_stream)


def prior_logps(prior: Prior, queries: Sequence[PriorQuery]) -> Tuple[float, ...]:
    """Return finite scores in input order, using scalar calls when needed."""
    items = tuple(queries)
    if not items:
        return ()
    if isinstance(prior, BatchedPrior):
        return _checked_scores(prior.logp_next_batch(items), len(items))
    return _checked_scores(tuple(_scalar_prior_score(prior, query) for query in items), len(items))


def _scalar_prior_score(prior: Prior, query: PriorQuery) -> float:
    if query.target_streams == STRUCTURAL_STREAM_NAMES:
        return prior.logp_next(query.prev_state, query.next_state, query.time_index, query.context)
    score_query = getattr(prior, "logp_query", None)
    if not callable(score_query):
        raise ValueError("a scalar prior needs logp_query to score partial targets.")
    return float(score_query(query))


@dataclass(frozen=True)
class TransitionScoreBreakdown:
    """All components used to produce one production transition weight."""

    raw_feature_contributions: Mapping[str, float]
    weighted_feature_contributions: Mapping[str, float]
    data_logp: float
    data_contribution: float
    gttm_score: float
    gttm_energy: float
    gttm_contribution: float
    final_log_weight: float
    target_tension: Optional[float] = None
    realized_tension: Optional[float] = None
    tension_deviation: float = 0.0
    target_tension_energy: float = 0.0
    target_tension_contribution: float = 0.0
    section_style_components: Mapping[str, float] = field(default_factory=dict)
    section_style_energy: float = 0.0
    section_style_contribution: float = 0.0
    prev_state: Optional[BeatState] = None
    next_state: Optional[BeatState] = None

    def check_decomposition(self, tol: float = 1e-9) -> None:
        """Check that final_log_weight equals data + gttm - tension_contribution - style_contribution within tol."""
        expected = (
            self.data_contribution
            + self.gttm_contribution
            - self.target_tension_contribution
            - self.section_style_contribution
        )
        diff = abs(self.final_log_weight - expected)
        if diff > tol:
            raise ValueError(
                f"TransitionScoreBreakdown decomposition violated: "
                f"final_log_weight={self.final_log_weight} != "
                f"data ({self.data_contribution}) + gttm ({self.gttm_contribution}) - "
                f"target_tension ({self.target_tension_contribution}) - "
                f"section_style ({self.section_style_contribution}). "
                f"Expected {expected}, discrepancy {diff} > tol {tol}."
            )


def score_transition_breakdown(
    query: PriorQuery,
    window: Optional[TransitionWindow],
    weights: PriorWeights,
    vocabularies: Vocabularies,
    edo: int,
    data_logp: float,
    *,
    meters=None,
    tonal_metric: TonalMetric | None = None,
) -> TransitionScoreBreakdown:
    """Compute base data and GTTM terms for one transition query and window."""
    raw = transition_feature_vector(
        query.prev_state,
        query.next_state,
        query.time_index,
        window=window,
        meters=meters,
        vocabularies=vocabularies,
        edo=edo,
        tonal_metric=tonal_metric,
    )
    weighted = weight_feature_vector(raw, weights)
    gttm_score = float(sum(weighted.values()))
    gttm_energy = -gttm_score
    data_contribution = float(weights.lambda_data * data_logp)
    gttm_contribution = float(-weights.lambda_gttm * gttm_energy)
    final_log_weight = float(data_contribution + gttm_contribution)
    return TransitionScoreBreakdown(
        raw_feature_contributions=dict(raw),
        weighted_feature_contributions=dict(weighted),
        data_logp=float(data_logp),
        data_contribution=data_contribution,
        gttm_score=gttm_score,
        gttm_energy=gttm_energy,
        gttm_contribution=gttm_contribution,
        final_log_weight=final_log_weight,
        prev_state=query.prev_state,
        next_state=query.next_state,
    )


# Backward-compatible alias
_transition_score_breakdown_from_data_logp = score_transition_breakdown


def _section_terms(
    prev: BeatState,
    next_st: BeatState,
    section_view: EdgeSectionView,
    weights: PriorWeights,
    vocabularies: Vocabularies,
    edo: int,
) -> Tuple[float, float, float, float]:
    """Return target tension, realized tension, tension energy and style energy."""
    from aimusic.scoring.tension import (
        beat_tension,
        section_style_energy,
        transition_target_tension_energy,
    )

    target_tension = section_view.target_tension
    realized_tension = beat_tension(prev, next_st, vocabularies, edo)
    target_tension_energy = transition_target_tension_energy(
        realized_tension, target_tension, weights.sigma_tension
    )
    is_multi_meter = getattr(section_view, "multi_meter", False)
    if not is_multi_meter and section_view.section.allowed_meters:
        is_multi_meter = len(section_view.section.allowed_meters) > 1
    style_energy = float(
        section_style_energy(
            prev,
            next_st,
            section_view,
            vocabularies,
            edo,
            style_weights=weights.style_weights,
            multi_meter=is_multi_meter,
            multi_meter_alignment_factor=weights.multi_meter_alignment_factor,
        )
    )
    return target_tension, realized_tension, target_tension_energy, style_energy


def with_section_terms(
    breakdown: TransitionScoreBreakdown,
    section_view: Optional[EdgeSectionView],
    weights: PriorWeights,
    vocabularies: Vocabularies,
    edo: int,
    *,
    prev_state: Optional[BeatState] = None,
    next_state: Optional[BeatState] = None,
) -> TransitionScoreBreakdown:
    """Add target tension and section style terms for the arrival state once per edge."""
    prev = prev_state if prev_state is not None else breakdown.prev_state
    next_st = next_state if next_state is not None else breakdown.next_state

    if section_view is None or next_st is None:
        return breakdown

    from aimusic.scoring.tension import section_style_breakdown

    terms = _section_terms(prev, next_st, section_view, weights, vocabularies, edo)
    target_tension, realized_tension, target_tension_energy, style_energy = terms
    tension_deviation = realized_tension - target_tension
    target_tension_contribution = float(weights.lambda_target_tension * target_tension_energy)

    style_breakdown = section_style_breakdown(
        prev,
        next_st,
        section_view,
        vocabularies,
        edo,
        style_weights=weights.style_weights,
    )
    style_components = dict(style_breakdown)
    section_style_contribution = float(weights.lambda_section_style * style_energy)

    final_log_weight = float(
        breakdown.data_contribution
        + breakdown.gttm_contribution
        - target_tension_contribution
        - section_style_contribution
    )

    return TransitionScoreBreakdown(
        raw_feature_contributions=breakdown.raw_feature_contributions,
        weighted_feature_contributions=breakdown.weighted_feature_contributions,
        data_logp=breakdown.data_logp,
        data_contribution=breakdown.data_contribution,
        gttm_score=breakdown.gttm_score,
        gttm_energy=breakdown.gttm_energy,
        gttm_contribution=breakdown.gttm_contribution,
        final_log_weight=final_log_weight,
        target_tension=target_tension,
        realized_tension=realized_tension,
        tension_deviation=tension_deviation,
        target_tension_energy=target_tension_energy,
        target_tension_contribution=target_tension_contribution,
        section_style_components=style_components,
        section_style_energy=style_energy,
        section_style_contribution=section_style_contribution,
        prev_state=prev,
        next_state=next_st,
    )


def calculate_transition_score_breakdown(
    prev_state: BeatState,
    next_state: BeatState,
    t: int,
    *,
    prior: Prior,
    context: Optional[PriorContext] = None,
    window: Optional[TransitionWindow] = None,
    weights: Optional[PriorWeights] = None,
    meters=None,
    vocabularies=None,
    edo: Optional[int] = None,
    tonal_metric: TonalMetric | None = None,
) -> TransitionScoreBreakdown:
    """Scalar transition scoring with raw and weighted feature diagnostics."""
    resolved_weights = PriorWeights() if weights is None else weights
    from aimusic.core.vocab import DEFAULT_VOCABULARIES
    resolved_vocabs = DEFAULT_VOCABULARIES if vocabularies is None else vocabularies
    resolved_edo = len(resolved_vocabs.keys) if edo is None else edo

    query = PriorQuery(prev_state, next_state, t, context)
    data_logp = _checked_scores((_scalar_prior_score(prior, query),), 1)[0]
    base = score_transition_breakdown(
        query,
        window,
        resolved_weights,
        resolved_vocabs,
        resolved_edo,
        data_logp,
        meters=meters,
        tonal_metric=tonal_metric,
    )
    sec_view = context.section_view if context is not None else None
    return with_section_terms(
        base,
        sec_view,
        resolved_weights,
        resolved_vocabs,
        resolved_edo,
    )


def calculate_transition_score_breakdowns(
    queries: Sequence[PriorQuery],
    *,
    prior: Prior,
    windows: Optional[Sequence[Optional[TransitionWindow]]] = None,
    weights: Optional[PriorWeights] = None,
    meters=None,
    vocabularies=None,
    edo: Optional[int] = None,
    include_section_terms: bool = True,
    tonal_metric: TonalMetric | None = None,
) -> Tuple[TransitionScoreBreakdown, ...]:
    """Batch transition scoring with windows aligned one-to-one with queries."""
    query_items = tuple(queries)
    resolved_weights = PriorWeights() if weights is None else weights
    from aimusic.core.vocab import DEFAULT_VOCABULARIES
    resolved_vocabs = DEFAULT_VOCABULARIES if vocabularies is None else vocabularies
    resolved_edo = len(resolved_vocabs.keys) if edo is None else edo

    if windows is None:
        window_items: tuple[TransitionWindow | None, ...] = (None,) * len(query_items)
    else:
        window_items = tuple(windows)
        if len(window_items) != len(query_items):
            raise ValueError("windows must align 1:1 with queries.")

    # A repeated query can have a different GTTM window but the same data score.
    unique_queries = tuple(dict.fromkeys(query_items))
    data_scores = dict(zip(unique_queries, prior_logps(prior, unique_queries)))
    results: list[TransitionScoreBreakdown] = []
    for query, window in zip(query_items, window_items):
        base = score_transition_breakdown(
            query,
            window,
            resolved_weights,
            resolved_vocabs,
            resolved_edo,
            data_scores[query],
            meters=meters,
            tonal_metric=tonal_metric,
        )
        if include_section_terms:
            sec_view = query.context.section_view if query.context is not None else None
            results.append(
                with_section_terms(
                    base,
                    sec_view,
                    resolved_weights,
                    resolved_vocabs,
                    resolved_edo,
                )
            )
        else:
            results.append(base)
    return tuple(results)


def calculate_transition_log_weight(
    prev_state: BeatState,
    next_state: BeatState,
    t: int,
    *,
    prior: Prior,
    context: Optional[PriorContext] = None,
    window: Optional[TransitionWindow] = None,
    weights: Optional[PriorWeights] = None,
    meters=None,
    vocabularies=None,
    edo: Optional[int] = None,
    target_tension: Optional[float] = None,
    section: Optional[object] = None,
    section_view: Optional[EdgeSectionView] = None,
    tonal_metric: TonalMetric | None = None,
) -> float:
    """Combine prior data likelihood, GTTM energy, target tension deviation, and section style energy into one edge weight."""
    effective_context = context
    effective_view = section_view
    if effective_view is None and context is not None:
        effective_view = context.section_view

    if effective_view is None and (target_tension is not None or section is not None):
        from aimusic.planning.sections import EdgeSectionView, PlanningSection

        sec_obj = section if isinstance(section, PlanningSection) else (
            context.section if context is not None and isinstance(context.section, PlanningSection) else None
        )
        if sec_obj is not None:
            tau = target_tension if target_tension is not None else (
                context.target_tension if context is not None and context.target_tension is not None else 0.5
            )
            effective_view = EdgeSectionView(
                section=sec_obj,
                section_index=0,
                offset_in_section=max(0, t + 1 - sec_obj.start_time),
                is_section_start=(t + 1 == sec_obj.start_time),
                target_tension=tau,
                arrival_time=t + 1,
            )
            effective_context = (
                replace(context, section_view=effective_view)
                if context is not None
                else PriorContext(history=(prev_state,), section_view=effective_view)
            )

    breakdown = calculate_transition_score_breakdown(
        prev_state,
        next_state,
        t,
        prior=prior,
        context=effective_context,
        window=window,
        weights=weights,
        meters=meters,
        vocabularies=vocabularies,
        edo=edo,
        tonal_metric=tonal_metric,
    )
    return breakdown.final_log_weight


def calculate_transition_log_weights(
    queries: Sequence[PriorQuery],
    *,
    prior: Prior,
    windows: Optional[Sequence[Optional[TransitionWindow]]] = None,
    weights: Optional[PriorWeights] = None,
    meters=None,
    vocabularies=None,
    edo: Optional[int] = None,
    target_tensions: Optional[Sequence[Optional[float]]] = None,
    sections: Optional[Sequence[Optional[object]]] = None,
    tonal_metric: TonalMetric | None = None,
    gttm_cache: Optional[dict] = None,
) -> Tuple[float, ...]:
    """Batch version of transition log-weight scoring with target tension and section style support."""
    effective_queries = list(queries)
    if target_tensions is not None or sections is not None:
        from aimusic.planning.sections import EdgeSectionView, PlanningSection

        for idx, q in enumerate(queries):
            cur_view = q.context.section_view if q.context is not None else None
            if cur_view is None:
                sec_obj = (
                    sections[idx] if sections is not None and idx < len(sections) and isinstance(sections[idx], PlanningSection)
                    else (q.context.section if q.context is not None and isinstance(q.context.section, PlanningSection) else None)
                )
                if sec_obj is not None:
                    tau = (
                        target_tensions[idx] if target_tensions is not None and idx < len(target_tensions) and target_tensions[idx] is not None
                        else (q.context.target_tension if q.context is not None and q.context.target_tension is not None else 0.5)
                    )
                    new_view = EdgeSectionView(
                        section=sec_obj,
                        section_index=0,
                        offset_in_section=max(0, q.time_index + 1 - sec_obj.start_time),
                        is_section_start=(q.time_index + 1 == sec_obj.start_time),
                        target_tension=tau,
                        arrival_time=q.time_index + 1,
                    )
                    new_ctx = (
                        replace(q.context, section_view=new_view)
                        if q.context is not None
                        else PriorContext(history=(q.prev_state,), section_view=new_view)
                    )
                    effective_queries[idx] = PriorQuery(
                        q.prev_state, q.next_state, q.time_index, new_ctx, target_streams=q.target_streams,
                    )

    if gttm_cache is None:
        breakdowns = calculate_transition_score_breakdowns(
            effective_queries,
            prior=prior,
            windows=windows,
            weights=weights,
            meters=meters,
            vocabularies=vocabularies,
            edo=edo,
            tonal_metric=tonal_metric,
        )
        return tuple(b.final_log_weight for b in breakdowns)

    # Weight-only path: same arithmetic, without building per-edge diagnostics.
    resolved_weights = PriorWeights() if weights is None else weights
    from aimusic.core.vocab import DEFAULT_VOCABULARIES
    resolved_vocabs = DEFAULT_VOCABULARIES if vocabularies is None else vocabularies
    resolved_edo = len(resolved_vocabs.keys) if edo is None else edo
    data_scores = prior_logps(prior, tuple(effective_queries))
    if len(data_scores) != len(effective_queries):
        raise ValueError("prior scoring must return one score per query.")
    if windows is not None and len(windows) != len(effective_queries):
        raise ValueError("windows must align 1:1 with queries.")

    results: list[float] = []
    for idx, query in enumerate(effective_queries):
        window = None if windows is None else windows[idx]
        prev, nxt = query.prev_state, query.next_state
        # Only phrase_periodicity reads the clock: at a downbeat with no explicit bar.
        clock = (
            query.time_index
            if nxt.beat_in_bar == 0 and (window is None or window.bar_index is None)
            else None
        )
        cache_key = (prev, nxt, window, clock)
        gttm_score = gttm_cache.get(cache_key)
        if gttm_score is None:
            raw = transition_feature_vector(
                prev, nxt, query.time_index, window=window, meters=meters,
                vocabularies=resolved_vocabs, edo=resolved_edo, tonal_metric=tonal_metric,
            )
            gttm_score = float(sum(weight_feature_vector(raw, resolved_weights).values()))
            gttm_cache[cache_key] = gttm_score
        data_contribution = float(resolved_weights.lambda_data * float(data_scores[idx]))
        gttm_contribution = float(-resolved_weights.lambda_gttm * -gttm_score)
        total = float(data_contribution + gttm_contribution)
        view = query.context.section_view if query.context is not None else None
        if view is not None:
            _, _, tension_energy, style_energy = _section_terms(
                prev, nxt, view, resolved_weights, resolved_vocabs, resolved_edo
            )
            total = float(
                data_contribution
                + gttm_contribution
                - float(resolved_weights.lambda_target_tension * tension_energy)
                - float(resolved_weights.lambda_section_style * style_energy)
            )
        results.append(total)
    return tuple(results)


calculate_log_weight = calculate_transition_log_weight


def require_supported_memory_model(prior: Prior, memory_order: int = 1) -> None:
    """Reject a prior declaring a longer required history than the graph supplies."""
    _require_int("memory_order", memory_order, minimum=1)
    required = getattr(prior, "required_history_order", 1)
    exact = getattr(getattr(prior, "config", None), "memory_order", None)
    if isinstance(prior, NeuralPrior):
        assert prior.manifest is not None
        if exact is None:
            exact = prior.manifest.memory_order
        required = getattr(prior.model, "required_history_order", required)
    _require_int("required_history_order", required, minimum=1)
    if exact is not None and exact != memory_order:
        raise ValueError(f"Neural prior requires exact memory_order={exact}, got {memory_order}")
    if required > memory_order:
        raise ValueError(
            f"Prior requires {required} history states but graph memory_order={memory_order}"
        )


def validate_prior_compatibility(
    prior: Prior, memory_order: int, edo: int, vocabularies: Vocabularies,
) -> None:
    """Check declared model requirements before candidate generation."""
    require_supported_memory_model(prior, memory_order)
    if not isinstance(prior, NeuralPrior):
        return
    assert prior.manifest is not None
    expected_edo = prior.manifest.expected_edo
    if expected_edo is not None and expected_edo != edo:
        raise ValueError(f"Prior expects {expected_edo}-EDO, got {edo}-EDO.")
    if prior.expected_vocabularies is None:
        return
    for stream, name in zip(STRUCTURAL_STREAM_NAMES, _VOCABULARY_FIELDS):
        if stream not in prior.manifest.token_streams:
            continue
        model_tokens = getattr(prior.expected_vocabularies, name).id_map
        for token in getattr(vocabularies, name):
            if model_tokens.get(token.id) != token:
                raise ValueError(
                    f"Prior vocabulary mismatch for {stream} token {token.id} ({token.label!r})."
                )
