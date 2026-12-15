from __future__ import annotations

import json
from dataclasses import dataclass, field
from math import isfinite
from pathlib import Path
from typing import Mapping, Optional, Protocol, Sequence, Tuple, cast, runtime_checkable

from aimusic.core.config import (
    NeuralPriorConfig,
    PlaceholderPriorMode,
    PriorFactorization,
    PriorWeights,
)
from aimusic.core.core_types import AugmentedBeatState, BeatState, musical_state
from aimusic.core.vocab import Vocabularies
from aimusic.core.protocols import TonalMetric
from aimusic.scoring.gttm_features import (
    TransitionWindow,
    transition_feature_vector,
    weighted_feature_breakdown,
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
        if stream not in STRUCTURAL_STREAM_NAMES:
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


@dataclass(frozen=True)
class PriorContext:
    """Optional transition-scoring context for external priors."""

    history: Tuple[BeatState, ...] = ()
    future_hints: Tuple[BeatState, ...] = ()
    section_name: Optional[str] = None
    metadata: MetadataPairs = ()
    history_tokens: Optional[StructuralTokenSequence] = None
    memory_order: Optional[int] = None
    bos_padding: int = 0
    future_hint_tokens: Optional[StructuralTokenSequence] = None

    def history_window(self) -> Tuple[Optional[BeatState], ...]:
        """The inclusive k-token history, with None denoting a BOS token."""
        return (None,) * self.bos_padding + self.history

    def __post_init__(self) -> None:
        _require_int("bos_padding", self.bos_padding, minimum=0)
        history = _coerce_state_tuple("history", self.history)
        if any(isinstance(state, AugmentedBeatState) for state in history):
            raise ValueError("prior history must contain plain BeatState values.")
        order = self.memory_order if self.memory_order is not None else max(1, len(history) + self.bos_padding)
        _require_int("memory_order", order, minimum=1)
        object.__setattr__(self, "memory_order", order)
        if (history or self.bos_padding) and len(history) + self.bos_padding != order:
            raise ValueError("history plus BOS padding must equal memory_order")
        future_hints = _coerce_state_tuple("future_hints", self.future_hints)
        if len(future_hints) > 1 or any(isinstance(hint, AugmentedBeatState) for hint in future_hints):
            raise ValueError("future_hints must contain at most one plain terminal BeatState.")
        object.__setattr__(self, "history", history)
        object.__setattr__(self, "future_hints", future_hints)

        if self.section_name is not None:
            _require_non_empty_str("section_name", self.section_name)

        metadata = _coerce_metadata("metadata", self.metadata)
        object.__setattr__(self, "metadata", metadata)

        history_tokens = StructuralTokenSequence.from_states(history)
        future_hint_tokens = StructuralTokenSequence.from_states(future_hints)
        if self.history_tokens is not None and self.history_tokens != history_tokens:
            raise ValueError("history_tokens must match history.")
        if self.future_hint_tokens is not None and self.future_hint_tokens != future_hint_tokens:
            raise ValueError("future_hint_tokens must match the terminal hint.")

        object.__setattr__(self, "history_tokens", history_tokens)
        object.__setattr__(self, "future_hint_tokens", future_hint_tokens)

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
        return cls(
            prev_event=StructuralEventTokens.from_state(query.prev_state),
            next_event=StructuralEventTokens.from_state(query.next_state),
            time_index=query.time_index,
            history_tokens=context.history_tokens,
            future_hint_tokens=context.future_hint_tokens,
            section_name=context.section_name,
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

    manifest_version: int = 1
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
        object.__setattr__(self, "metadata", _coerce_metadata("metadata", self.metadata))

    def to_dict(self) -> dict[str, object]:
        return {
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

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> "NeuralPriorManifest":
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
    """Algorithmic-only prior that contributes a constant neutral log-probability."""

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
    """Wrapper around an external neural prior or a deterministic placeholder."""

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

        if (
            self.config.supports_batch_scoring
            and self.manifest.supports_batch_scoring
            and isinstance(self.model, BatchedNeuralPriorModel)
        ):
            scores: list[float] = []
            size = self.config.batch_size
            for start in range(0, len(items), size):
                chunk = tuple(self._tokenize(query) for query in items[start:start + size])
                scores.extend(_checked_scores(self.model.score_transition_batch(chunk), len(chunk)))
            return tuple(scores)
        return tuple(self.logp_query(query) for query in items)


def supports_prior_target(prior: Prior, stream: str) -> bool:
    """Check whether a prior can score one proposed target stream."""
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


def _transition_score_breakdown_from_data_logp(
    query: PriorQuery,
    data_logp: float,
    *,
    window: Optional[TransitionWindow],
    weights: PriorWeights,
    meters=None,
    vocabularies=None,
    edo: Optional[int] = None,
    tonal_metric: TonalMetric | None = None,
) -> TransitionScoreBreakdown:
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
    weighted = weighted_feature_breakdown(
        query.prev_state,
        query.next_state,
        query.time_index,
        window=window,
        meters=meters,
        vocabularies=vocabularies,
        edo=edo,
        weights=weights,
        tonal_metric=tonal_metric,
    )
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
    query = PriorQuery(prev_state, next_state, t, context)
    data_logp = _checked_scores((_scalar_prior_score(prior, query),), 1)[0]
    return _transition_score_breakdown_from_data_logp(
        query,
        data_logp,
        window=window,
        weights=resolved_weights,
        meters=meters,
        vocabularies=vocabularies,
        edo=edo,
        tonal_metric=tonal_metric,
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
    tonal_metric: TonalMetric | None = None,
) -> Tuple[TransitionScoreBreakdown, ...]:
    """Batch transition scoring with windows aligned one-to-one with queries."""
    query_items = tuple(queries)
    resolved_weights = PriorWeights() if weights is None else weights
    if windows is None:
        window_items: tuple[TransitionWindow | None, ...] = (None,) * len(query_items)
    else:
        window_items = tuple(windows)
        if len(window_items) != len(query_items):
            raise ValueError("windows must align 1:1 with queries.")

    # A repeated query can have a different GTTM window but the same data score.
    unique_queries = tuple(dict.fromkeys(query_items))
    data_scores = dict(zip(unique_queries, prior_logps(prior, unique_queries)))
    return tuple(
        _transition_score_breakdown_from_data_logp(
            query,
            data_scores[query],
            window=window,
            weights=resolved_weights,
            meters=meters,
            vocabularies=vocabularies,
            edo=edo,
            tonal_metric=tonal_metric,
        )
        for query, window in zip(query_items, window_items)
    )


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
    tonal_metric: TonalMetric | None = None,
) -> float:
    """Combine prior data likelihood and GTTM energy into one graph-ready edge weight."""
    return calculate_transition_score_breakdown(
        prev_state,
        next_state,
        t,
        prior=prior,
        context=context,
        window=window,
        weights=weights,
        meters=meters,
        vocabularies=vocabularies,
        edo=edo,
        tonal_metric=tonal_metric,
    ).final_log_weight


def calculate_transition_log_weights(
    queries: Sequence[PriorQuery],
    *,
    prior: Prior,
    windows: Optional[Sequence[Optional[TransitionWindow]]] = None,
    weights: Optional[PriorWeights] = None,
    meters=None,
    vocabularies=None,
    edo: Optional[int] = None,
    tonal_metric: TonalMetric | None = None,
) -> Tuple[float, ...]:
    """Batch version of transition log-weight scoring."""
    return tuple(
        item.final_log_weight
        for item in calculate_transition_score_breakdowns(
            queries,
            prior=prior,
            windows=windows,
            weights=weights,
            meters=meters,
            vocabularies=vocabularies,
            edo=edo,
            tonal_metric=tonal_metric,
        )
    )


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
