from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from math import isclose, isfinite
from typing import TYPE_CHECKING, Any, Iterator, Sequence, Tuple

if TYPE_CHECKING:
    from aimusic.core.vocab import TokenVocabulary, Vocabularies


ExpressiveControls = Tuple[float, ...]
_TokenSortKey = tuple[int, int, int, int, int, int, int, int]
_HistorySortKey = tuple[tuple[_TokenSortKey, ...], int]
StateSortKey = tuple[_TokenSortKey, _HistorySortKey]


def _require_int(name: str, value: int, *, minimum: int | None = None) -> None:
    """Validate that a field is an integer and optionally above a floor."""
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be an int.")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}.")


def _require_real(name: str, value: float, *, minimum: float | None = None) -> None:
    """Validate that a field is a finite real number."""
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise TypeError(f"{name} must be a real number.")
    if not isfinite(float(value)):
        raise ValueError(f"{name} must be finite.")
    if minimum is not None and float(value) < minimum:
        raise ValueError(f"{name} must be >= {minimum}.")


def _safe_token_label(vocabulary: "TokenVocabulary[Any]", token_id: int) -> str | None:
    """Look up a token label while tolerating unknown ids."""
    if vocabulary.has_id(token_id):
        return vocabulary.token_for_id(token_id).label
    return None


def _format_token(field_name: str, token_id: int, label: str | None) -> str:
    """Render a token id in raw or label-aware form for logs."""
    if label is None:
        return f"{field_name}_id={token_id}"
    return f"{field_name}={label}[{token_id}]"


class ScoreValidationError(ValueError):
    """Raised when a serialized score/note payload is malformed or inconsistent."""

def _require_mapping(name: str, value: object) -> dict[str, object]:
    if not isinstance(value, dict):
        raise ScoreValidationError(f"{name} must be a JSON object, got {type(value).__name__}.")
    return value


def _require_key(data: dict[str, object], key: str, context: str) -> object:
    if key not in data:
        raise ScoreValidationError(f"{context} is missing required field '{key}'.")
    return data[key]


def _require_list(name: str, value: object) -> list:
    if not isinstance(value, list):
        raise ScoreValidationError(f"{name} must be a JSON array, got {type(value).__name__}.")
    return value


@dataclass(frozen=True)
class BeatState:
    """Canonical beat-level structural state.

    The project README defines:
      St = (meter_id, beat_in_bar, boundary_lvl, key_id, chord_id, role_id, head_id, groove_id)
    """

    meter_id: int
    beat_in_bar: int
    boundary_lvl: int
    key_id: int
    chord_id: int
    role_id: int
    head_id: int
    groove_id: int

    def __post_init__(self) -> None:
        for name in (
            "meter_id",
            "beat_in_bar",
            "boundary_lvl",
            "key_id",
            "chord_id",
            "role_id",
            "head_id",
            "groove_id",
        ):
            _require_int(name, getattr(self, name), minimum=0)

    def _token_sort_key(self) -> _TokenSortKey:
        return (
            self.meter_id, self.beat_in_bar, self.boundary_lvl, self.key_id,
            self.chord_id, self.role_id, self.head_id, self.groove_id,
        )

    def sort_key(self) -> StateSortKey:
        """Order graph nodes by musical tokens, then retained history."""
        return self._token_sort_key(), self._history_sort_key()

    def _history_sort_key(self) -> _HistorySortKey:
        return (), 0

    def token_labels(self, vocabularies: "Vocabularies") -> dict[str, str | None]:
        """Resolve human-readable labels for the state's structural token ids."""
        return {
            "meter": _safe_token_label(vocabularies.meters, self.meter_id),
            "beat": _safe_token_label(vocabularies.beat_positions, self.beat_in_bar),
            "boundary": _safe_token_label(vocabularies.boundaries, self.boundary_lvl),
            "key": _safe_token_label(vocabularies.keys, self.key_id),
            "chord": _safe_token_label(vocabularies.chords, self.chord_id),
            "role": _safe_token_label(vocabularies.roles, self.role_id),
            "head": _safe_token_label(vocabularies.heads, self.head_id),
            "groove": _safe_token_label(vocabularies.grooves, self.groove_id),
        }

    def to_dict(self, vocabularies: "Vocabularies | None" = None) -> dict[str, object]:
        """Serialize the structural state to a log/test-friendly mapping."""
        data: dict[str, object] = {
            "meter_id": self.meter_id,
            "beat_in_bar": self.beat_in_bar,
            "boundary_lvl": self.boundary_lvl,
            "key_id": self.key_id,
            "chord_id": self.chord_id,
            "role_id": self.role_id,
            "head_id": self.head_id,
            "groove_id": self.groove_id,
        }
        if vocabularies is not None:
            labels = self.token_labels(vocabularies)
            data.update(
                {
                    "meter_label": labels["meter"],
                    "beat_label": labels["beat"],
                    "boundary_label": labels["boundary"],
                    "key_label": labels["key"],
                    "chord_label": labels["chord"],
                    "role_label": labels["role"],
                    "head_label": labels["head"],
                    "groove_label": labels["groove"],
                }
            )
        return data

    def pretty(self, vocabularies: "Vocabularies | None" = None) -> str:
        """Return a compact human-readable representation for logs."""
        if vocabularies is None:
            return (
                "BeatState("
                f"meter_id={self.meter_id}, "
                f"beat_in_bar={self.beat_in_bar}, "
                f"boundary_lvl={self.boundary_lvl}, "
                f"key_id={self.key_id}, "
                f"chord_id={self.chord_id}, "
                f"role_id={self.role_id}, "
                f"head_id={self.head_id}, "
                f"groove_id={self.groove_id})"
            )

        labels = self.token_labels(vocabularies)
        rendered = ", ".join(
            (
                _format_token("meter", self.meter_id, labels["meter"]),
                _format_token("beat", self.beat_in_bar, labels["beat"]),
                _format_token("boundary", self.boundary_lvl, labels["boundary"]),
                _format_token("key", self.key_id, labels["key"]),
                _format_token("chord", self.chord_id, labels["chord"]),
                _format_token("role", self.role_id, labels["role"]),
                _format_token("head", self.head_id, labels["head"]),
                _format_token("groove", self.groove_id, labels["groove"]),
            )
        )
        return f"BeatState({rendered})"


@dataclass(frozen=True)
class NoteEvent:
    """Canonical score-level symbolic note event.

    Matches the design spec fields:
      (ton, toff, h, v, e, track)
    """

    ton: int
    toff: int
    h: int
    v: float
    e: ExpressiveControls = ()
    track: str = "default"
    pitch_curve: tuple[tuple[int, float], ...] = ()  # note-relative tick, semitone offset

    def __post_init__(self) -> None:
        _require_int("ton", self.ton, minimum=0)
        _require_int("toff", self.toff, minimum=0)
        if self.toff <= self.ton:
            raise ValueError("toff must be > ton.")
        _require_int("h", self.h)
        _require_real("v", self.v, minimum=0.0)
        if self.v > 1.0:
            raise ValueError("v must be <= 1.0.")

        expressive_controls = tuple(self.e)
        for idx, value in enumerate(expressive_controls):
            _require_real(f"e[{idx}]", value)
        object.__setattr__(self, "e", expressive_controls)

        previous_tick = -1
        curve = tuple((tick, value) for tick, value in self.pitch_curve)
        for tick, value in curve:
            _require_int("pitch curve tick", tick, minimum=0)
            _require_real("pitch curve offset", value)
            if not previous_tick < tick < self.toff - self.ton:
                raise ValueError("Pitch curve ticks must increase within the note duration.")
            previous_tick = tick
        object.__setattr__(self, "pitch_curve", curve)

        if not isinstance(self.track, str) or not self.track.strip():
            raise ValueError("track must be a non-empty string.")

    def to_dict(self) -> dict[str, object]:
        """Serialize the note event to a JSON-friendly mapping."""
        return {
            "ton": self.ton,
            "toff": self.toff,
            "duration_ticks": self.toff - self.ton,
            "h": self.h,
            "v": self.v,
            "e": list(self.e),
            "track": self.track,
            **({"pitch_curve": [list(point) for point in self.pitch_curve]} if self.pitch_curve else {}),
        }

    def pretty(self) -> str:
        """Return a compact, readable note-event summary."""
        return (
            "NoteEvent("
            f"track={self.track}, "
            f"ticks={self.ton}->{self.toff}, "
            f"h={self.h}, "
            f"v={self.v:.3f}, "
            f"e={list(self.e)})"
        )

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> "NoteEvent":
        """Deserialize a note event, validating structure with actionable errors."""
        data = _require_mapping("NoteEvent payload", data)

        ton = _require_key(data, "ton", "NoteEvent payload")
        toff = _require_key(data, "toff", "NoteEvent payload")
        h = _require_key(data, "h", "NoteEvent payload")
        v = _require_key(data, "v", "NoteEvent payload")
        e = data.get("e", [])
        track = data.get("track", "default")
        pitch_curve = data.get("pitch_curve", [])

        if not isinstance(ton, int) or isinstance(ton, bool):
            raise ScoreValidationError(f"NoteEvent field 'ton' must be an int, got {type(ton).__name__}.")
        if not isinstance(toff, int) or isinstance(toff, bool):
            raise ScoreValidationError(f"NoteEvent field 'toff' must be an int, got {type(toff).__name__}.")
        if not isinstance(h, int) or isinstance(h, bool):
            raise ScoreValidationError(f"NoteEvent field 'h' must be an int, got {type(h).__name__}.")
        if not isinstance(v, (int, float)) or isinstance(v, bool):
            raise ScoreValidationError(f"NoteEvent field 'v' must be a number, got {type(v).__name__}.")
        if not isinstance(e, list):
            raise ScoreValidationError(f"NoteEvent field 'e' must be a list, got {type(e).__name__}.")
        if not isinstance(track, str):
            raise ScoreValidationError(f"NoteEvent field 'track' must be a string, got {type(track).__name__}.")
        if not isinstance(pitch_curve, list):
            raise ScoreValidationError("NoteEvent field 'pitch_curve' must be a list.")

        if "duration_ticks" in data:
            duration_ticks = data["duration_ticks"]
            if not isinstance(duration_ticks, int) or isinstance(duration_ticks, bool):
                raise ScoreValidationError(
                    f"NoteEvent field 'duration_ticks' must be an int, got {type(duration_ticks).__name__}."
                )
            if duration_ticks != toff - ton:
                raise ScoreValidationError(
                    "NoteEvent field 'duration_ticks' "
                    f"({duration_ticks}) does not match toff - ton ({toff - ton})."
                )

        try:
            return cls(ton=ton, toff=toff, h=h, v=float(v), e=tuple(float(x) for x in e), track=track,
                       pitch_curve=tuple((tick, value) for tick, value in pitch_curve))
        except (TypeError, ValueError) as exc:
            raise ScoreValidationError(f"NoteEvent payload failed validation: {exc}") from exc


@dataclass(frozen=True)
class ScoreSection:
    """A run of complete bars in one meter. Score ticks count quarter notes."""

    name: str
    numerator: int
    denominator: int
    bars: int

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Score section name must be nonempty.")
        _require_int("section numerator", self.numerator, minimum=1)
        _require_int("section bars", self.bars, minimum=1)
        _require_int("section denominator", self.denominator, minimum=1)
        if self.numerator > 255 or self.denominator > 128 or self.denominator & (self.denominator - 1):
            raise ValueError("Score section meter is outside the supported MIDI range.")

    def bar_ticks(self, ticks_per_beat: int) -> int:
        ticks, remainder = divmod(4 * ticks_per_beat * self.numerator, self.denominator)
        if remainder or ticks <= 0:
            raise ValueError("Score section meter is not representable at this tick resolution.")
        return ticks


@dataclass(frozen=True)
class Score:
    """Immutable symbolic score represented as note events."""

    note_events: Tuple[NoteEvent, ...] = ()
    ticks_per_beat: int = 480
    tempo_bpm: float = 120.0
    sections: Tuple[ScoreSection, ...] = ()

    def __post_init__(self) -> None:
        note_events = tuple(self.note_events)
        if any(not isinstance(event, NoteEvent) for event in note_events):
            raise TypeError("note_events must contain only NoteEvent instances.")
        object.__setattr__(self, "note_events", note_events)

        _require_int("ticks_per_beat", self.ticks_per_beat, minimum=1)
        _require_real("tempo_bpm", self.tempo_bpm, minimum=0.0)
        if self.tempo_bpm == 0.0:
            raise ValueError("tempo_bpm must be > 0.")
        sections = tuple(self.sections)
        if any(not isinstance(section, ScoreSection) for section in sections):
            raise TypeError("sections must contain only ScoreSection instances.")
        object.__setattr__(self, "sections", sections)
        if sections:
            end = sum(section.bar_ticks(self.ticks_per_beat) * section.bars for section in sections)
            if any(event.toff > end for event in note_events):
                raise ValueError("Score contains a note after the end of its section form.")

    def __iter__(self) -> Iterator[NoteEvent]:
        return iter(self.note_events)

    def __len__(self) -> int:
        return len(self.note_events)

    def track_event_counts(self) -> dict[str, int]:
        """Return stable per-track event counts for diagnostics."""
        counts = Counter(event.track for event in self.note_events)
        return dict(sorted(counts.items()))

    def to_dict(self) -> dict[str, object]:
        """Serialize the score and all note events."""
        return {
            "event_count": len(self),
            "ticks_per_beat": self.ticks_per_beat,
            "tempo_bpm": self.tempo_bpm,
            "track_event_counts": self.track_event_counts(),
            "note_events": [event.to_dict() for event in self.note_events],
            **({"sections": [asdict(section) for section in self.sections]} if self.sections else {}),
        }

    def pretty(self, *, max_events: int = 3) -> str:
        """Return a concise score summary with an event preview."""
        preview_events = ", ".join(event.pretty() for event in self.note_events[:max_events])
        if len(self.note_events) > max_events:
            preview_events = f"{preview_events}, ..."
        track_counts = ", ".join(
            f"{track}:{count}" for track, count in self.track_event_counts().items()
        )
        return (
            "Score("
            f"events={len(self)}, "
            f"tempo_bpm={self.tempo_bpm:.1f}, "
            f"ticks_per_beat={self.ticks_per_beat}, "
            f"tracks={{{track_counts}}}, "
            f"preview=[{preview_events}])"
        )

    @classmethod
    def from_dict(cls, data: dict[str, object]) -> "Score":
        """Deserialize a score, validating structure with actionable errors."""
        data = _require_mapping("Score payload", data)

        raw_events = _require_list("Score field 'note_events'", _require_key(data, "note_events", "Score payload"))
        note_events = tuple(
            NoteEvent.from_dict(_require_mapping(f"Score note_events[{index}]", item))
            for index, item in enumerate(raw_events)
        )

        kwargs: dict[str, object] = {"note_events": note_events}
        if "ticks_per_beat" in data:
            kwargs["ticks_per_beat"] = data["ticks_per_beat"]
        if "tempo_bpm" in data:
            kwargs["tempo_bpm"] = data["tempo_bpm"]

        try:
            if "sections" in data:
                kwargs["sections"] = tuple(
                    ScoreSection(**_require_mapping("Score section", item))
                    for item in _require_list("Score field 'sections'", data["sections"])
                )
            score = cls(**kwargs)  # type: ignore[arg-type]
        except (TypeError, ValueError) as exc:
            raise ScoreValidationError(f"Score payload failed validation: {exc}") from exc

        if "event_count" in data and data["event_count"] != len(score):
            raise ScoreValidationError(
                f"Score field 'event_count' ({data['event_count']}) does not match "
                f"the number of note_events ({len(score)})."
            )
        if "track_event_counts" in data and data["track_event_counts"] != score.track_event_counts():
            raise ScoreValidationError(
                f"Score field 'track_event_counts' ({data['track_event_counts']}) does not match "
                f"the recomputed per-track counts ({score.track_event_counts()})."
            )

        return score


@dataclass(frozen=True)
class AugmentedBeatState(BeatState):
    """A BeatState with a canonical bounded, inclusive history window.

    Inherited musical tokens are the current state. Equality and hashing also
    include ``history``, so distinct histories cannot collapse in SB indexing.
    """

    history: Tuple[BeatState, ...]
    memory_order: int = 1

    @property
    def bos_padding(self) -> int:
        return self.memory_order - len(self.history)

    def _history_sort_key(self) -> _HistorySortKey:
        return (
            tuple(state._token_sort_key() for state in self.history),
            self.memory_order,
        )

    def __post_init__(self) -> None:
        super().__post_init__()
        history = tuple(self.history)
        if not history or any(type(s) is not BeatState for s in history):
            raise ValueError("history must be nonempty and contain plain BeatState values")
        if not isinstance(self.memory_order, int) or isinstance(self.memory_order, bool) or self.memory_order < 1:
            raise ValueError("memory_order must be a positive integer")
        if len(history) > self.memory_order:
            raise ValueError("history exceeds memory_order")
        if history[-1] != musical_state(self):
            raise ValueError("history must end in the current musical state")
        object.__setattr__(self, "history", history)

    def advance(self, state: BeatState, memory_order: int) -> "AugmentedBeatState":
        if memory_order < 1:
            raise ValueError("memory_order must be positive")
        if memory_order != self.memory_order:
            raise ValueError("advance memory_order must match the node memory_order")
        return augment_state((*self.history, musical_state(state))[-memory_order:], memory_order=memory_order)

    def to_dict(self, vocabularies: "Vocabularies | None" = None) -> dict[str, object]:
        result = super().to_dict(vocabularies)
        result["history"] = [s.to_dict(vocabularies) for s in self.history]
        result["memory_order"] = self.memory_order
        result["bos_padding"] = self.bos_padding
        return result


def musical_state(state: BeatState) -> BeatState:
    """Project an augmented graph node to its plain musical state."""
    return BeatState(*(getattr(state, field) for field in (
        "meter_id", "beat_in_bar", "boundary_lvl", "key_id", "chord_id",
        "role_id", "head_id", "groove_id")))


def augment_state(history: Sequence[BeatState], memory_order: int | None = None) -> AugmentedBeatState:
    items = tuple(musical_state(state) for state in history)
    if not items:
        raise ValueError("history must not be empty")
    current = items[-1]
    order = len(items) if memory_order is None else memory_order
    return AugmentedBeatState(**{field: getattr(current, field) for field in (
        "meter_id", "beat_in_bar", "boundary_lvl", "key_id", "chord_id",
        "role_id", "head_id", "groove_id")}, history=items, memory_order=order)


@dataclass(frozen=True)
class Layer:
    """Immutable collection of candidate BeatStates at a given beat index."""

    time_index: int
    states: Tuple[BeatState, ...]

    def __post_init__(self) -> None:
        _require_int("time_index", self.time_index, minimum=0)

        states = tuple(self.states)
        if any(not isinstance(state, BeatState) for state in states):
            raise TypeError("states must contain only BeatState instances.")
        if states and len({type(s) for s in states}) != 1:
            raise ValueError("Layer cannot mix plain and augmented BeatState instances")
        if states and isinstance(states[0], AugmentedBeatState):
            if len({(s.memory_order, len(s.history)) for s in states}) != 1:
                raise ValueError("Augmented layer states must share memory order and window length")
        if len(states) != len(set(states)):
            raise ValueError("Layer states must be unique.")
        object.__setattr__(self, "states", states)

    def __iter__(self) -> Iterator[BeatState]:
        return iter(self.states)

    def __len__(self) -> int:
        return len(self.states)

    def to_dict(self, vocabularies: "Vocabularies | None" = None) -> dict[str, object]:
        """Serialize the layer and its candidate states."""
        return {
            "time_index": self.time_index,
            "size": len(self),
            "states": [state.to_dict(vocabularies) for state in self.states],
        }

    def pretty(self, vocabularies: "Vocabularies | None" = None, *, max_states: int = 3) -> str:
        """Return a compact layer summary for logs."""
        preview = ", ".join(
            state.pretty(vocabularies) for state in self.states[:max_states]
        )
        if len(self.states) > max_states:
            preview = f"{preview}, ..."
        return f"Layer(t={self.time_index}, size={len(self)}, states=[{preview}])"


@dataclass(frozen=True)
class Edge:
    """Immutable transition edge between two BeatStates."""

    time_index: int
    source: BeatState
    target: BeatState
    log_weight: float

    def __post_init__(self) -> None:
        _require_int("time_index", self.time_index, minimum=0)
        if not isinstance(self.source, BeatState):
            raise TypeError("source must be a BeatState.")
        if not isinstance(self.target, BeatState):
            raise TypeError("target must be a BeatState.")
        _require_real("log_weight", self.log_weight)

    def to_dict(self, vocabularies: "Vocabularies | None" = None) -> dict[str, object]:
        """Serialize the edge and its endpoints."""
        return {
            "time_index": self.time_index,
            "log_weight": self.log_weight,
            "source": self.source.to_dict(vocabularies),
            "target": self.target.to_dict(vocabularies),
        }

    def pretty(self, vocabularies: "Vocabularies | None" = None) -> str:
        """Return a compact human-readable edge description."""
        return (
            "Edge("
            f"t={self.time_index}, "
            f"log_weight={self.log_weight:.3f}, "
            f"source={self.source.pretty(vocabularies)}, "
            f"target={self.target.pretty(vocabularies)})"
        )


@dataclass(frozen=True)
class EndpointDistribution:
    """Normalized probability distribution over a specific graph layer."""

    layer: Layer
    probabilities: Tuple[float, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.layer, Layer):
            raise TypeError("layer must be a Layer.")
        if len(self.layer) == 0:
            raise ValueError("EndpointDistribution layer must not be empty.")

        probabilities = tuple(self.probabilities)
        if len(probabilities) != len(self.layer):
            raise ValueError("probabilities must align 1:1 with the layer states.")
        for idx, prob in enumerate(probabilities):
            _require_real(f"probabilities[{idx}]", prob, minimum=0.0)

        total = float(sum(probabilities))
        if not isclose(total, 1.0, rel_tol=1e-9, abs_tol=1e-6):
            raise ValueError("EndpointDistribution probabilities must sum to 1.0.")

        object.__setattr__(self, "probabilities", probabilities)

    def probability_of(self, state: BeatState) -> float:
        """Return the probability mass of *state*, or 0.0 if absent."""
        for candidate, probability in zip(self.layer.states, self.probabilities):
            if candidate == state:
                return probability
        return 0.0

    def to_dict(self, vocabularies: "Vocabularies | None" = None) -> dict[str, object]:
        """Serialize the endpoint distribution and its support."""
        return {
            "time_index": self.layer.time_index,
            "support_size": len(self.layer),
            "support": [
                {
                    "state": state.to_dict(vocabularies),
                    "probability": probability,
                }
                for state, probability in zip(self.layer.states, self.probabilities)
            ],
        }

    def pretty(self, vocabularies: "Vocabularies | None" = None, *, max_states: int = 3) -> str:
        """Return a compact endpoint-distribution summary."""
        support_preview = ", ".join(
            (
                f"{state.pretty(vocabularies)}@{probability:.3f}"
                for state, probability in zip(
                    self.layer.states[:max_states],
                    self.probabilities[:max_states],
                )
            )
        )
        if len(self.layer) > max_states:
            support_preview = f"{support_preview}, ..."
        return (
            "EndpointDistribution("
            f"t={self.layer.time_index}, "
            f"size={len(self.layer)}, "
            f"support=[{support_preview}])"
        )
