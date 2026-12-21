"""Finite M3 search enumeration and non-perceptual lexicographic selection."""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields
import hashlib
import json
import math
import re
from typing import Any, Mapping, Sequence

from aimusic.audio.restyle_config import (
    METRIC_DIRECTIONS, METRIC_ORDER, SELECTION_POLICY, SearchConfig,
    SelectionConfig,
)


SEARCH_SCHEMA = "aimusic.audio.restyle-search/1"
CANDIDATE_SCHEMA = "aimusic.audio.restyle-candidate/1"
SELECTION_SCHEMA = "aimusic.audio.restyle-selection/1"
_SHA = re.compile(r"[0-9a-f]{64}")
_ROLE = re.compile(r"[a-z][a-z0-9_-]{0,31}")
_METRIC_MAX = {"notes_f1": 1.0, "rhythm_f": 1.0,
               "tuning_cents_p95": 100_000.0}


def _canonical(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":"),
                       ensure_ascii=True, allow_nan=False) + "\n").encode()


def _identity(name: str, value: str) -> None:
    if not isinstance(value, str) or _SHA.fullmatch(value) is None:
        raise ValueError(f"{name} must be a lowercase SHA-256")


def _finite(name: str, value: Any, *, minimum: float = 0.0) -> float:
    if (type(value) not in (int, float) or not math.isfinite(float(value))
            or float(value) < minimum):
        raise ValueError(f"{name} must be finite and at least {minimum}")
    return float(value)


@dataclass(frozen=True)
class SearchPoint:
    ordinal: int
    role: str
    chunk_sha256: str
    prompt_variant: int
    strength: float
    seed: int

    def __post_init__(self) -> None:
        if type(self.ordinal) is not int or not 0 <= self.ordinal < 1_000_000:
            raise ValueError("search ordinal outside bounded range")
        if not isinstance(self.role, str) or _ROLE.fullmatch(self.role) is None:
            raise ValueError("unsupported role")
        _identity("chunk_sha256", self.chunk_sha256)
        if type(self.prompt_variant) is not int or not 0 <= self.prompt_variant <= 7:
            raise ValueError("prompt_variant outside bounded range")
        object.__setattr__(self, "strength",
                           _finite("strength", self.strength, minimum=.01))
        if self.strength > 1:
            raise ValueError("strength outside bounded range")
        if type(self.seed) is not int or not 1 <= self.seed <= 4_294_967_294:
            raise ValueError("seed outside bounded range")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def sha256(self) -> str:
        return hashlib.sha256(_canonical(self.to_dict())).hexdigest()


@dataclass(frozen=True)
class SearchPlan:
    schema: str
    points: tuple[SearchPoint, ...]

    def __post_init__(self) -> None:
        if self.schema != SEARCH_SCHEMA:
            raise ValueError("unsupported search schema")
        object.__setattr__(self, "points", tuple(self.points))
        if not 1 <= len(self.points) <= 4096:
            raise ValueError("search plan outside candidate bound")
        if tuple(point.ordinal for point in self.points) != tuple(range(len(self.points))):
            raise ValueError("search ordinals are not exact and ordered")
        identities = tuple(point.sha256 for point in self.points)
        if len(set(identities)) != len(identities):
            raise ValueError("search plan contains duplicate points")

    def to_dict(self) -> dict[str, Any]:
        return {"schema": self.schema, "points": [point.to_dict() for point in self.points]}

    def canonical_bytes(self) -> bytes:
        return _canonical(self.to_dict())

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.canonical_bytes()).hexdigest()


def enumerate_search(required: Mapping[str, Sequence[str]],
                     config: SearchConfig) -> SearchPlan:
    """Enumerate role/chunk/variant/strength/seed in one declared stable order."""
    if not isinstance(required, Mapping) or not required:
        raise ValueError("required role/chunk map cannot be empty")
    points: list[SearchPoint] = []
    seen_chunks: set[str] = set()
    for role, chunks in required.items():
        if not isinstance(role, str) or _ROLE.fullmatch(role) is None:
            raise ValueError("unsupported required role")
        if not isinstance(chunks, (tuple, list)) or not chunks:
            raise ValueError("every role requires at least one chunk")
        for chunk in chunks:
            _identity("required chunk", chunk)
            if chunk in seen_chunks:
                raise ValueError("required chunks must be globally unique")
            seen_chunks.add(chunk)
            for variant in config.prompt_variants:
                for strength in config.strength_grid:
                    for seed in config.seeds:
                        points.append(SearchPoint(len(points), role, chunk, variant,
                                                  strength, seed))
                        if len(points) > config.max_candidates:
                            raise ValueError("expanded role/chunk search exceeds max_candidates")
    return SearchPlan(SEARCH_SCHEMA, tuple(points))


@dataclass(frozen=True)
class MetricValue:
    name: str
    direction: str
    value: float
    status: str

    def __post_init__(self) -> None:
        if self.name not in METRIC_ORDER:
            raise ValueError("unsupported selection metric")
        expected = METRIC_DIRECTIONS[METRIC_ORDER.index(self.name)]
        if self.direction != expected:
            raise ValueError("metric direction contradicts policy")
        object.__setattr__(self, "value", _finite("metric value", self.value))
        if self.value > _METRIC_MAX[self.name]:
            raise ValueError("metric value exceeds its supported domain")
        if self.status != "pass":
            raise ValueError("only complete passing metrics are selectable")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def required_metric_order(role: str, *, controlled_tuning: bool = False) -> tuple[str, ...]:
    """Canonical required subset for the bounded, supported scoring domains."""
    if type(controlled_tuning) is not bool:
        raise ValueError("controlled tuning flag must be boolean")
    if role == "drums" and not controlled_tuning:
        return ("rhythm_f",)
    if role in ("bass", "lead"):
        return METRIC_ORDER if controlled_tuning else METRIC_ORDER[:2]
    raise ValueError("unsupported selection role/tuning domain")


@dataclass(frozen=True)
class CandidateEvidence:
    schema: str
    candidate_sha256: str
    role: str
    metrics: tuple[MetricValue, ...]
    reserved_usd: float
    admitted: bool

    def __post_init__(self) -> None:
        if self.schema != CANDIDATE_SCHEMA:
            raise ValueError("unsupported candidate schema")
        _identity("candidate_sha256", self.candidate_sha256)
        if not isinstance(self.role, str) or _ROLE.fullmatch(self.role) is None:
            raise ValueError("unsupported candidate role")
        if not isinstance(self.metrics, (tuple, list)):
            raise ValueError("candidate metrics must be a sequence")
        object.__setattr__(self, "metrics", tuple(self.metrics))
        for metric in self.metrics:
            if not isinstance(metric, MetricValue):
                raise ValueError("candidate requires typed metric evidence")
            metric.__post_init__()
        compatible = [required_metric_order(self.role)]
        if self.role in ("bass", "lead"):
            compatible.append(required_metric_order(self.role, controlled_tuning=True))
        if tuple(metric.name for metric in self.metrics) not in compatible:
            raise ValueError("candidate requires exact canonical required metric order")
        object.__setattr__(self, "reserved_usd",
                           _finite("reserved_usd", self.reserved_usd))
        if self.admitted is not True:
            raise ValueError("only admitted candidate evidence is selectable")

    def to_dict(self) -> dict[str, Any]:
        return {"schema": self.schema, "candidate_sha256": self.candidate_sha256,
                "role": self.role,
                "metrics": [metric.to_dict() for metric in self.metrics],
                "reserved_usd": self.reserved_usd, "admitted": self.admitted}

    @classmethod
    def from_dict(cls, value: Mapping[str, Any]) -> "CandidateEvidence":
        expected = {field.name for field in fields(cls)}
        if not isinstance(value, Mapping) or set(value) != expected:
            raise ValueError("candidate has missing, unknown, or forbidden scalar fields")
        raw_metrics = value["metrics"]
        if not isinstance(raw_metrics, list):
            raise ValueError("candidate metrics must be a list")
        metrics: list[MetricValue] = []
        metric_fields = {field.name for field in fields(MetricValue)}
        for raw in raw_metrics:
            if not isinstance(raw, Mapping) or set(raw) != metric_fields:
                raise ValueError("malformed metric evidence")
            metrics.append(MetricValue(**raw))
        return cls(value["schema"], value["candidate_sha256"], value["role"],
                   tuple(metrics), value["reserved_usd"], value["admitted"])


@dataclass(frozen=True)
class RoleSelection:
    role: str
    candidate_sha256: str

    def __post_init__(self) -> None:
        if not isinstance(self.role, str) or _ROLE.fullmatch(self.role) is None:
            raise ValueError("unsupported selected role")
        _identity("selected candidate", self.candidate_sha256)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class SelectionResult:
    schema: str
    policy: str
    completion_reason: str
    selected: tuple[RoleSelection, ...]
    attempted_candidates: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.schema != SELECTION_SCHEMA or self.policy != SELECTION_POLICY:
            raise ValueError("unsupported selection schema or policy")
        if self.completion_reason not in ("search_complete", "budget_limited"):
            raise ValueError("unsupported successful completion reason")
        object.__setattr__(self, "selected", tuple(self.selected))
        object.__setattr__(self, "attempted_candidates", tuple(self.attempted_candidates))
        if not self.selected or tuple(sorted(x.role for x in self.selected)) != tuple(
                x.role for x in self.selected):
            raise ValueError("selected roles must be nonempty and canonical")
        if len({x.role for x in self.selected}) != len(self.selected):
            raise ValueError("selected roles must be unique")
        if not self.attempted_candidates or len(self.attempted_candidates) > 4096:
            raise ValueError("attempt inventory outside bounded range")
        for identity in self.attempted_candidates:
            _identity("attempted candidate", identity)
        if len(set(self.attempted_candidates)) != len(self.attempted_candidates):
            raise ValueError("attempt inventory contains duplicates")
        if not {x.candidate_sha256 for x in self.selected}.issubset(
                set(self.attempted_candidates)):
            raise ValueError("selection is absent from attempted inventory")

    def to_dict(self) -> dict[str, Any]:
        return {"schema": self.schema, "policy": self.policy,
                "completion_reason": self.completion_reason,
                "selected": [item.to_dict() for item in self.selected],
                "attempted_candidates": list(self.attempted_candidates)}

    def canonical_bytes(self) -> bytes:
        return _canonical(self.to_dict())


def _candidate_key(candidate: CandidateEvidence) -> tuple[Any, ...]:
    values: list[float] = []
    for metric in candidate.metrics:
        values.append(-metric.value if metric.direction == "higher" else metric.value)
    return (*values, candidate.reserved_usd, candidate.candidate_sha256)


def select_candidates(candidates: Sequence[CandidateEvidence], *,
                      required_roles: Sequence[str], config: SelectionConfig,
                      completion_reason: str = "search_complete") -> SelectionResult:
    """Select independently per role; arrival order never enters comparison."""
    if not isinstance(config, SelectionConfig):
        raise ValueError("selection requires typed configuration")
    config.__post_init__()
    roles = tuple(required_roles)
    if (not roles or any(not isinstance(role, str) for role in roles)
            or len(set(roles)) != len(roles) or tuple(sorted(roles)) != roles):
        raise ValueError("required roles must be unique, nonempty, and canonical")
    if not candidates or len(candidates) > 4096:
        raise ValueError("candidate inventory outside bounded range")
    for candidate in candidates:
        if not isinstance(candidate, CandidateEvidence):
            raise ValueError("selection requires typed candidate evidence")
        candidate.__post_init__()
    identities = tuple(candidate.candidate_sha256 for candidate in candidates)
    if len(set(identities)) != len(identities):
        raise ValueError("candidate identities must be unique")
    unknown = {candidate.role for candidate in candidates} - set(roles)
    if unknown:
        raise ValueError("candidate inventory contains an unsupported role")
    selected: list[RoleSelection] = []
    for role in roles:
        eligible = [candidate for candidate in candidates if candidate.role == role]
        if not eligible:
            raise ValueError("every required role needs an admitted candidate")
        # Never compare unlike vectors: cost must not occupy a missing metric's
        # position, nor may one candidate drop a required controlled tuning gate.
        signatures = {tuple((metric.name, metric.direction) for metric in candidate.metrics)
                      for candidate in eligible}
        if len(signatures) != 1:
            raise ValueError("candidates for one role have incompatible required metric domains")
        winner = min(eligible, key=_candidate_key)
        selected.append(RoleSelection(role, winner.candidate_sha256))
    return SelectionResult(SELECTION_SCHEMA, SELECTION_POLICY, completion_reason,
                           tuple(selected), tuple(sorted(identities)))


__all__ = ["CANDIDATE_SCHEMA", "SEARCH_SCHEMA", "SELECTION_SCHEMA",
           "CandidateEvidence", "MetricValue", "RoleSelection", "SearchPlan",
           "SearchPoint", "SelectionResult", "enumerate_search",
           "select_candidates"]
