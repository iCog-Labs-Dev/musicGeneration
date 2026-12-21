"""Canonical records for deterministic offline audio-fidelity scoring."""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import PurePosixPath
from types import MappingProxyType
from typing import Any, Mapping

from aimusic.audio.scoring.profile import FidelityProfile, SUPPORTED_METRICS, load_fidelity_profile


STATES = ("passed", "failed", "unmeasured", "not_applicable")


def canonical_bytes(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")


def _sha(value: str) -> str:
    if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise ValueError("expected lowercase SHA-256")
    return value


def _text(name: str, value: Any) -> str:
    if not isinstance(value, str) or not value.strip() or any(ord(c) < 32 for c in value):
        raise ValueError(f"{name} must be nonempty printable text")
    return value


def _path(value: str) -> str:
    _text("path", value)
    if "\\" in value:
        raise ValueError("paths must use portable forward slashes")
    parsed = PurePosixPath(value)
    if parsed.is_absolute() or str(parsed) != value or any(part in ("", ".", "..") for part in parsed.parts):
        raise ValueError("path must be normalized and relative")
    return value


def _finite(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ValueError(f"{name} must be finite")
    return float(value)


def _plain(value: Any) -> Any:
    if isinstance(value, Mapping):
        if any(not isinstance(k, str) for k in value):
            raise ValueError("canonical mapping keys must be strings")
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, tuple | list):
        return [_plain(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("non-finite canonical value")
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise ValueError(f"unsupported canonical value: {type(value).__name__}")


def _freeze_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        if any(not isinstance(k, str) for k in value):
            raise ValueError("canonical mapping keys must be strings")
        return MappingProxyType({k: _freeze_value(v) for k, v in value.items()})
    if isinstance(value, tuple | list):
        return tuple(_freeze_value(v) for v in value)
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("non-finite canonical value")
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise ValueError(f"unsupported canonical value: {type(value).__name__}")


def _frozen(value: Mapping[str, Any]) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError("canonical evidence must be a mapping")
    return _freeze_value(value)


@dataclass(frozen=True)
class InputRef:
    path: str
    sha256: str
    size: int
    kind: str
    role: str | None = None

    def __post_init__(self) -> None:
        _path(self.path)
        _sha(self.sha256)
        if type(self.size) is not int or not 0 <= self.size <= 2 * 1024**3:
            raise ValueError("input size outside bounded range")
        _text("input kind", self.kind)
        if self.role is not None:
            _text("role", self.role)

    def to_dict(self) -> dict[str, Any]:
        result = {"path": self.path, "sha256": self.sha256, "size": self.size, "kind": self.kind}
        if self.role is not None:
            result["role"] = self.role
        return result

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "InputRef":
        allowed = {"path", "sha256", "size", "kind", "role"}
        if set(data) - allowed or not {"path", "sha256", "size", "kind"} <= set(data):
            raise ValueError("invalid input reference fields")
        return cls(data["path"], data["sha256"], data["size"], data["kind"], data.get("role"))


@dataclass(frozen=True)
class MetricResult:
    name: str
    state: str
    domain: str
    required: bool
    value: float | None
    floor: float | None
    higher_is_better: bool
    observations: Mapping[str, Any]
    reason: str | None

    def __post_init__(self) -> None:
        _text("metric name", self.name)
        if self.state not in STATES:
            raise ValueError("invalid metric state")
        _text("metric domain", self.domain)
        if type(self.required) is not bool or type(self.higher_is_better) is not bool:
            raise ValueError("metric flags must be boolean")
        if self.value is not None:
            object.__setattr__(self, "value", _finite(self.value, "metric value"))
        if self.floor is not None:
            object.__setattr__(self, "floor", _finite(self.floor, "metric floor"))
        compound = None
        if self.name == "tuning" and isinstance(self.observations, Mapping) and self.observations.get("report") is not None:
            from aimusic.audio.scoring.tuning import load_tuning_report
            compound = load_tuning_report(_plain(self.observations["report"]))
            if self.value != compound.p95_abs_cents:
                raise ValueError("tuning value contradicts complete checker report")
        measured = self.state in ("passed", "failed")
        if compound is not None and not measured:
            raise ValueError("compound tuning report requires a measured state")
        if compound is None and measured != (self.value is not None):
            raise ValueError("measured states require values and unmeasured states forbid them")
        if not measured and not self.reason:
            raise ValueError("unmeasured/not-applicable metric requires a reason")
        if self.required and self.state == "not_applicable":
            raise ValueError("required metric cannot be not applicable")
        if measured:
            value, floor = self.value, self.floor
            if (value is None and compound is None) or floor is None:
                raise ValueError("measured metric requires its admission floor")
            threshold_passed = (compound.passed and value is not None and value <= floor if compound is not None else
                                value >= floor if self.higher_is_better else value <= floor)  # type: ignore[operator]
            if (self.state == "passed") != threshold_passed:
                raise ValueError("metric state contradicts value, floor, and comparison direction")
        if self.reason is not None:
            _text("metric reason", self.reason)
        object.__setattr__(self, "observations", _frozen(self.observations))

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "state": self.state, "domain": self.domain,
                "required": self.required, "value": self.value, "floor": self.floor,
                "higher_is_better": self.higher_is_better,
                "observations": _plain(self.observations), "reason": self.reason}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "MetricResult":
        fields = ("name", "state", "domain", "required", "value", "floor",
                  "higher_is_better", "observations", "reason")
        if set(data) != set(fields):
            raise ValueError("invalid metric fields")
        return cls(*(data[name] for name in fields))


@dataclass(frozen=True)
class ArtifactResult:
    path: str
    role: str
    domain: str
    metrics: tuple[MetricResult, ...]

    def __post_init__(self) -> None:
        _path(self.path)
        _text("role", self.role)
        _text("domain", self.domain)
        object.__setattr__(self, "metrics", tuple(self.metrics))
        names = [m.name for m in self.metrics]
        if not names or len(names) != len(set(names)):
            raise ValueError("artifact metrics must be nonempty and unique")

    def to_dict(self) -> dict[str, Any]:
        return {"path": self.path, "role": self.role, "domain": self.domain,
                "metrics": [m.to_dict() for m in self.metrics]}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ArtifactResult":
        if set(data) != {"path", "role", "domain", "metrics"}:
            raise ValueError("invalid artifact fields")
        return cls(data["path"], data["role"], data["domain"],
                   tuple(MetricResult.from_dict(row) for row in data["metrics"]))


@dataclass(frozen=True)
class AggregateResult:
    state: str
    ranking: float | None
    required_metrics: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.state not in ("passed", "failed"):
            raise ValueError("aggregate state must be passed or failed")
        if self.ranking is not None:
            ranking = _finite(self.ranking, "ranking")
            if not 0 <= ranking <= 1:
                raise ValueError("ranking must be in [0, 1]")
            object.__setattr__(self, "ranking", ranking)
        object.__setattr__(self, "required_metrics", tuple(self.required_metrics))
        if not self.required_metrics or len(set(self.required_metrics)) != len(self.required_metrics):
            raise ValueError("required metrics must be nonempty and unique")

    def to_dict(self) -> dict[str, Any]:
        return {"state": self.state, "ranking": self.ranking,
                "required_metrics": list(self.required_metrics)}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "AggregateResult":
        if set(data) != {"state", "ranking", "required_metrics"}:
            raise ValueError("invalid aggregate fields")
        return cls(data["state"], data["ranking"], tuple(data["required_metrics"]))


@dataclass(frozen=True)
class ScoringRequest:
    reference: InputRef
    candidates: tuple[InputRef, ...]
    render_manifest: InputRef
    profile: FidelityProfile
    output_names: tuple[str, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "candidates", tuple(self.candidates))
        object.__setattr__(self, "output_names", tuple(self.output_names))
        if not self.candidates:
            raise ValueError("scoring requires at least one candidate")
        if self.reference.kind != "midi" or self.render_manifest.kind != "render_manifest":
            raise ValueError("request requires renderer MIDI and render manifest identities")
        if any(candidate.kind != "audio" for candidate in self.candidates):
            raise ValueError("request candidates must be audio identities")
        if not self.profile.enabled or self.profile.name != "fidelity-v1":
            raise ValueError("request requires an enabled fidelity-v1 profile")
        paths = [self.reference.path, self.render_manifest.path, *(c.path for c in self.candidates)]
        if len(paths) != len(set(paths)):
            raise ValueError("scoring inputs must be distinct")
        if len(self.output_names) != len(set(self.output_names)) or not self.output_names:
            raise ValueError("output names must be nonempty and unique")
        for name in self.output_names:
            _path(name)
        if set(paths) & set(self.output_names):
            raise ValueError("scoring inputs cannot alias outputs")

    def to_dict(self) -> dict[str, Any]:
        return {"schema": "aimusic.audio-fidelity-request/1",
                "reference": self.reference.to_dict(),
                "candidates": [c.to_dict() for c in self.candidates],
                "render_manifest": self.render_manifest.to_dict(),
                "profile": self.profile.to_dict(), "output_names": list(self.output_names)}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ScoringRequest":
        if set(data) != {"schema", "reference", "candidates", "render_manifest", "profile", "output_names"}:
            raise ValueError("invalid scoring request fields")
        if data["schema"] != "aimusic.audio-fidelity-request/1":
            raise ValueError("invalid scoring request schema")
        if not isinstance(data["candidates"], list) or not isinstance(data["output_names"], list):
            raise ValueError("request inventories must be sequences")
        profile = data["profile"]
        return cls(InputRef.from_dict(data["reference"]),
                   tuple(InputRef.from_dict(row) for row in data["candidates"]),
                   InputRef.from_dict(data["render_manifest"]),
                   load_fidelity_profile(profile, enabled=profile.get("enabled"), strict=True),
                   tuple(data["output_names"]))

    @property
    def sha256(self) -> str:
        return hashlib.sha256(canonical_bytes(self.to_dict())).hexdigest()


@dataclass(frozen=True)
class FidelityReport:
    request_sha256: str
    inputs: tuple[InputRef, ...]
    profile: FidelityProfile
    targets_sha256: str
    artifacts: tuple[ArtifactResult, ...]
    aggregate: AggregateResult
    scorer: Mapping[str, Any]
    runtime: Mapping[str, Any]
    limitations: tuple[str, ...]
    request: ScoringRequest | None = None
    graph: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _sha(self.request_sha256)
        _sha(self.targets_sha256)
        object.__setattr__(self, "inputs", tuple(self.inputs))
        object.__setattr__(self, "artifacts", tuple(self.artifacts))
        if not isinstance(self.limitations, (tuple, list)):
            raise ValueError("report limitations must be a sequence of strings")
        limitations = tuple(self.limitations)
        for limitation in limitations:
            _text("report limitation", limitation)
        object.__setattr__(self, "limitations", limitations)
        object.__setattr__(self, "graph", _frozen(self.graph))
        if (self.request is None) != (not self.graph):
            raise ValueError("complete report requires both request and graph")
        if self.request is not None and (self.request_sha256 != self.request.sha256 or self.profile != self.request.profile):
            raise ValueError("embedded request identity contradicts report")
        object.__setattr__(self, "scorer", _frozen(self.scorer))
        object.__setattr__(self, "runtime", _frozen(self.runtime))
        if not self.inputs or not self.artifacts or not self.limitations:
            raise ValueError("report inputs, artifacts and limitations must be nonempty")
        if not self.profile.enabled or self.profile.name != "fidelity-v1":
            raise ValueError("report requires an enabled fidelity-v1 profile")
        if self.aggregate.ranking is not None:
            raise ValueError("fidelity-v1 ranking must be absent")
        if not self.scorer or not self.runtime:
            raise ValueError("report scorer and runtime identities must be nonempty")
        paths = [row.path for row in self.inputs]
        if len(paths) != len(set(paths)):
            raise ValueError("report input paths must be unique")
        kinds = [row.kind for row in self.inputs]
        if kinds.count("midi") != 1 or kinds.count("render_manifest") != 1:
            raise ValueError("report requires exactly one renderer MIDI and render manifest")
        if set(kinds) - {"midi", "render_manifest", "audio"}:
            raise ValueError("report contains unsupported input kinds")
        candidates = {row.path: row for row in self.inputs if row.kind == "audio"}
        artifact_paths = [row.path for row in self.artifacts]
        if len(artifact_paths) != len(set(artifact_paths)) or set(artifact_paths) != set(candidates):
            raise ValueError("report artifacts must cover every candidate exactly once")
        for artifact in self.artifacts:
            if (candidates[artifact.path].role or "unknown") != artifact.role:
                raise ValueError("artifact role contradicts candidate identity")
            if {metric.name for metric in artifact.metrics} != set(SUPPORTED_METRICS):
                raise ValueError("artifact must declare every fidelity-v1 metric state")
            requirements = self.profile.domain_for(artifact.role)
            for metric in artifact.metrics:
                needed = (requirements[metric.name] == "required" or
                          requirements[metric.name] == "unmeasured" and self.profile.weights.get(metric.name, 0) > 0)
                if needed and not metric.required:
                    raise ValueError("artifact omits a profile-required metric")
                if requirements[metric.name] == "not_applicable" and artifact.role == "drums":
                    if metric.state != "not_applicable":
                        raise ValueError("percussion cannot claim pitched measurements")
                _validate_profile_metric(metric, self.profile)
        metric_rows = [m for a in self.artifacts for m in a.metrics]
        required = [m for m in metric_rows if m.required]
        passed = bool(required) and all(m.state == "passed" for m in required)
        if self.graph:
            analyses = self.graph.get("analyses", {})
            if set(analyses) != set(artifact_paths):
                raise ValueError("graph must cover every artifact")
            passed = passed and all(row["coverage"]["state"] == "passed" for row in analyses.values())
        if (self.aggregate.state == "passed") != passed:
            raise ValueError("aggregate state contradicts required metrics")
        if set(self.aggregate.required_metrics) != {m.name for m in required}:
            raise ValueError("aggregate required metric list contradicts artifacts")

    def validate_bindings(self, request: ScoringRequest, targets: bytes) -> None:
        """Check external identities; this does not rerun target derivation or DSP."""
        if self.request_sha256 != request.sha256 or self.profile != request.profile:
            raise ValueError("report request/profile binding mismatch")
        expected = (request.reference, *request.candidates, request.render_manifest)
        if {row.path: row for row in self.inputs} != {row.path: row for row in expected}:
            raise ValueError("report input identities contradict the full request")
        if hashlib.sha256(targets).hexdigest() != self.targets_sha256:
            raise ValueError("report target digest mismatch")
        from aimusic.audio.scoring.target_validation import validate_targets
        data = validate_targets(targets)
        renderer = data.get("renderer_input")
        if not isinstance(renderer, Mapping) or InputRef.from_dict(renderer) != request.reference:
            raise ValueError("target renderer-input identity contradicts request")
        if self.graph:
            from aimusic.audio.scoring.graph import validate_score_report
            validate_score_report(self.canonical_bytes(), targets, request=request)

    def canonical_bytes(self) -> bytes:
        return canonical_bytes(self.to_dict())

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.canonical_bytes()).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        result = {"schema": "aimusic.audio-fidelity-report/1",
                "request_sha256": self.request_sha256,
                "inputs": [i.to_dict() for i in self.inputs],
                "profile": self.profile.to_dict(), "targets_sha256": self.targets_sha256,
                "artifacts": [a.to_dict() for a in self.artifacts],
                "aggregate": self.aggregate.to_dict(), "scorer": _plain(self.scorer),
                "runtime": _plain(self.runtime), "limitations": list(self.limitations)}
        if self.request is not None:
            result.update(request=self.request.to_dict(), graph=_plain(self.graph))
        return result

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "FidelityReport":
        expected = {"schema", "request_sha256", "inputs", "profile", "targets_sha256",
                    "artifacts", "aggregate", "scorer", "runtime", "limitations"}
        if "request" in data or "graph" in data:
            expected |= {"request", "graph"}
        if set(data) != expected or data.get("schema") != "aimusic.audio-fidelity-report/1":
            raise ValueError("invalid fidelity report fields/schema")
        profile = data["profile"]
        if not isinstance(profile, Mapping):
            raise ValueError("report profile must be a mapping")
        return cls(data["request_sha256"], tuple(InputRef.from_dict(v) for v in data["inputs"]),
                   load_fidelity_profile(profile, enabled=profile.get("enabled", True), strict=True),
                   data["targets_sha256"], tuple(ArtifactResult.from_dict(v) for v in data["artifacts"]),
                   AggregateResult.from_dict(data["aggregate"]), data["scorer"], data["runtime"],
                   data["limitations"],
                   ScoringRequest.from_dict(data["request"]) if "request" in data else None,
                   data.get("graph", {}))


def _validate_profile_metric(metric: MetricResult, profile: FidelityProfile) -> None:
    floor_name = {"rhythm": "rhythm_f", "notes": "notes_f1", "tuning": "tuning_cents_p95"}[metric.name]
    if metric.floor != profile.floors[floor_name] or metric.higher_is_better != (metric.name != "tuning"):
        raise ValueError("metric threshold contradicts profile")
    if metric.value is None:
        return
    if metric.name == "tuning":
        if metric.value < 0:
            raise ValueError("absolute tuning error must be nonnegative")
        return
    if not 0 <= metric.value <= 1:
        raise ValueError("fidelity F-score must be in [0, 1]")
    counts = metric.observations
    if any(type(counts.get(key)) is not int or counts[key] < 0 for key in ("tp", "fp", "fn")):
        raise ValueError("measured fidelity requires nonnegative integer tp/fp/fn counts")
    tp, fp, fn = (counts[key] for key in ("tp", "fp", "fn"))
    for key, expected in (("reference_count", tp + fn), ("candidate_count", tp + fp)):
        if key in counts and (type(counts[key]) is not int or counts[key] != expected):
            raise ValueError("declared cardinality contradicts match counts")
    if "matches" in counts:
        matches = counts["matches"]
        if not isinstance(matches, (tuple, list)) or len(matches) != tp:
            raise ValueError("match inventory contradicts true positives")
        refs, candidates = set(), set()
        for pair in matches:
            if (not isinstance(pair, (tuple, list)) or len(pair) != 2
                    or any(type(index) is not int for index in pair)
                    or not 0 <= pair[0] < tp + fn or not 0 <= pair[1] < tp + fp
                    or pair[0] in refs or pair[1] in candidates):
                raise ValueError("matches must be in-range and one-to-one")
            refs.add(pair[0])
            candidates.add(pair[1])
    denominator = 2 * tp + fp + fn
    f_score = 2 * tp / denominator if denominator else 0.0
    # Count consistency is a serialization invariant, not a tunable DSP tolerance.
    if abs(metric.value - f_score) > 1e-9:
        raise ValueError("metric value contradicts match counts")
    for key, expected in (("precision", tp / (tp + fp) if tp + fp else 0.0),
                          ("recall", tp / (tp + fn) if tp + fn else 0.0)):
        if key in counts and abs(_finite(counts[key], key) - expected) > 1e-9:
            raise ValueError(f"{key} contradicts match counts")


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _json_object(data: bytes) -> dict[str, Any]:
    try:
        value = json.loads(data.decode("utf-8"), object_pairs_hook=_unique_object,
                           parse_constant=lambda token: (_ for _ in ()).throw(ValueError(token)))
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise ValueError(f"invalid fidelity JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError("fidelity evidence must be a JSON object")
    return value


def load_report(data: bytes) -> FidelityReport:
    try:
        return FidelityReport.from_dict(_json_object(data))
    except (KeyError, TypeError, AttributeError, OverflowError) as exc:
        raise ValueError(f"malformed fidelity report: {exc}") from exc
