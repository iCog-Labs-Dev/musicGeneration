"""Fail-closed policy before optional endpoint effects.

This module does not select a provider, read media, create cache entries, stage
outputs, or publish files.  It turns already-established tuning evidence into an
immutable decision, then offers the only callback seam for optional endpoints.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Literal, Protocol, TypeVar

from aimusic.audio.scoring.tuning_check import ToneWindow, TuningReport


MaterialKind = Literal[
    "direct_12",
    "controlled_microtonal",
    "mts",
    "mpe",
    "event_only",
    "unmeasured",
]

_DENIAL_REASONS: dict[str, str] = {
    "mts": "mts_renderer_uncertified",
    "mpe": "mpe_frequency_unmeasured",
    "event_only": "event_only_frequency_unmeasured",
    "unmeasured": "tuning_evidence_unmeasured",
}


@dataclass(frozen=True)
class EndpointAdmissionPolicy:
    """Effective policy snapshot; microtonal endpoint use is opt-in."""

    allow_microtonal_diffusion: bool = False

    def __post_init__(self) -> None:
        if type(self.allow_microtonal_diffusion) is not bool:
            raise ValueError("edo.allow_microtonal_diffusion must be a boolean")

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> "EndpointAdmissionPolicy":
        if not isinstance(config, Mapping):
            raise ValueError("effective audio config must be a mapping")
        edo = config.get("edo", {})
        if not isinstance(edo, Mapping):
            raise ValueError("effective audio config edo must be a mapping")
        value = edo.get("allow_microtonal_diffusion", False)
        if type(value) is not bool:
            raise ValueError("edo.allow_microtonal_diffusion must be a boolean")
        return cls(value)


@dataclass(frozen=True)
class EndpointMaterial:
    """Established tuning class and exact controlled target definitions."""

    kind: MaterialKind
    required_windows: tuple[ToneWindow, ...] = ()
    sample_rate: int | None = None

    def __post_init__(self) -> None:
        allowed = {"direct_12", "controlled_microtonal", "mts", "mpe", "event_only", "unmeasured"}
        if self.kind not in allowed:
            raise ValueError(f"unsupported endpoint material kind: {self.kind!r}")
        if (not isinstance(self.required_windows, tuple)
                or not all(isinstance(window, ToneWindow) for window in self.required_windows)):
            raise ValueError("required_windows must be a tuple of ToneWindow values")
        for window in self.required_windows:
            window.__post_init__()
        names = tuple(window.name for window in self.required_windows if not window.percussion)
        if len(names) != len(set(names)):
            raise ValueError("required pitched window names must be unique")
        if self.kind == "controlled_microtonal":
            if not names:
                raise ValueError("controlled microtonal material requires pitched tuning windows")
            if type(self.sample_rate) is not int or self.sample_rate <= 0:
                raise ValueError("controlled microtonal material requires a positive sample_rate")
        elif self.required_windows or self.sample_rate is not None:
            raise ValueError(f"{self.kind} material cannot declare controlled tuning evidence")


@dataclass(frozen=True)
class EndpointAdmissionDecision:
    """Pure policy result; admission is not proof that later policies passed."""

    admitted: bool
    reason: str
    evidence_kind: str
    evidence_failures: tuple[str, ...] = ()

    request_sha256: str | None = None
    source_evidence_sha256: str | None = None

    def __post_init__(self) -> None:
        if type(self.admitted) is not bool:
            raise ValueError("admitted must be boolean")
        for value in (self.request_sha256, self.source_evidence_sha256):
            if value is not None and (not isinstance(value, str) or len(value) != 64
                                      or any(c not in "0123456789abcdef" for c in value)):
                raise ValueError("admission identity must be lowercase SHA-256")
        if (self.request_sha256 is None) != (self.source_evidence_sha256 is None):
            raise ValueError("bound admission requires request and source evidence identities")

    def require_admitted(self) -> None:
        self.__post_init__()
        if not self.admitted:
            raise EndpointAdmissionError(self)


class EndpointAdmissionError(RuntimeError):
    def __init__(self, decision: EndpointAdmissionDecision):
        self.decision = decision
        detail = "; ".join(decision.evidence_failures)
        super().__init__(decision.reason + (f": {detail}" if detail else ""))


def _decision(admitted: bool, reason: str, evidence_kind: str,
              failures: tuple[str, ...] = ()) -> EndpointAdmissionDecision:
    return EndpointAdmissionDecision(admitted, reason, evidence_kind, failures)


def evaluate_endpoint_admission(
    policy: EndpointAdmissionPolicy,
    material: EndpointMaterial,
    report: TuningReport | None = None,
) -> EndpointAdmissionDecision:
    """Evaluate tuning integrity without performing or preparing any effect."""
    if not isinstance(policy, EndpointAdmissionPolicy):
        raise TypeError("policy must be EndpointAdmissionPolicy")
    if not isinstance(material, EndpointMaterial):
        raise TypeError("material must be EndpointMaterial")
    policy.__post_init__()
    material.__post_init__()

    if material.kind == "direct_12":
        return _decision(True, "admitted_12_edo", "direct_12")
    if material.kind in _DENIAL_REASONS:
        return _decision(False, _DENIAL_REASONS[material.kind], "unmeasured")
    if not policy.allow_microtonal_diffusion:
        return _decision(False, "microtonal_diffusion_disabled", "policy")
    if report is None:
        return _decision(False, "tuning_evidence_missing", "missing")
    if not isinstance(report, TuningReport):
        raise TypeError("report must be TuningReport or None")
    if not report.controlled:
        return _decision(False, "tuning_evidence_unmeasured", "unmeasured")
    try:
        report.__post_init__()
        failures = report.failures
        measured_windows = tuple(row.window for row in report.windows)
        complete = (
            report.sample_rate == material.sample_rate
            and len(measured_windows) == len(set(measured_windows))
            and set(measured_windows) == set(material.required_windows)
        )
    except (ArithmeticError, ValueError) as exc:
        return _decision(False, "tuning_evidence_failed", "controlled_monophonic_audio", (str(exc),))
    if not complete:
        return _decision(False, "tuning_evidence_incomplete", "controlled_monophonic_audio", failures)
    if failures:
        return _decision(False, "tuning_evidence_failed", "controlled_monophonic_audio", failures)
    return _decision(True, "admitted_controlled_microtonal", "controlled_monophonic_audio")


class _Budget(Protocol):
    def record(self, *, calls: int = 1, usd: float = 0.0) -> None: ...


_Result = TypeVar("_Result")


def invoke_guarded_endpoint(
    decision: EndpointAdmissionDecision,
    *,
    budget: _Budget,
    endpoint: Callable[[], _Result],
    calls: int = 1,
    usd: float = 0.0,
) -> _Result:
    """Require admission, then reserve budget before invoking a local callback.

    The callback is intentionally provider-neutral. Cache, staging, and
    publication work belongs after this seam and therefore cannot occur on a
    denied decision.
    """
    if not isinstance(decision, EndpointAdmissionDecision):
        raise TypeError("decision must be EndpointAdmissionDecision")
    decision.require_admitted()
    budget.record(calls=calls, usd=usd)
    return endpoint()
