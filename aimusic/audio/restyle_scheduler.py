"""Canonical private M3 scheduling; no cache, publication, or orchestrator effects.

Search points are chunk attempts. A complete CandidateGraph groups points with
one role/variant/strength/seed; only complete, independently scored graphs can
win. Reconstruction/scoring is an injected private callback, not a provider.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
import time
from typing import Any

from aimusic.audio.endpoint_admission import EndpointAdmissionPolicy
from aimusic.audio.restyle_admission import evaluate_restyle_admission
from aimusic.audio.restyle_budget import BudgetExhausted, PersistentBudgetLedger
from aimusic.audio.restyle_budget_model import BudgetSnapshot, micro_usd
from aimusic.audio.restyle_config import SelectionConfig
from aimusic.audio.restyle_model import (
    PROVIDER_ATTEMPT_SCHEMA, ProviderAttempt, RestyleEndpoint, canonical_bytes,
)
from aimusic.audio.restyle_reconstruction import ReturnedChunk, source_chunk_wav
from aimusic.audio.restyle_retry import RetryPolicy
from aimusic.audio.restyle_scoring import (
    CandidateAssessment, CandidateGraph, source_material_evidence,
)
from aimusic.audio.restyle_selection import (
    CANDIDATE_SCHEMA, CandidateEvidence, MetricValue, SearchPlan, SearchPoint,
    SelectionResult, select_candidates,
)

SCHEDULE_SCHEMA = "aimusic.audio.restyle-schedule/1"
AssessCandidate = Callable[[CandidateGraph, tuple[ReturnedChunk, ...]], CandidateAssessment]
_PointKey = tuple[str, str, int, float, int]


@dataclass(frozen=True)
class ScheduleResult:
    """Digest-only diagnostics plus private winning evidence; never a publication.

    On no_candidate, selection and winners are empty even if some roles passed.
    The complete persistent ledger remains authoritative for uncertain attempts.
    """

    search_sha256: str
    stop_reason: str
    selection: SelectionResult | None
    missing_roles: tuple[str, ...]
    visited_points: tuple[str, ...]
    diagnostics: tuple[tuple[str, str], ...]
    admitted: tuple[CandidateEvidence, ...]
    budget: BudgetSnapshot
    winners: tuple[CandidateAssessment, ...] = field(repr=False)

    @property
    def completion_reason(self) -> str:
        return self.stop_reason if self.selection is not None else "no_candidate"

    def to_dict(self) -> dict[str, Any]:
        return {"schema": SCHEDULE_SCHEMA, "search_sha256": self.search_sha256,
                "completion_reason": self.completion_reason, "stop_reason": self.stop_reason,
                "selection": None if self.selection is None else self.selection.to_dict(),
                "missing_roles": list(self.missing_roles), "visited_points": list(self.visited_points),
                "diagnostics": [{"identity": identity, "reason": reason} for identity, reason in self.diagnostics],
                "admitted": [item.to_dict() for item in self.admitted], "budget": self.budget.to_dict()}

    def canonical_bytes(self) -> bytes:
        return canonical_bytes(self.to_dict())


def _point_key(point: SearchPoint) -> _PointKey:
    return (point.role, point.chunk_sha256, point.prompt_variant, point.strength, point.seed)


def _inventory(search: SearchPlan, candidates: Sequence[CandidateGraph],
               roles: tuple[str, ...]) -> dict[_PointKey, tuple[CandidateGraph, int]]:
    """Validate the entire declared inventory, including source gates, before effects."""
    search.__post_init__()
    if (not roles or len(roles) > 64 or roles != tuple(sorted(set(roles)))
            or {point.role for point in search.points} != set(roles)):
        raise ValueError("required roles must exactly cover the canonical search")
    if not 1 <= len(candidates) <= 4096:
        raise ValueError("candidate graph inventory outside bound")
    expected = {_point_key(point) for point in search.points}
    if len(expected) != len(search.points):
        raise ValueError("search repeats a semantic point")
    work: dict[_PointKey, tuple[CandidateGraph, int]] = {}
    sources: dict[str, tuple[str, str, str]] = {}
    for candidate in candidates:
        candidate.validate()
        role = candidate.source_ref.role
        assert role is not None
        source = (candidate.source.sha256, candidate.source_path, candidate.plan.sha256)
        if sources.setdefault(role, source) != source:
            raise ValueError("role candidates changed admitted source or structural plan")
        variants = {(prompt.variant.index, request.strength, request.seed)
                    for prompt, request in zip(candidate.prompts, candidate.requests)}
        if len(variants) != 1:
            raise ValueError("candidate chunks must share one search variant/strength/seed")
        for index, (prompt, request) in enumerate(zip(candidate.prompts, candidate.requests)):
            key = (role, request.chunk_sha256, prompt.variant.index, request.strength, request.seed)
            if key not in expected or key in work:
                raise ValueError("candidate graph inventory contradicts enumerated search")
            work[key] = candidate, index
    if set(work) != expected:
        raise ValueError("candidate graph inventory omits enumerated search points")
    return work


def _selection_evidence(assessment: CandidateAssessment, candidate: CandidateGraph,
                        reserved_micro_usd: int, config: SelectionConfig) -> CandidateEvidence | None:
    assessment.__post_init__()  # Revalidate retained report with both scoring validators.
    if assessment.graph_sha256 != candidate.sha256:
        raise ValueError("assessment belongs to another candidate graph")
    if not assessment.admitted:
        return None
    measured = {name: (value, higher) for name, value, higher in assessment.metrics}
    names = {"notes_f1": "notes", "rhythm_f": "rhythm", "tuning_cents_p95": "tuning"}
    if set(measured) != set(names.values()):
        # Never invent a tuning measurement for direct-12/not-applicable evidence.
        return None
    metrics = tuple(MetricValue(name, "higher" if measured[names[name]][1] else "lower",
                                measured[names[name]][0], "pass") for name in config.metric_order)
    return CandidateEvidence(CANDIDATE_SCHEMA, assessment.sha256, candidate.source_ref.role or "unknown",
                             metrics, reserved_micro_usd / 1_000_000, True)


def schedule_candidates(search: SearchPlan, candidates: Sequence[CandidateGraph], *,
                        required_roles: Sequence[str], endpoint: RestyleEndpoint,
                        ledger: PersistentBudgetLedger, admission_policy: EndpointAdmissionPolicy,
                        selection_config: SelectionConfig, assess: AssessCandidate,
                        retry_policy: RetryPolicy = RetryPolicy(), credential: str | None = None,
                        allow_paid: bool = False, wait: Callable[[float], None] = time.sleep) -> ScheduleResult:
    """Visit exact enumeration order, stopping at the first non-fitting reservation.

    The endpoint protocol owns invoke_guarded_endpoint and persistent completion;
    passing the ledger (not a counter) binds every attempt before provider entry.
    Reevaluate source admission for every retry. Unexpected errors propagate with
    conservative reservations intact, never becoming a successful partial run.
    """
    roles = tuple(required_roles)
    admission_policy.__post_init__()
    selection_config.__post_init__()
    retry_policy.__post_init__()
    if not isinstance(ledger, PersistentBudgetLedger):
        raise TypeError("scheduler requires the persistent budget ledger")
    work = _inventory(search, candidates, roles)
    chunks: dict[str, dict[int, ReturnedChunk]] = {}
    costs: dict[str, int] = {}
    admitted: list[CandidateEvidence] = []
    best: dict[str, CandidateAssessment] = {}
    visited: list[str] = []
    diagnostics: list[tuple[str, str]] = []
    stop = "search_complete"
    for point in search.points:
        candidate, index = work[_point_key(point)]
        identity = candidate.sha256
        request = candidate.requests[index]
        material = source_material_evidence(candidate.source, candidate.source_path)
        source = dict(candidate.source.inputs)[candidate.source_path]
        payload = source_chunk_wav(source, candidate.plan, index, channels=request.channels)
        visited.append(point.sha256)
        previous: str | None = None
        returned: ReturnedChunk | None = None
        for number in range(1, retry_policy.max_attempts + 1):
            decision = evaluate_restyle_admission(admission_policy, material, candidate.plan, index, request)
            if not decision.admitted:
                diagnostics.append((point.sha256, "admission_denied"))
                break
            if number > 1:
                wait(retry_policy.delays_sec[number - 2])
            attempt = ProviderAttempt(PROVIDER_ATTEMPT_SCHEMA, request.sha256, number, previous)
            try:
                result, audio = endpoint.invoke(request, attempt, payload, decision=decision, budget=ledger,
                                                credential=credential, allow_paid=allow_paid)
            except BudgetExhausted:
                stop = "budget_limited"
                diagnostics.append((point.sha256, "budget_exhausted"))
                break
            result.__post_init__()
            if result.attempt != attempt or result.request_sha256 != request.sha256:
                raise ValueError("endpoint returned a different attempt")
            # Ensure a conforming adapter durably completed this exact attempt.
            rows = [row for row in ledger.snapshot().reservations if row.attempt_sha256 == attempt.sha256]
            if len(rows) != 1 or rows[0].result_sha256 != result.sha256:
                raise ValueError("endpoint result lacks its completed persistent reservation")
            costs[identity] = costs.get(identity, 0) + micro_usd(request.price.usd)
            if result.response is not None:
                if audio is None:
                    raise ValueError("successful endpoint result omitted its audio")
                returned = ReturnedChunk(index, request, result.response, audio)
                break
            previous = attempt.sha256
            if result.error is None or result.error.kind not in retry_policy.retryable_kinds:
                break
        if stop == "budget_limited":
            break
        if returned is None:
            diagnostics.append((point.sha256, "no_chunk_candidate"))
            continue
        retained = chunks.setdefault(identity, {})
        retained[index] = returned
        if len(retained) != len(candidate.requests):
            continue
        assessment = assess(candidate, tuple(retained[i] for i in range(len(candidate.requests))))
        del chunks[identity]
        evidence = _selection_evidence(assessment, candidate, costs[identity], selection_config)
        if evidence is None:
            diagnostics.append((identity, "candidate_not_selectable"))
            continue
        admitted.append(evidence)
        role_selection = select_candidates([item for item in admitted if item.role == point.role],
                                           required_roles=(point.role,), config=selection_config)
        if role_selection.selected[0].candidate_sha256 == assessment.sha256:
            best[point.role] = assessment  # Drop losing private audio, not its canonical evidence.
    missing = tuple(role for role in roles if role not in best)
    selection = None if missing else select_candidates(admitted, required_roles=roles,
                                                        config=selection_config, completion_reason=stop)
    return ScheduleResult(search.sha256, stop, selection, missing, tuple(visited), tuple(diagnostics),
                          tuple(sorted(admitted, key=lambda item: item.candidate_sha256)), ledger.snapshot(),
                          () if missing else tuple(best[role] for role in roles))


__all__ = ["SCHEDULE_SCHEMA", "ScheduleResult", "schedule_candidates"]
