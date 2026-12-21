"""Deterministic retry scheduling outside provider HTTP clients."""
from __future__ import annotations

from dataclasses import dataclass
import math
import time
from collections.abc import Callable
from typing import Any

from aimusic.audio.chunking import ChunkPlan
from aimusic.audio.endpoint_admission import EndpointAdmissionDecision, EndpointAdmissionPolicy
from aimusic.audio.restyle_admission import (
    SourceMaterialEvidence, evaluate_restyle_admission, validate_source_chunk_wav,
)
from aimusic.audio.restyle_model import (
    PROVIDER_ATTEMPT_SCHEMA, ProviderAttempt, ProviderRequest, ProviderResult,
    RestyleEndpoint,
)


RETRYABLE_KINDS = ("rate_limit", "server", "transport")


@dataclass(frozen=True)
class RetryPolicy:
    max_attempts: int = 1
    retryable_kinds: tuple[str, ...] = RETRYABLE_KINDS
    delays_sec: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        if type(self.max_attempts) is not int or not 1 <= self.max_attempts <= 32:
            raise ValueError("max_attempts outside bounded range")
        object.__setattr__(self, "retryable_kinds", tuple(self.retryable_kinds))
        if (len(self.retryable_kinds) != len(set(self.retryable_kinds))
                or any(kind not in RETRYABLE_KINDS for kind in self.retryable_kinds)):
            raise ValueError("retryable kinds must be unique canonical transient classes")
        delays = self.delays_sec or (0.0,) * (self.max_attempts - 1)
        if (len(delays) != self.max_attempts - 1
                or any(type(value) not in (int, float)
                       or not math.isfinite(float(value)) or not 0 <= value <= 60
                       for value in delays)):
            raise ValueError("retry delays must be finite and match max_attempts - 1")
        object.__setattr__(self, "delays_sec", tuple(float(value) for value in delays))


@dataclass(frozen=True)
class RetryOutcome:
    results: tuple[ProviderResult, ...]
    payload: bytes | None

    def __post_init__(self) -> None:
        object.__setattr__(self, "results", tuple(self.results))
        if not self.results or len(self.results) > 32:
            raise ValueError("retry outcome requires bounded results")
        if self.payload is not None and self.results[-1].response is None:
            raise ValueError("failed retry outcome cannot retain provider payload")
        if self.payload is None and self.results[-1].response is not None:
            raise ValueError("successful retry outcome requires provider payload")


def invoke_with_retries(endpoint: RestyleEndpoint, request: ProviderRequest,
                        source_wav: bytes, *, decision: EndpointAdmissionDecision,
                        budget: Any, credential: str | None, allow_paid: bool,
                        policy: RetryPolicy,
                        wait: Callable[[float], None] = time.sleep) -> RetryOutcome:
    """Invoke in attempt order; each adapter entry performs its own reservation."""
    results: list[ProviderResult] = []
    previous: str | None = None
    for number in range(1, policy.max_attempts + 1):
        if number > 1:
            wait(policy.delays_sec[number - 2])
        attempt = ProviderAttempt(PROVIDER_ATTEMPT_SCHEMA, request.sha256,
                                  number, previous)
        result, payload = endpoint.invoke(
            request, attempt, source_wav, decision=decision, budget=budget,
            credential=credential, allow_paid=allow_paid)
        results.append(result)
        if result.response is not None:
            return RetryOutcome(tuple(results), payload)
        if result.error is None or result.error.kind not in policy.retryable_kinds:
            return RetryOutcome(tuple(results), None)
        previous = attempt.sha256
    return RetryOutcome(tuple(results), None)


def invoke_source_with_retries(
        endpoint: RestyleEndpoint, request: ProviderRequest, source_wav: bytes, *,
        source: SourceMaterialEvidence, plan: ChunkPlan, chunk_index: int, full_source_wav: bytes,
        admission_policy: EndpointAdmissionPolicy, budget: Any,
        credential: str | None, allow_paid: bool, policy: RetryPolicy) -> RetryOutcome:
    """Validate captured full-source bytes and the submitted chunk before admission."""
    validate_source_chunk_wav(source, plan, chunk_index, request, source_wav, full_source_wav=full_source_wav)
    decision = evaluate_restyle_admission(admission_policy, source, plan, chunk_index, request)
    decision.require_admitted()
    return invoke_with_retries(endpoint, request, source_wav, decision=decision,
                               budget=budget, credential=credential, allow_paid=allow_paid, policy=policy)


__all__ = ["RETRYABLE_KINDS", "RetryOutcome", "RetryPolicy", "invoke_with_retries", "invoke_source_with_retries"]
