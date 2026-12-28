"""Guarded Stable Audio audio-to-audio HTTP adapter."""
from __future__ import annotations

import hashlib
import time
from typing import Any, Callable

from aimusic.audio.endpoint_admission import (
    EndpointAdmissionDecision, invoke_guarded_endpoint,
)
from aimusic.audio.restyle_budget import PersistentBudgetLedger
from aimusic.audio.restyle_model import (
    PROVIDER_RESULT_SCHEMA, ProviderAttempt, ProviderError, ProviderRequest,
    ProviderResponse, ProviderResult,
)
from aimusic.audio.restyle_wave import validate_returned_wav
from aimusic.audio.restyle_offline import replay_active


STABILITY_HOST = "api.stability.ai"
STABILITY_A2A_URL = "https://api.stability.ai/v2beta/audio/stable-audio-2/audio-to-audio"


class StableAudioEndpoint:
    """Synchronous bounded adapter with injected transport for mock/replay modes."""

    def __init__(self, *, transport: Any = None, timeout_seconds: float = 60.0,
                 clock: Callable[[], float] = time.monotonic) -> None:
        if not 0 < timeout_seconds <= 600:
            raise ValueError("timeout_seconds outside bounded range")
        self._transport = transport
        self._timeout = float(timeout_seconds)
        self._clock = clock

    def invoke(self, request: ProviderRequest, attempt: ProviderAttempt,
               source_wav: bytes, *, decision: EndpointAdmissionDecision,
               budget: Any, credential: str | None,
               allow_paid: bool) -> tuple[ProviderResult, bytes | None]:
        request.__post_init__()
        if decision.request_sha256 is not None and decision.request_sha256 != request.sha256:
            raise ValueError("admission belongs to another provider request")
        attempt.__post_init__()
        if attempt.request_sha256 != request.sha256:
            raise ValueError("attempt does not bind the supplied request")
        if (len(source_wav) != request.source_size
                or hashlib.sha256(source_wav).hexdigest() != request.source_sha256):
            raise ValueError("source WAV contradicts provider request")
        if request.mode == "live":
            if request.duration_seconds < 6.0:
                raise ValueError("live provider duration is below the contract minimum")
            if not isinstance(credential, str) or not credential.strip() or not allow_paid:
                raise PermissionError("live restyle requires credential and paid-call authorization")
        else:
            if request.mode == "replay" and request.duration_seconds < 6.0:
                raise ValueError("replay request duration is below the recorded contract minimum")
            if credential is not None or allow_paid:
                raise ValueError("mock/replay modes forbid live authorization material")
            if self._transport is None:
                raise RuntimeError(f"{request.mode} mode requires an injected offline transport")
            if request.mode == "mock" and type(self._transport).__name__ != "MockTransport":
                raise RuntimeError("mock mode requires the explicit in-process MockTransport")
            if request.mode == "replay" and not replay_active():
                raise RuntimeError("replay mode requires an active validated cassette context")
        bound_budget = budget.for_attempt(request, attempt) if isinstance(budget, PersistentBudgetLedger) else budget
        return invoke_guarded_endpoint(
            decision, budget=bound_budget, calls=1, usd=request.price.usd,
            endpoint=lambda: self._invoke_reserved(request, attempt, source_wav,
                                                   credential=credential, budget=budget),
        )

    def _invoke_reserved(self, request: ProviderRequest, attempt: ProviderAttempt,
                         source_wav: bytes, *, credential: str | None,
                         budget: Any) -> tuple[ProviderResult, bytes | None]:
        result, payload = self._invoke_http(request, attempt, source_wav, credential=credential)
        if isinstance(budget, PersistentBudgetLedger):
            budget.complete(result)
        return result, payload

    def _invoke_http(self, request: ProviderRequest, attempt: ProviderAttempt,
                     source_wav: bytes, *,
                     credential: str | None) -> tuple[ProviderResult, bytes | None]:
        import httpx

        headers = {"accept": "audio/*"}
        if credential is not None:
            headers["authorization"] = f"Bearer {credential}"
        data = {"prompt": request.prompt, "output_format": "wav",
                "duration": f"{request.duration_seconds:.6f}",
                "model": request.model, "seed": str(request.seed),
                "strength": f"{request.strength:.6f}"}
        files = {"audio": ("source.wav", source_wav, "audio/wav")}
        started = self._clock()
        try:
            with httpx.Client(transport=self._transport, timeout=self._timeout,
                              follow_redirects=False, trust_env=False) as client:
                with client.stream("POST", STABILITY_A2A_URL, data=data, files=files,
                                   headers=headers) as response:
                    content_type = response.headers.get("content-type", "").split(";", 1)[0].lower()
                    elapsed_ms = max(0.0, (self._clock() - started) * 1000.0)
                    try:
                        body = self._bounded_body(response, request.max_response_size)
                    except ValueError:
                        return self._invalid_response(request, attempt,
                                                      "response_size_invalid"), None
                    if response.status_code != 200:
                        return self._error_result(request, attempt, response.status_code,
                                                  body, elapsed_ms), None
                    try:
                        evidence = validate_returned_wav(
                            body, sample_rate=request.sample_rate, channels=request.channels,
                            expected_frames=request.expected_frames,
                            tolerance_frames=max(1, round(request.sample_rate * .02)),
                            max_size=request.max_response_size)
                        provider_response = ProviderResponse(
                            request.sha256, attempt.sha256, content_type, evidence.size,
                            evidence.sha256, elapsed_ms)
                    except ValueError:
                        return self._invalid_response(request, attempt,
                                                      "wav_contract_invalid"), None
                    return ProviderResult(PROVIDER_RESULT_SCHEMA, request.sha256,
                                          attempt, provider_response, None), body
        except httpx.HTTPError:
            elapsed_ms = max(0.0, (self._clock() - started) * 1000.0)
            error = ProviderError(request.sha256, attempt.sha256, "transport", True,
                                  None, "transport")
            return ProviderResult(PROVIDER_RESULT_SCHEMA, request.sha256,
                                  attempt, None, error), None

    def _bounded_body(self, response: Any, maximum: int) -> bytes:
        body = bytearray()
        for chunk in response.iter_bytes():
            if len(body) + len(chunk) > maximum:
                raise ValueError("provider response exceeds configured byte bound")
            body.extend(chunk)
        return bytes(body)

    def _error_result(self, request: ProviderRequest, attempt: ProviderAttempt,
                      status: int, body: bytes, elapsed_ms: float) -> ProviderResult:
        del elapsed_ms  # Timing belongs to successful response evidence in schema v1.
        kind = self._error_kind(status, body)
        diagnostic = f"{kind} (HTTP {status})"
        error = ProviderError(request.sha256, attempt.sha256, kind,
                              kind in ("rate_limit", "server", "transport"),
                              status, diagnostic)
        return ProviderResult(PROVIDER_RESULT_SCHEMA, request.sha256,
                              attempt, None, error)

    def _invalid_response(self, request: ProviderRequest, attempt: ProviderAttempt,
                          code: str) -> ProviderResult:
        del code  # Retain only the same categorical diagnostic as failed caches.
        error = ProviderError(request.sha256, attempt.sha256, "invalid_response",
                              False, 200, "invalid_response (HTTP 200)")
        return ProviderResult(PROVIDER_RESULT_SCHEMA, request.sha256,
                              attempt, None, error)

    def _error_kind(self, status: int, body: bytes) -> str:
        lowered = body[:512].lower()
        if status in (401, 403):
            return "authentication"
        if status == 402 or b"credit" in lowered:
            return "insufficient_credits"
        if status == 413:
            return "payload_too_large"
        if status == 422:
            return "unprocessable_input"
        if status == 429:
            return "rate_limit"
        if status >= 500:
            return "server"
        if b"moderation" in lowered or b"content filter" in lowered:
            return "moderation"
        return "invalid_request"

__all__ = ["STABILITY_A2A_URL", "STABILITY_HOST", "StableAudioEndpoint"]
