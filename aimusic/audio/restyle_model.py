"""Immutable provider-neutral records for the optional restyle boundary."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
import re
from typing import Any, Literal, Mapping, Protocol

from aimusic.audio.endpoint_admission import EndpointAdmissionDecision
from aimusic.audio.restyle_config import PROVIDER_CONTRACT


PROVIDER_REQUEST_SCHEMA = "aimusic.audio.restyle-request/1"
PROVIDER_ATTEMPT_SCHEMA = "aimusic.audio.restyle-attempt/1"
PROVIDER_RESULT_SCHEMA = "aimusic.audio.restyle-result/1"
PROVIDER_MODES = ("mock", "replay", "live")
ERROR_KINDS = ("invalid_request", "invalid_response", "authentication", "insufficient_credits",
               "moderation", "payload_too_large", "unprocessable_input",
               "rate_limit", "server", "transport")
MAX_DIAGNOSTIC = 512
_SHA = re.compile(r"[0-9a-f]{64}")
_TEXT = re.compile(r"[ -~]+")


def canonical_bytes(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":"),
                       ensure_ascii=True, allow_nan=False) + "\n").encode("utf-8")


def _sha(name: str, value: str) -> str:
    if not isinstance(value, str) or _SHA.fullmatch(value) is None:
        raise ValueError(f"{name} must be a lowercase SHA-256")
    return value


def _text(name: str, value: str, *, maximum: int = 160) -> str:
    if (not isinstance(value, str) or not value.strip() or len(value) > maximum
            or _TEXT.fullmatch(value) is None):
        raise ValueError(f"{name} must be bounded printable ASCII")
    return value


def _finite(name: str, value: Any, *, minimum: float = 0.0,
            maximum: float = 1_000_000.0) -> float:
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(float(value)) or not minimum <= float(value) <= maximum):
        raise ValueError(f"{name} must be finite and in [{minimum}, {maximum}]")
    return float(value)


@dataclass(frozen=True)
class PricingEstimate:
    version: str
    credits: float
    usd: float

    def __post_init__(self) -> None:
        _text("pricing version", self.version)
        object.__setattr__(self, "credits", _finite("credits", self.credits))
        object.__setattr__(self, "usd", _finite("usd", self.usd))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ProviderRequest:
    schema: str
    endpoint: str
    model: str
    contract_version: str
    mode: Literal["mock", "replay", "live"]
    prompt: str
    prompt_sha256: str
    chunk_sha256: str
    source_sha256: str
    source_size: int
    seed: int
    strength: float
    duration_seconds: float
    sample_rate: int
    channels: int
    expected_frames: int
    max_response_size: int
    output_format: Literal["wav"]
    price: PricingEstimate

    def __post_init__(self) -> None:
        if self.schema != PROVIDER_REQUEST_SCHEMA:
            raise ValueError("unsupported provider request schema")
        _text("endpoint", self.endpoint)
        _text("model", self.model)
        _text("contract_version", self.contract_version)
        if (self.endpoint != "stable_audio_a2a" or self.model != "stable-audio-2.5"
                or self.contract_version != PROVIDER_CONTRACT):
            raise ValueError("unsupported provider endpoint/model/contract")
        if self.mode not in PROVIDER_MODES:
            raise ValueError("unsupported provider mode")
        _text("prompt", self.prompt, maximum=800)
        _sha("prompt_sha256", self.prompt_sha256)
        _sha("chunk_sha256", self.chunk_sha256)
        _sha("source_sha256", self.source_sha256)
        if type(self.source_size) is not int or not 1 <= self.source_size <= 49_000_000:
            raise ValueError("source_size outside bounded range")
        if type(self.seed) is not int or not 0 <= self.seed <= 2**32 - 1:
            raise ValueError("seed outside uint32 range")
        object.__setattr__(self, "strength", _finite("strength", self.strength,
                                                     minimum=0.0, maximum=1.0))
        object.__setattr__(self, "duration_seconds",
                           _finite("duration_seconds", self.duration_seconds,
                                   minimum=0.001, maximum=190.0))
        if type(self.sample_rate) is not int or not 8_000 <= self.sample_rate <= 192_000:
            raise ValueError("sample_rate outside bounded range")
        if type(self.channels) is not int or not 1 <= self.channels <= 2:
            raise ValueError("channels outside bounded range")
        if type(self.expected_frames) is not int or not 1 <= self.expected_frames <= 36_480_000:
            raise ValueError("expected_frames outside bounded range")
        if abs(self.expected_frames / self.sample_rate - self.duration_seconds) > 1 / self.sample_rate:
            raise ValueError("expected_frames contradict duration_seconds")
        if type(self.max_response_size) is not int or not 44 <= self.max_response_size <= 100_000_000:
            raise ValueError("max_response_size outside bounded range")
        if self.output_format != "wav":
            raise ValueError("M3 accepts direct WAV output only")

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        return result

    def canonical_bytes(self) -> bytes:
        return canonical_bytes(self.to_dict())

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.canonical_bytes()).hexdigest()

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ProviderRequest":
        fields = tuple(cls.__dataclass_fields__)
        if set(data) != set(fields) or not isinstance(data["price"], Mapping):
            raise ValueError("invalid provider request fields")
        values = [data[field] for field in fields]
        values[-1] = PricingEstimate(**data["price"])
        return cls(*values)


@dataclass(frozen=True)
class ProviderAttempt:
    schema: str
    request_sha256: str
    number: int
    retry_of_sha256: str | None

    def __post_init__(self) -> None:
        if self.schema != PROVIDER_ATTEMPT_SCHEMA:
            raise ValueError("unsupported provider attempt schema")
        _sha("request_sha256", self.request_sha256)
        if type(self.number) is not int or not 1 <= self.number <= 32:
            raise ValueError("attempt number outside bounded range")
        if (self.number == 1) != (self.retry_of_sha256 is None):
            raise ValueError("only retries bind a previous attempt")
        if self.retry_of_sha256 is not None:
            _sha("retry_of_sha256", self.retry_of_sha256)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def sha256(self) -> str:
        return hashlib.sha256(canonical_bytes(self.to_dict())).hexdigest()


@dataclass(frozen=True)
class ProviderResponse:
    request_sha256: str
    attempt_sha256: str
    content_type: Literal["audio/wav", "audio/x-wav", "audio/wave"]
    size: int
    sha256: str
    elapsed_ms: float

    def __post_init__(self) -> None:
        _sha("request_sha256", self.request_sha256)
        _sha("attempt_sha256", self.attempt_sha256)
        if self.content_type not in ("audio/wav", "audio/x-wav", "audio/wave"):
            raise ValueError("response must be direct WAV audio")
        if type(self.size) is not int or not 1 <= self.size <= 512 * 1024**2:
            raise ValueError("response size outside bounded range")
        _sha("response sha256", self.sha256)
        object.__setattr__(self, "elapsed_ms", _finite("elapsed_ms", self.elapsed_ms,
                                                       maximum=3_600_000.0))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ProviderError:
    request_sha256: str
    attempt_sha256: str
    kind: str
    retryable: bool
    status_code: int | None
    diagnostic: str

    def __post_init__(self) -> None:
        _sha("request_sha256", self.request_sha256)
        _sha("attempt_sha256", self.attempt_sha256)
        if self.kind not in ERROR_KINDS:
            raise ValueError("unsupported provider error kind")
        if type(self.retryable) is not bool:
            raise ValueError("retryable must be boolean")
        if self.retryable != (self.kind in ("rate_limit", "server", "transport")):
            raise ValueError("retryable flag contradicts the canonical error kind")
        if self.status_code is not None and (type(self.status_code) is not int
                                              or not 100 <= self.status_code <= 599):
            raise ValueError("invalid HTTP status code")
        _text("diagnostic", self.diagnostic, maximum=MAX_DIAGNOSTIC)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ProviderResult:
    schema: str
    request_sha256: str
    attempt: ProviderAttempt
    response: ProviderResponse | None
    error: ProviderError | None

    def __post_init__(self) -> None:
        if self.schema != PROVIDER_RESULT_SCHEMA:
            raise ValueError("unsupported provider result schema")
        _sha("request_sha256", self.request_sha256)
        if self.attempt.request_sha256 != self.request_sha256:
            raise ValueError("attempt contradicts result request")
        if (self.response is None) == (self.error is None):
            raise ValueError("provider result requires exactly one response or error")
        evidence = self.response if self.response is not None else self.error
        if evidence is None or evidence.request_sha256 != self.request_sha256:
            raise ValueError("result evidence contradicts request")
        if evidence.attempt_sha256 != self.attempt.sha256:
            raise ValueError("result evidence contradicts attempt")

    def to_dict(self) -> dict[str, Any]:
        return {"schema": self.schema, "request_sha256": self.request_sha256,
                "attempt": self.attempt.to_dict(),
                "response": None if self.response is None else self.response.to_dict(),
                "error": None if self.error is None else self.error.to_dict()}

    def canonical_bytes(self) -> bytes:
        return canonical_bytes(self.to_dict())

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.canonical_bytes()).hexdigest()


class RestyleEndpoint(Protocol):
    """Injectable endpoint; implementations must enter through guarded admission."""

    def invoke(self, request: ProviderRequest, attempt: ProviderAttempt,
               source_wav: bytes, *,
               decision: EndpointAdmissionDecision, budget: Any,
               credential: str | None, allow_paid: bool) -> tuple[ProviderResult, bytes | None]: ...


__all__ = ["ERROR_KINDS", "MAX_DIAGNOSTIC", "PROVIDER_ATTEMPT_SCHEMA",
           "PROVIDER_MODES", "PROVIDER_REQUEST_SCHEMA", "PROVIDER_RESULT_SCHEMA",
           "PricingEstimate", "ProviderAttempt", "ProviderError", "ProviderRequest",
           "ProviderResponse", "ProviderResult", "RestyleEndpoint", "canonical_bytes"]
