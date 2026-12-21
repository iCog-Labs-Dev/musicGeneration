"""Pure, bounded M3 settings; no provider, filesystem, or credential access."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields
import hashlib
import json
import math
import re
from typing import Any, Literal, TypeVar

from aimusic.audio.scoring.profile import FidelityProfile, load_fidelity_profile

RestyleMode = Literal["mock", "replay", "live"]
PROVIDER_URL = "https://api.stability.ai/v2beta/audio/stable-audio-2/audio-to-audio"
PROVIDER_CONTRACT = "stable-audio-2-a2a/2026-12-21"
SELECTION_POLICY = "bounded_fidelity_lexicographic_v1"
METRIC_ORDER = ("notes_f1", "rhythm_f", "tuning_cents_p95")
METRIC_DIRECTIONS = ("higher", "higher", "lower")
CONFIG_SCHEMA = "aimusic.restyle-config/1"
MAX_CONFIG_BYTES = 65536


def _integer(name: str, value: Any, low: int, high: int) -> None:
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{name} must be an integer in [{low}, {high}]")


def _number(name: str, value: Any, low: float, high: float) -> float:
    if type(value) not in (int, float) or not low <= value <= high:
        raise ValueError(f"{name} must be finite and in [{low}, {high}]")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite")
    return 0.0 if result == 0 else result


def _sequence(name: str, value: Any, maximum: int) -> tuple[Any, ...]:
    if not isinstance(value, (list, tuple)) or not 1 <= len(value) <= maximum:
        raise ValueError(f"{name} must be a nonempty sequence of at most {maximum} values")
    if any(value.count(item) != 1 for item in value):
        raise ValueError(f"{name} contains duplicate values")
    return tuple(value)


@dataclass(frozen=True)
class ProviderConfig:
    endpoint: str
    model: str
    contract_version: str
    output_format: str
    min_duration_sec: float
    max_duration_sec: float
    max_request_bytes: int
    max_response_bytes: int
    timeout_sec: float
    price_estimate_version: str
    estimated_credits_per_call: float
    estimated_usd_per_call: float

    def __post_init__(self) -> None:
        if (self.endpoint != PROVIDER_URL or self.model != "stable-audio-2.5"
                or self.contract_version != PROVIDER_CONTRACT or self.output_format != "wav"):
            raise ValueError("unsupported Stable Audio endpoint/model/contract/output format")
        for name, low, high in (("min_duration_sec", 6, 190), ("max_duration_sec", 6, 190),
                               ("timeout_sec", 1, 600), ("estimated_credits_per_call", 8, 1000),
                               ("estimated_usd_per_call", 0.000001, 100)):
            object.__setattr__(self, name, _number(name, getattr(self, name), low, high))
        if self.min_duration_sec > self.max_duration_sec:
            raise ValueError("provider duration bounds are contradictory")
        _integer("max_request_bytes", self.max_request_bytes, 1024, 49_000_000)
        _integer("max_response_bytes", self.max_response_bytes, 1024, 100_000_000)
        if not isinstance(self.price_estimate_version, str) or not re.fullmatch(
            r"local-estimate/[1-9][0-9]{0,3}", self.price_estimate_version
        ):
            raise ValueError("unsupported price_estimate_version")


@dataclass(frozen=True)
class PromptConfig:
    template_version: str
    max_positive_chars: int
    max_negative_chars: int
    odd_meter_negative: str

    def __post_init__(self) -> None:
        if self.template_version != "musical-facts/1":
            raise ValueError("unsupported prompt template_version")
        _integer("max_positive_chars", self.max_positive_chars, 1, 10000)
        _integer("max_negative_chars", self.max_negative_chars, 1, 10000)
        if self.max_positive_chars + self.max_negative_chars > 10000:
            raise ValueError("combined prompt bounds exceed provider prompt limit")
        if self.odd_meter_negative != "four-on-the-floor":
            raise ValueError("unsupported odd_meter_negative constraint")
        if len(self.odd_meter_negative) > self.max_negative_chars:
            raise ValueError("negative constraint exceeds prompt bound")


@dataclass(frozen=True)
class ChunkConfig:
    max_duration_sec: float
    max_chunks: int
    overlap_bars: int
    seam_on_boundary_lvl: int
    duration_tolerance_sec: float
    channel_policy: str

    def __post_init__(self) -> None:
        for name, low, high in (("max_duration_sec", 6, 190), ("duration_tolerance_sec", 0, 1)):
            object.__setattr__(self, name, _number(name, getattr(self, name), low, high))
        _integer("max_chunks", self.max_chunks, 1, 128)
        _integer("overlap_bars", self.overlap_bars, 0, 8)
        _integer("seam_on_boundary_lvl", self.seam_on_boundary_lvl, 0, 16)
        if self.channel_policy != "preserve":
            raise ValueError("unsupported channel_policy; conversion is not implicit")


@dataclass(frozen=True)
class SearchConfig:
    strength_grid: tuple[float, ...]
    prompt_variants: tuple[int, ...]
    seeds: tuple[int, ...]
    max_candidates: int

    def __post_init__(self) -> None:
        strengths = _sequence("strength_grid", self.strength_grid, 16)
        variants = _sequence("prompt_variants", self.prompt_variants, 8)
        seeds = _sequence("seeds", self.seeds, 32)
        object.__setattr__(self, "strength_grid", tuple(_number("strength", x, .01, 1) for x in strengths))
        for value in variants:
            _integer("prompt variant", value, 0, 7)
        for value in seeds:
            # Zero requests provider randomness, so it is not a reproducible seed.
            _integer("seed", value, 1, 4294967294)
        object.__setattr__(self, "prompt_variants", variants)
        object.__setattr__(self, "seeds", seeds)
        _integer("max_candidates", self.max_candidates, 1, 4096)
        if len(strengths) * len(variants) * len(seeds) > self.max_candidates:
            raise ValueError("search product exceeds max_candidates")


@dataclass(frozen=True)
class RetryConfig:
    max_attempts: int
    delays_sec: tuple[float, ...]
    retryable_errors: tuple[str, ...]

    def __post_init__(self) -> None:
        _integer("max_attempts", self.max_attempts, 1, 5)
        if not isinstance(self.delays_sec, (list, tuple)) or len(self.delays_sec) != self.max_attempts - 1:
            raise ValueError("delays_sec must contain exactly max_attempts - 1 delays")
        delays = tuple(_number("retry delay", x, 0, 60) for x in self.delays_sec)
        if tuple(sorted(delays)) != delays:
            raise ValueError("retry delays must be nondecreasing")
        object.__setattr__(self, "delays_sec", delays)
        errors = _sequence("retryable_errors", self.retryable_errors, 3)
        if any(x not in ("transport", "rate_limit", "server") for x in errors):
            raise ValueError("unsupported retryable error")
        object.__setattr__(self, "retryable_errors", errors)


@dataclass(frozen=True)
class BudgetConfig:
    max_endpoint_calls: int
    max_usd_estimate: float

    def __post_init__(self) -> None:
        _integer("max_endpoint_calls", self.max_endpoint_calls, 0, 10000)
        object.__setattr__(self, "max_usd_estimate", _number("max_usd_estimate", self.max_usd_estimate, 0, 1000))


@dataclass(frozen=True)
class SelectionConfig:
    policy: str
    metric_order: tuple[str, ...]
    directions: tuple[str, ...]

    def __post_init__(self) -> None:
        order = _sequence("metric_order", self.metric_order, 3)
        if self.policy != SELECTION_POLICY or order != METRIC_ORDER:
            raise ValueError("selection requires the canonical supported metric order and policy")
        if not isinstance(self.directions, (list, tuple)) or tuple(self.directions) != METRIC_DIRECTIONS:
            raise ValueError("selection metric directions are contradictory")
        object.__setattr__(self, "metric_order", order)
        object.__setattr__(self, "directions", tuple(self.directions))


@dataclass(frozen=True)
class RestyleConfig:
    mode: RestyleMode | None
    endpoints: tuple[str, ...]
    provider: ProviderConfig
    prompts: PromptConfig
    chunk: ChunkConfig
    search: SearchConfig
    retry: RetryConfig
    budget: BudgetConfig
    selection: SelectionConfig
    scoring: FidelityProfile | None
    allow_microtonal_diffusion: bool

    def __post_init__(self) -> None:
        if self.mode is not None and self.mode not in ("mock", "replay", "live"):
            raise ValueError("restyle.mode must be mock, replay, live, or null")
        endpoints = _sequence("endpoints", self.endpoints, 1)
        if endpoints != ("stable_audio_a2a",):
            raise ValueError("unsupported restyle endpoint")
        object.__setattr__(self, "endpoints", endpoints)
        for name, cls in (("provider", ProviderConfig), ("prompts", PromptConfig), ("chunk", ChunkConfig),
                          ("search", SearchConfig), ("retry", RetryConfig), ("budget", BudgetConfig),
                          ("selection", SelectionConfig)):
            if not isinstance(getattr(self, name), cls):
                raise ValueError(f"{name} must be typed immutable settings")
        if not self.provider.min_duration_sec <= self.chunk.max_duration_sec <= self.provider.max_duration_sec:
            raise ValueError("chunk duration contradicts provider bounds")
        if type(self.allow_microtonal_diffusion) is not bool:
            raise ValueError("allow_microtonal_diffusion must be boolean")
        if self.scoring is not None and (not isinstance(self.scoring, FidelityProfile)
                                         or not self.scoring.enabled or self.scoring.name != "fidelity-v1"):
            raise ValueError("scoring must be an enabled fidelity-v1 profile or null")
        if self.mode is not None and self.scoring is None:
            raise ValueError("enabled restyle requires enabled fidelity scoring")


    def to_dict(self) -> dict[str, Any]:
        """Detached closed projection; no paths, arbitrary raw fields, or credentials."""
        result: dict[str, Any] = {
            "schema": CONFIG_SCHEMA, "mode": self.mode, "endpoints": list(self.endpoints),
            "allow_microtonal_diffusion": self.allow_microtonal_diffusion,
            "scoring": self.scoring.to_dict() if self.scoring is not None else None,
        }
        for name in ("provider", "prompts", "chunk", "search", "retry", "budget", "selection"):
            result[name] = {key: list(value) if isinstance(value, tuple) else value
                            for key, value in asdict(getattr(self, name)).items()}
        return result

    def canonical_bytes(self) -> bytes:
        """Versioned sorted UTF-8 JSON, finite numbers only, terminated by one LF."""
        return (json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"),
                           ensure_ascii=True, allow_nan=False) + "\n").encode("utf-8")

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.canonical_bytes()).hexdigest()

    @classmethod
    def from_dict(cls, value: Any) -> RestyleConfig:
        expected = {f.name for f in fields(cls)} | {"schema"}
        if not isinstance(value, Mapping) or set(value) != expected or value["schema"] != CONFIG_SCHEMA:
            raise ValueError("serialized restyle configuration has missing, unknown, or unsupported fields")
        scoring = value["scoring"]
        if scoring is not None:
            scoring = load_fidelity_profile(scoring, enabled=True, strict=True)
        return cls(
            value["mode"], value["endpoints"],
            _record(ProviderConfig, value["provider"], "provider"),
            _record(PromptConfig, value["prompts"], "prompts"),
            _record(ChunkConfig, value["chunk"], "chunk"),
            _record(SearchConfig, value["search"], "search"),
            _record(RetryConfig, value["retry"], "retry"),
            _record(BudgetConfig, value["budget"], "budget"),
            _record(SelectionConfig, value["selection"], "selection"),
            scoring, value["allow_microtonal_diffusion"],
        )

    @classmethod
    def from_json(cls, data: bytes | str) -> RestyleConfig:
        if not isinstance(data, (bytes, str)) or len(data) > MAX_CONFIG_BYTES:
            raise ValueError("serialized restyle configuration exceeds its byte bound or has invalid type")
        try:
            text = data.decode("utf-8") if isinstance(data, bytes) else data
            if len(text.encode("utf-8")) > MAX_CONFIG_BYTES:
                raise ValueError("serialized restyle configuration exceeds its byte bound")
            value = json.loads(text, object_pairs_hook=_unique_object, parse_constant=_invalid_constant)
        except (UnicodeError, ValueError, RecursionError):
            # Never echo input, parser excerpts, or a credential-shaped unknown value.
            raise ValueError("invalid serialized restyle configuration JSON") from None
        return cls.from_dict(value)


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate configuration key")
        result[key] = value
    return result


def _invalid_constant(value: str) -> Any:
    raise ValueError("configuration numbers must be finite")


T = TypeVar("T")


def _record(cls: type[T], value: Any, label: str) -> T:
    if not isinstance(value, Mapping) or set(value) != {f.name for f in fields(cls)}:  # type: ignore[arg-type]
        raise ValueError(f"{label} has missing or unknown fields")
    return cls(**value)


def parse_restyle_config(raw: Mapping[str, Any]) -> RestyleConfig:
    """Validate complete effective settings, before any M3 effect is permitted."""
    stages = raw.get("stages", {})
    if not isinstance(stages, Mapping):
        raise ValueError("stages must be a mapping")
    for name in ("analysis", "render", "prompts", "restyle", "scoring"):
        if type(stages.get(name)) is not bool:
            raise ValueError(f"stages.{name} must be boolean")
    restyle = raw.get("restyle")
    required = {"mode", "endpoints", "provider", "chunk", "retry", "selection"}
    if not isinstance(restyle, Mapping) or set(restyle) != required:
        raise ValueError("restyle has missing or unknown fields")
    mode = restyle["mode"]
    if mode is None:
        if stages["restyle"] or stages["prompts"]:
            raise ValueError("enabled prompts/restyle requires an explicit mode")
    elif not all(stages[name] for name in ("analysis", "render", "prompts", "restyle", "scoring")):
        raise ValueError("restyle mode requires analysis, render, prompts, restyle and scoring stages")
    scoring = (load_fidelity_profile(raw.get("scoring"), enabled=True)
               if stages["scoring"] else None)
    if scoring is not None and scoring.name != "fidelity-v1":
        raise ValueError("M3 requires the fidelity-v1 scorer profile")
    edo = raw.get("edo", {})
    if not isinstance(edo, Mapping):
        raise ValueError("edo must be a mapping")
    return RestyleConfig(
        mode, restyle["endpoints"],
        _record(ProviderConfig, restyle["provider"], "provider"),
        _record(PromptConfig, raw.get("prompts"), "prompts"),
        _record(ChunkConfig, restyle["chunk"], "chunk"),
        _record(SearchConfig, raw.get("search"), "search"),
        _record(RetryConfig, restyle["retry"], "retry"),
        _record(BudgetConfig, raw.get("budget"), "budget"),
        _record(SelectionConfig, restyle["selection"], "selection"),
        scoring, edo.get("allow_microtonal_diffusion", False),
    )
