"""Deterministic, provider-neutral prompt records for optional restyling."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
import re
from typing import Any, Mapping


PROMPT_SCHEMA = "aimusic.audio.restyle-prompt/1"
PROMPT_TEMPLATE = "bounded-musical-facts-v1"
SUPPORTED_ROLES = ("bass", "comping", "drums", "lead")
TUNING_CLASSES = ("direct_12", "controlled_microtonal")
MAX_TEXT = 800
_SHA = re.compile(r"[0-9a-f]{64}")
_METER = re.compile(r"[1-9][0-9]?/[1-9][0-9]?")


def _canonical(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":"),
                       ensure_ascii=True, allow_nan=False) + "\n").encode("utf-8")


def _text(name: str, value: str, *, maximum: int = 120) -> str:
    if (not isinstance(value, str) or not value.strip() or len(value) > maximum
            or any(ord(char) < 32 for char in value)):
        raise ValueError(f"{name} must be bounded printable text")
    return value.strip()


def _optional_text(name: str, value: str | None) -> str | None:
    return None if value is None else _text(name, value)


def _identity(name: str, value: str) -> str:
    if not isinstance(value, str) or _SHA.fullmatch(value) is None:
        raise ValueError(f"{name} must be a lowercase SHA-256")
    return value


@dataclass(frozen=True)
class PromptFacts:
    """Trusted musical facts bound to one source chunk."""

    source_sha256: str
    analysis_sha256: str
    chunk_id: str
    role: str
    tempo_bpm: float
    meter: str
    key: str | None
    section: str | None
    tension: float | None
    tuning_class: str

    def __post_init__(self) -> None:
        _identity("source_sha256", self.source_sha256)
        _identity("analysis_sha256", self.analysis_sha256)
        _text("chunk_id", self.chunk_id)
        if self.role not in SUPPORTED_ROLES:
            raise ValueError(f"unsupported prompt role: {self.role!r}")
        if (isinstance(self.tempo_bpm, bool)
                or not isinstance(self.tempo_bpm, (int, float))
                or not math.isfinite(float(self.tempo_bpm))
                or not 20.0 <= float(self.tempo_bpm) <= 400.0):
            raise ValueError("tempo_bpm must be finite and in [20, 400]")
        object.__setattr__(self, "tempo_bpm", float(self.tempo_bpm))
        if not isinstance(self.meter, str) or _METER.fullmatch(self.meter) is None:
            raise ValueError("meter must be a bounded positive N/D value")
        numerator, denominator = (int(value) for value in self.meter.split("/"))
        if numerator > 32 or denominator not in (1, 2, 4, 8, 16, 32):
            raise ValueError("meter is outside supported bounds")
        object.__setattr__(self, "key", _optional_text("key", self.key))
        object.__setattr__(self, "section", _optional_text("section", self.section))
        if self.tension is not None:
            if (isinstance(self.tension, bool)
                    or not isinstance(self.tension, (int, float))
                    or not math.isfinite(float(self.tension))
                    or not 0.0 <= float(self.tension) <= 1.0):
                raise ValueError("tension must be finite and in [0, 1]")
            object.__setattr__(self, "tension", float(self.tension))
        if self.tuning_class not in TUNING_CLASSES:
            raise ValueError("unsupported tuning_class")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "PromptFacts":
        fields = tuple(cls.__dataclass_fields__)
        if set(data) != set(fields):
            raise ValueError("invalid prompt fact fields")
        return cls(*(data[field] for field in fields))


@dataclass(frozen=True)
class PromptTemplate:
    identity: str = PROMPT_TEMPLATE
    odd_meter_negative: str = "no four-on-the-floor pulse"

    def __post_init__(self) -> None:
        _text("template identity", self.identity)
        _text("odd-meter negative", self.odd_meter_negative, maximum=160)

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


@dataclass(frozen=True)
class PromptVariant:
    index: int
    descriptor: str

    def __post_init__(self) -> None:
        if type(self.index) is not int or not 0 <= self.index <= 31:
            raise ValueError("prompt variant index must be in [0, 31]")
        _text("prompt variant descriptor", self.descriptor, maximum=160)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PromptRecord:
    schema: str
    facts: PromptFacts
    template: PromptTemplate
    variant: PromptVariant
    positive: str
    negative: str

    def __post_init__(self) -> None:
        if self.schema != PROMPT_SCHEMA:
            raise ValueError("unsupported prompt schema")
        _text("positive prompt", self.positive, maximum=MAX_TEXT)
        _text("negative prompt", self.negative, maximum=MAX_TEXT)
        expected_positive, expected_negative = _project_text(
            self.facts, self.template, self.variant)
        if (self.positive, self.negative) != (expected_positive, expected_negative):
            raise ValueError("prompt text contradicts bound facts/template/variant")

    def to_dict(self) -> dict[str, Any]:
        return {"schema": self.schema, "facts": self.facts.to_dict(),
                "template": self.template.to_dict(), "variant": self.variant.to_dict(),
                "positive": self.positive, "negative": self.negative}

    def canonical_bytes(self) -> bytes:
        return _canonical(self.to_dict())

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.canonical_bytes()).hexdigest()

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "PromptRecord":
        if set(data) != {"schema", "facts", "template", "variant", "positive", "negative"}:
            raise ValueError("invalid prompt record fields")
        template = data["template"]
        variant = data["variant"]
        if not isinstance(template, Mapping) or set(template) != {"identity", "odd_meter_negative"}:
            raise ValueError("invalid prompt template fields")
        if not isinstance(variant, Mapping) or set(variant) != {"index", "descriptor"}:
            raise ValueError("invalid prompt variant fields")
        return cls(data["schema"], PromptFacts.from_dict(data["facts"]),
                   PromptTemplate(template["identity"], template["odd_meter_negative"]),
                   PromptVariant(variant["index"], variant["descriptor"]),
                   data["positive"], data["negative"])


def project_prompt(facts: PromptFacts, *, variant: PromptVariant,
                   template: PromptTemplate = PromptTemplate()) -> PromptRecord:
    """Project trusted facts through a versioned local template; no I/O occurs."""
    positive, negative = _project_text(facts, template, variant)
    return PromptRecord(PROMPT_SCHEMA, facts, template, variant, positive, negative)


def _project_text(facts: PromptFacts, template: PromptTemplate,
                  variant: PromptVariant) -> tuple[str, str]:
    key = facts.key if facts.key is not None else "unknown key"
    section = facts.section if facts.section is not None else "unknown section"
    tension = "unknown tension" if facts.tension is None else f"tension {facts.tension:.3f}"
    tuning = ("12-EDO tuning" if facts.tuning_class == "direct_12"
              else "preserve the supplied controlled microtonal tuning")
    positive = (f"{facts.role} stem; {facts.tempo_bpm:.3f} BPM; meter {facts.meter}; "
                f"{key}; section {section}; {tension}; {tuning}; {variant.descriptor}")
    negatives = ["no tempo drift", "no meter change", "no role substitution"]
    if facts.meter != "4/4":
        negatives.append(template.odd_meter_negative)
    if facts.tuning_class == "controlled_microtonal":
        negatives.append("no twelve-tone equal-temperament pitch correction")
    return positive, "; ".join(negatives)


__all__ = ["MAX_TEXT", "PROMPT_SCHEMA", "PROMPT_TEMPLATE", "PromptFacts",
           "PromptRecord", "PromptTemplate", "PromptVariant", "SUPPORTED_ROLES",
           "TUNING_CLASSES", "project_prompt"]
