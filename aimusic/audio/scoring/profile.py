"""Validated offline fidelity-scoring profiles."""
from __future__ import annotations

from dataclasses import dataclass
import math
from types import MappingProxyType
from typing import Any, Mapping


SUPPORTED_METRICS = ("rhythm", "notes", "tuning")
PROFILE_FIELDS = {"name", "weights", "floors", "tolerances", "max_polyphony", "enabled"}
FLOOR_FIELDS = {"rhythm_f", "notes_f1", "tuning_cents_p95"}
TOLERANCE_FIELDS = {
    "onset_tolerance_sec", "pitch_tolerance_cents",
    "activity_tolerance_sec", "numeric_epsilon",
}
ROLE_DOMAINS = {
    "drums": {"rhythm": "required", "notes": "not_applicable", "tuning": "not_applicable"},
    "bass": {"rhythm": "required", "notes": "required", "tuning": "not_applicable"},
    "lead": {"rhythm": "required", "notes": "required", "tuning": "not_applicable"},
    "comping": {"rhythm": "required", "notes": "unmeasured", "tuning": "unmeasured"},
    "mix": {"rhythm": "required", "notes": "unmeasured", "tuning": "unmeasured"},
}


def _number(name: str, value: Any, *, minimum: float, maximum: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ValueError(f"{name} must be a finite number")
    result = float(value)
    if result < minimum or (maximum is not None and result > maximum):
        bound = f"[{minimum}, {maximum}]" if maximum is not None else f">= {minimum}"
        raise ValueError(f"{name} must be {bound}")
    return result


def _mapping(values: Mapping[str, float]) -> Mapping[str, float]:
    return MappingProxyType(dict(sorted(values.items())))


@dataclass(frozen=True)
class FidelityProfile:
    name: str
    weights: Mapping[str, float]
    floors: Mapping[str, float]
    tolerances: Mapping[str, float]
    max_polyphony: int = 1
    enabled: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("profile name must be nonempty")
        if type(self.enabled) is not bool:
            raise ValueError("profile enabled must be boolean")
        if any(not isinstance(k, str) for k in self.weights):
            raise ValueError("weight names must be strings")
        if set(self.floors) != FLOOR_FIELDS:
            raise ValueError("profile floors must contain exactly the fidelity-v1 floor fields")
        if set(self.tolerances) != TOLERANCE_FIELDS:
            raise ValueError("profile tolerances must contain exactly the fidelity-v1 tolerance fields")
        weights = {k: _number(f"weight {k}", v, minimum=0.0) for k, v in self.weights.items()}
        if self.enabled and (set(weights) - set(SUPPORTED_METRICS)):
            raise ValueError(f"unsupported positive metric weights: {sorted(set(weights) - set(SUPPORTED_METRICS))}")
        if self.enabled and (not weights or sum(weights.values()) <= 0):
            raise ValueError("enabled profile requires positive supported weights")
        floors = {
            "rhythm_f": _number("rhythm_f", self.floors.get("rhythm_f"), minimum=0.0, maximum=1.0),
            "notes_f1": _number("notes_f1", self.floors.get("notes_f1"), minimum=0.0, maximum=1.0),
            "tuning_cents_p95": _number("tuning_cents_p95", self.floors.get("tuning_cents_p95"), minimum=1e-12),
        }
        tolerances = {
            "onset_tolerance_sec": _number("onset_tolerance_sec", self.tolerances.get("onset_tolerance_sec"), minimum=1e-12),
            "pitch_tolerance_cents": _number("pitch_tolerance_cents", self.tolerances.get("pitch_tolerance_cents"), minimum=1e-12),
            "activity_tolerance_sec": _number("activity_tolerance_sec", self.tolerances.get("activity_tolerance_sec"), minimum=0.0),
            "numeric_epsilon": _number("numeric_epsilon", self.tolerances.get("numeric_epsilon"), minimum=0.0),
        }
        if type(self.max_polyphony) is not int or self.max_polyphony < 1:
            raise ValueError("max_polyphony must be a positive integer")
        object.__setattr__(self, "weights", _mapping(weights))
        object.__setattr__(self, "floors", _mapping(floors))
        object.__setattr__(self, "tolerances", _mapping(tolerances))

    @classmethod
    def defaults(cls) -> "FidelityProfile":
        return cls(
            "fidelity-v1",
            {"rhythm": 0.45, "notes": 0.45, "tuning": 0.10},
            {"rhythm_f": 0.85, "notes_f1": 0.70, "tuning_cents_p95": 15.0},
            {"onset_tolerance_sec": 0.05, "pitch_tolerance_cents": 50.0,
             "activity_tolerance_sec": 0.08, "numeric_epsilon": 1e-9},
        )

    def domain_for(self, role: str, *, polyphony: int = 1, controlled_tuning: bool = False) -> dict[str, str]:
        if role not in ROLE_DOMAINS:
            return {name: "unmeasured" for name in SUPPORTED_METRICS}
        result = dict(ROLE_DOMAINS[role])
        if polyphony > self.max_polyphony and result["notes"] == "required":
            result["notes"] = "unmeasured"
        if controlled_tuning and role in ("bass", "lead") and polyphony <= self.max_polyphony:
            result["tuning"] = "required"
        return result

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "weights": dict(self.weights),
            "floors": dict(self.floors),
            "tolerances": dict(self.tolerances),
            "max_polyphony": self.max_polyphony,
            "enabled": self.enabled,
        }


def load_fidelity_profile(data: Mapping[str, Any] | None, *, enabled: bool,
                          strict: bool = False) -> FidelityProfile:
    if type(enabled) is not bool:
        raise ValueError("profile enabled flag must be boolean")
    if data is not None and not isinstance(data, Mapping):
        raise ValueError("scoring profile must be a mapping")
    raw = dict(data or {})
    if not enabled and not strict:
        defaults = FidelityProfile.defaults()
        return FidelityProfile(
            "disabled-legacy",
            {},
            defaults.floors,
            defaults.tolerances,
            defaults.max_polyphony,
            False,
        )
    defaults = FidelityProfile.defaults()
    if strict and set(raw) != PROFILE_FIELDS:
        raise ValueError("serialized scoring profile has missing or unknown fields")
    if set(raw) - PROFILE_FIELDS:
        raise ValueError("scoring profile has unknown fields")
    if "enabled" in raw and (type(raw["enabled"]) is not bool or raw["enabled"] is not enabled):
        raise ValueError("profile enabled flag is invalid or contradictory")
    if strict and not enabled:
        raise ValueError("a fidelity report must bind an enabled scoring profile")
    weights = raw.get("weights", defaults.weights)
    floors = raw.get("floors", defaults.floors)
    tolerances = raw.get("tolerances", defaults.tolerances)
    if not isinstance(weights, Mapping) or not isinstance(floors, Mapping) or not isinstance(tolerances, Mapping):
        raise ValueError("profile weights, floors, and tolerances must be mappings")
    if set(floors) - FLOOR_FIELDS or set(tolerances) - TOLERANCE_FIELDS:
        raise ValueError("profile floors or tolerances contain unknown fields")
    if strict and (set(floors) != FLOOR_FIELDS or set(tolerances) != TOLERANCE_FIELDS):
        raise ValueError("serialized profile floors/tolerances are incomplete")
    merged_floors = {**defaults.floors, **floors}
    merged_tolerances = {**defaults.tolerances, **tolerances}
    return FidelityProfile(
        raw.get("name", defaults.name),
        weights,
        merged_floors,
        merged_tolerances,
        raw.get("max_polyphony", defaults.max_polyphony),
        True,
    )
